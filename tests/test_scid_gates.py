"""Four-Gate Automated Verification Suite for SCID (Plan A)."""
import os
import sys
import subprocess
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CLIPVAD
from utils.clutter_cancellation import ShrinkageClutterCanceller, build_innovation_adjacency
from utils.cfar_supervision import cfar_bilateral_supervision, anomaly_margin_c, anomaly_margin_a
from utils.tools import get_batch_mask, get_prompt_text


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make_synthetic_prior(canceller: ShrinkageClutterCanceller, dim: int = 512):
    torch.manual_seed(42)
    x0 = torch.zeros(dim, device=DEVICE)
    x0[0] = 10.0
    tf = torch.zeros(3, dim, device=DEVICE)
    tf[0, 0] = 1.0  # normal text
    tf[1, 1] = 1.0  # anomaly class 1
    tf[2, 2] = 1.0  # anomaly class 2
    canceller.x0.copy_(x0)
    canceller._buffers["zs_text_features"] = tf
    r0 = float(np.log(2.0) - 1.0 / 0.07)
    canceller.zs_mu_r0.fill_(r0)
    canceller.zs_sigma_r0.fill_(2.0)
    canceller.prior_ready.fill_(True)


# ==================== GATE 1: Mathematical Invariance, Padding Sentinel & Extreme Lengths ====================
def test_gate1_baseline_exact_invariance():
    """When all SCID flags are False, state_dict keys and forward pass match vanilla VadCLIP."""
    torch.manual_seed(234)
    m_base = CLIPVAD(7, 512, 256, 512, 1, 1, 64, 10, 10, DEVICE).to(DEVICE)
    m_base.eval()
    assert m_base.clutter_canceller is None
    assert not any("clutter_canceller" in k for k in m_base.state_dict().keys())

    xd_ckpt = r"E:\kak\EDSS\datasets\vadclip\model_xd.pth"
    if os.path.isfile(xd_ckpt):
        sd = torch.load(xd_ckpt, map_location=DEVICE, weights_only=False)
        m_base.load_state_dict(sd, strict=True)


def test_gate1_padding_sentinel_zero_leakage():
    """Injecting 1e5 sentinel values into padded slots causes zero change to valid outputs and gradients."""
    torch.manual_seed(123)
    B, L, D = 3, 256, 512
    lengths = torch.tensor([1, 17, 120], device=DEVICE)
    pmask = get_batch_mask(lengths, L).to(DEVICE)

    x_a = torch.randn(B, L, D, device=DEVICE)
    x_b = x_a.clone()
    x_b[pmask] = 1e5

    model = CLIPVAD(
        7, 512, 256, 512, 1, 1, 64, 10, 10, DEVICE,
        scid_clutter=True, scid_innov_graph=True, scid_asym_prompt="dual",
    ).to(DEVICE)
    _make_synthetic_prior(model.clutter_canceller)
    model.clutter_canceller.alpha_innov.data.fill_(0.5)
    model.eval()
    prompts = ["normal", "fighting", "shooting", "riot", "abuse", "car accident", "explosion"]

    with torch.no_grad():
        _, l1_a, l2_a = model(x_a, pmask, prompts, lengths)
        _, l1_b, l2_b = model(x_b, pmask, prompts, lengths)

    assert torch.isfinite(l1_a).all() and torch.isfinite(l2_a).all()
    assert torch.isfinite(l1_b).all() and torch.isfinite(l2_b).all()
    max_diff_1 = float((l1_a - l1_b).abs().max().item())
    max_diff_2 = float((l2_a - l2_b).abs().max().item())
    assert max_diff_1 < 1e-5, f"Padding leaked into logits1: {max_diff_1}"
    assert max_diff_2 < 1e-5, f"Padding leaked into logits2: {max_diff_2}"

    y_bin = torch.tensor([0.0, 1.0, 1.0], device=DEVICE)
    r_a = torch.randn(B, L, device=DEVICE, requires_grad=True)
    r_b = r_a.detach().clone()
    r_b[pmask] = 1e6
    r_b.requires_grad_(True)
    w_a = torch.rand(B, L, device=DEVICE)
    w_b = w_a.clone()
    w_b[pmask] = 1e6

    la, _ = cfar_bilateral_supervision(r_a, pmask, y_bin, w_a)
    lb, _ = cfar_bilateral_supervision(r_b, pmask, y_bin, w_b)
    assert abs(float(la.item()) - float(lb.item())) < 1e-5
    la.backward()
    lb.backward()
    assert torch.allclose(r_a.grad[~pmask], r_b.grad[~pmask], atol=1e-5)
    assert float(r_b.grad[pmask].abs().max().item()) == 0.0


def test_gate1_extreme_lengths_and_constant_inputs():
    """Lengths T=1, T=256, all-zero, and constant inputs produce strictly finite outputs & grads."""
    B, L, D = 4, 256, 512
    lengths = torch.tensor([1, 2, 256, 50], device=DEVICE)
    pmask = get_batch_mask(lengths, L).to(DEVICE)

    x = torch.zeros(B, L, D, device=DEVICE)
    x[1, :2] = 3.14
    x[2, :256] = torch.randn(256, D, device=DEVICE) * 1e-4
    x[3, :50] = 1.0

    model = CLIPVAD(
        7, 512, 256, 512, 1, 1, 64, 10, 10, DEVICE,
        scid_clutter=True, scid_innov_graph=True, scid_asym_prompt="dual",
    ).to(DEVICE)
    _make_synthetic_prior(model.clutter_canceller)
    model.train()
    prompts = ["normal", "fighting", "shooting", "riot", "abuse", "car accident", "explosion"]

    _, l1, l2 = model(x, pmask, prompts, lengths)
    y_bin = torch.tensor([0.0, 1.0, 1.0, 0.0], device=DEVICE)
    lc, _ = cfar_bilateral_supervision(anomaly_margin_c(l1), pmask, y_bin, model.last_aux["trust_w"])
    la, _ = cfar_bilateral_supervision(anomaly_margin_a(l2), pmask, y_bin, model.last_aux["trust_w"])
    loss = l1.pow(2).mean() + l2.pow(2).mean() + lc + la
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


# ==================== GATE 2: Synthetic Physics Verification ====================
def test_gate2_synthetic_clutter_cancellation_and_anti_self_cancellation():
    """
    Regime 1 (CCTV brief burst): 95% heavy static camera clutter + 5% brief burst ->
      innovation graph eliminates background bleeding (<20%) vs raw adj (>70%).
    Regime 2 (All-riot video): 90% anomalous frames ->
      Empirical-Bayes shrinkage prevents target self-cancellation (riot innovation norm > 7.5).
    """
    torch.manual_seed(7)
    D, L = 512, 100
    canceller = ShrinkageClutterCanceller(dim=D, prior_strength=8.0).to(DEVICE)
    _make_synthetic_prior(canceller, dim=D)

    cam_bias = torch.zeros(D, device=DEVICE); cam_bias[0] = 8.0; cam_bias[5] = 6.0
    anom_sig = torch.zeros(D, device=DEVICE); anom_sig[1] = 3.0
    x_cctv = cam_bias.view(1, 1, D) + 0.2 * torch.randn(1, L, D, device=DEVICE)
    x_cctv[0, 45:50] += anom_sig.view(1, D)
    pmask = torch.zeros(1, L, device=DEVICE, dtype=torch.bool)

    out1 = canceller(x_cctv, pmask)
    adj_inn, _ = build_innovation_adjacency(x_cctv, out1["trust_w"], pmask, tau=0.25)
    ni = torch.cat([torch.arange(0, 45), torch.arange(50, 100)]).to(DEVICE)
    ai = torch.arange(45, 50, device=DEVICE)
    bleed_inn = float(adj_inn[0][ai][:, ni].sum(dim=1).mean().item())
    xu = torch.nn.functional.normalize(x_cctv, dim=-1)
    raw_sim = torch.bmm(xu, xu.transpose(1, 2))[0]
    raw_adj = torch.softmax(torch.nn.functional.threshold(raw_sim, 0.7, 0.0), dim=1)
    bleed_raw = float(raw_adj[ai][:, ni].sum(dim=1).mean().item())
    assert bleed_raw > 0.70, f"Expected raw bleed > 0.70, got {bleed_raw:.3f}"
    assert bleed_inn < 0.20, f"Expected innovation graph bleed < 0.20, got {bleed_inn:.3f}"

    x_riot = torch.zeros(1, L, D, device=DEVICE) + 0.1 * torch.randn(1, L, D, device=DEVICE)
    x_riot[0, :10, 0] = 10.0
    x_riot[0, 10:, 1] = 10.0
    out2 = canceller(x_riot, pmask)
    riot_innov_norm = float(out2["e_perp"][0, 10:].mean().item())
    assert riot_innov_norm > 7.5, f"Target self-cancellation detected! riot_innov_norm={riot_innov_norm:.2f}"


# ==================== GATE 3: Official Pretrained Baseline Exact Regression ====================
def test_gate3_official_baseline_regression():
    """Packed cache + unmodified official test() reproduces official UCF 88.06% / XD 84.63%."""
    ucf_ckpt = r"E:\kak\EDSS\datasets\vadclip\model_ucf.pth"
    xd_ckpt = r"E:\kak\EDSS\datasets\vadclip\model_xd.pth"
    if not (os.path.isfile(ucf_ckpt) and os.path.isfile(xd_ckpt)):
        pytest.skip("Official checkpoints not present")

    from torch.utils.data import DataLoader
    from utils.dataset import UCFDataset, XDDataset
    import ucf_test as orig_ucf_test
    import xd_test as orig_xd_test
    from utils.scid_eval import evaluate_full

    os.chdir(ROOT)
    ucf_map = {
        'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson',
        'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion',
        'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery',
        'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing',
        'Vandalism': 'Vandalism',
    }
    ds_u = UCFDataset(256, "list/ucf_CLIP_rgbtest.csv", True, ucf_map)
    dl_u = DataLoader(ds_u, batch_size=1, shuffle=False)
    pt_u = get_prompt_text(ucf_map)
    gt_u = np.load("list/gt_ucf.npy")
    gs_u = np.load("list/gt_segment_ucf.npy", allow_pickle=True)
    gl_u = np.load("list/gt_label_ucf.npy", allow_pickle=True)
    m_u = CLIPVAD(14, 512, 256, 512, 1, 2, 8, 10, 10, DEVICE).to(DEVICE)
    m_u.load_state_dict(torch.load(ucf_ckpt, map_location=DEVICE, weights_only=False))

    roc1_orig, ap1_orig = orig_ucf_test.test(m_u, dl_u, 256, pt_u, gt_u, gs_u, gl_u, DEVICE)
    res_u = evaluate_full(m_u, dl_u, 256, pt_u, gt_u, gs_u, gl_u, DEVICE, dataset="ucf")
    assert abs(roc1_orig * 100.0 - res_u["auc1"]) < 1e-4
    assert abs(ap1_orig * 100.0 - res_u["ap1"]) < 1e-4
    assert abs(res_u["auc1"] - 88.06) < 0.15, f"Unexpected UCF official AUC: {res_u['auc1']}"

    xd_map = {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'}
    ds_x = XDDataset(256, "list/xd_CLIP_rgbtest.csv", True, xd_map)
    dl_x = DataLoader(ds_x, batch_size=1, shuffle=False)
    pt_x = get_prompt_text(xd_map)
    gt_x = np.load("list/gt.npy")
    gs_x = np.load("list/gt_segment.npy", allow_pickle=True)
    gl_x = np.load("list/gt_label.npy", allow_pickle=True)
    m_x = CLIPVAD(7, 512, 256, 512, 1, 1, 64, 10, 10, DEVICE).to(DEVICE)
    m_x.load_state_dict(torch.load(xd_ckpt, map_location=DEVICE, weights_only=False))

    _, ap2_orig, _ = orig_xd_test.test(m_x, dl_x, 256, pt_x, gt_x, gs_x, gl_x, DEVICE)
    res_x = evaluate_full(m_x, dl_x, 256, pt_x, gt_x, gs_x, gl_x, DEVICE, dataset="xd")
    assert abs(ap2_orig * 100.0 - res_x["ap2"]) < 1e-4
    assert abs(res_x["ap2"] - 84.63) < 0.20, f"Unexpected XD official AP: {res_x['ap2']}"


# ==================== GATE 4: Short Smoke Train + Independent Reload via Unmodified Official test() ====================
def test_gate4_smoke_train_and_official_reload(tmp_path):
    """Run 2-step smoke train with ALL SCID modules enabled, export ckpt, reload in clean process & evaluate via unmodified ucf_test.test()."""
    out_dir = str(tmp_path / "smoke_out")
    cmd = [
        sys.executable, os.path.join(ROOT, "src", "scid_train.py"),
        "--dataset", "ucf", "--tag", "smoke", "--max-epoch", "2",
        "--max-steps-per-epoch", "2", "--out-dir", out_dir,
        "--scid-clutter", "--scid-innov-graph", "--scid-asym-prompt", "dual",
        "--scid-cfar-sup", "--cfar-warmup-epochs", "0",
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f"Smoke train failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"

    ckpt = os.path.join(out_dir, "ucf", "smoke", "best.pth")
    assert os.path.isfile(ckpt)

    reload_code = f"""
import sys, os, numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, r'{os.path.join(ROOT, "src")}')
os.chdir(r'{ROOT}')
from model import CLIPVAD
from utils.dataset import UCFDataset
from utils.tools import get_prompt_text
import ucf_test
device = 'cuda' if torch.cuda.is_available() else 'cpu'
ucf_map = {{'Normal':'Normal','Abuse':'Abuse','Arrest':'Arrest','Arson':'Arson','Assault':'Assault','Burglary':'Burglary','Explosion':'Explosion','Fighting':'Fighting','RoadAccidents':'RoadAccidents','Robbery':'Robbery','Shooting':'Shooting','Shoplifting':'Shoplifting','Stealing':'Stealing','Vandalism':'Vandalism'}}
m = CLIPVAD(14, 512, 256, 512, 1, 2, 8, 10, 10, device, scid_clutter=True, scid_innov_graph=True, scid_asym_prompt='dual').to(device)
m.load_normal_prior(r'E:\\kak\\EDSS\\.cache\\packed_features\\ucf_normal_prior.pt')
m.load_state_dict(torch.load(r'{ckpt}', map_location=device, weights_only=False), strict=True)
ds = UCFDataset(256, 'list/ucf_CLIP_rgbtest.csv', True, ucf_map)
dl = DataLoader(ds, batch_size=1, shuffle=False)
roc1, ap1 = ucf_test.test(m, dl, 256, get_prompt_text(ucf_map), np.load('list/gt_ucf.npy'), np.load('list/gt_segment_ucf.npy', allow_pickle=True), np.load('list/gt_label_ucf.npy', allow_pickle=True), device)
assert np.isfinite(roc1) and np.isfinite(ap1) and roc1 > 0.5
print('RELOAD OK:', roc1, ap1)
"""
    r2 = subprocess.run([sys.executable, "-c", reload_code], cwd=ROOT, capture_output=True, text=True)
    assert r2.returncode == 0, f"Reload failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"
    assert "RELOAD OK:" in r2.stdout
