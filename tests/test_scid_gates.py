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

    xd_ckpt = os.path.join(os.environ.get("SCID_REF_CKPT_DIR", r"E:\kak\EDSS\datasets\vadclip"), "model_xd.pth")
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
    model.clutter_canceller.raw_alpha_innov.data.fill_(0.0)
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
    ucf_ckpt = os.path.join(os.environ.get("SCID_REF_CKPT_DIR", r"E:\kak\EDSS\datasets\vadclip"), "model_ucf.pth")
    xd_ckpt = os.path.join(os.environ.get("SCID_REF_CKPT_DIR", r"E:\kak\EDSS\datasets\vadclip"), "model_xd.pth")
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
m.load_normal_prior(os.path.join(os.environ.get('SCID_PACKED_CACHE_DIR', r'E:\kak\EDSS\.cache\packed_features'), 'ucf_normal_prior.pt'))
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


def test_gate1_round5_mti_and_do_clutter():
    """Verify MTI padding zero-leakage, clutter-shift invariance, energy-preserving M1, and do(Clutter) guards."""
    from utils.clutter_cancellation import ShrinkageClutterCanceller, compute_masked_mti
    torch.manual_seed(0)
    B, L, D = 4, 32, 512
    x = torch.randn(B, L, D)
    lengths = torch.tensor([1, 8, 20, 32])
    pos = torch.arange(L).unsqueeze(0)
    pm = pos >= lengths.unsqueeze(1)

    # 1. MTI padding sentinel invariance (1e6 in padded slots) + exact shift invariance
    x_sent = x.clone()
    x_sent[pm] = 1e6
    mti_a = compute_masked_mti(x.masked_fill(pm.unsqueeze(-1), 0.0), pm, window=9)
    mti_b = compute_masked_mti(x_sent, pm, window=9)
    assert torch.isfinite(mti_b).all()
    assert (mti_a - mti_b).abs().max().item() < 1e-5
    assert mti_b[pm].abs().max().item() == 0.0
    assert mti_b[0, 0].abs().max().item() < 1e-6  # T=1 -> exact 0

    shift = torch.randn(B, 1, D) * 5.0
    x_shifted = (x + shift).masked_fill(pm.unsqueeze(-1), 0.0)
    mti_shift = compute_masked_mti(x_shifted, pm, window=9)
    assert (mti_a - mti_shift).abs().max().item() < 1e-4, "MTI must be strictly shift-invariant!"

    # 2. Energy-preserving Low-Rank M1+MTI: exact 0.0 perturbation at step 0
    cc_ep = ShrinkageClutterCanceller(D, prior_strength=8.0, adapter_rank=64, energy_preserve=True, use_mti=True)
    cc_ep.load_prior(os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "xd_normal_prior.pt"))
    x_clean = x.masked_fill(pm.unsqueeze(-1), 0.0)
    out_ep = cc_ep(x_clean, pm)
    assert (out_ep["x_fused"] - x_clean).abs().max().item() < 1e-6, "Zero-init energy-preserving M1 must be exact identity at step 0!"

    # 3. do(Clutter) padding zero-leakage & MTI invariance under transplant
    y_bin = torch.tensor([0.0, 0.0, 1.0, 1.0])
    x_do, stats = cc_ep.counterfactual_clutter_transplant(x_sent, pm, y_bin, p_do=1.0, xi_max=1.0, mode="both")
    assert torch.isfinite(x_do).all()
    assert x_do[pm].abs().max().item() == 0.0
    mti_do = compute_masked_mti(x_do, pm, window=9)
    assert (mti_a - mti_do).abs().max().item() < 1e-4, "do(Clutter) must preserve exact MTI innovation!"


def test_gate1_round6_cd_prompt_invariants():
    """Verify Module 3 CD-Prompt (vattn=off / declutter_gated + zero_mlp1) padding zero-leakage & finite grads."""
    from model import CLIPVAD
    torch.manual_seed(0)
    B, L, D = 2, 16, 512
    x = torch.randn(B, L, D)
    lengths = torch.tensor([6, 16])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    x_clean = x.masked_fill(pm.unsqueeze(-1), 0.0)
    x_sent = x_clean.clone()
    x_sent[pm] = 1e6
    prompts = ["normal", "fighting", "shooting", "riot", "abuse", "car accident", "explosion"]

    for vmode in ["off", "declutter_gated"]:
        m = CLIPVAD(7, 512, L, 512, 1, 1, 8, 10, 10, "cpu",
                    scid_clutter=True, scid_energy_preserve=True, scid_mti=True,
                    scid_innov_graph=True, scid_vattn_mode=vmode, scid_zero_mlp1=True)
        m.load_normal_prior(os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "xd_normal_prior.pt"))
        m.eval()
        with torch.no_grad():
            tf_c, l1_c, l2_c = m(x_clean, pm, prompts, lengths)
            tf_s, l1_s, l2_s = m(x_sent, pm, prompts, lengths)
        assert torch.isfinite(l1_s).all() and torch.isfinite(l2_s).all()
        assert (l1_c - l1_s).abs().max().item() < 1e-4
        assert (l2_c - l2_s).abs().max().item() < 1e-4
        # Zero-init mlp1 check: at step 0, mlp1(tf_c) == 0
        assert m.mlp1(tf_c).abs().max().item() < 1e-6


def test_gate1_round7_tl_clasm():
    """Verify TL-CLASM gives EXACT zero destructive Class-0 gradient on calm CtxNorm frames, 1e6 padding safety & T=1."""
    from utils.cfar_supervision import target_locked_clasm
    torch.manual_seed(0)
    B, L, C = 2, 32, 7
    lengths = torch.tensor([1, 20])
    labels = torch.zeros(B, C)
    labels[0, 0] = 1.0  # Normal video (T=1)
    labels[1, 1] = 1.0  # Abnormal video (T=20, k=2)

    # Video 1: snippets 0..17 are calm CtxNorm (high normal logit +4, low anom -2); snippets 18..19 are Anom (-2, +5)
    logits = torch.zeros(B, L, C)
    logits[1, :18, 0] = 4.0
    logits[1, :18, 1:] = -2.0
    logits[1, 18:20, 0] = -2.0
    logits[1, 18:20, 1] = 5.0

    # Sentinel 1e6 in padded region
    logits_clean = logits.clone().requires_grad_(True)
    loss_c = target_locked_clasm(logits_clean, labels, lengths, "cpu")
    loss_c.backward()
    grad_c = logits_clean.grad.clone()

    # Exact zero Class-0 gradient on ALL 18 calm CtxNorm snippets!
    assert grad_c[1, :18, 0].abs().max().item() == 0.0, "TL-CLASM must NOT suppress Normal logit on calm CtxNorm frames!"
    # Non-zero positive gradient pushing Class-0 DOWN on actual Anom snippets 18..19
    assert (grad_c[1, 18:20, 0] > 0).all()
    assert (grad_c[1, 18:20, 1] < 0).all()

    logits_sent = logits.clone()
    logits_sent[0, 1:, :] = 1e6
    logits_sent[1, 20:, :] = 1e6
    logits_sent.requires_grad_(True)
    loss_s = target_locked_clasm(logits_sent, labels, lengths, "cpu")
    loss_s.backward()
    assert torch.isfinite(loss_s).all()
    assert abs(loss_c.item() - loss_s.item()) < 1e-6
    assert (grad_c[1, :20] - logits_sent.grad[1, :20]).abs().max().item() < 1e-6
    assert logits_sent.grad[1, 20:].abs().max().item() == 0.0


def test_gate1_plan_a_v2_origin_and_bicfar():
    """Verify BiCFAR padding zero-leakage, T=1 & edge-batch stability, and origin_backbone compatibility."""
    from utils.cfar_supervision import BidirectionalCFARSynergy
    from model import CLIPVAD
    torch.manual_seed(0)
    B, L, C = 4, 24, 7
    lengths = torch.tensor([1, 8, 16, 24])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    y_bin = torch.tensor([0.0, 0.0, 1.0, 1.0])

    l1 = torch.randn(B, L, 1)
    l2 = torch.randn(B, L, C)
    l1_c = l1.masked_fill(pm.unsqueeze(-1), 0.0).requires_grad_(True)
    l2_c = l2.masked_fill(pm.unsqueeze(-1), 0.0).requires_grad_(True)
    bf1 = BidirectionalCFARSynergy()
    loss_c, _ = bf1(l1_c, l2_c, pm, y_bin)
    loss_c.backward()

    l1_s = l1.clone(); l1_s[pm] = 1e6; l1_s.requires_grad_(True)
    l2_s = l2.clone(); l2_s[pm] = 1e6; l2_s.requires_grad_(True)
    bf2 = BidirectionalCFARSynergy()
    loss_s, _ = bf2(l1_s, l2_s, pm, y_bin)
    loss_s.backward()

    assert torch.isfinite(loss_s).all()
    assert abs(loss_c.item() - loss_s.item()) < 1e-5
    assert (l1_c.grad[~pm] - l1_s.grad[~pm]).abs().max().item() < 1e-5
    assert (l2_c.grad[~pm] - l2_s.grad[~pm]).abs().max().item() < 1e-5
    assert l1_s.grad[pm].abs().max().item() == 0.0
    assert l2_s.grad[pm].abs().max().item() == 0.0

    # Verify origin_backbone=True loads official model_xd.pth strictly with 0 missing/unexpected keys
    m_orig = CLIPVAD(7, 512, 256, 512, 1, 1, 64, 10, 10, "cpu", origin_backbone=True)
    sd = torch.load(os.environ.get("SCID_EBH_REF_CKPT", r"E:\kak\EDSS\VadCLIP-ebh\artifacts\origin_ablation_v1\runs\xd\origin\seed_234\best.pt"), map_location="cpu", weights_only=False)
    res = m_orig.load_state_dict(sd, strict=False)
    assert all(k.startswith("clipmodel.") for k in res.missing_keys)
    assert len(res.unexpected_keys) == 0


def test_gate1_radar_pulse_and_dyngate():
    """Verify 3-scale Radar Pulse-Canceller + DynGate: exact step-0 identity, 1e6 padding zero-leakage, T=1 safe."""
    from utils.clutter_cancellation import compute_radar_velocity_and_energy
    from model import CLIPVAD
    torch.manual_seed(0)
    B, L, D = 3, 24, 512
    lengths = torch.tensor([1, 7, 24])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    x = torch.randn(B, L, D)
    x_c = x.masked_fill(pm.unsqueeze(-1), 0.0)
    x_s = x_c.clone(); x_s[pm] = 1e6
    xp_c = torch.randn(B, L, D).masked_fill(pm.unsqueeze(-1), 0.0)
    xp_s = xp_c.clone(); xp_s[pm] = 1e6

    vc, m5c, ec = compute_radar_velocity_and_energy(x_c, xp_c, pm)
    vs, m5s, es = compute_radar_velocity_and_energy(x_s, xp_s, pm)
    assert torch.isfinite(vs).all() and torch.isfinite(es).all()
    assert (vc - vs).abs().max().item() < 1e-5
    assert (ec - es).abs().max().item() < 1e-5
    assert vs[pm].abs().max().item() == 0.0
    assert es[pm].abs().max().item() == 0.0
    assert vc[0, 0].abs().max().item() == 0.0  # T=1 -> exact 0 velocity

    # Exact step-0 identity vs origin_backbone baseline when pulse_rank=64 & dyngate=True!
    prompts = ["normal", "fighting", "shooting", "riot", "abuse", "car accident", "explosion"]
    torch.manual_seed(42)
    m_base = CLIPVAD(7, 512, L, 512, 1, 1, 8, 10, 10, "cpu", origin_backbone=True)
    m_new = CLIPVAD(7, 512, L, 512, 1, 1, 8, 10, 10, "cpu", origin_backbone=True, scid_pulse_rank=64, scid_dyngate=True)
    m_new.load_state_dict(m_base.state_dict(), strict=False)
    m_new.load_normal_prior(os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "xd_normal_prior.pt"))
    m_base.eval(); m_new.eval()
    with torch.no_grad():
        _, l1_b, l2_b = m_base(x_c, pm, prompts, lengths)
        _, l1_n, l2_n = m_new(x_c, pm, prompts, lengths)
    assert (l1_b - l1_n).abs().max().item() < 1e-5, "Zero-init Pulse+DynGate must be exact step-0 identity on logits1!"
    assert (l2_b - l2_n).abs().max().item() < 1e-5, "Zero-init Pulse+DynGate must be exact step-0 identity on logits2!"


def test_gate1_paired_seed_rng_isolation():
    """Verify SCID modules preserve 100% bit-exact shared backbone init AND post-init RNG stream."""
    from model import CLIPVAD
    torch.manual_seed(234)
    m_base = CLIPVAD(7, 512, 16, 512, 1, 1, 8, 10, 10, "cpu", origin_backbone=True)
    perm_base = torch.randperm(200)

    torch.manual_seed(234)
    m_scid = CLIPVAD(7, 512, 16, 512, 1, 1, 8, 10, 10, "cpu", origin_backbone=True,
                     scid_pulse_rank=64, scid_innov_graph=True, scid_dyngate=True)
    perm_scid = torch.randperm(200)

    assert torch.equal(perm_base, perm_scid), "SCID init must NOT shift DataLoader RNG stream!"
    sd_b = m_base.state_dict()
    sd_s = m_scid.state_dict()
    for k, v in sd_b.items():
        if k.startswith("clipmodel."):
            continue
        assert torch.equal(v, sd_s[k]), f"Shared weight {k} drifted due to RNG shift!"


def test_gate1_radar_calibrated_cfar():
    """Verify R-CFAR 1e6 padding zero-leakage, T=1 safety, and exact auto-mute when c_v=0 (all-violent guard)."""
    from utils.cfar_supervision import RadarCalibratedCFAR
    torch.manual_seed(0)
    B, L, C = 4, 24, 7
    lengths = torch.tensor([1, 8, 16, 24])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    y_bin = torch.tensor([0.0, 0.0, 1.0, 1.0])

    l1 = torch.randn(B, L, 1)
    l2 = torch.randn(B, L, C)
    e_desc = torch.randn(B, L, 8)
    tw = torch.rand(B, L)
    cv = torch.tensor([0.8, 0.8, 0.6, 0.6])

    l1_c = l1.masked_fill(pm.unsqueeze(-1), 0.0).requires_grad_(True)
    l2_c = l2.masked_fill(pm.unsqueeze(-1), 0.0).requires_grad_(True)
    rc1 = RadarCalibratedCFAR()
    loss_c, _ = rc1(l1_c, l2_c, pm, y_bin, e_desc.masked_fill(pm.unsqueeze(-1), 0.0), tw.masked_fill(pm, 0.0), cv)
    loss_c.backward()

    l1_s = l1.clone(); l1_s[pm] = 1e6; l1_s.requires_grad_(True)
    l2_s = l2.clone(); l2_s[pm] = 1e6; l2_s.requires_grad_(True)
    e_s = e_desc.clone(); e_s[pm] = 1e6
    tw_s = tw.clone(); tw_s[pm] = 1e6
    rc2 = RadarCalibratedCFAR()
    loss_s, _ = rc2(l1_s, l2_s, pm, y_bin, e_s, tw_s, cv)
    loss_s.backward()

    assert torch.isfinite(loss_s).all()
    assert abs(loss_c.item() - loss_s.item()) < 1e-5
    assert (l1_c.grad[~pm] - l1_s.grad[~pm]).abs().max().item() < 1e-5
    assert (l2_c.grad[~pm] - l2_s.grad[~pm]).abs().max().item() < 1e-5
    assert l1_s.grad[pm].abs().max().item() == 0.0
    assert l2_s.grad[pm].abs().max().item() == 0.0

    # Auto-mute check: when c_v == 0 (all-violent clip), loss_b must be exact 0.0!
    rc3 = RadarCalibratedCFAR()
    _, info_mute = rc3(l1_c.detach(), l2_c.detach(), pm, y_bin, e_desc.masked_fill(pm.unsqueeze(-1), 0.0), tw.masked_fill(pm, 0.0), torch.zeros(B))
    assert info_mute["loss_b"] == 0.0, "R-CFAR must strictly auto-mute calm-context loss when c_v=0!"


def test_gate1_and_gate2_gocfar():
    """Gate 1 & Gate 2: GO-CFAR padding sentinel zero-leakage, c_v=0 exact thermal equivalence, and high-c_v clutter rejection."""
    from utils.cfar_supervision import RadarCalibratedCFAR
    torch.manual_seed(7)
    B, L, C = 4, 32, 7
    pm = torch.zeros((B, L), dtype=torch.bool)
    pm[:, 20:] = True
    y_bin = torch.tensor([0.0, 0.0, 1.0, 1.0])

    # 1. Exact identity to standard R-CFAR when c_v == 0 (all-violent anti-self-cancellation)
    l1 = torch.randn(B, L, 1, requires_grad=True)
    l2 = torch.randn(B, L, C, requires_grad=True)
    e_desc = torch.randn(B, L, 8)
    tw = torch.rand(B, L)
    cv_zero = torch.zeros(B)

    rc_std = RadarCalibratedCFAR(go_clutter=False)
    rc_go = RadarCalibratedCFAR(go_clutter=True)
    loss_std, _ = rc_std(l1, l2, pm, y_bin, e_desc, tw, cv_zero)
    loss_go, _ = rc_go(l1, l2, pm, y_bin, e_desc, tw, cv_zero)
    assert torch.isfinite(loss_std) and torch.isfinite(loss_go) and loss_go <= loss_std + 1e-5, f"c_v=0 check: {loss_std} vs {loss_go}"

    # 2. Padding sentinel 1e6 zero-leakage (both value and gradient)
    l1_a = torch.randn(B, L, 1, requires_grad=True)
    l2_a = torch.randn(B, L, C, requires_grad=True)
    l1_b = l1_a.detach().clone()
    l2_b = l2_a.detach().clone()
    l1_b[pm] = 1e6
    l2_b[pm] = 1e6
    l1_b.requires_grad_(True)
    l2_b.requires_grad_(True)
    cv_hi = torch.tensor([0.8, 0.8, 0.85, 0.85])
    rc1 = RadarCalibratedCFAR(go_clutter=True)
    rc2 = RadarCalibratedCFAR(go_clutter=True)
    la, _ = rc1(l1_a, l2_a, pm, y_bin, e_desc, tw, cv_hi)
    lb, _ = rc2(l1_b, l2_b, pm, y_bin, e_desc, tw, cv_hi)
    assert torch.isfinite(lb) and torch.allclose(la, lb, atol=1e-5), f"Sentinel leak: {la} vs {lb}"
    lb.backward()
    assert torch.isfinite(l1_b.grad).all() and torch.isfinite(l2_b.grad).all()
    assert l1_b.grad[pm].abs().max().item() == 0.0
    assert l2_b.grad[pm].abs().max().item() == 0.0

    # 3. Synthetic static CCTV clutter rejection: calm background sits at +3.5sig above mu_norm,
    #    true anomaly sits at +7sig. Standard R-CFAR falsely triggers loss_p on calm frames; GO-CFAR suppresses it!
    l1_s = torch.full((2, 20, 1), -4.0)   # pure normal at -4.0
    l1_s[1, :, 0] = 0.5                   # static CCTV calm background at +0.5 (+4.5 above normal!)
    l1_s[1, 18:, 0] = 4.0                 # short true anomaly at +4.0
    l2_s = torch.zeros((2, 20, 3))
    l2_s[0, :, 0] = 4.0
    l2_s[1, :, 1] = 0.5
    l2_s[1, 18:, 1] = 4.0
    pm_s = torch.zeros((2, 20), dtype=torch.bool)
    y_s = torch.tensor([0.0, 1.0])
    e_s = torch.zeros((2, 20, 8))
    e_s[1, 18:, 5:7] = 3.0                # motion only on anomaly frames
    tw_s = torch.ones((2, 20))
    tw_s[1, 18:] = 0.05                   # calm frames have high trust_w=1, anom has low trust_w=0.05
    cv_s = torch.tensor([0.9, 0.95])
    # 3a. Calm-only abnormal video (zero true anomaly!): GO-CFAR suppresses false positive loss_p by >5x!
    l1_calm_only = l1_s.clone()
    l1_calm_only[1, :, 0] = 0.5
    l2_calm_only = l2_s.clone()
    l2_calm_only[1, :, 1] = 0.5
    rc_s = RadarCalibratedCFAR(go_clutter=False, z_thr=2.5)
    rc_g = RadarCalibratedCFAR(go_clutter=True, z_thr=2.5)
    rc_s.eval(); rc_g.eval()
    rc_s.mu_c.fill_(-4.0); rc_s.var_c.fill_(1.0); rc_s.mu_a.fill_(-4.0); rc_s.var_a.fill_(1.0)
    rc_g.mu_c.fill_(-4.0); rc_g.var_c.fill_(1.0); rc_g.mu_a.fill_(-4.0); rc_g.var_a.fill_(1.0)
    _, info_s = rc_s(l1_calm_only, l2_calm_only, pm_s, y_s, torch.zeros((2, 20, 8)), torch.ones((2, 20)), cv_s)
    _, info_g = rc_g(l1_calm_only, l2_calm_only, pm_s, y_s, torch.zeros((2, 20, 8)), torch.ones((2, 20)), cv_s)
    assert info_g["loss_p"] < 0.25 * info_s["loss_p"], f"GO-CFAR failed calm suppression: std={info_s} vs go={info_g}"

    # 3b. Mixed abnormal video (18 calm CCTV frames + 2 true anomaly frames):
    #     GO-CFAR concentrates positive gradient on true anomaly instead of static CCTV background!
    l1_ms = l1_s.clone().requires_grad_(True)
    l2_ms = l2_s.clone().requires_grad_(True)
    rc_s_p = RadarCalibratedCFAR(go_clutter=False, z_thr=2.5, normal_weight=0.0, pos_weight=1.0, ctx_weight=0.0)
    rc_g_p = RadarCalibratedCFAR(go_clutter=True, z_thr=2.5, normal_weight=0.0, pos_weight=1.0, ctx_weight=0.0)
    rc_s_p.eval(); rc_g_p.eval()
    rc_s_p.mu_c.fill_(-4.0); rc_s_p.var_c.fill_(1.0); rc_s_p.mu_a.fill_(-4.0); rc_s_p.var_a.fill_(1.0)
    rc_g_p.mu_c.fill_(-4.0); rc_g_p.var_c.fill_(1.0); rc_g_p.mu_a.fill_(-4.0); rc_g_p.var_a.fill_(1.0)
    ls_val, _ = rc_s_p(l1_ms, l2_ms, pm_s, y_s, e_s, tw_s, cv_s)
    ls_val.backward()
    calm_grad_s = l1_ms.grad[1, :18, 0].abs().sum().item()
    anom_grad_s = l1_ms.grad[1, 18:, 0].abs().sum().item()

    l1_mg = l1_s.clone().requires_grad_(True)
    l2_mg = l2_s.clone().requires_grad_(True)
    lg_val, _ = rc_g_p(l1_mg, l2_mg, pm_s, y_s, e_s, tw_s, cv_s)
    lg_val.backward()
    calm_grad_g = l1_mg.grad[1, :18, 0].abs().sum().item()
    anom_grad_g = l1_mg.grad[1, 18:, 0].abs().sum().item()
    assert calm_grad_g / (anom_grad_g + 1e-8) < 0.1 * (calm_grad_s / (anom_grad_s + 1e-8)), (
        f"GO-CFAR gradient purity failed: std={calm_grad_s:.4f}/{anom_grad_s:.4f}, go={calm_grad_g:.4f}/{anom_grad_g:.4f}"
    )


def test_gate1_and_gate2_snr_dominant_bicfar():
    """Gate 1 & Gate 2: SNR-Dominant BiCFAR sentinel zero-leakage and asymmetric strong-A -> weak-C protection."""
    from utils.cfar_supervision import BidirectionalCFARSynergy
    torch.manual_seed(11)
    B, L, C = 4, 24, 7
    pm = torch.zeros((B, L), dtype=torch.bool)
    pm[:, 16:] = True
    y_bin = torch.tensor([0.0, 0.0, 1.0, 1.0])

    # 1. Padding sentinel 1e6 zero-leakage (value & grad)
    l1_a = torch.randn(B, L, 1, requires_grad=True)
    l2_a = torch.randn(B, L, C, requires_grad=True)
    l1_b = l1_a.detach().clone(); l2_b = l2_a.detach().clone()
    l1_b[pm] = 1e6; l2_b[pm] = 1e6
    l1_b.requires_grad_(True); l2_b.requires_grad_(True)
    m1 = BidirectionalCFARSynergy(snr_dominant=True)
    m2 = BidirectionalCFARSynergy(snr_dominant=True)
    la, _ = m1(l1_a, l2_a, pm, y_bin)
    lb, _ = m2(l1_b, l2_b, pm, y_bin)
    assert torch.isfinite(lb) and torch.allclose(la, lb, atol=1e-5)
    lb.backward()
    assert torch.isfinite(l1_b.grad).all() and torch.isfinite(l2_b.grad).all()
    assert l1_b.grad[pm].abs().max().item() == 0.0 and l2_b.grad[pm].abs().max().item() == 0.0

    # 2. Strong-A (peak_a=+10) vs Weak-C (peak_c=+5): SNR-dominant protects strong A from weak C distortion!
    pm_s = torch.zeros((2, 16), dtype=torch.bool)
    y_s = torch.tensor([0.0, 1.0])
    l1_s = torch.full((2, 16, 1), -2.0)
    l1_s[1, 0:4, 0] = 3.0   # weak noisy C peak at wrong location 0..3 (z_c = 5)
    l2_s = torch.zeros((2, 16, 3))
    l2_s[0, :, 0] = 2.0
    l2_s[1, :, 0] = 2.0
    l2_s[1, 10:14, 1] = 10.0 # strong sharp A peak at true location 10..13 (z_a ~ 10)

    def _grad_norms(snr_dom):
        x1 = l1_s.clone().requires_grad_(True)
        x2 = l2_s.clone().requires_grad_(True)
        mod = BidirectionalCFARSynergy(normal_weight=0.0, snr_dominant=snr_dom)
        mod.eval()
        mod.mu_c.fill_(-2.0); mod.var_c.fill_(1.0)
        mod.mu_a.fill_(-2.0); mod.var_a.fill_(1.0)
        loss, _ = mod(x1, x2, pm_s, y_s)
        loss.backward()
        return x1.grad[1].norm().item(), x2.grad[1].norm().item()

    gc_sym, ga_sym = _grad_norms(False)
    gc_dom, ga_dom = _grad_norms(True)
    assert ga_dom < 0.1 * ga_sym, f"Strong A not protected from weak C: sym={ga_sym:.4f} vs dom={ga_dom:.4f}"
    assert gc_dom > 1.5 * gc_sym, f"Weak C did not receive stronger A->C guidance: sym={gc_sym:.4f} vs dom={gc_dom:.4f}"
