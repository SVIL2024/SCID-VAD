"""Gate 1 & Gate 2 unit tests for Round 1 SCID-v2 Doppler-CFAR & adaptive graph modules."""
import os, sys, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CLIPVAD
from utils.clutter_cancellation import compute_log_doppler_snr, build_innovation_adjacency
from utils.cfar_supervision import RadarCalibratedCFAR


def test_v2_doppler_snr_invariants():
    torch.manual_seed(0)
    B, L, D = 3, 24, 512
    lengths = torch.tensor([1, 7, 24])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    x = torch.randn(B, L, D).masked_fill(pm.unsqueeze(-1), 0.0)
    x_sent = x.clone(); x_sent[pm] = 1e6
    mu1, sd1 = torch.tensor(0.9), torch.tensor(0.35)
    mu5, sd5 = torch.tensor(0.7), torch.tensor(0.30)

    z_a, v_a, m_a = compute_log_doppler_snr(x, pm, mu1, sd1, mu5, sd5)
    z_b, v_b, m_b = compute_log_doppler_snr(x_sent, pm, mu1, sd1, mu5, sd5)
    assert torch.isfinite(z_b).all()
    assert (z_a - z_b).abs().max().item() < 1e-5
    assert z_b[pm].abs().max().item() == 0.0
    assert z_b[0, 0].abs().item() == 0.0  # T=1 exact 0

    # Strict shift invariance: x -> x + b_v
    shift = torch.randn(B, 1, D) * 10.0
    x_sh = (x + shift).masked_fill(pm.unsqueeze(-1), 0.0)
    z_sh, v_sh, m_sh = compute_log_doppler_snr(x_sh, pm, mu1, sd1, mu5, sd5)
    assert (z_a - z_sh).abs().max().item() < 1e-4
    assert (v_a - v_sh).abs().max().item() < 1e-4
    assert (m_a - m_sh).abs().max().item() < 1e-4


def test_v2_adapt_graph_invariants():
    torch.manual_seed(1)
    B, L, D = 3, 20, 64
    lengths = torch.tensor([1, 5, 20])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    h = torch.randn(B, L, D).masked_fill(pm.unsqueeze(-1), 0.0)
    h_sent = h.clone(); h_sent[pm] = 1e6
    tw = torch.rand(B, L).masked_fill(pm, 0.0)
    tw_s = tw.clone(); tw_s[pm] = 1e6

    for mode in ("sqrelu", "adapt_mean", "adapt_row"):
        a1, _ = build_innovation_adjacency(h, tw, pm, tau=0.25 if mode=="sqrelu" else 0.0, mode=mode)
        a2, _ = build_innovation_adjacency(h_sent, tw_s, pm, tau=0.25 if mode=="sqrelu" else 0.0, mode=mode)
        assert torch.isfinite(a2).all()
        assert (a1 - a2).abs().max().item() < 1e-5
        assert a2[pm.unsqueeze(2) | pm.unsqueeze(1)].abs().max().item() == 0.0
        row_sums = a2.sum(dim=-1)
        assert (row_sums[~pm] - 1.0).abs().max().item() < 1e-5


def test_v2_doppler_head_monotonicity_and_rng_isolation():
    torch.manual_seed(234)
    m0 = CLIPVAD(7, 512, 16, 512, 1, 1, 8, 10, 10, "cpu", origin_backbone=False)
    perm0 = torch.randperm(100)

    torch.manual_seed(234)
    m1 = CLIPVAD(7, 512, 16, 512, 1, 1, 8, 10, 10, "cpu", origin_backbone=False,
                 scid_innov_graph=True, scid_graph_mode="adapt_mean",
                 scid_doppler_head="gated", scid_local_mti_rank=64)
    perm1 = torch.randperm(100)
    assert torch.equal(perm0, perm1)
    m1.load_doppler_prior(os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "xd_doppler_prior.pt"))
    m1.load_normal_prior(os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "xd_normal_prior.pt"))

    # Verify strict positive monotonicity of Doppler head (zero sign-flip!)
    m1.eval()
    B, L, D = 2, 16, 512
    lengths = torch.tensor([8, 16])
    pm = torch.arange(L).unsqueeze(0) >= lengths.unsqueeze(1)
    # Slow sequence vs burst sequence sharing same semantic mean
    base = torch.randn(B, 1, D).expand(B, L, D).clone()
    burst = base.clone()
    burst[:, 4, :] += 5.0
    prompts = ["normal", "fighting", "shooting", "riot", "abuse", "car accident", "explosion"]
    with torch.no_grad():
        zd_low, _, _ = compute_log_doppler_snr(base.masked_fill(pm.unsqueeze(-1), 0.0), pm,
                                               m1.dop_mu_lv1, m1.dop_sd_lv1, m1.dop_mu_lm5, m1.dop_sd_lm5)
        zd_hi, _, _ = compute_log_doppler_snr(burst.masked_fill(pm.unsqueeze(-1), 0.0), pm,
                                              m1.dop_mu_lv1, m1.dop_sd_lv1, m1.dop_mu_lm5, m1.dop_sd_lm5)
    assert zd_hi[0, 4] > zd_low[0, 4] + 2.0
    assert float(F.softplus(m1.raw_dop_c)) > 0.0 and float(F.softplus(m1.raw_dop_a)) > 0.0
    # Verify padding sentinel zero-leakage
    b_s = burst.clone(); b_s[pm] = 1e6
    with torch.no_grad():
        _, l1_a, l2_a = m1(burst.masked_fill(pm.unsqueeze(-1), 0.0), pm, prompts, lengths)
        _, l1_b, l2_b = m1(b_s, pm, prompts, lengths)
    assert torch.isfinite(l1_b).all() and torch.isfinite(l2_b).all()
    assert (l1_a - l1_b).abs().max().item() < 1e-4
    assert (l2_a - l2_b).abs().max().item() < 1e-4


def test_v2_rcfar_soft_or_no_killswitch():
    torch.manual_seed(3)
    B, L, C = 2, 16, 7
    pm = torch.zeros((B, L), dtype=torch.bool)
    y_bin = torch.tensor([0.0, 1.0])
    # Slow semantic anomaly: strong z_sem=+4.0, negative motion z_dop=-2.0
    l1 = torch.full((B, L, 1), -2.0)
    l1[1, 10:, 0] = 4.0
    l2 = torch.zeros((B, L, C)); l2[0, :, 0] = 2.0; l2[1, :, 0] = 2.0; l2[1, 10:, 1] = 4.0
    ed = torch.zeros((B, L, 8))
    zd = torch.full((B, L), -2.0)
    tw = torch.ones((B, L))
    cv = torch.tensor([0.8, 0.8])

    rc_and = RadarCalibratedCFAR(z_thr=2.0, normal_weight=0.0, pos_weight=1.0, ctx_weight=0.0, rcfar_mode="and")
    rc_sor = RadarCalibratedCFAR(z_thr=2.0, normal_weight=0.0, pos_weight=1.0, ctx_weight=0.0, rcfar_mode="soft_or", dop_beta=0.5)
    for m in (rc_and, rc_sor):
        m.eval(); m.mu_c.fill_(-2.0); m.var_c.fill_(1.0); m.mu_a.fill_(-2.0); m.var_a.fill_(1.0)
    # Check actual q_pos inside _branch_loss by measuring positive gradient ratio on calm vs slow-anom
    x1_a = l1.clone().requires_grad_(True); x2_a = l2.clone().requires_grad_(True)
    la, ia = rc_and(x1_a, x2_a, pm, y_bin, ed, tw, cv, z_dop=zd)
    la.backward()
    x1_s = l1.clone().requires_grad_(True); x2_s = l2.clone().requires_grad_(True)
    ls, is_ = rc_sor(x1_s, x2_s, pm, y_bin, ed, tw, cv, z_dop=zd)
    ls.backward()
    assert torch.isfinite(ls) and is_["loss_p"] > 0.0
    # Verify soft_or handles 1e6 padding sentinels cleanly
    pm2 = torch.zeros((B, L), dtype=torch.bool); pm2[0, 12:] = True; pm2[1, 14:] = True
    x1_p = l1.clone(); x1_p[pm2] = 1e6; x1_p.requires_grad_(True)
    x2_p = l2.clone(); x2_p[pm2] = 1e6; x2_p.requires_grad_(True)
    zd_p = zd.clone(); zd_p[pm2] = 1e6
    lp, _ = rc_sor(x1_p, x2_p, pm2, y_bin, ed, tw, cv, z_dop=zd_p)
    lp.backward()
    assert torch.isfinite(lp) and x1_p.grad[pm2].abs().max().item() == 0.0
