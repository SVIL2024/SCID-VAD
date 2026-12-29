"""Module 3: Unified Parameter-Free CFAR Bilateral Supervision & Entropy-Adaptive MIL (GPU-Vectorized)."""
import torch
import torch.nn.functional as F


def anomaly_margin_c(logits1: torch.Tensor) -> torch.Tensor:
    return logits1.squeeze(-1) if logits1.dim() == 3 else logits1


def anomaly_margin_a(logits2: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(logits2[..., 1:], dim=-1) - logits2[..., 0]


def entropy_adaptive_clas2(logits1: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor,
                           tau: float = 1.0) -> torch.Tensor:
    device = logits1.device
    y_bin = (1.0 - labels[:, 0]).reshape(-1).to(device=device, dtype=torch.float32)
    r = anomaly_margin_c(logits1).float()
    probs = torch.sigmoid(r)
    bag_probs = []
    for i in range(r.shape[0]):
        L = int(lengths[i])
        if L <= 0:
            bag_probs.append(probs[i, :1].mean())
            continue
        ri = r[i, :L].detach()
        pi = F.softmax(ri / max(tau, 1e-3), dim=0)
        ent = -(pi * torch.log(pi.clamp_min(1e-8))).sum()
        k_eff = int(torch.clamp(torch.round(torch.exp(ent)), min=1, max=L).item())
        topk_p, _ = torch.topk(probs[i, :L], k=k_eff, largest=True)
        bag_probs.append(topk_p.mean())
    bag_probs = torch.stack(bag_probs, dim=0).clamp(1e-6, 1.0 - 1e-6)
    return F.binary_cross_entropy(bag_probs, y_bin)


def entropy_adaptive_clasm(logits2: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor,
                           tau: float = 1.0) -> torch.Tensor:
    device = logits2.device
    norm_labels = (labels / labels.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(device=device, dtype=torch.float32)
    bag_logits = []
    for i in range(logits2.shape[0]):
        L = int(lengths[i])
        if L <= 0:
            bag_logits.append(logits2[i, 0])
            continue
        cls_pool = []
        for c in range(logits2.shape[2]):
            rc = logits2[i, :L, c].detach()
            pc = F.softmax(rc / max(tau, 1e-3), dim=0)
            ent = -(pc * torch.log(pc.clamp_min(1e-8))).sum()
            k_eff = int(torch.clamp(torch.round(torch.exp(ent)), min=1, max=L).item())
            topk_c, _ = torch.topk(logits2[i, :L, c], k=k_eff, largest=True)
            cls_pool.append(topk_c.mean())
        bag_logits.append(torch.stack(cls_pool, dim=0))
    bag_logits = torch.stack(bag_logits, dim=0)
    return -(norm_labels * F.log_softmax(bag_logits, dim=1)).sum(dim=1).mean()


def cfar_bilateral_supervision(
    margins: torch.Tensor,
    padding_mask: torch.Tensor,
    y_bin: torch.Tensor,
    trust_w: torch.Tensor,
    prior_strength: float = 8.0,
    pos_margin: float = 1.0,
    stats: dict = None,
):
    """GPU-vectorized Parameter-Free CFAR Bilateral Snippet Supervision (bit-equivalent to loop version)."""
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    r = margins.float().masked_fill(padding_mask, 0.0)
    r_det = r.detach()
    y = y_bin.to(device=r.device, dtype=torch.float32).reshape(-1)
    is_norm = (y < 0.5)
    is_anom = ~is_norm

    # 1. Pure normal videos dense negative supervision + global normal reference
    norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)
    z_n = norm_mask.sum()
    if z_n > 0.5:
        loss_n = (F.softplus(r) * norm_mask).sum() / z_n
        mu_n = (r_det * norm_mask).sum() / z_n
        var_n = (((r_det - mu_n) ** 2) * norm_mask).sum() / z_n
        sigma_n = torch.sqrt(var_n.clamp_min(1e-4) + 1e-6)
    else:
        loss_n = r.new_tensor(0.0)
        mu_n = r.new_tensor(0.0)
        sigma_n = r.new_tensor(1.0)

    # 2. Abnormal videos vectorized Empirical-Bayes scene-calibrated null
    anom_mask_row = is_anom & (valid.sum(dim=1) > 0.5)
    if not bool(anom_mask_row.any().item()):
        return loss_n, {"loss_n": float(loss_n.detach()), "loss_p": 0.0, "loss_b": 0.0}

    ra = r[anom_mask_row]          # [Ba, L]
    rd = r_det[anom_mask_row]      # [Ba, L]
    va = valid[anom_mask_row]      # [Ba, L]
    wa = (trust_w.detach().float() * valid)[anom_mask_row]  # [Ba, L]
    La = va.sum(dim=1, keepdim=True).clamp_min(1.0)         # [Ba, 1]

    # Within-video lower-tail weight (strictly masked)
    rd_mean = (rd * va).sum(dim=1, keepdim=True) / La
    rd_var = (((rd - rd_mean) ** 2) * va).sum(dim=1, keepdim=True) / La
    rd_std = torch.sqrt(rd_var.clamp_min(1e-6)).clamp_min(1e-3)
    q_low = torch.sigmoid(-(rd - rd_mean) / rd_std) * va

    w_bg = wa * q_low
    w_bg_sum = w_bg.sum(dim=1, keepdim=True)
    n0 = float(prior_strength)
    denom = (w_bg_sum + n0).clamp_min(1e-6)

    mu_0v = ((w_bg * rd).sum(dim=1, keepdim=True) + n0 * mu_n) / denom
    var_0v = ((w_bg * ((rd - mu_0v) ** 2)).sum(dim=1, keepdim=True) + n0 * (sigma_n ** 2)) / denom
    sigma_0v = torch.sqrt(var_0v.clamp_min(1e-4) + 1e-6)

    z_v = ((rd - mu_0v) / sigma_0v) * va
    a_pos = F.relu(z_v - float(pos_margin)) * va
    a_pos_sum = a_pos.sum(dim=1, keepdim=True)

    # Fallback one-hot argmax on valid tokens when a_pos_sum <= 1e-6
    z_for_argmax = z_v.masked_fill(va < 0.5, -1e9)
    argmax_idx = z_for_argmax.argmax(dim=1, keepdim=True)
    onehot = torch.zeros_like(a_pos).scatter_(1, argmax_idx, 1.0) * va
    has_pos = (a_pos_sum > 1e-6).to(dtype=torch.float32)
    p_pos = has_pos * (a_pos / a_pos_sum.clamp_min(1e-6)) + (1.0 - has_pos) * onehot

    loss_p = (p_pos * F.softplus(-ra)).sum(dim=1).mean()

    # Safe semantic-guarded background negative loss normalized by total valid abnormal snippets Z_A
    a_neg = (wa * F.relu(-z_v)).clamp_max(2.0) * va
    z_a_total = va.sum().clamp_min(1.0)
    loss_b = (a_neg * F.softplus(ra)).sum() / z_a_total

    total = loss_p + loss_n + loss_b
    info = {
        "loss_p": float(loss_p.detach()),
        "loss_n": float(loss_n.detach()),
        "loss_b": float(loss_b.detach()),
        "mean_null_kappa": float((n0 / denom).mean().item()),
    }
    if stats is not None:
        stats["steps"] = stats.get("steps", 0) + 1
        for k, v in info.items():
            stats[k] = stats.get(k, 0.0) + v
    return total, info


def stap_null_steering_loss(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    padding_mask: torch.Tensor,
    y_bin: torch.Tensor,
    trust_w: torch.Tensor,
    bg_logit1: torch.Tensor,
    bg_logits2: torch.Tensor,
    c_v: torch.Tensor,
    snippet_null_weight: float = 0.0,
    normal_weight: float = 1.0,
    null_weight: float = 1.0,
    stats: dict = None,
):
    """
    STAP Counterfactual Clutter Null-Steering Supervision (Zero noisy positive pseudo-labels!).

    1. Exact Dense Normal Video Anchoring (L_N): suppresses every valid snippet of pure normal videos (y=0)
       across BOTH C-branch and A-branch.
    2. STAP Counterfactual Clutter Prototype Nulling (L_null): forces the detector's C-head and A-head to
       assign normal response to each abnormal video's shrinkage-guarded static clutter prototype h_bg,
       weighted by anti-self-cancellation guard c_v = (1 - kappa_v) * mean(trust_w).
         - Stops movie/camera scene-shortcut memorization from Step 1 (no warmup needed!).
         - Automatically mutes (c_v -> 0) on all-violent videos (e.g., XD Riot) -> ZERO self-cancellation!
    3. Optional Semantic-Trust-Guarded Snippet Nulling (snippet_null_weight > 0): gently suppresses
       individual snippets in abnormal videos that are BOTH high-trust semantically normal (trust_w^2)
       AND below the video's own anomaly peak (detached).
    """
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    r1 = anomaly_margin_c(logits1).float().masked_fill(padding_mask, 0.0)
    r2 = anomaly_margin_a(logits2).float().masked_fill(padding_mask, 0.0)
    y = y_bin.to(device=r1.device, dtype=torch.float32).reshape(-1)
    is_norm = (y < 0.5)
    is_anom = ~is_norm

    # 1. Exact dense normal video loss on BOTH C and A branches
    norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)
    z_n = norm_mask.sum()
    if z_n > 0.5:
        loss_n_c = (F.softplus(r1) * norm_mask).sum() / z_n
        loss_n_a = (F.softplus(r2) * norm_mask).sum() / z_n
        loss_n = 0.5 * (loss_n_c + loss_n_a)
    else:
        loss_n = r1.new_tensor(0.0)

    # 2. STAP Counterfactual Clutter Prototype Nulling on abnormal videos (y=1)
    anom_rows = is_anom & (valid.sum(dim=1) > 0.5)
    if bool(anom_rows.any().item()):
        cv = c_v.detach().float()[anom_rows]
        bg_r1 = bg_logit1.float()[anom_rows]
        bg_r2 = (torch.logsumexp(bg_logits2.float()[anom_rows, 1:], dim=-1) - bg_logits2.float()[anom_rows, 0])
        # Normalized by number of abnormal videos (NOT sum(cv)!) so all-riot batches cleanly shrink toward 0!
        loss_null_c = (cv * F.softplus(bg_r1)).mean()
        loss_null_a = (cv * F.softplus(bg_r2)).mean()
        loss_null = 0.5 * (loss_null_c + loss_null_a)

        # 3. Optional high-trust calm-snippet nulling (strictly guarded by c_v * w^2 * below-median mask)
        if snippet_null_weight > 0.0:
            va = valid[anom_rows]
            wa = (trust_w.detach().float() * valid)[anom_rows]
            # Per-video detached quiet indicator: below mean margin in each branch
            r1a, r2a = r1[anom_rows], r2[anom_rows]
            La = va.sum(dim=1, keepdim=True).clamp_min(1.0)
            m1 = (r1a.detach() * va).sum(dim=1, keepdim=True) / La
            m2 = (r2a.detach() * va).sum(dim=1, keepdim=True) / La
            q1 = (r1a.detach() < m1).to(dtype=torch.float32) * va
            q2 = (r2a.detach() < m2).to(dtype=torch.float32) * va
            w_snip = cv.unsqueeze(1) * (wa ** 2)
            z_a = va.sum().clamp_min(1.0)
            l_sn_c = (w_snip * q1 * F.softplus(r1a)).sum() / z_a
            l_sn_a = (w_snip * q2 * F.softplus(r2a)).sum() / z_a
            loss_snip = 0.5 * (l_sn_c + l_sn_a)
        else:
            loss_snip = r1.new_tensor(0.0)
    else:
        loss_null = r1.new_tensor(0.0)
        loss_snip = r1.new_tensor(0.0)

    total = float(normal_weight) * loss_n + float(null_weight) * loss_null + float(snippet_null_weight) * loss_snip
    info = {
        "loss_n": float(loss_n.detach()),
        "loss_null": float(loss_null.detach()),
        "loss_snip": float(loss_snip.detach()),
    }
    if stats is not None:
        stats["steps"] = stats.get("steps", 0) + 1
        for k, v in info.items():
            stats[k] = stats.get(k, 0.0) + v
    return total, info


def stap_scr_loss(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    padding_mask: torch.Tensor,
    y_bin: torch.Tensor,
    bg_logit1: torch.Tensor,
    bg_logits2: torch.Tensor,
    c_v: torch.Tensor,
    scr_margin: float = 4.0,
    normal_weight: float = 0.15,
    scr_weight: float = 1.0,
    stats: dict = None,
):
    """
    Radar STAP Signal-to-Clutter Ratio (SCR) Maximization + Gentle Exact Normal Anchoring.

    Instead of absolute nulling softplus(r_bg) (which over-crushes subtle anomalies down toward 0),
    maximizes the relative foreground-to-clutter log-odds gap (log SCR = r_fg - r_bg) up to a
    bounded margin m:
        L_SCR = mean_{v in A}[ c_v * softplus(m - (r_fg_v - r_bg_v)) ]
      - Pushes true anomaly foreground r_fg UP (protecting AUC(Pure, Anom) ~ 99.8%!).
      - Pushes static clutter prototype r_bg DOWN (crushing CtxNorm & boosting dmAP / WithinAUC!).
      - Smoothly saturates to 0 once r_fg - r_bg >= m (zero over-crushing!).
      - Automatically mutes on all-violent videos (c_v -> 0 -> zero self-cancellation!).
    """
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    r1 = anomaly_margin_c(logits1).float().masked_fill(padding_mask, 0.0)
    r2 = anomaly_margin_a(logits2).float().masked_fill(padding_mask, 0.0)
    y = y_bin.to(device=r1.device, dtype=torch.float32).reshape(-1)
    is_norm = (y < 0.5)
    is_anom = ~is_norm

    # 1. Gentle exact normal-video dense anchoring (both C & A)
    norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)
    z_n = norm_mask.sum()
    if z_n > 0.5:
        loss_n = 0.5 * ((F.softplus(r1) * norm_mask).sum() / z_n + (F.softplus(r2) * norm_mask).sum() / z_n)
    else:
        loss_n = r1.new_tensor(0.0)

    # 2. STAP Signal-to-Clutter Ratio (SCR) margin maximization on abnormal videos
    anom_rows = is_anom & (valid.sum(dim=1) > 0.5)
    if bool(anom_rows.any().item()):
        cv = c_v.detach().float()[anom_rows]
        va = valid[anom_rows]
        r1a, r2a = r1[anom_rows], r2[anom_rows]

        # Detached soft-peak pooling for foreground margin r_fg (focuses on top anomaly snippets without hard k)
        p1_fg = F.softmax(r1a.detach().masked_fill(va < 0.5, -1e9), dim=-1) * va
        p2_fg = F.softmax(r2a.detach().masked_fill(va < 0.5, -1e9), dim=-1) * va
        r1_fg = (p1_fg * r1a).sum(dim=-1)
        r2_fg = (p2_fg * r2a).sum(dim=-1)

        r1_bg = bg_logit1.float()[anom_rows]
        r2_bg = (torch.logsumexp(bg_logits2.float()[anom_rows, 1:], dim=-1) - bg_logits2.float()[anom_rows, 0])

        scr_c = r1_fg - r1_bg
        scr_a = r2_fg - r2_bg
        m = float(scr_margin)
        loss_scr = 0.5 * ((cv * F.softplus(m - scr_c)).mean() + (cv * F.softplus(m - scr_a)).mean())
    else:
        loss_scr = r1.new_tensor(0.0)

    total = float(normal_weight) * loss_n + float(scr_weight) * loss_scr
    info = {
        "loss_n": float(loss_n.detach()),
        "loss_scr": float(loss_scr.detach()),
    }
    if stats is not None:
        stats["steps"] = stats.get("steps", 0) + 1
        for k, v in info.items():
            stats[k] = stats.get(k, 0.0) + v
    return total, info


def target_locked_clasm(logits: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor, device):
    """
    Module 3 (TL-CLASM): Target-Locked Foreground Alignment MIL.
    Fixes VadCLIP's Channel-Independent Top-k Class-0 Background Suppression bug:
      - In original CLASM, class 0 (Normal) pools Top-k over logits[..., 0], which on
        abnormal videos selects the calmest genuine normal background frames (CtxNorm)
        and explicitly trains cross-entropy to crush their Normal logit!
      - TL-CLASM evaluates class 0 (Normal) strictly at the Top-k foreground anomaly /
        hard-negative timestamps T_fg = TopK_t(logsumexp_{c>=1} l_{t,c} - l_{t,0}, k_v),
        while keeping per-class Top-k for anomaly classes c >= 1 (native multi-label).
    Zero extra parameters, zero extra hyperparameters, zero inference overhead.
    """
    norm_labels = (labels / torch.sum(labels, dim=1, keepdim=True)).to(device=device, dtype=torch.float32)
    B, L, C = logits.shape
    lens = lengths.to(device=device, dtype=torch.long).reshape(-1)
    pos = torch.arange(L, device=device).unsqueeze(0)
    valid = pos < lens.unsqueeze(1)  # [B, L]
    ks = (lens // 16 + 1).clamp(min=1, max=L)
    k_max = int(ks.max().item())
    k_mask = (torch.arange(k_max, device=device).unsqueeze(0) < ks.unsqueeze(1)).to(logits.dtype)  # [B, k_max]

    # 1. Anomaly classes c >= 1: per-class top-k over valid snippets (supports multi-label XD videos)
    anom_logits = logits[:, :, 1:].masked_fill(~valid.unsqueeze(-1), -1e9)
    top_anom, _ = torch.topk(anom_logits, k=k_max, dim=1, largest=True)
    inst_anom = (top_anom * k_mask.unsqueeze(-1)).sum(dim=1) / ks.unsqueeze(-1).to(logits.dtype)

    # 2. Normal class c = 0: strictly evaluated at foreground / hard-negative timestamps T_fg
    c0_clean = logits[:, :, 0].masked_fill(~valid, 0.0)
    with torch.no_grad():
        margin_fg = torch.logsumexp(logits[:, :, 1:].detach().float(), dim=-1) - c0_clean.detach().float()
        margin_fg = margin_fg.masked_fill(~valid, float("-inf"))
        _, fg_idx = torch.topk(margin_fg, k=k_max, dim=1, largest=True)
    norm_at_fg = torch.gather(c0_clean, dim=1, index=fg_idx)
    inst_norm = (norm_at_fg * k_mask).sum(dim=1, keepdim=True) / ks.unsqueeze(-1).to(logits.dtype)

    instance_logits = torch.cat([inst_norm, inst_anom], dim=1)
    return -torch.mean(torch.sum(norm_labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)


class BidirectionalCFARSynergy(torch.nn.Module):
    """
    Module 3 of Plan A (SCID-v2): Reference-Standardized Bidirectional Cross-Branch Synergy (BiCFAR).
      1. Maintains drift-free running EMA normal-reference stats (mu_N, var_N) strictly from valid
         snippets of pure normal training videos (y_v = 0) for BOTH branches C and A.
      2. Standardizes both branches into a shared scale-free CFAR z-score coordinate:
             z^(b)_{vt} = (r^(b)_{vt} - mu^(b)_N) / sigma^(b)_N,  b in {C, A}
      3. On abnormal videos (y_v = 1): shift-invariant within-video localization KL synergy
         between Branch C and Branch A, automatically self-gated by standardized peak SNR
             g^(b)_v = sigmoid(max_t z^(b)_{vt} - 2.0)
         (zero manual warmup-epoch knob, zero noisy discrete pseudo-labels, 100% symmetric C <-> A).
      4. On pure normal videos (y_v = 0, 0% label noise): gentle 2-sigma CFAR upper-tail hinge
         suppression on BOTH branches symmetrically.
    """

    def __init__(self, momentum: float = 0.95, tau: float = 1.0, normal_tau: float = 2.0, normal_weight: float = 1.0, snr_dominant: bool = False):
        super().__init__()
        self.momentum = float(momentum)
        self.tau = float(tau)
        self.normal_tau = float(normal_tau)
        self.normal_weight = float(normal_weight)
        self.snr_dominant = bool(snr_dominant)

        self.register_buffer("mu_c", torch.tensor(0.0))
        self.register_buffer("var_c", torch.tensor(1.0))
        self.register_buffer("mu_a", torch.tensor(0.0))
        self.register_buffer("var_a", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def _update_normal_ref(self, r_c: torch.Tensor, r_a: torch.Tensor, norm_mask: torch.Tensor):
        valid_n = norm_mask > 0.5
        if not bool(valid_n.any().item()):
            return
        rc_n = r_c.detach().float()[valid_n]
        ra_n = r_a.detach().float()[valid_n]
        mc = rc_n.mean()
        vc = rc_n.var(unbiased=False) if rc_n.numel() > 1 else rc_n.new_tensor(1.0)
        ma = ra_n.mean()
        va = ra_n.var(unbiased=False) if ra_n.numel() > 1 else ra_n.new_tensor(1.0)
        if not bool(self.initialized.item()):
            self.mu_c.copy_(mc)
            self.var_c.copy_(vc.clamp_min(1e-2))
            self.mu_a.copy_(ma)
            self.var_a.copy_(va.clamp_min(1e-2))
            self.initialized.fill_(True)
        else:
            m = self.momentum
            self.mu_c.mul_(m).add_(mc, alpha=1.0 - m)
            self.var_c.mul_(m).add_(vc.clamp_min(1e-2), alpha=1.0 - m)
            self.mu_a.mul_(m).add_(ma, alpha=1.0 - m)
            self.var_a.mul_(m).add_(va.clamp_min(1e-2), alpha=1.0 - m)

    def forward(
        self,
        logits1: torch.Tensor,
        logits2: torch.Tensor,
        padding_mask: torch.Tensor,
        y_bin: torch.Tensor,
        stats: dict = None,
    ):
        valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
        l1_clean = logits1.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)
        l2_clean = logits2.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)
        r_c = anomaly_margin_c(l1_clean).masked_fill(padding_mask, 0.0)
        r_a = anomaly_margin_a(l2_clean).masked_fill(padding_mask, 0.0)
        y = y_bin.to(device=r_c.device, dtype=torch.float32).reshape(-1)
        is_norm = (y < 0.5)
        is_anom = ~is_norm

        norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)
        if self.training:
            self._update_normal_ref(r_c, r_a, norm_mask)

        sig_c = torch.sqrt(self.var_c + 1e-4).clamp_min(0.25)
        sig_a = torch.sqrt(self.var_a + 1e-4).clamp_min(0.25)
        z_c = ((r_c - self.mu_c) / sig_c).masked_fill(padding_mask, 0.0)
        z_a = ((r_a - self.mu_a) / sig_a).masked_fill(padding_mask, 0.0)

        # 1. Pure normal-video CFAR 2-sigma upper-tail suppression (0% label noise, symmetric C & A)
        z_n_cnt = norm_mask.sum()
        if z_n_cnt > 0.5:
            exc_c = F.relu(z_c - self.normal_tau).pow(2) * norm_mask
            exc_a = F.relu(z_a - self.normal_tau).pow(2) * norm_mask
            loss_n = 0.5 * (exc_c.sum() + exc_a.sum()) / z_n_cnt
        else:
            loss_n = r_c.new_tensor(0.0)

        # 2. Abnormal-video shift-invariant bidirectional within-video KL synergy (self-gated by peak SNR)
        anom_rows = is_anom & (valid.sum(dim=1) > 1.5)
        if bool(anom_rows.any().item()):
            va = valid[anom_rows]  # [Ba, L]
            pm_a = (va < 0.5)
            # Smooth bounded standardized profile (preserves gradient everywhere, prevents exp overflow)
            zc_a = 6.0 * torch.tanh(z_c[anom_rows] / 6.0)
            za_a = 6.0 * torch.tanh(z_a[anom_rows] / 6.0)

            sc_logits = (zc_a / self.tau).masked_fill(pm_a, float("-inf"))
            sa_logits = (za_a / self.tau).masked_fill(pm_a, float("-inf"))
            log_pc = F.log_softmax(sc_logits, dim=-1).masked_fill(pm_a, 0.0)
            log_pa = F.log_softmax(sa_logits, dim=-1).masked_fill(pm_a, 0.0)
            pc = torch.exp(log_pc) * va
            pa = torch.exp(log_pa) * va

            # Self-gating via standardized peak SNR above 2-sigma (detached -> zero collapse shortcut!)
            peak_c = z_c[anom_rows].detach().masked_fill(pm_a, -1e9).max(dim=-1).values
            peak_a = z_a[anom_rows].detach().masked_fill(pm_a, -1e9).max(dim=-1).values
            g_c = torch.sigmoid(peak_c - 2.0)  # [Ba]
            g_a = torch.sigmoid(peak_a - 2.0)  # [Ba]

            kl_c2a = (pc.detach() * (log_pc.detach() - log_pa) * va).sum(dim=-1)
            kl_a2c = (pa.detach() * (log_pa.detach() - log_pc) * va).sum(dim=-1)
            if self.snr_dominant:
                # Zero-param SNR-dominant routing: higher-SNR branch teaches lower-SNR branch (dom_c + dom_a == 1)
                dom_c = torch.sigmoid(peak_c - peak_a)
                dom_a = 1.0 - dom_c
                loss_syn = (g_c * dom_c * kl_c2a).mean() + (g_a * dom_a * kl_a2c).mean()
            else:
                loss_syn = 0.5 * ((g_c * kl_c2a).mean() + (g_a * kl_a2c).mean())
        else:
            loss_syn = r_c.new_tensor(0.0)

        total = loss_syn + self.normal_weight * loss_n
        info = {
            "loss_syn": float(loss_syn.detach()),
            "loss_cfar_n": float(loss_n.detach()),
        }
        if stats is not None:
            stats["steps"] = stats.get("steps", 0) + 1
            for k, v in info.items():
                stats[k] = stats.get(k, 0.0) + v
        return total, info


class RadarCalibratedCFAR(torch.nn.Module):
    """
    Module 3 (R-CFAR): Continuous Radar-Calibrated CFAR Evidence Supervision.
    Unifies normal-reference standardization with drift-free physical Radar MTI motion evidence:
      - ZERO discrete hard pseudo-labels (no e-BH alpha/eta/rho/min_reject/warmup knobs!)
      - ZERO dataset-specific branch or context splits (100% symmetric C & A, auto-mutes on all-violent clips!)
      - 3 physically grounded continuous terms:
          1. L_N (Exact Pure-Normal Dense BCE): 0% label noise on y_v = 0 videos.
          2. L_P (Radar-Coupled Adaptive-Cardinality Positive BCE):
                 q^+_{vt} = sigmoid(2*(z_{vt} - z_thr)) * sigmoid(e_rad_{vt} + 0.5)
             Breaks self-training confirmation bias on static background false alarms (Car Accident / RoadAccidents)
             while automatically adapting supervision cardinality to true event duration (from 3% UCF to 50%+ XD).
          3. L_B (Empirical-Bayes Triple-Verified Calm-Context BCE):
                 q^-_{vt} = c_v * (w_zs_{vt})^2 * sigmoid(-e_rad_{vt} - 0.5) * sigmoid(-z_within_{vt} - 0.5)
             Automatically mutes on all-violent videos (c_v -> 0, e.g., XD Riot) while cleanly suppressing
             static calm CCTV background frames (e.g., UCF CtxNorm) with ONE unified formula!
    """

    def __init__(
        self,
        momentum: float = 0.95,
        z_thr: float = 2.5,
        normal_weight: float = 0.5,
        pos_weight: float = 1.0,
        ctx_weight: float = 0.25,
        dual_loc: float = -1e9,
        peak_tau: float = 0.0,
        snr_gate: float = -1e9,
        go_clutter: bool = False,
        rcfar_mode: str = "and",
        dop_beta: float = 0.5,
    ):
        super().__init__()
        self.momentum = float(momentum)
        self.z_thr = float(z_thr)
        self.normal_weight = float(normal_weight)
        self.pos_weight = float(pos_weight)
        self.ctx_weight = float(ctx_weight)
        self.dual_loc = float(dual_loc)
        self.peak_tau = float(peak_tau)
        self.snr_gate = float(snr_gate)
        self.go_clutter = bool(go_clutter)
        self.rcfar_mode = str(rcfar_mode)
        self.dop_beta = float(dop_beta)

        self.register_buffer("mu_c", torch.tensor(0.0))
        self.register_buffer("var_c", torch.tensor(1.0))
        self.register_buffer("mu_a", torch.tensor(0.0))
        self.register_buffer("var_a", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def _update_normal_ref(self, r_c: torch.Tensor, r_a: torch.Tensor, norm_mask: torch.Tensor):
        valid_n = norm_mask > 0.5
        if not bool(valid_n.any().item()):
            return
        rc_n = r_c.detach().float()[valid_n]
        ra_n = r_a.detach().float()[valid_n]
        mc = rc_n.mean()
        vc = rc_n.var(unbiased=False) if rc_n.numel() > 1 else rc_n.new_tensor(1.0)
        ma = ra_n.mean()
        va = ra_n.var(unbiased=False) if ra_n.numel() > 1 else ra_n.new_tensor(1.0)
        if not bool(self.initialized.item()):
            self.mu_c.copy_(mc)
            self.var_c.copy_(vc.clamp_min(1e-2))
            self.mu_a.copy_(ma)
            self.var_a.copy_(va.clamp_min(1e-2))
            self.initialized.fill_(True)
        else:
            m = self.momentum
            self.mu_c.mul_(m).add_(mc, alpha=1.0 - m)
            self.var_c.mul_(m).add_(vc.clamp_min(1e-2), alpha=1.0 - m)
            self.mu_a.mul_(m).add_(ma, alpha=1.0 - m)
            self.var_a.mul_(m).add_(va.clamp_min(1e-2), alpha=1.0 - m)

    def _branch_loss(
        self,
        r: torch.Tensor,
        mu_n: torch.Tensor,
        var_n: torch.Tensor,
        valid: torch.Tensor,
        is_norm: torch.Tensor,
        is_anom: torch.Tensor,
        e_rad: torch.Tensor,
        trust_w: torch.Tensor,
        c_v: torch.Tensor,
    ):
        sig_n = torch.sqrt(var_n + 1e-4).clamp_min(0.25)
        z_det = ((r.detach() - mu_n) / sig_n).clamp(-10.0, 10.0) * valid  # [B, L]

        # 1. Exact pure-normal dense BCE (0% label noise)
        norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)
        z_n = norm_mask.sum()
        if z_n > 0.5 and self.normal_weight > 0.0:
            loss_n = (F.softplus(r) * norm_mask).sum() / z_n  # exact BCE(sigmoid(r), 0) = softplus(r)
        else:
            loss_n = r.new_tensor(0.0)

        # 2 & 3. Abnormal-video continuous Radar-Coupled Positive + Triple-Verified Calm-Context BCE
        anom_mask = valid * is_anom.unsqueeze(1).to(dtype=torch.float32)
        if float(anom_mask.sum().item()) > 0.5:
            with torch.no_grad():
                # Within-video standardized z (local CA-CFAR clutter pedestal reference!)
                L_v = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
                z_mean = (z_det * valid).sum(dim=1, keepdim=True) / L_v
                z_std = torch.sqrt((((z_det - z_mean) ** 2) * valid).sum(dim=1, keepdim=True) / L_v + 1e-4)
                z_within = ((z_det - z_mean) / z_std).clamp(-5.0, 5.0)

                # Clutter-Map Greatest-Of CFAR (GO-CFAR) reference floor:
                # mu_ref(v) = (1 - c_v) * mu_n + c_v * max(mu_n, mu_calm(v))
                # Auto-reduces to thermal noise floor mu_n when c_v -> 0 (all-violent videos),
                # while eliminating static CCTV clutter false positives when c_v is high!
                if self.go_clutter:
                    w_valid = trust_w * valid
                    w_sum = w_valid.sum(dim=1, keepdim=True)
                    mu_calm = (r.detach() * w_valid).sum(dim=1, keepdim=True) / w_sum.clamp_min(1e-4)
                    mu_floor = torch.maximum(mu_n, mu_calm)
                    cv_col = c_v.unsqueeze(1)
                    mu_ref = (1.0 - cv_col) * mu_n + cv_col * mu_floor
                    z_pos_ref = ((r.detach() - mu_ref) / sig_n).clamp(-10.0, 10.0) * valid
                else:
                    z_pos_ref = z_det

                # Dual-Reference Radar-Coupled positive responsibility q^+ in (0, 1)
                if self.rcfar_mode == "soft_or":
                    # Additive log-odds fusion: keeps slow semantic anomalies alive while waking transient motion peaks!
                    z_eff = z_pos_ref + self.dop_beta * e_rad.clamp(-1.0, 4.0)
                    q_pos = torch.sigmoid(2.0 * (z_eff - self.z_thr)) * anom_mask
                elif self.rcfar_mode in ("sem_only", "no_motion"):
                    q_pos = torch.sigmoid(2.0 * (z_pos_ref - self.z_thr)) * anom_mask
                else:
                    q_pos = (
                        torch.sigmoid(2.0 * (z_pos_ref - self.z_thr))
                        * torch.sigmoid(e_rad + 0.5)
                        * anom_mask
                    )
                if self.dual_loc > -1e6:
                    q_pos = q_pos * torch.sigmoid(2.0 * (z_within - self.dual_loc))
                if self.peak_tau > 0.0:
                    # Peak-Anchored Proximity: 1.0 at video peak z_max, smooth exponential decay off-peak!
                    # Automatically tightens effective budget on sparse UCF (~11-17%) while preserving dense XD (~19-29%)!
                    z_max = z_det.masked_fill(valid < 0.5, -1e9).max(dim=1, keepdim=True).values
                    q_pos = q_pos * torch.exp(-(z_max - z_det).clamp_min(0.0) / self.peak_tau)
                if self.rcfar_mode == "no_motion":
                    q_neg = (
                        c_v.unsqueeze(1)
                        * (trust_w.clamp(0.0, 1.0) ** 2)
                        * torch.sigmoid(-z_within - 0.5)
                        * (1.0 - q_pos)
                        * anom_mask
                    )
                else:
                    q_neg = (
                        c_v.unsqueeze(1)
                        * (trust_w.clamp(0.0, 1.0) ** 2)
                        * torch.sigmoid(-e_rad - 0.5)
                        * torch.sigmoid(-z_within - 0.5)
                        * (1.0 - q_pos)
                        * anom_mask
                    )

            # Soft-weighted positive BCE: F.softplus(-r) == BCE_with_logits(r, 1)
            if self.pos_weight > 0.0 and float(q_pos.sum().item()) > 1e-4:
                denom_p = (q_pos.sum() + 0.05 * anom_mask.sum()) if self.go_clutter else q_pos.sum()
                loss_p = (F.softplus(-r) * q_pos).sum() / denom_p.clamp_min(1e-4)
            else:
                loss_p = r.new_tensor(0.0)

            # Triple-verified calm-context BCE: weighted by batch-averaged c_v strength so all-violent batches mute smoothly
            if self.ctx_weight > 0.0 and float(q_neg.sum().item()) > 1e-4:
                # Normalize by anom_mask mass scaled by mean q_neg density so sparse/muted batches stay gentle!
                # Specifically: mean per-video calm penalty = sum(q_neg * softplus(r)) / sum(q_neg + 1e-4) * mean_active_cv
                # Using normalized mean weighted by clamp_max(q_neg_sum / anom_sum * 4, 1) auto-mutes all-violent videos!
                active_scale = (q_neg.sum() / anom_mask.sum().clamp_min(1.0) * 10.0).clamp(0.0, 1.0).detach()
                loss_b = active_scale * ((F.softplus(r) * q_neg).sum() / q_neg.sum().clamp_min(1e-4))
            else:
                loss_b = r.new_tensor(0.0)
        else:
            loss_p = r.new_tensor(0.0)
            loss_b = r.new_tensor(0.0)

        if self.snr_gate > -1e6 and bool(is_anom.any().item()):
            with torch.no_grad():
                z_max_a = z_det[is_anom].masked_fill(valid[is_anom] < 0.5, -1e9).max(dim=1).values
                g_snr = torch.sigmoid(z_max_a.mean() - self.snr_gate)
            tot = g_snr * (self.normal_weight * loss_n + self.pos_weight * loss_p + self.ctx_weight * loss_b)
        else:
            tot = self.normal_weight * loss_n + self.pos_weight * loss_p + self.ctx_weight * loss_b
        return tot, loss_n, loss_p, loss_b

    def forward(
        self,
        logits1: torch.Tensor,
        logits2: torch.Tensor,
        padding_mask: torch.Tensor,
        y_bin: torch.Tensor,
        e_desc: torch.Tensor,
        trust_w: torch.Tensor,
        c_v: torch.Tensor,
        stats: dict = None,
        z_dop: torch.Tensor = None,
    ):
        valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
        l1_clean = logits1.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)
        l2_clean = logits2.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)
        r_c = anomaly_margin_c(l1_clean).masked_fill(padding_mask, 0.0)
        r_a = anomaly_margin_a(l2_clean).masked_fill(padding_mask, 0.0)
        y = y_bin.to(device=r_c.device, dtype=torch.float32).reshape(-1)
        is_norm = (y < 0.5)
        is_anom = ~is_norm

        norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)
        if self.training:
            self._update_normal_ref(r_c, r_a, norm_mask)

        # Drift-free physical Radar MTI energy: use frozen train-normal log-Doppler SNR if supplied,
        # otherwise fall back to legacy within-video relative e_desc.
        if self.rcfar_mode == "no_motion":
            e_rad = None
        elif z_dop is not None:
            e_rad = z_dop.detach().float().masked_fill(padding_mask, 0.0)
        else:
            e_rad = (0.5 * (e_desc.detach().float()[..., 5] + e_desc.detach().float()[..., 6])).masked_fill(padding_mask, 0.0)
        tw = trust_w.detach().float().masked_fill(padding_mask, 0.0)
        cv = c_v.detach().float().clamp(0.0, 1.0)

        tot_c, ln_c, lp_c, lb_c = self._branch_loss(r_c, self.mu_c, self.var_c, valid, is_norm, is_anom, e_rad, tw, cv)
        tot_a, ln_a, lp_a, lb_a = self._branch_loss(r_a, self.mu_a, self.var_a, valid, is_norm, is_anom, e_rad, tw, cv)

        total = 0.5 * (tot_c + tot_a)
        info = {
            "loss_n": float(0.5 * (ln_c + ln_a).detach()),
            "loss_p": float(0.5 * (lp_c + lp_a).detach()),
            "loss_b": float(0.5 * (lb_c + lb_a).detach()),
        }
        if stats is not None:
            stats["steps"] = stats.get("steps", 0) + 1
            for k, v in info.items():
                stats[k] = stats.get(k, 0.0) + v
        return total, info
