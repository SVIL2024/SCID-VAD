"""Module 3: Unified Parameter-Free CFAR Bilateral Supervision & Entropy-Adaptive MIL."""
import torch
import torch.nn.functional as F


def anomaly_margin_c(logits1: torch.Tensor) -> torch.Tensor:
    """C-branch scalar anomaly margin [B, L]."""
    return logits1.squeeze(-1) if logits1.dim() == 3 else logits1


def anomaly_margin_a(logits2: torch.Tensor) -> torch.Tensor:
    """A-branch log-odds anomaly margin logsumexp(anom) - normal [B, L]."""
    return torch.logsumexp(logits2[..., 1:], dim=-1) - logits2[..., 0]


def entropy_adaptive_clas2(logits1: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor,
                           tau: float = 1.0) -> torch.Tensor:
    """
    Entropy-Adaptive Effective-Support MIL for binary C-branch.
    Replaces fixed k = floor(T/16)+1 with per-video effective support size
    K_eff = exp(H(softmax(r / tau))) bounded cleanly in [1, T_v].
    """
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
    """
    Entropy-Adaptive Effective-Support MIL for multi-class A-branch.
    """
    device = logits2.device
    norm_labels = (labels / labels.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(device=device, dtype=torch.float32)
    bag_logits = []
    for i in range(logits2.shape[0]):
        L = int(lengths[i])
        if L <= 0:
            bag_logits.append(logits2[i, 0])
            continue
        # Per-class adaptive effective support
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
    """
    Unified Parameter-Free CFAR Bilateral Snippet Supervision (same formula for UCF & XD, C & A).

    1. Pure normal videos (y=0): dense negative BCE on every valid snippet (exact labels).
    2. Abnormal videos (y=1): Empirical-Bayes Scene-Calibrated Null (mu_0v, sigma_0v)
       shrunk toward batch normal statistics (mu_N, sigma_N) using drift-free trust_w
       and detached lower-tail weights:
         - Long CCTV videos with calm background -> tracks camera pedestal automatically.
         - All-violent videos (e.g., XD Riot) -> shrinks to global normal reference (no self-cancellation!).
    3. Sparse ReLU-gated CFAR positive loss: strictly 0 weight on z <= pos_margin,
       proportional to excess SNR on z > pos_margin (with argmax fallback if none exceed).
    4. Safe Semantic-Guarded background negative loss: weight = trust_w * relu(-z),
       normalized by total valid abnormal snippets Z_A so all-violent videos (trust_w -> 0)
       automatically mute negative context loss (zero per-dataset开关/hacks!).
    """
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    r = margins.float()
    r_det = r.detach()
    y = y_bin.to(device=r.device, dtype=torch.float32).reshape(-1)
    is_norm = (y < 0.5)
    is_anom = ~is_norm

    # 1. Pure normal videos dense negative supervision + global normal batch reference
    norm_mask = valid * is_norm.unsqueeze(1).to(dtype=torch.float32)  # [B, L]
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

    # 2. Abnormal videos calibrated CFAR bilateral supervision
    anom_indices = torch.nonzero(is_anom, as_tuple=False).reshape(-1)
    if anom_indices.numel() == 0:
        return loss_n, {"loss_n": float(loss_n.detach()), "loss_p": 0.0, "loss_b": 0.0}

    pos_losses = []
    neg_loss_num = r.new_tensor(0.0)
    z_a_total = 0.0
    pos_fracs = []
    bg_weight_sums = []
    kappas = []

    w_det = (trust_w.detach().float() * valid)

    for idx in anom_indices.tolist():
        vm = valid[idx] > 0.5
        L = int(vm.sum().item())
        if L == 0:
            continue
        ri = r[idx, vm]          # [L]
        rd = r_det[idx, vm]      # [L]
        wi = w_det[idx, vm]      # [L] in [0, 1]

        # Lower-tail weight within video (detached) to isolate calm background from peaks
        rd_mean = rd.mean()
        rd_std = rd.std(unbiased=False).clamp_min(1e-3)
        q_low = torch.sigmoid(-(rd - rd_mean) / rd_std)
        w_bg = wi * q_low  # joint semantic-normal + lower-tail weight
        w_bg_sum = w_bg.sum()

        n0 = float(prior_strength)
        denom = (w_bg_sum + n0).clamp_min(1e-6)
        mu_0v = ((w_bg * rd).sum() + n0 * mu_n) / denom
        var_0v = ((w_bg * ((rd - mu_0v) ** 2)).sum() + n0 * (sigma_n ** 2)) / denom
        sigma_0v = torch.sqrt(var_0v.clamp_min(1e-4) + 1e-6)
        kappas.append(float((n0 / denom).item()))

        # Calibrated CFAR z-score (detached for target weighting)
        z_v = (rd - mu_0v) / sigma_0v

        # Sparse ReLU-gated positive weights (strictly 0 on z <= pos_margin)
        a_pos = F.relu(z_v - float(pos_margin))
        if float(a_pos.sum().item()) > 1e-6:
            p_pos = a_pos / a_pos.sum()
            pos_fracs.append(float((a_pos > 0).float().mean().item()))
        else:
            p_pos = torch.zeros_like(z_v)
            p_pos[torch.argmax(z_v)] = 1.0
            pos_fracs.append(1.0 / L)

        pos_losses.append((p_pos * F.softplus(-ri)).sum())

        # Safe semantic-guarded background negative loss (normalized by Z_A, NOT sum(a_neg)!)
        # Automatically mutes when wi -> 0 (all-violent videos) and activates when wi ~ 1 & z_v < 0!
        a_neg = (wi * F.relu(-z_v)).clamp_max(2.0)
        neg_loss_num = neg_loss_num + (a_neg * F.softplus(ri)).sum()
        bg_weight_sums.append(float(a_neg.mean().item()))
        z_a_total += float(L)

    loss_p = torch.stack(pos_losses).mean() if pos_losses else r.new_tensor(0.0)
    loss_b = neg_loss_num / max(z_a_total, 1.0)
    total = loss_p + loss_n + loss_b

    info = {
        "loss_p": float(loss_p.detach()),
        "loss_n": float(loss_n.detach()),
        "loss_b": float(loss_b.detach()),
        "mean_pos_frac": sum(pos_fracs) / max(len(pos_fracs), 1),
        "mean_bg_weight": sum(bg_weight_sums) / max(len(bg_weight_sums), 1),
        "mean_null_kappa": sum(kappas) / max(len(kappas), 1),
    }
    if stats is not None:
        stats["steps"] = stats.get("steps", 0) + 1
        for k, v in info.items():
            stats[k] = stats.get(k, 0.0) + v
    return total, info
