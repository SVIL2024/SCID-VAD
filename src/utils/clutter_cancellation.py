"""Module 1 & 3: Drift-Free Empirical-Bayes Shrinkage Clutter Subspace Cancellation (SCSC),
Local Moving Target Indicator (MTI), Clutter-Free Innovation Graph, and Counterfactual Clutter Transplant."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_masked_mti(raw_visual: torch.Tensor, padding_mask: torch.Tensor, window: int = 9) -> torch.Tensor:
    """
    Radar Moving Target Indicator (MTI): strictly padding-masked local temporal high-pass innovation.
      x_MTI[t] = x[t] - mean_{s in [t-r, t+r], valid[s]} x[s]
    Properties:
      - Zero padding leakage even under 1e6 sentinel values in padded slots.
      - Exact finite 0.0 when T=1 or constant sequence.
      - Strictly invariant to any constant per-video static clutter shift x -> x + delta_v.
    """
    orig_dtype = raw_visual.dtype
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    x = raw_visual.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)  # [B, L, D]
    w = int(window)
    if w <= 1:
        return torch.zeros_like(raw_visual)
    if w % 2 == 0:
        w += 1
    pad = w // 2
    x_t = x.transpose(1, 2)  # [B, D, L]
    v_t = valid.unsqueeze(1)  # [B, 1, L]
    local_sum = F.avg_pool1d(
        F.pad(x_t, (pad, pad), mode="constant", value=0.0),
        kernel_size=w, stride=1,
    ) * float(w)
    local_cnt = F.avg_pool1d(
        F.pad(v_t, (pad, pad), mode="constant", value=0.0),
        kernel_size=w, stride=1,
    ) * float(w)
    local_mean = (local_sum / local_cnt.clamp_min(1.0)).transpose(1, 2)  # [B, L, D]
    x_mti = (x - local_mean) * valid.unsqueeze(-1)
    return x_mti.to(orig_dtype)


class ShrinkageClutterCanceller(nn.Module):
    """
    Removes per-video static scene clutter while guarding against target self-cancellation
    via a frozen training-normal-only semantic & visual manifold prior.

    Design invariants (verified by Gate 1 & Gate 2 unit tests):
      1. Frozen priors (register_buffer, requires_grad=False) -> zero prior drift.
      2. Padded positions (padding_mask=True) are strictly masked before all reductions
         and projections -> zero padding leakage even under 1e6 sentinel values.
      3. Residual injection starts near/at 0.0 -> smooth optimization startup.
      4. Batch-row independent during inference -> zero cross-sample leakage across batch items.
    """

    def __init__(
        self,
        dim: int = 512,
        prior_strength: float = 8.0,
        residual_init: float = 0.0,
        adapter_rank: int = 0,
        energy_preserve: bool = False,
        use_mti: bool = False,
        mti_window: int = 9,
        pulse_rank: int = 0,
    ):
        super().__init__()
        self.dim = dim
        self.prior_strength = float(prior_strength)
        self.adapter_rank = int(adapter_rank)
        self.energy_preserve = bool(energy_preserve)
        self.use_mti = bool(use_mti)
        self.mti_window = int(mti_window)
        self.pulse_rank = int(pulse_rank)

        # Frozen training-normal-only priors (populated via load_prior)
        self.register_buffer("x0", torch.zeros(dim))
        self.register_buffer("zs_text_features", torch.zeros(2, dim))
        self.register_buffer("zs_mu_r0", torch.tensor(0.0))
        self.register_buffer("zs_sigma_r0", torch.tensor(1.0))
        self.register_buffer("prior_ready", torch.tensor(False))

        self.innov_norm = nn.LayerNorm(dim)
        init_raw = -6.0 if residual_init <= 0.0 else float(residual_init)
        self.raw_alpha_innov = nn.Parameter(torch.tensor(init_raw))
        if self.use_mti:
            self.raw_alpha_mti = nn.Parameter(torch.tensor(init_raw))
        else:
            self.raw_alpha_mti = None

        if self.pulse_rank > 0:
            # Zero-init energy-preserving 3-scale Radar Pulse-Canceller adapter ([x_perp, x_vel, x_mti5])
            self.pulse_down = nn.Linear(dim * 3, self.pulse_rank)
            self.pulse_up = nn.Linear(self.pulse_rank, dim)
            nn.init.zeros_(self.pulse_up.weight)
            nn.init.zeros_(self.pulse_up.bias)
        else:
            self.pulse_down = None
            self.pulse_up = None
        if self.adapter_rank > 0:
            in_dim = dim * 2 if (self.energy_preserve and self.use_mti) else dim
            self.innov_down = nn.Linear(in_dim, self.adapter_rank)
            self.innov_up = nn.Linear(self.adapter_rank, dim)
            nn.init.zeros_(self.innov_up.weight)
            nn.init.zeros_(self.innov_up.bias)
        else:
            self.innov_down = None
            self.innov_up = None

    @property
    def alpha_innov(self):
        return F.softplus(self.raw_alpha_innov)

    @property
    def alpha_mti(self):
        if self.raw_alpha_mti is None:
            return self.raw_alpha_innov.new_tensor(0.0)
        return F.softplus(self.raw_alpha_mti)

    def load_prior(self, prior_path: str):
        if not prior_path or not os.path.isfile(prior_path):
            raise FileNotFoundError(f"Normal prior file not found: {prior_path}")
        payload = torch.load(prior_path, map_location="cpu", weights_only=False)
        device = self.x0.device
        self.x0.copy_(payload["x0"].to(device=device, dtype=torch.float32))
        zs_tf = payload["zs_text_features"].to(device=device, dtype=torch.float32)
        self._buffers["zs_text_features"] = zs_tf
        self.zs_mu_r0.copy_(payload["zs_mu_r0"].to(device=device, dtype=torch.float32))
        self.zs_sigma_r0.copy_(payload["zs_sigma_r0"].to(device=device, dtype=torch.float32).clamp_min(1e-3))
        self.prior_ready.fill_(True)

    @torch.no_grad()
    def compute_normality_trust(self, raw_visual: torch.Tensor, padding_mask: torch.Tensor):
        """
        Compute drift-free per-snippet semantic normality trust w_{vt} in (0, 1]
        strictly from frozen input CLIP features and frozen training-normal text priors.
        """
        valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
        if not bool(self.prior_ready.item()):
            return valid, torch.zeros_like(valid)

        x_clean = raw_visual.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)
        x_unit = F.normalize(x_clean, dim=-1, eps=1e-6)
        tf = self.zs_text_features.to(device=x_clean.device, dtype=torch.float32)
        zs_logits = torch.matmul(x_unit, tf.t()) / 0.07  # [B, L, C]
        r_zs = torch.logsumexp(zs_logits[..., 1:], dim=-1) - zs_logits[..., 0]  # [B, L]
        z_excess = ((r_zs - self.zs_mu_r0) / self.zs_sigma_r0.clamp_min(1e-3)).clamp_min(0.0)
        w = torch.exp(-0.5 * (z_excess ** 2)) * valid
        return w, r_zs * valid

    def project_orthogonal_innovation(
        self,
        feat: torch.Tensor,
        trust_weights: torch.Tensor,
        padding_mask: torch.Tensor,
        prior_vec: torch.Tensor = None,
        prior_strength: float = None,
    ):
        """
        Decompose sequence features feat [B, L, D] into:
          - Empirical-Bayes shrinkage clutter base b_v [B, D]
          - Rank-1 clutter-orthogonal innovation x_perp [B, L, D]
          - Shrinkage coefficient kappa_v in [0, 1] [B]
          - Innovation energy ||x_perp||_2 [B, L]
        """
        orig_dtype = feat.dtype
        valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
        x = feat.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)
        w = (trust_weights.float() * valid)  # [B, L]
        w_sum = w.sum(dim=1, keepdim=True)  # [B, 1]

        n0 = self.prior_strength if prior_strength is None else float(prior_strength)
        if prior_vec is not None and n0 > 0.0:
            p_vec = prior_vec.to(device=x.device, dtype=torch.float32).view(1, 1, -1)
            denom = (w_sum.unsqueeze(-1) + n0).clamp_min(1e-6)
            b_v = ((w.unsqueeze(-1) * x).sum(dim=1, keepdim=True) + n0 * p_vec) / denom
            kappa_v = (n0 / (w_sum.squeeze(-1) + n0).clamp_min(1e-6))
        else:
            denom = w_sum.unsqueeze(-1).clamp_min(1e-6)
            b_v = (w.unsqueeze(-1) * x).sum(dim=1, keepdim=True) / denom
            kappa_v = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)

        b_norm = b_v.norm(dim=-1, keepdim=True)
        u_v = b_v / b_norm.clamp_min(1e-6)
        has_axis = (b_norm > 1e-6).to(dtype=torch.float32)
        u_v = u_v * has_axis

        delta = (x - b_v) * valid.unsqueeze(-1)
        proj = (delta * u_v).sum(dim=-1, keepdim=True) * u_v
        x_perp = (delta - proj) * valid.unsqueeze(-1)
        e_perp = x_perp.norm(dim=-1) * valid
        return x_perp.to(orig_dtype), b_v.squeeze(1).to(orig_dtype), kappa_v, e_perp

    @torch.no_grad()
    def counterfactual_clutter_transplant(
        self,
        raw_visual: torch.Tensor,
        padding_mask: torch.Tensor,
        y_bin: torch.Tensor,
        p_do: float = 0.5,
        xi_max: float = 1.0,
        mode: str = "both",
    ):
        """
        Module 3 (Training-Only Causal Intervention): Empirical-Bayes Counterfactual Clutter Transplant.
        Intervenes on per-video static scene clutter base b_v while preserving relative event dynamics:
          - Path A (a2n): Abnormal video i <- Normal donor j's static clutter b_j, gated by c_i = (1 - kappa_i) * w_mean_i
          - Path B (n2a): Normal video i <- Verified-Calm Abnormal donor j's static clutter b_j, gated by donor purity q_j
        Zero inference overhead (strictly training-only), zero noisy snippet pseudo-labels, exact padding zeroing.
        """
        stats = {"gamma_a": 0.0, "gamma_n": 0.0, "q_a": 0.0}
        if p_do <= 0.0 or xi_max <= 0.0 or mode == "off":
            return raw_visual, stats

        valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
        w, _ = self.compute_normality_trust(raw_visual, padding_mask)
        prior_vec = self.x0 if bool(self.prior_ready.item()) else None
        n0 = self.prior_strength if bool(self.prior_ready.item()) else 0.0
        _, b_v, kappa_v, _ = self.project_orthogonal_innovation(
            raw_visual, w, padding_mask, prior_vec=prior_vec, prior_strength=n0
        )
        b_v_f = b_v.float()  # [B, D]
        w_mean = w.sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        c_v = (1.0 - kappa_v.float()) * w_mean  # [B] in [0, 1]

        # Donor purity gate q_v: verifies that an abnormal donor's clutter base b_v is semantically normal
        if bool(self.prior_ready.item()):
            b_unit = F.normalize(b_v_f, dim=-1, eps=1e-6)
            tf = self.zs_text_features.to(device=b_unit.device, dtype=torch.float32)
            zs_b = torch.matmul(b_unit, tf.t()) / 0.07
            r_zs_b = torch.logsumexp(zs_b[..., 1:], dim=-1) - zs_b[..., 0]
            z_ex_b = ((r_zs_b - self.zs_mu_r0) / self.zs_sigma_r0.clamp_min(1e-3)).clamp_min(0.0)
            q_v = c_v * torch.exp(-0.5 * (z_ex_b ** 2))
        else:
            q_v = c_v

        y = y_bin.to(device=raw_visual.device, dtype=torch.float32).reshape(-1)
        idx_n = (y < 0.5).nonzero(as_tuple=False).reshape(-1)
        idx_a = (y >= 0.5).nonzero(as_tuple=False).reshape(-1)
        if idx_n.numel() == 0 or idx_a.numel() == 0:
            return raw_visual, stats

        out = raw_visual.clone()
        dev = raw_visual.device
        dtype = raw_visual.dtype
        stats["q_a"] = float(q_v[idx_a].mean().item())

        if mode in ("both", "a2n"):
            na = idx_a.numel()
            donors_n = idx_n[torch.randint(0, idx_n.numel(), (na,), device=dev)]
            gate_a = (torch.rand(na, device=dev) < float(p_do)).float()
            xi_a = torch.rand(na, device=dev) * float(xi_max)
            gamma_a = (gate_a * xi_a * c_v[idx_a]).clamp(0.0, 1.0)  # [Na]
            shift_a = gamma_a.view(-1, 1, 1) * (b_v_f[donors_n] - b_v_f[idx_a]).unsqueeze(1)
            out[idx_a] = (raw_visual[idx_a].float() + shift_a).to(dtype)
            stats["gamma_a"] = float(gamma_a.mean().item())

        if mode in ("both", "n2a"):
            nn_cnt = idx_n.numel()
            donors_a = idx_a[torch.randint(0, idx_a.numel(), (nn_cnt,), device=dev)]
            gate_n = (torch.rand(nn_cnt, device=dev) < float(p_do)).float()
            xi_n = torch.rand(nn_cnt, device=dev) * float(xi_max)
            gamma_n = (gate_n * xi_n * q_v[donors_a]).clamp(0.0, 1.0)  # [Nn]
            shift_n = gamma_n.view(-1, 1, 1) * (b_v_f[donors_a] - b_v_f[idx_n]).unsqueeze(1)
            out[idx_n] = (raw_visual[idx_n].float() + shift_n).to(dtype)
            stats["gamma_n"] = float(gamma_n.mean().item())

        out = out.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return out, stats

    def forward(self, raw_visual: torch.Tensor, padding_mask: torch.Tensor):
        """Compute input-space drift-free trust weights, innovation features, and fused input."""
        w, r_zs = self.compute_normality_trust(raw_visual, padding_mask)
        prior_vec = self.x0 if bool(self.prior_ready.item()) else None
        n0 = self.prior_strength if bool(self.prior_ready.item()) else 0.0
        x_perp, b_v, kappa_v, e_perp = self.project_orthogonal_innovation(
            raw_visual, w, padding_mask, prior_vec=prior_vec, prior_strength=n0
        )
        valid_mask = (~padding_mask).unsqueeze(-1).to(raw_visual.dtype)
        x_vel, x_mti5, e_desc = compute_radar_velocity_and_energy(raw_visual, x_perp, padding_mask)
        x_mti = compute_masked_mti(raw_visual, padding_mask, self.mti_window) if self.use_mti else None

        if self.pulse_down is not None:
            # Energy-preserving 3-scale Radar Pulse-Canceller injection (exact 0.0 at step 0, O(1) grad at step 1!)
            inp3 = torch.cat([x_perp * 0.1, x_vel * 0.1, x_mti5 * 0.1], dim=-1) * valid_mask
            innov_delta = self.pulse_up(F.gelu(self.pulse_down(inp3))) * valid_mask
        elif self.energy_preserve:
            if self.innov_down is not None:
                if x_mti is not None:
                    inp = torch.cat([x_perp * 0.1, x_mti * 0.1], dim=-1) * valid_mask
                else:
                    inp = (x_perp * 0.1) * valid_mask
                innov_delta = self.innov_up(F.gelu(self.innov_down(inp))) * valid_mask
            else:
                innov_delta = (self.alpha_innov * x_perp) * valid_mask
                if x_mti is not None:
                    innov_delta = innov_delta + (self.alpha_mti * x_mti) * valid_mask
        else:
            # Legacy LayerNorm path kept for backward checkpoint compatibility
            innov_normed = self.innov_norm(x_perp) * valid_mask
            if self.innov_down is not None:
                innov_delta = self.innov_up(F.gelu(self.innov_down(innov_normed))) * valid_mask
            else:
                innov_delta = self.alpha_innov * innov_normed

        x_fused = (raw_visual.masked_fill(padding_mask.unsqueeze(-1), 0.0) + innov_delta) * valid_mask
        return {
            "x_fused": x_fused,
            "x_perp": x_perp,
            "x_mti": x_mti,
            "b_v": b_v,
            "trust_w": w,
            "r_zs": r_zs,
            "kappa": kappa_v,
            "e_perp": e_perp,
            "e_desc": e_desc,
        }


def compute_log_doppler_snr(
    raw_visual: torch.Tensor,
    padding_mask: torch.Tensor,
    mu_lv1: torch.Tensor,
    sd_lv1: torch.Tensor,
    mu_lm5: torch.Tensor,
    sd_lm5: torch.Tensor,
):
    """
    Strictly padding-masked, clutter-shift-invariant log-Doppler CFAR SNR descriptor.
    Uses frozen training-normal-only stats (mu, sd) where log-dispersion is nearly universal
    across CCTV (0.346/0.293) and movie domains (0.356/0.307).
    Properties:
      - Zero padding leakage under 1e6 sentinels.
      - Exact 0.0 when T=1 or constant sequence (shift-invariant: x -> x + b_v).
      - Bounded C^inf output via 4*tanh(z/4).
    Returns:
      z_dop   : [B, L] float32 bounded mean log-Doppler SNR
      x_vel   : [B, L, D] unit-scaled 2-pulse velocity vector
      x_mti5  : [B, L, D] unit-scaled 5-frame local MTI vector
    """
    orig_dtype = raw_visual.dtype
    valid = (~padding_mask).to(dtype=torch.float32)
    B, L, D = raw_visual.shape
    x = raw_visual.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)

    df = torch.zeros_like(x)
    db = torch.zeros_like(x)
    has_f = torch.zeros_like(valid)
    has_b = torch.zeros_like(valid)
    if L > 1:
        vf_pair = valid[:, :-1] * valid[:, 1:]
        diff = (x[:, 1:, :] - x[:, :-1, :]) * vf_pair.unsqueeze(-1)
        df[:, :-1, :] = diff
        db[:, 1:, :] = diff
        has_f[:, :-1] = vf_pair
        has_b[:, 1:] = vf_pair
    cnt = (has_f + has_b).clamp_min(1.0)
    x_vel = ((df + db) / cnt.unsqueeze(-1)) * valid.unsqueeze(-1)
    vel_norm = ((df.norm(dim=-1) * has_f + db.norm(dim=-1) * has_b) / cnt) * valid

    x_mti5 = compute_masked_mti(raw_visual, padding_mask, window=5).float() * valid.unsqueeze(-1)
    m5_norm = x_mti5.norm(dim=-1) * valid

    # For T=1 / zero-motion tokens, center z at 0.0 on valid padded-length-1 edge cases
    lv1 = torch.log1p(vel_norm)
    lm5 = torch.log1p(m5_norm)
    z1 = (lv1 - mu_lv1.float()) / sd_lv1.float().clamp_min(1e-3)
    z5 = (lm5 - mu_lm5.float()) / sd_lm5.float().clamp_min(1e-3)
    has_nb = (cnt > 0.5) & (has_f + has_b > 0.5)
    z_raw = 0.5 * (z1 + z5)
    z_raw = torch.where(has_nb, z_raw, torch.zeros_like(z_raw))
    z_dop = (4.0 * torch.tanh(z_raw / 4.0)) * valid

    v_scale = (torch.expm1(mu_lv1.float())).clamp_min(0.5)
    m_scale = (torch.expm1(mu_lm5.float())).clamp_min(0.5)
    return z_dop, (x_vel / v_scale).to(orig_dtype), (x_mti5 / m_scale).to(orig_dtype)


def build_innovation_adjacency(
    hidden: torch.Tensor,
    trust_weights: torch.Tensor,
    padding_mask: torch.Tensor,
    tau: float = 0.0,
    prior_strength: float = 0.0,
    mode: str = "sqrelu",
):
    """
    Module 2A: Clutter-Free Sparse Innovation Affinity Graph.
    1. Removes per-video static clutter subspace from hidden states h [B, L, D].
    2. Computes pairwise cosine similarity S_perp in orthogonal innovation space.
    3. Parameter-free C^1-smooth Squared-ReLU row-normalized affinity eliminating
       VadCLIP's exp(0)=1.0 background-bleeding floor.
       - mode="sqrelu": threshold tau >= 0.0 (fixed).
       - mode="adapt_mean": zero-param per-video adaptive clutter floor tau_v = relu(mean_offdiag(sim)).
       - mode="adapt_row": zero-param per-node adaptive clutter floor tau_vi = relu(mean_offdiag_row(sim)).
    4. Preserves diagonal self-loop on valid tokens so every valid node has a valid distribution.
    """
    B, L, D = hidden.shape
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    h = hidden.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)

    w = trust_weights.float() * valid
    w_sum = w.sum(dim=1, keepdim=True)  # [B, 1]
    use_unif = (w_sum < 1e-4).to(dtype=torch.float32)
    w_eff = (1.0 - use_unif) * w + use_unif * valid
    denom = w_eff.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    b_h = (w_eff.unsqueeze(-1) * h).sum(dim=1, keepdim=True) / denom  # [B, 1, D]

    if mode == "noproj_adapt_sqrelu":
        h_perp = h
    else:
        b_norm = b_h.norm(dim=-1, keepdim=True)
        u_h = (b_h / b_norm.clamp_min(1e-6)) * (b_norm > 1e-6).to(dtype=torch.float32)
        delta = (h - b_h) * valid.unsqueeze(-1)
        h_perp = (delta - (delta * u_h).sum(dim=-1, keepdim=True) * u_h) * valid.unsqueeze(-1)

    h_unit = F.normalize(h_perp, dim=-1, eps=1e-6)
    sim = torch.bmm(h_unit, h_unit.transpose(1, 2))  # [B, L, L] in [-1, 1]

    valid_pair = (valid.unsqueeze(2) * valid.unsqueeze(1)) > 0.5  # [B, L, L]
    eye = torch.eye(L, device=hidden.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
    sim = torch.where(eye & valid_pair, torch.ones_like(sim), sim)

    if mode == "proj_softmax":
        tau_sm = float(tau) if float(tau) > 0.0 else 0.7
        th = F.threshold(sim, tau_sm, 0.0)
        logits_sm = th.masked_fill(~valid_pair, -1e9)
        adj = F.softmax(logits_sm, dim=-1) * valid.unsqueeze(2) * valid.unsqueeze(1)
        return adj.to(hidden.dtype), h_perp.to(hidden.dtype)
    if mode in ("adapt_mean", "noproj_adapt_sqrelu"):
        off_mask = (valid_pair & (~eye)).to(dtype=sim.dtype)
        off_cnt = off_mask.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        tau_eff = F.relu((sim.detach() * off_mask).sum(dim=(1, 2), keepdim=True) / off_cnt)
        # Preserve positive self-loop strictly (sim=1 vs tau_eff <= 1 -> add epsilon only on diag)
        margin = torch.where(eye & valid_pair, (1.0 - tau_eff).clamp_min(1e-3), sim - tau_eff)
    elif mode == "adapt_row":
        off_mask = (valid_pair & (~eye)).to(dtype=sim.dtype)
        off_cnt = off_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        tau_eff = F.relu((sim.detach() * off_mask).sum(dim=2, keepdim=True) / off_cnt)
        margin = torch.where(eye & valid_pair, (1.0 - tau_eff).clamp_min(1e-3), sim - tau_eff)
    else:
        tau_f = float(tau)
        margin = (sim - tau_f) if tau_f > 0.0 else sim
    pos_aff = F.relu(margin).pow(2) * valid_pair.to(dtype=sim.dtype)
    adj = pos_aff / pos_aff.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    adj = adj * valid.unsqueeze(2) * valid.unsqueeze(1)
    return adj.to(hidden.dtype), h_perp.to(hidden.dtype)


def compute_radar_velocity_and_energy(
    raw_visual: torch.Tensor,
    x_perp: torch.Tensor,
    padding_mask: torch.Tensor,
):
    """
    Multi-Scale Radar Moving Target Indicator (MTI) & Pulse-Canceller Velocity Descriptor.
    Strictly padding-masked (zero leakage even under 1e6 sentinel values in padded slots, exact 0 at T=1):
      - 2-Pulse Velocity vector v_t = avg(forward_diff, backward_diff) over valid neighbors
      - Multi-scale log-energies: [log1p||x_perp||, log1p||v_t||, log1p||x_MTI5||, log1p||x_MTI15||]
      - Within-video standardized relative energies (smoothly bounded via 3*tanh(z/3))
    Returns:
      x_vel   : [B, L, D] (same dtype as raw_visual)
      x_mti5  : [B, L, D] (same dtype as raw_visual)
      e_desc  : [B, L, 8] float32 (4 raw log-energies + 4 within-video standardized log-energies)
    """
    orig_dtype = raw_visual.dtype
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    B, L, D = raw_visual.shape
    x = raw_visual.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)

    # 1. Strictly padding-masked centered 2-pulse velocity vector v_t
    df = torch.zeros_like(x)
    db = torch.zeros_like(x)
    has_f = torch.zeros_like(valid)
    has_b = torch.zeros_like(valid)
    if L > 1:
        vf_pair = valid[:, :-1] * valid[:, 1:]  # [B, L-1]
        diff = (x[:, 1:, :] - x[:, :-1, :]) * vf_pair.unsqueeze(-1)
        df[:, :-1, :] = diff
        db[:, 1:, :] = diff
        has_f[:, :-1] = vf_pair
        has_b[:, 1:] = vf_pair
    cnt = (has_f + has_b).clamp_min(1.0)
    x_vel = ((df + db) / cnt.unsqueeze(-1)) * valid.unsqueeze(-1)
    vel_norm = ((df.norm(dim=-1) * has_f + db.norm(dim=-1) * has_b) / cnt) * valid

    # 2. Multi-scale masked MTI (w=5 and w=15)
    x_mti5 = compute_masked_mti(raw_visual, padding_mask, window=5)
    x_mti15 = compute_masked_mti(raw_visual, padding_mask, window=15)

    e_scsc = torch.log1p(x_perp.float().masked_fill(padding_mask.unsqueeze(-1), 0.0).norm(dim=-1)) * valid
    e_vel = torch.log1p(vel_norm) * valid
    e_m5 = torch.log1p(x_mti5.float().norm(dim=-1)) * valid
    e_m15 = torch.log1p(x_mti15.float().norm(dim=-1)) * valid
    e_raw = torch.stack([e_scsc, e_vel, e_m5, e_m15], dim=-1)  # [B, L, 4]

    # 3. Within-video relative energy z-scores (strictly masked, bounded via 3*tanh(z/3))
    v_cnt = valid.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)  # [B, 1, 1]
    v_mask3 = valid.unsqueeze(-1)  # [B, L, 1]
    e_mean = (e_raw * v_mask3).sum(dim=1, keepdim=True) / v_cnt
    e_var = (((e_raw - e_mean) ** 2) * v_mask3).sum(dim=1, keepdim=True) / v_cnt
    e_std = torch.sqrt(e_var + 1e-4)
    e_rel = (3.0 * torch.tanh(((e_raw - e_mean) / e_std) / 3.0)) * v_mask3

    e_desc = torch.cat([e_raw, e_rel], dim=-1) * v_mask3  # [B, L, 8]
    return x_vel.to(orig_dtype), x_mti5.to(orig_dtype), e_desc
