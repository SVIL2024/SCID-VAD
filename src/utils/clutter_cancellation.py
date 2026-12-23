"""Module 1: Drift-Free Empirical-Bayes Shrinkage Clutter Subspace Cancellation (SCSC)."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class ShrinkageClutterCanceller(nn.Module):
    """
    Removes per-video static scene clutter while guarding against target self-cancellation
    via a frozen training-normal-only semantic & visual manifold prior.

    Design invariants (verified by Gate 1 & Gate 2 unit tests):
      1. Frozen priors (register_buffer, requires_grad=False) -> zero prior drift.
      2. Padded positions (padding_mask=True) are strictly masked before all reductions
         and projections -> zero padding leakage even under 1e6 sentinel values.
      3. Residual injection gate starts at 0.0 -> smooth optimization startup.
      4. Batch-row independent -> zero cross-sample leakage across batch items.
    """

    def __init__(self, dim: int = 512, prior_strength: float = 8.0, residual_init: float = 0.0):
        super().__init__()
        self.dim = dim
        self.prior_strength = float(prior_strength)

        # Frozen training-normal-only priors (populated via load_prior)
        self.register_buffer("x0", torch.zeros(dim))
        self.register_buffer("zs_text_features", torch.zeros(2, dim))
        self.register_buffer("zs_mu_r0", torch.tensor(0.0))
        self.register_buffer("zs_sigma_r0", torch.tensor(1.0))
        self.register_buffer("prior_ready", torch.tensor(False))

        # Lightweight zero-initialized residual adapter for input innovation injection
        self.innov_norm = nn.LayerNorm(dim)
        self.alpha_innov = nn.Parameter(torch.tensor(float(residual_init)))

    def load_prior(self, prior_path: str):
        if not prior_path or not os.path.isfile(prior_path):
            raise FileNotFoundError(f"Normal prior file not found: {prior_path}")
        payload = torch.load(prior_path, map_location="cpu", weights_only=False)
        device = self.x0.device
        self.x0.copy_(payload["x0"].to(device=device, dtype=torch.float32))
        zs_tf = payload["zs_text_features"].to(device=device, dtype=torch.float32)
        # Re-register buffer if class count differs (e.g., 14 for UCF vs 7 for XD)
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

        # Rank-1 orthogonal projection against static clutter axis u_v
        b_norm = b_v.norm(dim=-1, keepdim=True)
        u_v = b_v / b_norm.clamp_min(1e-6)
        has_axis = (b_norm > 1e-6).to(dtype=torch.float32)
        u_v = u_v * has_axis

        delta = (x - b_v) * valid.unsqueeze(-1)
        proj = (delta * u_v).sum(dim=-1, keepdim=True) * u_v
        x_perp = (delta - proj) * valid.unsqueeze(-1)
        e_perp = x_perp.norm(dim=-1) * valid
        return x_perp.to(orig_dtype), b_v.squeeze(1).to(orig_dtype), kappa_v, e_perp

    def forward(self, raw_visual: torch.Tensor, padding_mask: torch.Tensor):
        """Compute input-space drift-free trust weights, innovation features, and fused input."""
        w, r_zs = self.compute_normality_trust(raw_visual, padding_mask)
        prior_vec = self.x0 if bool(self.prior_ready.item()) else None
        n0 = self.prior_strength if bool(self.prior_ready.item()) else 0.0
        x_perp, b_v, kappa_v, e_perp = self.project_orthogonal_innovation(
            raw_visual, w, padding_mask, prior_vec=prior_vec, prior_strength=n0
        )
        valid_mask = (~padding_mask).unsqueeze(-1).to(raw_visual.dtype)
        # Apply LayerNorm only on valid positions; zero-masked residual injection
        innov_normed = self.innov_norm(x_perp) * valid_mask
        x_fused = (raw_visual.masked_fill(padding_mask.unsqueeze(-1), 0.0) + self.alpha_innov * innov_normed) * valid_mask
        return {
            "x_fused": x_fused,
            "x_perp": x_perp,
            "b_v": b_v,
            "trust_w": w,
            "r_zs": r_zs,
            "kappa": kappa_v,
            "e_perp": e_perp,
        }


def build_innovation_adjacency(
    hidden: torch.Tensor,
    trust_weights: torch.Tensor,
    padding_mask: torch.Tensor,
    tau: float = 0.25,
    prior_strength: float = 0.0,
):
    """
    Module 2A: Clutter-Free Sparse Innovation Affinity Graph.
    1. Removes per-video static clutter subspace from hidden states h [B, L, D].
    2. Computes pairwise cosine similarity S_perp in orthogonal innovation space.
    3. Strictly masks non-positive similarities (S_perp <= 0) and padded tokens to -inf
       BEFORE softmax (fixing VadCLIP's exp(0)=1.0 background-bleeding bug!).
    4. Preserves diagonal self-loop on valid tokens so every valid node has a valid distribution.
    """
    B, L, D = hidden.shape
    valid = (~padding_mask).to(dtype=torch.float32)  # [B, L]
    h = hidden.float().masked_fill(padding_mask.unsqueeze(-1), 0.0)

    # Center hidden sequence using trust weights (pure video clutter removal in feature space)
    w = trust_weights.float() * valid
    w_sum = w.sum(dim=1, keepdim=True)  # [B, 1]
    # Fallback to uniform valid weights if trust sum is tiny
    use_unif = (w_sum < 1e-4).to(dtype=torch.float32)
    w_eff = (1.0 - use_unif) * w + use_unif * valid
    denom = w_eff.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    b_h = (w_eff.unsqueeze(-1) * h).sum(dim=1, keepdim=True) / denom  # [B, 1, D]

    b_norm = b_h.norm(dim=-1, keepdim=True)
    u_h = (b_h / b_norm.clamp_min(1e-6)) * (b_norm > 1e-6).to(dtype=torch.float32)
    delta = (h - b_h) * valid.unsqueeze(-1)
    h_perp = (delta - (delta * u_h).sum(dim=-1, keepdim=True) * u_h) * valid.unsqueeze(-1)

    h_unit = F.normalize(h_perp, dim=-1, eps=1e-6)
    sim = torch.bmm(h_unit, h_unit.transpose(1, 2))  # [B, L, L] in [-1, 1]

    # Valid pair mask & parameter-free C^1-smooth Squared-ReLU innovation affinity.
    # Eliminates softmax's exp(0+)=1.0 floor where dozens of noisy background nodes swamp brief anomalies!
    valid_pair = (valid.unsqueeze(2) * valid.unsqueeze(1)) > 0.5  # [B, L, L]
    eye = torch.eye(L, device=hidden.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
    sim = torch.where(eye & valid_pair, torch.ones_like(sim), sim)

    pos_aff = F.relu(sim).pow(2) * valid_pair.to(dtype=sim.dtype)
    adj = pos_aff / pos_aff.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    adj = adj * valid.unsqueeze(2) * valid.unsqueeze(1)
    return adj.to(hidden.dtype), h_perp.to(hidden.dtype)
