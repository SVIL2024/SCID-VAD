"""Correct e-BH rejection evidence on videos whose normal labels are known."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .betting import _to_bt, length_mask
from .ebh import pseudo_label_loss


GATE_SELECTORS = frozenset({"ebh_normal_gate", "evidence_normal_gate"})


@dataclass(frozen=True)
class NormalGateTerms:
    losses: torch.Tensor
    decision_margin: torch.Tensor
    log_e_gradient: torch.Tensor
    witness_rank: torch.Tensor


def normal_gate_terms(log_e, lengths, alpha=0.3, selector="ebh_normal_gate", threshold=0.0):
    """Penalize positive normal-video decision margins with a one-sided Huber loss.

    Standard e-BH rejects at least one hypothesis exactly when
    max_k(log_e_(k) + log(k/T)) + log(alpha) >= 0. The sorting and
    maximizing rank are held fixed in its local subgradient. For an ordinary
    evidence cutoff, the corresponding margin is max_t(log_e_t) - threshold.
    Normal references and the evidence tilt must be detached by the caller.
    """
    if selector not in GATE_SELECTORS:
        raise ValueError(f"unknown normal gate selector: {selector}")
    if not math.isfinite(alpha) or not 0 < alpha <= 1 or not math.isfinite(threshold):
        raise ValueError("alpha must lie in (0, 1] and the threshold must be finite")
    evidence = _to_bt(log_e)
    lens = torch.as_tensor(lengths, device=evidence.device).reshape(-1)
    if (lens.shape != (evidence.shape[0],) or bool((lens < 0).any())
            or bool((lens > evidence.shape[1]).any()) or bool((lens != lens.floor()).any())):
        raise ValueError("video lengths must match the batch and valid snippet extent")
    valid = length_mask(lens, evidence.shape[1], evidence.device, torch.bool)
    order = evidence.detach().masked_fill(~valid, -torch.inf).argsort(
        dim=1, descending=True, stable=True)
    ordered = evidence.gather(1, order)
    ranks = torch.arange(1, evidence.shape[1] + 1, device=evidence.device, dtype=evidence.dtype)
    ranked_valid = ranks[None] <= lens[:, None]
    if selector == "ebh_normal_gate":
        criteria = ordered + ranks.log()[None] - lens.clamp_min(1).log()[:, None] + math.log(alpha)
    else:
        criteria = ordered - threshold
    criteria = criteria.masked_fill(~ranked_valid, -torch.inf)
    position = criteria.detach().argmax(dim=1, keepdim=True)
    selected = criteria.gather(1, position).squeeze(1)
    margin = torch.where(lens > 0, selected, torch.zeros_like(selected))
    excess = margin.relu()
    losses = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none")
    original_position = order.gather(1, position)
    gradient = torch.zeros_like(evidence).scatter(1, original_position, excess.detach().clamp_max(1)[:, None])
    witness = torch.where(lens > 0, position.squeeze(1) + 1, torch.zeros_like(lens))
    return NormalGateTerms(losses, margin, gradient, witness)


class NormalGateAuxiliary(nn.Module):
    """Retain the parent detector objective and correct its normal-video gate."""

    def __init__(self, base_alpha: float, weight: float = 0.1):
        super().__init__()
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("normal gate weight must be finite and nonnegative")
        self.base_alpha = base_alpha
        self.weight = weight

    def forward(self, logits, log_e, lengths, labels, alpha=0.3,
                min_reject=1, normal_weight=1.0, stats=None,
                max_frac=1.0, neg_frac=0.0, selector="ebh_normal_gate",
                fixed_k=0, fixed_frac=0.0, soft_temperature=1.0,
                context_weight=None, loge_threshold=0.0):
        if selector not in GATE_SELECTORS:
            raise ValueError(f"unknown normal gate selector: {selector}")
        base = pseudo_label_loss(
            logits, log_e, lengths, labels, self.base_alpha,
            min_reject, normal_weight, stats, max_frac, neg_frac,
            "ebh", fixed_k, fixed_frac, soft_temperature,
            context_weight=context_weight, loge_threshold=0.0)
        scores, evidence = _to_bt(logits), _to_bt(log_e)
        lens = torch.as_tensor(lengths, device=scores.device).reshape(-1)
        normal = labels.to(device=scores.device).reshape(-1) < 0.5
        feedback = scores.sum() * 0
        if bool(normal.any()) and self.weight > 0:
            terms = normal_gate_terms(evidence[normal], lens[normal], alpha, selector, loge_threshold)
            feedback = terms.losses.mean()
            if stats is not None:
                for key, value in {
                    "gate_normal_videos": int(normal.sum()),
                    "gate_active_videos": int((terms.decision_margin > 0).sum()),
                    "gate_margin_positive_sum": float(terms.decision_margin.detach().relu().sum()),
                    "gate_log_e_gradient_l1": float(terms.log_e_gradient.abs().sum()),
                }.items():
                    stats[key] = stats.get(key, 0) + value
        if stats is not None:
            for key, value in {
                "path_steps": 1, "path_base_loss_sum": float(base.detach()),
                "path_auxiliary_loss_sum": self.weight * float(feedback.detach()),
            }.items():
                stats[key] = stats.get(key, 0) + value
        return base + self.weight * feedback
