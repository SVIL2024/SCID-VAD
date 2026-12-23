"""Reverse e-BH targets for aligning selected background with normal margins."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .betting import _to_bt, length_mask
from .ebh import ebh_reject, pseudo_label_loss
from .ebh_path import path_targets


BACKGROUND_SELECTORS = frozenset({
    "ebh_background_path", "evidence_background_path", "ebh_background_uniform",
})


@dataclass(frozen=True)
class BackgroundTargets:
    weights: torch.Tensor
    support: torch.Tensor
    positive_reference: torch.Tensor


@torch.no_grad()
def background_targets(
    log_e: torch.Tensor, lengths: torch.Tensor, positive: torch.Tensor,
    eta: float, alpha: float, selector: str = "ebh_background_path",
    threshold: float = 0.0,
) -> BackgroundTargets:
    """Read background evidence relative to each video's positive reference.

    The reversed evidence uses the original normal-reference scale. Positive
    targets, references, and complete selection-path coefficients are detached.
    A video without a positive reference contributes no background targets.
    """
    if selector not in BACKGROUND_SELECTORS:
        raise ValueError(f"unknown background selector: {selector}")
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    evidence = _to_bt(log_e).detach().float()
    lens = torch.as_tensor(lengths, device=evidence.device).reshape(-1)
    valid = length_mask(lens, evidence.shape[1], evidence.device, torch.bool)
    if positive.shape != evidence.shape:
        raise ValueError("positive mask must have the same shape as evidence")
    positive = positive.to(device=evidence.device, dtype=torch.bool) & valid
    count = positive.sum(1, keepdim=True)
    reference = evidence.masked_fill(~positive, 0).sum(1, keepdim=True) / count.clamp_min(1)
    reverse = reference - evidence - 0.5 * eta * eta
    method = "evidence_path" if selector == "evidence_background_path" else "ebh_path"
    weights = path_targets(reverse, lens, alpha, method, threshold).weights
    weights = weights.masked_fill(positive | ~valid | (count == 0), 0)
    support = weights > 0
    if selector == "ebh_background_uniform":
        weights = support * weights.sum(1, keepdim=True) / support.sum(1, keepdim=True).clamp_min(1)
    return BackgroundTargets(weights, support, reference)


def normal_gap_penalty(log_e: torch.Tensor, eta: float) -> torch.Tensor:
    """One-sided Huber penalty above the current normal-reference mean.

    The supplied evidence keeps gradients through student margins only.
    The positive Huber derivative is bounded by one in standardized units.
    """
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    standardized = (_to_bt(log_e) + 0.5 * eta * eta) / eta
    gap = standardized.clamp_min(0)
    return F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none")


class BackgroundPathAuxiliary(nn.Module):
    """Retain the parent objective and correct high background margin offsets."""

    def __init__(self, eta: float, base_alpha: float, weight: float):
        super().__init__()
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("background feedback weight must be finite and nonnegative")
        if not math.isfinite(eta) or eta <= 0:
            raise ValueError("eta must be finite and positive")
        self.eta, self.base_alpha, self.weight = eta, base_alpha, weight

    def forward(self, logits, log_e, lengths, labels, alpha=0.3,
                min_reject=1, normal_weight=1.0, stats=None,
                max_frac=1.0, neg_frac=0.0, selector="ebh_background_path",
                fixed_k=0, fixed_frac=0.0, soft_temperature=1.0,
                context_weight=None, loge_threshold=0.0):
        if selector not in BACKGROUND_SELECTORS:
            raise ValueError(f"unknown background selector: {selector}")
        base = pseudo_label_loss(
            logits, log_e, lengths, labels, self.base_alpha,
            min_reject, normal_weight, stats, max_frac, neg_frac,
            "ebh", fixed_k, fixed_frac, soft_temperature,
            context_weight=context_weight, loge_threshold=0.0)
        evidence = _to_bt(log_e)
        abnormal = labels.to(device=evidence.device).reshape(-1) > 0.5
        lens = torch.as_tensor(lengths, device=evidence.device).reshape(-1)
        feedback = base * 0
        if self.weight > 0 and bool(abnormal.any()):
            active, active_lengths = evidence[abnormal], lens[abnormal]
            positive = ebh_reject(active, active_lengths, self.base_alpha, min_reject, max_frac)
            targets = background_targets(active, active_lengths, positive,
                                         self.eta, alpha, selector, loge_threshold)
            feedback = (targets.weights * normal_gap_penalty(active, self.eta)).sum(1).mean()
            if stats is not None:
                for key, value in {
                    "path_active_videos": int(targets.support.any(1).sum()),
                    "path_mass_sum": float(targets.weights.sum()),
                    "path_abnormal_videos": int(abnormal.sum()),
                }.items():
                    stats[key] = stats.get(key, 0) + value
        if stats is not None:
            for key, value in {
                "path_steps": 1, "path_base_loss_sum": float(base.detach()),
                "path_background_loss_sum": float(feedback.detach()),
                "path_auxiliary_loss_sum": self.weight * float(feedback.detach()),
            }.items():
                stats[key] = stats.get(key, 0) + value
        return base + self.weight * feedback
