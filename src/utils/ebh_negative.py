"""e-BH path feedback on the known-normal videos in weak supervision."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .betting import _to_bt
from .ebh import pseudo_label_loss
from .ebh_path import path_targets


NORMAL_SELECTORS = {
    "ebh_normal_path": "ebh_path",
    "evidence_normal_path": "evidence_path",
    "ebh_normal_uniform": "ebh_path_uniform",
}


class NormalPathAuxiliary(nn.Module):
    """Add verified negative targets at the model's high-evidence normal clips."""

    def __init__(self, base_alpha: float, weight: float = 1.0):
        super().__init__()
        if weight < 0:
            raise ValueError("normal feedback weight must be nonnegative")
        self.base_alpha = base_alpha
        self.weight = weight

    def forward(self, logits, log_e, lengths, labels, alpha=0.3,
                min_reject=1, normal_weight=1.0, stats=None,
                max_frac=1.0, neg_frac=0.0, selector="ebh_normal_path",
                fixed_k=0, fixed_frac=0.0, soft_temperature=1.0,
                context_weight=None, loge_threshold=0.0):
        if selector not in NORMAL_SELECTORS:
            raise ValueError(f"unknown normal feedback selector: {selector}")
        base = pseudo_label_loss(
            logits, log_e, lengths, labels, self.base_alpha,
            min_reject, normal_weight, stats, max_frac, neg_frac,
            "ebh", fixed_k, fixed_frac, soft_temperature,
            context_weight=context_weight, loge_threshold=0.0)
        scores = _to_bt(logits)
        evidence = _to_bt(log_e)
        lens = torch.as_tensor(lengths, device=scores.device).reshape(-1)
        normal = labels.to(device=scores.device).reshape(-1) < 0.5
        feedback = scores.sum() * 0
        if bool(normal.any()) and self.weight > 0:
            targets = path_targets(evidence[normal], lens[normal], alpha,
                                   NORMAL_SELECTORS[selector], loge_threshold)
            feedback = (targets.weights * F.softplus(scores[normal])).sum(1).mean()
            if stats is not None:
                for key, value in {
                    "path_active_videos": int(targets.support.any(1).sum()),
                    "path_mass_sum": float(targets.weights.sum()),
                    "path_normal_videos": int(normal.sum()),
                }.items():
                    stats[key] = stats.get(key, 0) + value
        if stats is not None:
            for key, value in {
                "path_steps": 1, "path_base_loss_sum": float(base.detach()),
                "path_negative_loss_sum": float(feedback.detach()),
                "path_auxiliary_loss_sum": self.weight * float(feedback.detach()),
            }.items():
                stats[key] = stats.get(key, 0) + value
        return base + self.weight * feedback
