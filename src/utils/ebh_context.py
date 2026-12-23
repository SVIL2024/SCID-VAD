"""Video-centered evidence calibrated by normal within-video variation."""
from __future__ import annotations

import torch

from .betting import BettingAggregator, DualBranchBetting, _to_bt, abnormal_margin, length_mask
from .ebh_reference import detached_null_reference, student_log_evidence


def video_residuals(scores: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Remove each video's additive score offset, retaining centering gradients."""
    values = _to_bt(scores)
    lens = torch.as_tensor(lengths, device=values.device).reshape(-1)
    if (values.ndim != 2 or lens.numel() != values.shape[0]
            or bool(((lens < 0) | (lens > values.shape[1])).any())):
        raise ValueError("video lengths must match the score tensor")
    valid = length_mask(lens, values.shape[1], values.device, torch.bool)
    center = (values * valid).sum(1, keepdim=True) / lens.clamp_min(1)[:, None]
    return (values - center).masked_fill(~valid, 0)


def centered_log_evidence(
    aggregator: BettingAggregator, scores: torch.Tensor, lengths: torch.Tensor,
    normal: torch.Tensor,
) -> torch.Tensor:
    """Score video residuals against the retained normal residual reference."""
    residuals = video_residuals(scores, lengths)
    if bool(normal.any()):
        normal_lengths = lengths[normal]
        aggregator.update_null(residuals[normal], normal_lengths)
        center, scale = detached_null_reference(aggregator, residuals[normal], normal_lengths)
    else:
        center = scale = None
    return student_log_evidence(aggregator, residuals, center, scale)


class ContextDualBranchBetting(DualBranchBetting):
    """Use normal residual variation for the existing two evidence branches."""

    def log_evidence(self, logits1, logits2, text_labels, lengths):
        normal = text_labels[:, 0] > 0.5
        binary = (1.0 - text_labels[:, 0]).detach()
        return (centered_log_evidence(self.agg1, logits1, lengths, normal),
                centered_log_evidence(self.agg2, abnormal_margin(logits2), lengths, normal), binary)
