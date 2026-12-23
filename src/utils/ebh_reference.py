"""Normal references held constant for differentiable evidence supervision."""
from __future__ import annotations

import torch

from .betting import BettingAggregator, DualBranchBetting, _to_bt, abnormal_margin


@torch.no_grad()
def detached_null_reference(
    aggregator: BettingAggregator, scores: torch.Tensor, lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate the batch reference without a gradient through its moments."""
    return aggregator.batch_null(scores, lengths)


def student_log_evidence(
    aggregator: BettingAggregator, scores: torch.Tensor,
    center: torch.Tensor | None, scale: torch.Tensor | None,
) -> torch.Tensor:
    """Differentiate student scores while keeping the evidence tilt constant."""
    standardized = aggregator.standardize(scores, center, scale)
    eta = aggregator.eta.detach()
    return (eta * standardized - 0.5 * eta * eta).clamp(
        -aggregator.exp_clamp, aggregator.exp_clamp)


class DetachedDualBranchBetting(DualBranchBetting):
    """Keep the evidence values and student gradients, fixing the reference."""

    def log_evidence(self, logits1, logits2, text_labels, lengths):
        normal = text_labels[:, 0] > 0.5
        binary = (1.0 - text_labels[:, 0]).detach()
        scores1 = _to_bt(logits1)
        scores2 = abnormal_margin(logits2)
        if bool(normal.any()):
            normal_lengths = lengths[normal]
            center1, scale1 = detached_null_reference(
                self.agg1, scores1[normal], normal_lengths)
            center2, scale2 = detached_null_reference(
                self.agg2, scores2[normal], normal_lengths)
        else:
            center1 = scale1 = center2 = scale2 = None
        return (student_log_evidence(self.agg1, scores1, center1, scale1),
                student_log_evidence(self.agg2, scores2, center2, scale2), binary)
