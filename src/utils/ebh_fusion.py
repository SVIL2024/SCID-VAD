"""Use the existing two scoring branches to construct geometric evidence."""
from __future__ import annotations

import torch

from .betting import DualBranchBetting, length_mask


def geometric_log_evidence(classification: torch.Tensor, alignment: torch.Tensor,
                           lengths: torch.Tensor) -> torch.Tensor:
    """Detach both references and combine only valid per-snippet evidence."""
    if classification.ndim != 2 or classification.shape != alignment.shape:
        raise ValueError("branch evidence must have matching [batch, time] shapes")
    lens = torch.as_tensor(lengths, device=classification.device).reshape(-1)
    if (lens.shape != (len(classification),) or bool((lens <= 0).any())
            or bool((lens > classification.shape[1]).any())
            or bool((lens != lens.floor()).any())):
        raise ValueError("one positive valid length per video is required")
    valid = length_mask(lens, classification.shape[1], classification.device, torch.bool)
    first = classification.detach().float().masked_fill(~valid, 0)
    second = alignment.detach().float().masked_fill(~valid, 0)
    if not bool(torch.isfinite(first).all()) or not bool(torch.isfinite(second).all()):
        raise ValueError("valid branch evidence must be finite")
    return first / 2 + second / 2


class GeometricEvidenceBetting(DualBranchBetting):
    """Preserve both normal estimators and expose one shared detached evidence."""

    def log_evidence(self, logits1, logits2, text_labels, lengths):
        first, second, labels = super().log_evidence(logits1, logits2, text_labels, lengths)
        fused = geometric_log_evidence(first, second, lengths)
        return fused, fused, labels
