"""Batch normal references evaluated under each video's own adapted text."""
from __future__ import annotations

import torch

from .betting import DualBranchBetting, abnormal_margin, length_mask
from .ebh_prompt_reference import AlignmentCapture, normal_prompt_moments, standardized_prompt_evidence


class PromptReferenceBetting(DualBranchBetting):
    """Keep the parent losses and replace only A-branch selection evidence."""

    def __init__(self, capture: AlignmentCapture, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture = capture

    def log_evidence(self, logits1, logits2, text_labels, lengths):
        first, original, labels = super().log_evidence(logits1, logits2, text_labels, lengths)
        evidence = self.prompt_evidence(logits2, text_labels, lengths, original)
        return first, evidence, labels

    def prompt_evidence(self, logits2, text_labels, lengths, original):
        """Detached same-text evidence, independently of which loss consumes it."""
        normal = text_labels[:, 0] > 0.5
        if not bool(normal.any()) or bool(normal.all()):
            return original.detach()
        with torch.no_grad():
            visual, text = self.capture.normalized(logits2)
            valid = length_mask(lengths, visual.shape[1], visual.device, torch.bool)
            gallery = visual[valid & normal[:, None]]
            margin = abnormal_margin(logits2)
            _, native_scale = self.agg2.batch_null(margin[normal], lengths[normal])
            eta = float(self.agg2.eta.detach())
            moments = normal_prompt_moments(gallery, text, eta / float(native_scale))
            evidence = standardized_prompt_evidence(margin.double(), moments.mean[:, None],
                                                      moments.variance[:, None], eta).float()
            evidence = evidence.masked_fill(~valid, 0)
        return evidence
