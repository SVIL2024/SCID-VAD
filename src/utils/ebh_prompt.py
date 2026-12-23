"""Construct visual prompt context from evidence-selected video snippets."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .ebh import ebh_reject, evidence_threshold_mask


@dataclass(frozen=True)
class ContextEvidence:
    mean: float
    variance: float
    eta: float
    alpha: float

    def __post_init__(self):
        if (not all(math.isfinite(value) for value in
                    (self.mean, self.variance, self.eta, self.alpha))
                or self.variance < 0 or self.eta <= 0 or not 0 < self.alpha <= 1):
            raise ValueError("finite normal moments, positive eta and alpha in (0, 1] are required")

    def log_values(self, scores: torch.Tensor) -> torch.Tensor:
        sigma = math.sqrt(max(self.variance, 1e-4) + 1e-6)
        return (self.eta * (scores.detach().float() - self.mean) / sigma
                - self.eta ** 2 / 2).clamp(-30, 30)


def video_context_supports(c_logits: torch.Tensor, length: int,
                           evidence: ContextEvidence) -> dict[str, torch.Tensor]:
    """Select on a complete video, then reshape supports into its padded windows."""
    if (c_logits.ndim != 2 or length != int(length)
            or not 0 < length <= c_logits.numel()):
        raise ValueError("windowed C logits and a positive original video length are required")
    scores = c_logits.detach().float().reshape(-1)[:int(length)]
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("valid C logits must be finite")
    log_e = torch.zeros_like(c_logits, dtype=torch.float32).reshape(-1)
    log_e[:int(length)] = evidence.log_values(scores)
    return context_supports_from_evidence(log_e.reshape_as(c_logits), length, evidence)


def context_supports_from_evidence(log_e: torch.Tensor, length: int,
                                  evidence: ContextEvidence) -> dict[str, torch.Tensor]:
    """Apply the same video-wide e-BH and ordinary grid to any declared evidence."""
    shape = log_e.shape
    if log_e.ndim != 2 or length != int(length) or not 0 < length <= log_e.numel():
        raise ValueError("windowed evidence and a positive original video length are required")
    scores = log_e.detach().float().reshape(-1)[:int(length)]
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("valid evidence must be finite")
    log_e = scores.unsqueeze(0)
    lengths = torch.tensor([length], device=scores.device)
    selected = {"all_valid": torch.ones_like(log_e, dtype=torch.bool),
                "ebh": ebh_reject(log_e, lengths, evidence.alpha, 0, 1.0)}
    for cutoff in (2, 3, 4, 5, 6):
        threshold = evidence.eta * cutoff - evidence.eta ** 2 / 2
        selected[f"ordinary_c{cutoff}"] = evidence_threshold_mask(
            log_e, lengths, threshold, 0, 1.0)
    result = {}
    for name, support in selected.items():
        padded = torch.zeros(shape.numel(), dtype=torch.bool, device=scores.device)
        padded[:int(length)] = support.reshape(-1)
        result[name] = padded.reshape(shape)
    return result


def selected_visual_context(features: torch.Tensor, selected: torch.Tensor,
                            original: torch.Tensor,
                            weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Use a selected feature direction, with optional original signed weights."""
    if (features.ndim != 3 or selected.shape != features.shape[:2]
            or selected.dtype != torch.bool
            or original.shape != (features.shape[0], 1, features.shape[2])):
        raise ValueError("features [windows, time, dim], boolean support and context [windows, 1, dim] are required")
    values = torch.where(selected[..., None], features, torch.zeros_like(features))
    if weights is not None:
        if weights.shape != selected.shape:
            raise ValueError("context weights must have the same window and time axes")
        valid_weights = torch.where(selected, weights.to(features), torch.zeros_like(selected, dtype=features.dtype))
        if not bool(torch.isfinite(valid_weights).all()):
            raise ValueError("selected context weights must be finite")
    if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(original).all()):
        raise ValueError("selected features and original context must be finite")
    total = values.sum(1, keepdim=True) if weights is None else valid_weights.unsqueeze(1) @ values
    norm = total.norm(dim=-1, keepdim=True)
    active = selected.any(1) & (norm[:, 0, 0] > 1e-12)
    direction = total / norm.clamp_min(1e-12)
    return torch.where(active[:, None, None], direction, original), active
