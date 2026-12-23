"""Exact e-BH selection-path supervision and matched training controls."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .betting import _to_bt, length_mask
from .ebh import bottom_frac_mask


PATH_SELECTORS = frozenset({"ebh_path", "evidence_path", "ebh_path_uniform"})


@dataclass(frozen=True)
class PathTargets:
    weights: torch.Tensor
    support: torch.Tensor
    log_entry: torch.Tensor


@torch.no_grad()
def path_targets(log_e: torch.Tensor, lengths: torch.Tensor, alpha: float,
                 selector: str = "ebh_path", threshold: float = 0.0) -> PathTargets:
    """Integrate normalized selection losses exactly, including tied evidence.

    For each sorted entry level z_r = min(a*_r / alpha, 1), interval
    (z_r, z_{r+1}) contributes (z_{r+1} - z_r) / r to every admitted item.
    Suffix sums collect these contributions. Padding has z=1 and contributes
    no interval. The returned coefficients already include normalization.
    """
    if selector not in PATH_SELECTORS:
        raise ValueError(f"unknown path selector: {selector}")
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1]")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    evidence = _to_bt(log_e).detach().float()
    if evidence.ndim != 2 or evidence.shape[1] == 0:
        raise ValueError("evidence must have shape [batch, positive width]")
    lens = torch.as_tensor(lengths, device=evidence.device).reshape(-1)
    if lens.numel() != evidence.shape[0]:
        raise ValueError("lengths must contain one entry per video")
    if bool(((lens < 0) | (lens > evidence.shape[1])).any()):
        raise ValueError("lengths must lie within the evidence width")
    valid = length_mask(lens, evidence.shape[1], evidence.device, torch.bool)
    ordered, order = torch.sort(evidence.masked_fill(~valid, -torch.inf),
                                dim=1, descending=True, stable=True)
    rank = torch.arange(1, evidence.shape[1] + 1, device=evidence.device,
                        dtype=evidence.dtype)[None]
    ordered_valid = rank <= lens[:, None]
    if selector == "evidence_path":
        entry = math.log(alpha) + threshold - ordered
    else:
        candidate = torch.log(lens.clamp_min(1).to(evidence.dtype))[:, None] - rank.log() - ordered
        candidate = candidate.masked_fill(~ordered_valid, torch.inf)
        entry = torch.cummin(candidate.flip(1), dim=1).values.flip(1)
    entry = entry.masked_fill(~ordered_valid, torch.inf)
    relative = torch.exp((entry - math.log(alpha)).clamp_max(0))
    next_level = torch.cat((relative[:, 1:], torch.ones_like(relative[:, :1])), dim=1)
    increments = (next_level - relative).clamp_min(0) / rank
    ordered_weights = torch.cumsum(increments.flip(1), dim=1).flip(1)
    weights = torch.zeros_like(ordered_weights).scatter(1, order, ordered_weights)
    weights = weights.masked_fill(~valid, 0)
    support = weights > 0
    if selector == "ebh_path_uniform":
        mass = weights.sum(1, keepdim=True)
        weights = support.to(weights.dtype) * mass / support.sum(1, keepdim=True).clamp_min(1)
    log_entry = torch.full_like(entry, torch.inf).scatter(1, order, entry)
    return PathTargets(weights, support, log_entry)


def path_pseudo_loss(logits, log_e, lengths, labels, alpha: float = 0.5,
                     min_reject: int = 1, normal_weight: float = 1.0, stats=None,
                     max_frac: float = 1.0, neg_frac: float = 0.0,
                     selector: str = "ebh_path", fixed_k: int = 0,
                     fixed_frac: float = 0.0, soft_temperature: float = 1.0,
                     context_weight: float | None = None,
                     loge_threshold: float = 0.0):
    """Video-averaged path loss with the detector's shared negative losses.

    The legacy selector arguments are accepted for the frozen trainer's call
    signature. Positive path targets use only evidence, alpha, and (for the
    evidence control) the common threshold. No post-selection transformation
    or further normalization is applied to the path coefficients.
    """
    if selector not in PATH_SELECTORS:
        raise ValueError(f"unknown path selector: {selector}")
    scores = _to_bt(logits)
    lens = torch.as_tensor(lengths, device=scores.device).reshape(-1)
    valid = length_mask(lens, scores.shape[1], scores.device, torch.bool)
    abnormal = labels.to(device=scores.device).reshape(-1) > 0.5
    if abnormal.numel() != scores.shape[0]:
        raise ValueError("labels must contain one entry per video")
    if context_weight is None:
        context_weight = normal_weight
    loss = (scores * 0).sum()
    positive_loss = loss
    context_loss = loss
    normal_loss = loss
    if bool(abnormal.any()):
        active_scores = scores[abnormal]
        evidence = _to_bt(log_e)[abnormal]
        targets = path_targets(evidence, lens[abnormal], alpha, selector, loge_threshold)
        positive_loss = (F.softplus(-active_scores) * targets.weights).sum(1).mean()
        loss = loss + positive_loss
        if neg_frac > 0 and context_weight > 0:
            context = bottom_frac_mask(evidence, lens[abnormal], neg_frac,
                                       exclude=targets.support)
            context_loss = (F.softplus(active_scores) * context).sum() / context.sum().clamp_min(1)
            loss = loss + context_weight * context_loss
        if stats is not None:
            with torch.no_grad():
                masses = targets.weights.sum(1)
                stats["k"] = float(targets.support.sum(1).float().mean())
                stats["selection_selected_total"] = stats.get("selection_selected_total", 0.0) + float(targets.support.sum())
                stats["selection_video_total"] = stats.get("selection_video_total", 0) + int(abnormal.sum())
                stats["selection_fraction_total"] = stats.get("selection_fraction_total", 0.0) + float(
                    (targets.support.sum(1) / lens[abnormal].clamp_min(1)).sum())
                stats["path_mass_sum"] = stats.get("path_mass_sum", 0.0) + float(masses.sum())
                stats["path_active_videos"] = stats.get("path_active_videos", 0) + int((masses > 0).sum())
                stats["path_positive_gradient_sum"] = stats.get("path_positive_gradient_sum", 0.0) + float(
                    (targets.weights * torch.sigmoid(-active_scores)).sum())
    if normal_weight > 0 and bool((~abnormal).any()):
        normal_valid = valid[~abnormal]
        normal_loss = (F.softplus(scores[~abnormal]) * normal_valid).sum() / normal_valid.sum().clamp_min(1)
        loss = loss + normal_weight * normal_loss
    if stats is not None:
        stats["path_steps"] = stats.get("path_steps", 0) + 1
        for key, value in (("path_positive_loss_sum", positive_loss),
                           ("path_context_loss_sum", context_loss),
                           ("path_normal_loss_sum", normal_loss)):
            stats[key] = stats.get(key, 0.0) + float(value.detach())
    return loss
