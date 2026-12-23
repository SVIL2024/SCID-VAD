"""Learn video categories from a common evidence-selected snippet set."""
from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .betting import length_mask
from .ebh import ebh_reject, evidence_threshold_mask, pseudo_label_loss


CLASS_SELECTORS = frozenset({"ebh_class_pool", "evidence_class_pool"})
NORMAL_CLASS_SELECTORS = frozenset({"ebh_normal_class", "evidence_normal_class"})
ALL_CLASS_SELECTORS = CLASS_SELECTORS | NORMAL_CLASS_SELECTORS


def shared_class_loss(logits: torch.Tensor, labels: torch.Tensor,
                      lengths: torch.Tensor, log_e: torch.Tensor, alpha: float,
                      selector: str, legacy_loss: Callable, device,
                      min_reject: int = 1, max_frac: float = 1.0,
                      threshold: float = 0.0, stats: dict | None = None) -> torch.Tensor:
    """Replace abnormal-video class pooling, retaining normal-video supervision.

    Each class is averaged over the same selected snippets before video-label
    cross entropy. Selection is detached. Normal videos retain the supplied
    trainer loss, and the full loss retains its original per-video averaging.
    Empty selected sets contribute zero while remaining in the batch average.
    Normal-class selectors change only the normal-category aggregate and keep
    the supplied pooling for every abnormal category.
    """
    if selector not in ALL_CLASS_SELECTORS:
        raise ValueError(f"unknown class pooling selector: {selector}")
    if (logits.ndim != 3 or labels.shape != (logits.shape[0], logits.shape[2])
            or log_e.shape != logits.shape[:2] or logits.shape[2] < 2):
        raise ValueError("class logits, evidence and video labels must have compatible shapes")
    labels = labels.to(device=logits.device, dtype=logits.dtype)
    lens = torch.as_tensor(lengths, device=logits.device).reshape(-1)
    if (lens.shape != (len(logits),) or bool((lens <= 0).any())
            or bool((lens > logits.shape[1]).any())
            or bool((lens != lens.floor()).any()) or bool((labels.sum(1) <= 0).any())):
        raise ValueError("positive video lengths and nonempty category labels are required")
    abnormal = labels[:, 0] < 0.5
    if not bool(abnormal.any()):
        return legacy_loss(logits, labels, lens, device)
    if selector.startswith("ebh_"):
        selected = ebh_reject(log_e[abnormal], lens[abnormal], alpha, min_reject, max_frac)
    else:
        selected = evidence_threshold_mask(log_e[abnormal], lens[abnormal], threshold,
                                            min_reject, max_frac)
    counts = selected.sum(1)
    values = logits[abnormal].masked_fill(~selected[..., None], 0)
    pooled = values.sum(1) / counts.clamp_min(1)[:, None]
    if selector in NORMAL_CLASS_SELECTORS:
        # Constant normal-channel inputs make the retained pooling return the
        # selected normal mean; all abnormal-category inputs stay intact.
        normal_channel = pooled[:, 0, None, None].expand(-1, logits.shape[1], -1)
        comparison = torch.cat((normal_channel, logits[abnormal, :, 1:]), dim=-1)
        active = counts > 0
        abnormal_total = pooled.sum() * 0
        if bool(active.any()):
            abnormal_total = active.sum() * legacy_loss(
                comparison[active], labels[abnormal][active], lens[abnormal][active], device)
    else:
        target = labels[abnormal] / labels[abnormal].sum(1, keepdim=True)
        per_video = -(target * F.log_softmax(pooled, dim=1)).sum(1)
        abnormal_total = (per_video * (counts > 0)).sum()
    total = abnormal_total
    if bool((~abnormal).any()):
        total = total + (~abnormal).sum() * legacy_loss(
            logits[~abnormal], labels[~abnormal], lens[~abnormal], device)
    if stats is not None:
        valid = length_mask(lens[abnormal], logits.shape[1], logits.device, torch.bool)
        for key, value in {
            "class_steps": 1,
            "class_abnormal_videos": int(abnormal.sum()),
            "class_active_videos": int((counts > 0).sum()),
            "class_selected_snippets": int(counts.sum()),
            "class_valid_snippets": int(valid.sum()),
            "class_abnormal_loss_sum": float(abnormal_total.detach()),
        }.items():
            stats[key] = stats.get(key, 0) + value
    return total / len(logits)


def class_pool_pseudo_loss(logits, log_e, lengths, labels, alpha=0.5,
                          min_reject=1, normal_weight=1.0, stats=None,
                          max_frac=1.0, neg_frac=0.0, selector="ebh_class_pool",
                          fixed_k=0, fixed_frac=0.0, soft_temperature=1.0,
                          context_weight=None, loge_threshold=0.0):
    """Keep the parent's binary e-BH objective in every class-pooling comparison."""
    if selector not in ALL_CLASS_SELECTORS:
        raise ValueError(f"unknown class pooling selector: {selector}")
    loss = pseudo_label_loss(
        logits, log_e, lengths, labels, alpha, min_reject, normal_weight, stats,
        max_frac, neg_frac, "ebh", fixed_k, fixed_frac, soft_temperature,
        context_weight=context_weight, loge_threshold=0.0)
    if stats is not None:
        stats["path_steps"] = stats.get("path_steps", 0) + 1
        stats["path_base_loss_sum"] = stats.get("path_base_loss_sum", 0) + float(loss.detach())
    return loss
