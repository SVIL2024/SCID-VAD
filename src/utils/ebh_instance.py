"""Add instance category supervision selected with same-text normal evidence."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .betting import DualBranchBetting, length_mask
from .ebh import ebh_reject, evidence_threshold_mask, pseudo_label_loss
from .ebh_prompt_betting import PromptReferenceBetting


INSTANCE_SELECTORS = frozenset({'ebh_instance_class', 'evidence_instance_class'})


class InstanceCategoryBetting(PromptReferenceBetting):
    """Keep native evidence for existing losses; expose separate class evidence."""

    def log_evidence(self, logits1, logits2, text_labels, lengths):
        first, original, labels = DualBranchBetting.log_evidence(self, logits1, logits2, text_labels, lengths)
        self.instance_evidence = self.prompt_evidence(logits2, text_labels, lengths, original)
        return first, original, labels


def instance_category_loss(logits: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor,
                           log_e: torch.Tensor, alpha: float, selector: str,
                           threshold: float = 0., stats: dict | None = None) -> torch.Tensor:
    """Mean category CE within raw support, averaged over the original full batch."""
    if selector not in INSTANCE_SELECTORS:
        raise ValueError(f'unknown instance-category selector: {selector}')
    if (logits.ndim != 3 or logits.shape[2] < 2 or labels.shape != (len(logits), logits.shape[2])
            or log_e.shape != logits.shape[:2]):
        raise ValueError('class logits, video labels and evidence must align')
    labels = labels.to(device=logits.device, dtype=logits.dtype)
    lengths = torch.as_tensor(lengths, device=logits.device).reshape(-1)
    if (lengths.shape != (len(logits),) or bool((lengths <= 0).any())
            or bool((lengths > logits.shape[1]).any()) or bool((lengths != lengths.floor()).any())
            or not bool(torch.isfinite(labels).all()) or bool((labels < 0).any())
            or bool((labels.sum(1) <= 0).any())):
        raise ValueError('valid video lengths and nonempty nonnegative labels are required')
    abnormal = labels[:, 0] < 0.5
    valid = length_mask(lengths, logits.shape[1], logits.device, torch.bool)
    selected = torch.zeros_like(valid)
    if bool(abnormal.any()):
        evidence = log_e.detach().masked_fill(~valid, 0)
        if selector == 'ebh_instance_class':
            chosen = ebh_reject(evidence[abnormal], lengths[abnormal], alpha, 0, 1.)
        else:
            chosen = evidence_threshold_mask(evidence[abnormal], lengths[abnormal], threshold, 0, 1.)
        selected[abnormal] = chosen
    counts = selected.sum(1)
    safe = logits.masked_fill(~selected[..., None], 0)
    targets = (labels / labels.sum(1, keepdim=True)).detach()
    per_snippet = -(F.log_softmax(safe, dim=-1) * targets[:, None]).sum(-1)
    per_video = (per_snippet * selected).sum(1) / counts.clamp_min(1)
    if stats is not None:
        for key, value in {
            'class_instance_steps': 1,
            'class_instance_abnormal_videos': int(abnormal.sum()),
            'class_instance_active_videos': int((counts > 0).sum()),
            'class_instance_selected_snippets': int(counts.sum()),
            'class_instance_loss_sum': float(per_video.detach().sum()),
        }.items():
            stats[key] = stats.get(key, 0) + value
    return per_video.mean()


def instance_pseudo_loss(logits, log_e, lengths, labels, alpha=0.5,
                        min_reject=1, normal_weight=1., stats=None,
                        max_frac=1., neg_frac=0., selector='ebh_instance_class',
                        fixed_k=0, fixed_frac=0., soft_temperature=1.,
                        context_weight=None, loge_threshold=0.):
    """Preserve the complete native e-BH binary loss for every class comparison."""
    if selector not in INSTANCE_SELECTORS:
        raise ValueError(f'unknown instance-category selector: {selector}')
    loss = pseudo_label_loss(logits, log_e, lengths, labels, alpha, min_reject,
                             normal_weight, stats, max_frac, neg_frac, 'ebh',
                             fixed_k, fixed_frac, soft_temperature,
                             context_weight=context_weight, loge_threshold=0.)
    if stats is not None:
        stats['path_steps'] = stats.get('path_steps', 0) + 1
        stats['path_base_loss_sum'] = stats.get('path_base_loss_sum', 0) + float(loss.detach())
    return loss
