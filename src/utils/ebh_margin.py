"""Supervision of evidence margins along the complete e-BH selection path."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .betting import _to_bt, length_mask
from .ebh import bottom_frac_mask
from .ebh_path import path_targets


MARGIN_SELECTORS = frozenset({
    "ebh_margin_path", "evidence_margin_path", "ebh_margin_endpoint",
})


@dataclass(frozen=True)
class MarginTerms:
    losses: torch.Tensor
    support: torch.Tensor
    coefficient_mass: torch.Tensor
    log_e_gradient: torch.Tensor


def _integrated_logistic(start, end, log_c):
    """Integral of log(1 + c/a), with detached integration boundaries."""
    tiny = torch.finfo(log_c.dtype).tiny
    c = log_c.exp()
    log_start, log_end = start.clamp_min(tiny).log(), end.clamp_min(tiny).log()
    first = end * F.softplus(log_c - log_end) - start * F.softplus(log_c - log_start)
    second = c * (F.softplus(log_end - log_c) - F.softplus(log_start - log_c))
    return first + second


def margin_terms(log_e, lengths, alpha, selector="ebh_margin_path", threshold=0.0,
                 interval_chunk=0):
    """Integrate the positive logistic loss relative to each selection boundary.

    At level a and selected-set size k, the e-BH decision margin is
    log(E_t) - log(T/(a*k)). For the ordinary path it is
    log(E_t) - threshold - log(alpha/a). Selection sets and their entry levels
    are detached; gradients flow through the evidence inside the logistic loss.
    Empty sets contribute zero. Each level is normalized before integration.
    """
    if selector not in MARGIN_SELECTORS:
        raise ValueError(f"unknown margin selector: {selector}")
    evidence = _to_bt(log_e).float()
    lens = torch.as_tensor(lengths, device=evidence.device).reshape(-1)
    ordinary = selector == "evidence_margin_path"
    targets = path_targets(evidence, lens, alpha,
                           "evidence_path" if ordinary else "ebh_path", threshold)
    valid = length_mask(lens, evidence.shape[1], evidence.device, torch.bool)
    if selector == "ebh_margin_endpoint":
        support = (targets.log_entry <= math.log(alpha)) & valid
        count = support.sum(1, keepdim=True).clamp_min(1)
        boundary = (lens.clamp_min(1).float().log()[:, None]
                    - math.log(alpha) - count.float().log())
        weights = support.float() / count
        losses = (F.softplus(boundary - evidence) * weights).sum(1)
        gradient = (weights * torch.sigmoid(boundary - evidence)).detach()
        return MarginTerms(losses, support, weights.sum(1), gradient)

    order = evidence.detach().masked_fill(~valid, -torch.inf).argsort(
        dim=1, descending=True, stable=True)
    ordered = evidence.gather(1, order)
    entries = targets.log_entry.gather(1, order)
    levels = torch.exp((entries - math.log(alpha)).clamp_max(0)) * alpha
    end = torch.cat((levels[:, 1:], torch.full_like(levels[:, :1], alpha)), dim=1)
    width = end - levels
    rank = torch.arange(1, evidence.shape[1] + 1, device=evidence.device,
                        dtype=evidence.dtype)
    chunk = interval_chunk or evidence.shape[1]
    if chunk < 1:
        raise ValueError("interval_chunk must be nonnegative")
    losses = evidence.sum(1) * 0
    sorted_gradient = torch.zeros_like(evidence)
    for offset in range(0, evidence.shape[1], chunk):
        span = slice(offset, offset + chunk)
        if not bool((width[:, span] > 0).any()):
            continue
        # Axes are video, path interval (selected-set size), snippet rank.
        interval_rank = rank[span][None, :, None]
        eligible = ((rank[None, None, :] <= interval_rank)
                    & (interval_rank <= lens[:, None, None])
                    & (width[:, span, None] > 0))
        if ordinary:
            log_c = (math.log(alpha) + threshold - ordered[:, None, :]).expand_as(eligible)
        else:
            log_c = (lens.clamp_min(1).float().log()[:, None, None]
                     - interval_rank.log() - ordered[:, None, :])
        log_c = log_c.masked_fill(~eligible, 0)
        start, finish = levels[:, span, None], end[:, span, None]
        integrals = _integrated_logistic(start, finish, log_c).masked_fill(~eligible, 0)
        normalizer = alpha * interval_rank
        losses = losses + (integrals / normalizer).sum((1, 2))
        with torch.no_grad():
            c = log_c.exp()
            gradient = c * torch.log1p(width[:, span, None] / (start + c))
            sorted_gradient += (gradient.masked_fill(~eligible, 0) / normalizer).sum(1)
    gradient = torch.zeros_like(sorted_gradient).scatter(1, order, sorted_gradient)
    return MarginTerms(losses, targets.support, targets.weights.sum(1), gradient)


def margin_pseudo_loss(logits, log_e, lengths, labels, alpha=0.5,
                       min_reject=1, normal_weight=1.0, stats=None,
                       max_frac=1.0, neg_frac=0.0, selector="ebh_margin_path",
                       fixed_k=0, fixed_frac=0.0, soft_temperature=1.0,
                       context_weight=None, loge_threshold=0.0):
    """Criterion-margin positives with the retained normal and context losses."""
    scores = _to_bt(logits)
    evidence = _to_bt(log_e)
    lens = torch.as_tensor(lengths, device=scores.device).reshape(-1)
    valid = length_mask(lens, scores.shape[1], scores.device, torch.bool)
    abnormal = labels.to(device=scores.device).reshape(-1) > 0.5
    if abnormal.numel() != scores.shape[0]:
        raise ValueError("labels must contain one entry per video")
    if context_weight is None:
        context_weight = normal_weight
    loss = (scores * 0).sum()
    positive_loss = context_loss = normal_loss = loss
    if bool(abnormal.any()):
        terms = margin_terms(evidence[abnormal], lens[abnormal], alpha,
                             selector, loge_threshold)
        positive_loss = terms.losses.mean()
        loss = loss + positive_loss
        if neg_frac > 0 and context_weight > 0:
            context = bottom_frac_mask(evidence[abnormal], lens[abnormal], neg_frac,
                                       exclude=terms.support)
            context_loss = ((F.softplus(scores[abnormal]) * context).sum()
                            / context.sum().clamp_min(1))
            loss = loss + context_weight * context_loss
        if stats is not None:
            with torch.no_grad():
                stats["k"] = float(terms.support.sum(1).float().mean())
                increments = {
                    "selection_selected_total": float(terms.support.sum()),
                    "selection_video_total": int(abnormal.sum()),
                    "selection_fraction_total": float((terms.support.sum(1)
                                                        / lens[abnormal].clamp_min(1)).sum()),
                    "path_mass_sum": float(terms.coefficient_mass.sum()),
                    "path_active_videos": int((terms.coefficient_mass > 0).sum()),
                    "path_log_e_gradient_sum": float(terms.log_e_gradient.sum()),
                }
                for key, value in increments.items():
                    stats[key] = stats.get(key, 0) + value
    if normal_weight > 0 and bool((~abnormal).any()):
        normal_valid = valid[~abnormal]
        normal_loss = ((F.softplus(scores[~abnormal]) * normal_valid).sum()
                       / normal_valid.sum().clamp_min(1))
        loss = loss + normal_weight * normal_loss
    if stats is not None:
        stats["path_steps"] = stats.get("path_steps", 0) + 1
        for key, value in (("path_positive_loss_sum", positive_loss),
                           ("path_context_loss_sum", context_loss),
                           ("path_normal_loss_sum", normal_loss)):
            stats[key] = stats.get(key, 0.0) + float(value.detach())
    return loss
