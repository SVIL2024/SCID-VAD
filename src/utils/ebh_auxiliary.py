"""Context evidence as an auxiliary objective to the retained e-BH supervision."""
from __future__ import annotations

import torch
from torch import nn

from .betting import BettingAggregator, _to_bt
from .ebh import pseudo_label_loss
from .ebh_context import centered_log_evidence
from .ebh_margin import margin_terms


AUXILIARY_SELECTORS = {
    "ebh_context_aux": "ebh_margin_path",
    "evidence_context_aux": "evidence_margin_path",
    "ebh_context_endpoint_aux": "ebh_margin_endpoint",
}


class ContextPathAuxiliary(nn.Module):
    """Retain the base target loss and add relative evidence supervision."""

    def __init__(self, eta: float, base_alpha: float, weight: float = 0.1):
        super().__init__()
        if weight < 0:
            raise ValueError("auxiliary weight must be nonnegative")
        self.base_alpha = base_alpha
        self.weight = weight
        self.reference = BettingAggregator(init_eta=eta, learn_eta=False,
                                            learn_lambda=False, learn_scale=False)

    def forward(self, logits, log_e, lengths, labels, alpha=0.3,
                min_reject=1, normal_weight=1.0, stats=None,
                max_frac=1.0, neg_frac=0.0, selector="ebh_context_aux",
                fixed_k=0, fixed_frac=0.0, soft_temperature=1.0,
                context_weight=None, loge_threshold=0.0):
        if selector not in AUXILIARY_SELECTORS:
            raise ValueError(f"unknown auxiliary selector: {selector}")
        base = pseudo_label_loss(
            logits, log_e, lengths, labels, self.base_alpha,
            min_reject, normal_weight, stats, max_frac, neg_frac,
            "ebh", fixed_k, fixed_frac, soft_temperature,
            context_weight=context_weight, loge_threshold=0.0)
        scores = _to_bt(logits)
        lens = torch.as_tensor(lengths, device=scores.device).reshape(-1)
        abnormal = labels.to(device=scores.device).reshape(-1) > 0.5
        additional = scores.sum() * 0
        if self.weight > 0:
            self.reference.to(scores.device)
            context_e = centered_log_evidence(self.reference, scores, lens, ~abnormal)
        if bool(abnormal.any()) and self.weight > 0:
            terms = margin_terms(context_e[abnormal], lens[abnormal], alpha,
                                 AUXILIARY_SELECTORS[selector], loge_threshold)
            additional = terms.losses.mean()
            if stats is not None:
                for key, value in {
                    "path_active_videos": int((terms.coefficient_mass > 0).sum()),
                    "path_mass_sum": float(terms.coefficient_mass.sum()),
                    "path_log_e_gradient_sum": float(terms.log_e_gradient.sum()),
                }.items():
                    stats[key] = stats.get(key, 0) + value
        if stats is not None:
            for key, value in {
                "path_steps": 1, "path_base_loss_sum": float(base.detach()),
                "path_positive_loss_sum": float(additional.detach()),
                "path_auxiliary_loss_sum": self.weight * float(additional.detach()),
            }.items():
                stats[key] = stats.get(key, 0) + value
        return base + self.weight * additional
