"""Retired dual-head sensitivity/stability experiment.

This module implements a tested experimental branch, but it did not improve
the retained UCF result and is not used by the registered checkpoints or test
path. It remains available only for reproducibility of historical runs. Its
sensitivity/stability motivation is a hypothesis, not an established finding.
"""
import torch
import torch.nn as nn


class DualHeadClassifier(nn.Module):
    """Two independent classifiers for sensitivity vs stability.

    Args:
        input_dim: feature dimension (512 for CLIP)
        fusion_weight: weight for sensitivity head in [0, 1], default 0.6
                      fused_logit = w * sens + (1-w) * stab
    """
    def __init__(self, input_dim=512, fusion_weight=0.6):
        super().__init__()
        self.classifier_sens = nn.Sequential(
            nn.Dropout(0.7),
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.7),
            nn.Linear(input_dim // 2, 1),
        )
        self.classifier_stab = nn.Sequential(
            nn.Dropout(0.7),
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.7),
            nn.Linear(input_dim // 2, 1),
        )

        # Fusion weight (learnable or fixed)
        self.fusion_weight = nn.Parameter(
            torch.tensor(fusion_weight), requires_grad=False
        )

    def forward(self, visual):
        """Forward pass.

        Args:
            visual: [B, T, D] visual features

        Returns:
            logits_sens: [B, T] sensitivity head logits
            logits_stab: [B, T] stability head logits
            logits_fused: [B, T] weighted fusion for inference
        """
        # Ensure visual is float32 to match classifier weights
        visual = visual.float() if visual.dtype != torch.float32 else visual
        logits_sens = self.classifier_sens(visual).squeeze(-1)
        logits_stab = self.classifier_stab(visual).squeeze(-1)

        w = self.fusion_weight.clamp(0, 1)
        logits_fused = w * logits_sens + (1 - w) * logits_stab

        return logits_sens, logits_stab, logits_fused

    def set_fusion_weight(self, weight):
        """Update fusion weight (for progressive training or grid search)."""
        self.fusion_weight.data.fill_(weight)


class DualHeadLoss(nn.Module):
    """Compute dual-head loss with different objectives.

    Sensitivity head: higher selector level (0.30-0.40)
    Stability head: lower selector level (0.10-0.15) + temporal smoothness
    """
    def __init__(
        self,
        alpha_sens=0.35,
        alpha_stab=0.15,
        ebh_weight_sens=1.0,
        ebh_weight_stab=0.5,
        smooth_weight=0.005,
        max_frac_sens=0.30,
        max_frac_stab=0.20,
        neg_frac=0.1,
    ):
        super().__init__()
        self.alpha_sens = alpha_sens
        self.alpha_stab = alpha_stab
        self.ebh_weight_sens = ebh_weight_sens
        self.ebh_weight_stab = ebh_weight_stab
        self.smooth_weight = smooth_weight
        self.max_frac_sens = max_frac_sens
        self.max_frac_stab = max_frac_stab
        self.neg_frac = neg_frac

    def forward(
        self,
        logits_sens,
        logits_stab,
        log_e_sens,
        log_e_stab,
        lengths,
        labels,
    ):
        """Compute dual-head loss.

        Args:
            logits_sens: [B, T] sensitivity head logits
            logits_stab: [B, T] stability head logits
            log_e_sens: [B, T] log e-values for sensitivity head
            log_e_stab: [B, T] log e-values for stability head
            lengths: [B] valid snippet counts
            labels: [B] video labels

        Returns:
            loss_total: scalar total loss
            stats: dict of component losses for logging
        """
        from .ebh import ebh_pseudo_loss
        from .regularizers import smoothness_loss

        # Sensitivity head: aggressive e-BH only
        stats_sens = {}
        loss_sens = ebh_pseudo_loss(
            logits_sens,
            log_e_sens,
            lengths,
            labels,
            alpha=self.alpha_sens,
            min_reject=1,
            normal_weight=1.0,
            stats=stats_sens,
            max_frac=self.max_frac_sens,
            neg_frac=self.neg_frac,
        )

        # Stability head: conservative e-BH + smoothness
        stats_stab = {}
        loss_stab = ebh_pseudo_loss(
            logits_stab,
            log_e_stab,
            lengths,
            labels,
            alpha=self.alpha_stab,
            min_reject=1,
            normal_weight=1.0,
            stats=stats_stab,
            max_frac=self.max_frac_stab,
            neg_frac=self.neg_frac,
        )

        loss_smooth = smoothness_loss(logits_stab, lengths)

        # Weighted combination
        loss_total = (
            self.ebh_weight_sens * loss_sens
            + self.ebh_weight_stab * (loss_stab + self.smooth_weight * loss_smooth)
        )

        stats = {
            "loss_sens": loss_sens.item(),
            "loss_stab": loss_stab.item(),
            "loss_smooth": loss_smooth.item(),
            "k_sens": stats_sens.get("k", 0),
            "k_stab": stats_stab.get("k", 0),
            "k_sens_anom": stats_sens.get("k", 0),  # same as k
            "k_stab_anom": stats_stab.get("k", 0),  # same as k
        }

        return loss_total, stats
