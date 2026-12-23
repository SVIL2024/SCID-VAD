"""Measuring the *statistical contract* of the e-BH snippet selector.

The mathematical e-BH procedure takes a nominal false-discovery level
``alpha`` and, for valid e-values, bounds the expected false-discovery
proportion under its theorem's conditions (Wang & Ramdas, JRSS-B 2022). The
learned evidence in this repository does not satisfy that validity condition.

This module measures the resulting empirical FDP/FDR on saved predictions and
contrasts it with top-k MIL. It is a diagnostic of a failed contract, not an
implementation claim that the contract holds.

Nothing here touches the AUC/AP evaluation path; it is a separate read-only
analysis over saved predictions.
"""

import torch

__all__ = ["false_discovery_proportion", "empirical_fdr", "topk_mask"]


def _valid_mask(lengths: torch.Tensor, T: int, device) -> torch.Tensor:
    idx = torch.arange(T, device=device).unsqueeze(0)
    return idx < lengths.to(device).unsqueeze(1)


def false_discovery_proportion(selected: torch.Tensor,
                               gt: torch.Tensor,
                               lengths: torch.Tensor) -> torch.Tensor:
    """Per-video ``|R ∩ normal| / |R|`` over the valid snippets.

    ``selected`` ``[B, T]`` bool, ``gt`` ``[B, T]`` in {0, 1} (1 = anomalous),
    ``lengths`` ``[B]``.  Videos with an empty rejection set score 0, which is
    the usual FDR convention (there is nothing to be wrong about).
    """
    B, T = selected.shape
    valid = _valid_mask(lengths, T, selected.device)

    sel = selected.bool() & valid
    truth = gt.to(selected.device) > 0.5

    n_rej = sel.sum(1).float()
    n_false = (sel & ~truth).sum(1).float()
    return torch.where(n_rej > 0, n_false / n_rej.clamp_min(1.0),
                       torch.zeros_like(n_rej))


def empirical_fdr(selected: torch.Tensor,
                  gt: torch.Tensor,
                  lengths: torch.Tensor) -> float:
    """Mean FDP across videos -- the Monte-Carlo estimate of the FDR."""
    return float(false_discovery_proportion(selected, gt, lengths).mean())


def topk_mask(scores: torch.Tensor, lengths: torch.Tensor, k: int) -> torch.Tensor:
    """The baseline selector: the k highest-scoring valid snippets per video.

    This is what `CLAS2` uses (with ``k = floor(T/16) + 1``).  It is included
    here only as the thing e-BH is being compared against: it always returns
    exactly k snippets, whatever the evidence, and its false-discovery
    proportion is an *outcome*, never a *request*.
    """
    B, T = scores.shape
    valid = _valid_mask(lengths, T, scores.device)
    masked = scores.masked_fill(~valid, float("-inf"))

    out = torch.zeros_like(scores, dtype=torch.bool)
    order = masked.argsort(dim=1, descending=True)
    kk = torch.clamp(lengths.to(scores.device), max=k)
    for i in range(B):
        out[i, order[i, : int(kk[i])]] = True
    return out
