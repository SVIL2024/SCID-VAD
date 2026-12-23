"""Training identities and same-input selector measurements, without gradients."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .betting import length_mask
from .ebh import ebh_reject, evidence_threshold_mask


STANDARDIZED_CUTOFFS = (2.0, 3.0, 4.0, 5.0, 6.0)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _state_digest(value) -> str:
    digest = hashlib.sha256()

    def consume(item):
        digest.update(type(item).__name__.encode())
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                consume(key)
                consume(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                consume(child)
        else:
            digest.update(repr(item).encode())
        digest.update(b"\0")

    consume(value)
    return digest.hexdigest()


def write_training_identity(path: str, stage: str, model, optimizer,
                            scheduler) -> None:
    """Record comparable states without sampling or changing RNG state."""
    if not path:
        return
    target = Path(path)
    payload = json.loads(target.read_text()) if target.exists() else {}
    state = {key: tensor for key, tensor in model.state_dict().items()
             if not key.startswith("clipmodel.")}
    rng = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    payload[stage] = {
        "model_sha256": _state_digest(state),
        "optimizer_sha256": _state_digest(optimizer.state_dict()),
        "scheduler_sha256": _state_digest(scheduler.state_dict()),
        "rng_sha256": _state_digest(rng),
    }
    _write_json(target, payload)


@dataclass
class _Comparison:
    videos: int = 0
    same: int = 0
    jaccard_sum: float = 0.0
    ebh_postprocess_changed: int = 0
    threshold_postprocess_changed: int = 0

    def update(self, reference, candidate, raw_reference, raw_candidate):
        self.videos += reference.shape[0]
        self.same += int((reference == candidate).all(1).sum())
        intersection = (reference & candidate).sum(1).float()
        union = (reference | candidate).sum(1).float()
        jaccard = torch.where(union > 0, intersection / union.clamp_min(1),
                              torch.ones_like(union))
        self.jaccard_sum += float(jaccard.double().sum())
        self.ebh_postprocess_changed += int((reference != raw_reference).any(1).sum())
        self.threshold_postprocess_changed += int((candidate != raw_candidate).any(1).sum())

    def summary(self) -> dict:
        denominator = max(1, self.videos)
        return {
            "videos": self.videos,
            "identical_mask_rate": self.same / denominator,
            "mean_jaccard": self.jaccard_sum / denominator,
            "ebh_postprocess_change_rate": self.ebh_postprocess_changed / denominator,
            "threshold_postprocess_change_rate": self.threshold_postprocess_changed / denominator,
        }


@dataclass
class _Reference:
    steps: int = 0
    fallback_steps: int = 0
    mean_sum: float = 0.0
    sigma_sum: float = 0.0


class SelectionDiagnostics:
    """Accumulate selector agreement and actual minibatch reference statistics."""

    def __init__(self, directory: str, eta: float, min_reject: int,
                 max_frac: float):
        self.directory = Path(directory)
        self.eta = eta
        self.min_reject = min_reject
        self.max_frac = max_frac
        self.comparisons: dict[tuple[str, float], _Comparison] = {}
        self.references: dict[str, _Reference] = {}

    @torch.no_grad()
    def record(self, margins, log_e, lengths, labels, branch: str,
               alpha: float) -> None:
        margins = margins.detach().reshape(log_e.shape).float()
        evidence = log_e.detach()
        normal = labels.reshape(-1) <= 0.5
        reference = self.references.setdefault(branch, _Reference())
        reference.steps += 1
        if bool(normal.any()):
            values = margins[normal]
            valid = length_mask(lengths[normal], values.shape[1],
                                values.device, values.dtype)
            count = valid.sum().clamp_min(1)
            mean = (values * valid).sum() / count
            variance = ((values - mean).square() * valid).sum() / count
            sigma = torch.sqrt(variance.clamp_min(1e-4) + 1e-6)
            reference.mean_sum += float(mean)
            reference.sigma_sum += float(sigma)
        else:
            reference.fallback_steps += 1
            reference.sigma_sum += (1.0 + 1e-6) ** 0.5
        anomalous = ~normal
        if not bool(anomalous.any()):
            return
        evidence, lens = evidence[anomalous], lengths[anomalous]
        selected = ebh_reject(evidence, lens, alpha,
                              self.min_reject, self.max_frac)
        raw_selected = ebh_reject(evidence, lens, alpha, 0, 1.0)
        for c in STANDARDIZED_CUTOFFS:
            threshold = self.eta * c - 0.5 * self.eta ** 2
            candidate = evidence_threshold_mask(
                evidence, lens, threshold, self.min_reject, self.max_frac)
            raw_candidate = evidence_threshold_mask(evidence, lens, threshold, 0, 1.0)
            row = self.comparisons.setdefault((branch, c), _Comparison())
            row.update(selected, candidate, raw_selected, raw_candidate)

    def finish_epoch(self, epoch: int) -> None:
        comparisons = [
            {"branch": branch, "c": c,
             "log_e_threshold": self.eta * c - 0.5 * self.eta ** 2,
             **row.summary()}
            for (branch, c), row in sorted(self.comparisons.items())
        ]
        references = {
            branch: {
                "steps": row.steps,
                "fallback_steps": row.fallback_steps,
                "mean_of_batch_means": row.mean_sum / max(1, row.steps),
                "mean_of_batch_sigmas": row.sigma_sum / max(1, row.steps),
            }
            for branch, row in self.references.items()
        }
        _write_json(self.directory / f"epoch_{epoch:03d}.json", {
            "epoch": epoch, "comparisons": comparisons,
            "normal_reference": references,
            "empty_pair_jaccard": 1.0,
        })
        self.comparisons.clear()
        self.references.clear()
