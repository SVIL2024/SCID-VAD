"""Normal visual features scored under the current window's adapted text."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class WindowLayout:
    video: np.ndarray
    start: np.ndarray
    length: np.ndarray


def window_layout(lengths: np.ndarray, width: int) -> WindowLayout:
    """Map real windows to flattened snippets, excluding extra evaluator padding."""
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not len(lengths) or not np.isfinite(lengths).all()
            or np.any(lengths <= 0) or np.any(lengths != lengths.astype(np.int64))
            or not isinstance(width, int) or width < 1):
        raise ValueError("positive integer video lengths and a window width are required")
    videos, starts, valid = [], [], []
    offset = 0
    for video, length in enumerate(lengths.astype(np.int64)):
        for local in range(0, int(length), width):
            videos.append(video)
            starts.append(offset + local)
            valid.append(min(width, int(length) - local))
        offset += int(length)
    return WindowLayout(*(np.asarray(values, dtype=np.int64) for values in (videos, starts, valid)))


class AlignmentCapture:
    """Observe normalized features and text; require exact original A-logit replay."""

    def __init__(self, model):
        self.features = self.text = None
        self.handles = (model.linear.register_forward_hook(self._visual),
                        model.mlp1.register_forward_hook(self._text))

    def _visual(self, module, inputs, output):
        self.features = output

    def _text(self, module, inputs, output):
        self.text = inputs[0] + output

    @torch.no_grad()
    def normalized(self, expected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.features is None or self.text is None:
            raise ValueError("a complete model forward is required before alignment capture")
        visual = self.features / self.features.norm(dim=-1, keepdim=True)
        text = self.text / self.text.norm(dim=-1, keepdim=True)
        replay = visual @ text.permute(0, 2, 1).type(visual.dtype) / 0.07
        if not torch.equal(replay, expected):
            raise ValueError("captured unit features and text do not exactly reproduce A logits")
        return visual, text

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.features = self.text = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass(frozen=True)
class PromptMoments:
    mean: torch.Tensor
    variance: torch.Tensor
    log_moment: torch.Tensor
    normal_count: int
    beta: float


@torch.no_grad()
def normal_prompt_moments(
    gallery: torch.Tensor,
    text: torch.Tensor,
    beta: float,
    *,
    feature_chunk: int = 65536,
    prompt_chunk: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> PromptMoments:
    """Population moments and log mean exponential, using every gallery row.

    Inputs are unit visual features [N, D] and unit text [W, C, D]. Dot
    products retain their input precision; all reductions accumulate in fp64.
    Chunk sizes affect memory use only, never the reference population.
    """
    if (gallery.ndim != 2 or text.ndim != 3 or not len(gallery) or not len(text)
            or text.shape[1] < 2 or gallery.shape[1] != text.shape[2]
            or gallery.dtype not in (torch.float32, torch.float64)
            or gallery.dtype != text.dtype or gallery.device != text.device
            or not math.isfinite(beta) or beta <= 0
            or feature_chunk < 1 or prompt_chunk < 1):
        raise ValueError("aligned floating-point features, text, and positive scales are required")
    for values in (text.reshape(-1, text.shape[-1]), gallery):
        for block in values.split(feature_chunk):
            if (not bool(torch.isfinite(block).all())
                    or not bool(torch.allclose(block.norm(dim=-1),
                                               torch.ones(len(block), device=block.device, dtype=block.dtype),
                                               rtol=0, atol=2e-5))):
                raise ValueError("reference features and text must be finite unit vectors")
    means, variances, log_moments = [], [], []
    for first in range(0, len(text), prompt_chunk):
        current = text[first:first + prompt_chunk]
        columns = current.reshape(-1, current.shape[-1]).T
        total = torch.zeros(len(current), dtype=torch.float64, device=gallery.device)
        square = torch.zeros_like(total)
        log_total = torch.full_like(total, -torch.inf)
        for block in gallery.split(feature_chunk):
            logits = (block @ columns / 0.07).reshape(len(block), len(current), current.shape[1])
            margin = (torch.logsumexp(logits[..., 1:], dim=-1) - logits[..., 0]).double()
            total += margin.sum(0)
            square += margin.square().sum(0)
            log_total = torch.logaddexp(log_total, torch.logsumexp(beta * margin, dim=0))
        mean = total / len(gallery)
        means.append(mean)
        variances.append((square / len(gallery) - mean.square()).clamp_min(0))
        log_moments.append(log_total - math.log(len(gallery)))
        if progress is not None:
            progress(min(first + prompt_chunk, len(text)), len(text))
    return PromptMoments(torch.cat(means), torch.cat(variances), torch.cat(log_moments),
                         len(gallery), beta)


@torch.no_grad()
def standardized_prompt_evidence(margin: torch.Tensor, mean: torch.Tensor,
                                 variance: torch.Tensor, eta: float) -> torch.Tensor:
    """Use the inherited exponent with the window-specific normal moments."""
    if (not math.isfinite(eta) or eta <= 0 or not bool(torch.isfinite(margin).all())
            or not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(variance).all())
            or bool((variance < 0).any())):
        raise ValueError("finite margins, valid normal moments and a positive eta are required")
    sigma = (variance.clamp_min(1e-4) + 1e-6).sqrt()
    return (eta * (margin - mean) / sigma - eta ** 2 / 2).clamp(-30, 30)


@torch.no_grad()
def empirical_prompt_evidence(margin: torch.Tensor, log_moment: torch.Tensor,
                              beta: float, normal_count: int) -> torch.Tensor:
    """Normalize the test exponential jointly with the normal gallery sum."""
    if (not isinstance(normal_count, int) or normal_count < 1
            or not math.isfinite(beta) or beta <= 0
            or not bool(torch.isfinite(margin).all())
            or not bool(torch.isfinite(log_moment).all())):
        raise ValueError("finite margins and moment, positive beta and a normal count are required")
    value = beta * margin.double()
    denominator = torch.logaddexp(value, math.log(normal_count) + log_moment.double())
    return math.log(normal_count + 1) + value - denominator
