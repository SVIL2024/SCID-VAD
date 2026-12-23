"""Normal-score references conditioned on existing video context features."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


KERNEL_SCALES = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, None)


@dataclass(frozen=True)
class VideoMoments:
    context: np.ndarray
    count: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    cross: np.ndarray


@torch.no_grad()
def normal_video_moments(visual: torch.Tensor, c_margin: torch.Tensor,
                         a_margin: torch.Tensor, lengths: torch.Tensor) -> VideoMoments:
    """Retain valid input context and both normal score moments for each view."""
    if (visual.ndim != 3 or c_margin.shape != visual.shape[:2]
            or a_margin.shape != c_margin.shape):
        raise ValueError('visual features and both margin arrays must align by video and time')
    lengths = torch.as_tensor(lengths, device=visual.device).reshape(-1)
    if (lengths.shape != (len(visual),) or bool((lengths <= 0).any())
            or bool((lengths > visual.shape[1]).any()) or bool((lengths != lengths.floor()).any())):
        raise ValueError('each normal view requires a positive valid length')
    valid = torch.arange(visual.shape[1], device=visual.device)[None] < lengths[:, None]
    features = torch.where(valid[..., None], visual.double(), 0.)
    margins = torch.stack((c_margin, a_margin), dim=-1).double()
    margins = torch.where(valid[..., None], margins, 0.)
    if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(margins).all()):
        raise ValueError('valid normal features and margins must be finite')
    denominator = lengths.double()[:, None]
    return VideoMoments((features.sum(1) / denominator).cpu().numpy(),
                        lengths.cpu().numpy(), (margins.sum(1) / denominator).cpu().numpy(),
                        (margins.square().sum(1) / denominator).cpu().numpy(),
                        ((margins[..., 0] * margins[..., 1]).sum(1) / lengths).cpu().numpy())


def merge_normal_views(data: VideoMoments, groups: np.ndarray) -> tuple[VideoMoments, np.ndarray]:
    """Combine augmented views before leaving out an original video for calibration."""
    count = np.asarray(data.count, dtype=np.float64)
    if (count.ndim != 1 or len(count) != len(groups) or len(count) == 0
            or not np.isfinite(count).all() or np.any(count <= 0)
            or data.mean.shape != (len(count), 2) or data.second.shape != data.mean.shape
            or data.cross.shape != count.shape or data.context.ndim != 2
            or len(data.context) != len(count)):
        raise ValueError('normal views, score moments and original-video groups must align')
    names, inverse = np.unique(groups, return_inverse=True)
    total = np.bincount(inverse, weights=count, minlength=len(names))

    def average(values):
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('normal view moments must be finite')
        expand = (slice(None),) + (None,) * (values.ndim - 1)
        result = np.zeros((len(names), *values.shape[1:]), dtype=np.float64)
        np.add.at(result, inverse, values * count[expand])
        return result / total[expand]

    return VideoMoments(average(data.context), total, average(data.mean),
                        average(data.second), average(data.cross)), names


def context_distances(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Squared distances between unit directions of raw CLIP context means."""
    def unit(values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError('context features must be a finite matrix')
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norm <= 1e-12):
            raise ValueError('each context must have a nonzero direction')
        return values / norm

    a, b = unit(first), unit(second)
    if a.shape[1] != b.shape[1]:
        raise ValueError('training and query contexts must have the same feature dimension')
    return np.maximum(2. - 2. * a @ b.T, 0.)


def mixed_reference(distances: np.ndarray, data: VideoMoments,
                    scale: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Mix normal distributions; positive infinity excludes a whole training group."""
    distance = np.asarray(distances, dtype=np.float64)
    if (distance.ndim != 2 or distance.shape[1] != len(data.count)
            or np.isnan(distance).any() or np.any(distance < 0)
            or (scale is not None and (not np.isfinite(scale) or scale <= 0))):
        raise ValueError('nonnegative context distances and a positive kernel scale are required')
    finite = np.isfinite(distance)
    if np.any(~finite.any(1)):
        raise ValueError('each query needs at least one available normal video')
    if scale is None:
        weights = finite.astype(np.float64)
    else:
        shifted = distance - np.min(distance, axis=1, keepdims=True)
        weights = np.exp(-shifted / scale)
    weights *= data.count[None]
    weights /= weights.sum(1, keepdims=True)
    mean = weights @ data.mean
    second = weights @ data.second
    return mean, np.maximum(second - mean ** 2, 0.)


def fit_scene_reference(normal: VideoMoments, test_context: np.ndarray) -> dict:
    """Choose kernel scales using only leave-video-out normal-score likelihood."""
    distances = context_distances(normal.context, normal.context)
    if len(distances) < 2:
        raise ValueError('at least two original normal videos are required')
    upper = distances[np.triu_indices(len(distances), 1)]
    positive = upper[upper > 1e-12]
    if not len(positive):
        raise ValueError('normal contexts have no distinguishable directions')
    base_scale = float(np.median(positive))
    np.fill_diagonal(distances, np.inf)
    observed_variance = np.maximum(normal.second - normal.mean ** 2, 0.)
    losses, per_video = [], []
    for multiplier in KERNEL_SCALES:
        scale = None if multiplier is None else base_scale * multiplier
        mean, variance = mixed_reference(distances, normal, scale)
        variance = np.maximum(variance, 1e-4) + 1e-6
        nll = 0.5 * (np.log(variance) + (observed_variance + (normal.mean - mean) ** 2) / variance)
        losses.append(np.average(nll, axis=0, weights=normal.count))
        per_video.append(nll)
    losses = np.asarray(losses)
    chosen = np.argmin(losses, axis=0)
    for branch in range(2):
        if losses[chosen[branch], branch] + 1e-12 >= losses[-1, branch]:
            chosen[branch] = len(KERNEL_SCALES) - 1
    query_distances = context_distances(test_context, normal.context)
    means, variances = [], []
    for branch, choice in enumerate(chosen):
        multiplier = KERNEL_SCALES[choice]
        mean, variance = mixed_reference(query_distances, normal,
                                         None if multiplier is None else base_scale * multiplier)
        means.append(mean[:, branch])
        variances.append(variance[:, branch])
    return {'mean': np.stack(means, axis=1), 'variance': np.stack(variances, axis=1),
            'loo_nll': losses, 'loo_per_video': np.stack(per_video),
            'chosen': chosen, 'base_scale': base_scale}
