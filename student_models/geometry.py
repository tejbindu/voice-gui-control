"""Spatial probability alignment between regular screenshot grids."""

from __future__ import annotations

import torch


def align_grid_probabilities(source: torch.Tensor, target_height: int, target_width: int, valid_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> torch.Tensor:
    """Redistribute source-cell probability mass by normalized rectangle overlap."""
    if source.ndim != 2 or target_height < 1 or target_width < 1:
        raise ValueError("source must be a 2-D grid and target dimensions must be positive")
    x0, y0, x1, y1 = valid_rect
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"Invalid normalized valid rectangle: {valid_rect}")
    values = source.float()
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Source probabilities must be finite and nonnegative")
    total = values.sum()
    if total <= 0:
        raise ValueError("Source probability mass must be positive")
    values = values / total
    source_h, source_w = values.shape
    sy0 = torch.arange(source_h, dtype=values.dtype, device=values.device) / source_h
    sy1 = sy0 + 1 / source_h
    sx0 = torch.arange(source_w, dtype=values.dtype, device=values.device) / source_w
    sx1 = sx0 + 1 / source_w
    ty0 = torch.arange(target_height, dtype=values.dtype, device=values.device) / target_height
    ty1 = ty0 + 1 / target_height
    tx0 = torch.arange(target_width, dtype=values.dtype, device=values.device) / target_width
    tx1 = tx0 + 1 / target_width
    overlap_x = (torch.minimum(sx1[:, None], tx1[None, :]) - torch.maximum(sx0[:, None], tx0[None, :])).clamp_min(0)
    overlap_y = (torch.minimum(sy1[:, None], ty1[None, :]) - torch.maximum(sy0[:, None], ty0[None, :])).clamp_min(0)
    source_area = 1.0 / (source_h * source_w)
    transfer = values[:, :, None, None] * (overlap_y[:, None, :, None] * overlap_x[None, :, None, :]) / source_area
    output = transfer.sum(dim=(0, 1))
    target_centers_y = (ty0 + ty1) / 2
    target_centers_x = (tx0 + tx1) / 2
    valid = (target_centers_y[:, None] >= y0) & (target_centers_y[:, None] < y1) & (target_centers_x[None, :] >= x0) & (target_centers_x[None, :] < x1)
    output = output * valid
    mass = output.sum()
    if mass <= 0:
        raise ValueError("No source mass overlaps the valid target region")
    return output / mass


def probabilities_from_scores(scores: torch.Tensor, scores_kind: str) -> torch.Tensor:
    """Convert a grid of declared logits or probabilities to normalized mass."""
    scores = scores.float()
    if scores.ndim != 2 or not torch.isfinite(scores).all():
        raise ValueError("Scores must be a finite two-dimensional grid")
    if scores_kind == "logits":
        return scores.flatten().softmax(0).reshape_as(scores)
    if scores_kind != "probabilities":
        raise ValueError("scores_kind must be 'logits' or 'probabilities'")
    scores = scores.clamp_min(0)
    mass = scores.sum()
    if mass <= 0:
        raise ValueError("Probability scores have no positive mass")
    return scores / mass
