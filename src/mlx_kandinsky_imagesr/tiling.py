"""Boundary-aware Hanning tiling used by the pure-MLX ImageSR pipeline."""

from __future__ import annotations

import math

import mlx.core as mx


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    """Compute tile start offsets along one axis, snapping the final tile to the edge."""
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: mx.array, tile: int) -> tuple[mx.array, int, int]:
    """Replicate-pad an NHWC `(1, H, W, C)` tensor to at least `(tile, tile)`."""
    _, height, width, _ = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    out = image
    if pad_h > 0:
        bottom = mx.repeat(out[:, -1:, :, :], pad_h, axis=1)
        out = mx.concatenate([out, bottom], axis=1)
    if pad_w > 0:
        right = mx.repeat(out[:, :, -1:, :], pad_w, axis=2)
        out = mx.concatenate([out, right], axis=2)
    return out, height, width


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Create a 2D Hanning blending window that keeps outer image edges at weight 1."""
    wy = 0.5 - 0.5 * mx.cos(2.0 * math.pi * mx.arange(height, dtype=dtype) / float(height))
    wx = 0.5 - 0.5 * mx.cos(2.0 * math.pi * mx.arange(width, dtype=dtype) / float(width))
    if top:
        wy = mx.concatenate([mx.ones((height // 2,), dtype=dtype), wy[height // 2 :]], axis=0)
    if bottom:
        wy = mx.concatenate([wy[: height // 2], mx.ones((height - height // 2,), dtype=dtype)], axis=0)
    if left:
        wx = mx.concatenate([mx.ones((width // 2,), dtype=dtype), wx[width // 2 :]], axis=0)
    if right:
        wx = mx.concatenate([wx[: width // 2], mx.ones((width - width // 2,), dtype=dtype)], axis=0)
    return wy[:, None] * wx[None, :]
