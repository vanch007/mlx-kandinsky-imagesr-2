from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_kandinsky_imagesr.tiling import boundary_aware_window, pad_to_min_tile, tile_positions


def test_tile_positions_snap_last_tile_to_edge() -> None:
    assert tile_positions(100, 32, 24) == [0, 24, 48, 68]
    assert tile_positions(32, 32, 24) == [0]
    assert tile_positions(16, 32, 24) == [0]


@pytest.mark.parametrize(
    ("input_size", "upscale_factor", "expected"),
    [(1024, 2, 3), (1024, 4, 5), (2048, 2, 5), (2048, 4, 11), (4096, 2, 11), (128, 4, 1)],
)
def test_tile_grid_counts_match_upstream(input_size: int, upscale_factor: int, expected: int) -> None:
    lq_tile = 1024 // upscale_factor
    stride = max(1, int(lq_tile * 0.75))
    assert len(tile_positions(max(input_size, lq_tile), lq_tile, stride)) == expected


def test_pad_to_min_tile_replicates_and_records_original_shape() -> None:
    image = mx.arange(18, dtype=mx.float32).reshape(1, 2, 3, 3)
    padded, height, width = pad_to_min_tile(image, 4)
    assert (height, width) == (2, 3)
    assert padded.shape == (1, 4, 4, 3)
    np.testing.assert_array_equal(np.asarray(padded[:, -1, -1, :]), np.asarray(image[:, -1, -1, :]))


def test_boundary_window_keeps_image_edges_nonzero() -> None:
    window = boundary_aware_window(16, 16, top=True, bottom=False, left=True, right=False)
    w_np = np.asarray(window)
    assert w_np[0, 0] == pytest.approx(1.0)
    assert w_np[-1, -1] > 0.0
    assert w_np[0, 12] < 1.0
    assert w_np[12, 0] < 1.0
