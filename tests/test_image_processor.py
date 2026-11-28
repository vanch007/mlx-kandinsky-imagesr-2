from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image, ImageCms

from mlx_kandinsky_imagesr.image_processor import array_to_pil, image_to_array, to_srgb


def test_pil_round_trip_preserves_rgb8_values() -> None:
    array = np.array([[[0, 127, 255], [4, 5, 6]]], dtype=np.uint8)
    arr = image_to_array(Image.fromarray(array))
    assert arr.shape == (1, 1, 2, 3)
    assert arr.dtype == mx.float32
    assert np.array_equal(np.asarray(array_to_pil(arr)), array)


def test_to_srgb_applies_exif_and_strips_icc() -> None:
    img = Image.new("RGB", (4, 2), color=(10, 20, 30))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> 2x4
    srgb_profile = ImageCms.createProfile("sRGB")
    img.info["icc_profile"] = ImageCms.ImageCmsProfile(srgb_profile).tobytes()
    img.info["exif"] = exif.tobytes()
    out = to_srgb(img)
    assert out.size == (2, 4)
    assert out.mode == "RGB"


def test_accepts_uint8_chw_and_hwc_numpy() -> None:
    chw = np.full((3, 2, 4), 255, dtype=np.uint8)
    out = image_to_array(chw)
    assert out.shape == (1, 2, 4, 3)
    assert float(mx.min(out)) == 1.0
    assert float(mx.max(out)) == 1.0

    hwc = np.zeros((2, 4, 3), dtype=np.uint8)
    out2 = image_to_array(hwc)
    assert out2.shape == (1, 2, 4, 3)
    assert float(mx.max(out2)) == 0.0


def test_rejects_batched_or_nonfinite_inputs() -> None:
    with pytest.raises(ValueError, match="expected one RGB image"):
        image_to_array(np.zeros((2, 3, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="NaN or infinity"):
        image_to_array(np.full((4, 4, 3), np.nan, dtype=np.float32))
