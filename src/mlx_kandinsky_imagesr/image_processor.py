"""Input color management and MLX/NumPy/PIL conversion (NHWC layout)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image, ImageCms, ImageOps

ICC_RENDERING_INTENT = ImageCms.Intent.RELATIVE_COLORIMETRIC
ICC_GRAY_MODES = ("L", "LA")


def _is_srgb(profile: ImageCms.ImageCmsProfile) -> bool:
    return ImageCms.getProfileDescription(profile).strip().lower().startswith("srgb")


def _apply_icc(image: Image.Image, profile_bytes: bytes) -> Image.Image:
    source = ImageCms.getOpenProfile(io.BytesIO(profile_bytes))
    if _is_srgb(source):
        return image.convert("RGB")
    if image.mode in ICC_GRAY_MODES:
        image = image.convert("L")
    elif image.mode not in ("RGB", "CMYK"):
        image = image.convert("RGB")
    return ImageCms.profileToProfile(
        image,
        source,
        ImageCms.createProfile("sRGB"),
        renderingIntent=ICC_RENDERING_INTENT,
        outputMode="RGB",
    )


def to_srgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert embedded ICC colors to sRGB."""
    image = ImageOps.exif_transpose(image)
    profile_bytes = image.info.get("icc_profile")
    if not profile_bytes:
        return image.convert("RGB")
    image.load()
    try:
        rgb = _apply_icc(image, profile_bytes)
    except ImageCms.PyCMSError:
        rgb = image.convert("RGB")
    rgb.info.pop("icc_profile", None)
    return rgb


def image_to_array(image: Any) -> mx.array:
    """Convert a path, PIL image, NumPy array, or MLX array to `(1, H, W, 3)` float32 RGB in `[0, 1]`."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = to_srgb(opened)
    elif isinstance(image, Image.Image):
        image = to_srgb(image)

    if isinstance(image, Image.Image):
        array = np.asarray(image, dtype=np.float32) / 255.0
        return mx.array(array[None, ...], dtype=mx.float32)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3:
            if arr.shape[-1] == 3:
                arr = arr[None, ...]
            elif arr.shape[0] == 3:
                arr = np.transpose(arr, (1, 2, 0))[None, ...]
        elif arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (0, 2, 3, 1))
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[-1] != 3:
            raise ValueError(f"expected one RGB image shaped (H,W,3), (3,H,W), or (1,H,W,3), got {tuple(image.shape)}")
        if arr.dtype == np.uint8:
            arr_f = arr.astype(np.float32) / 255.0
        else:
            arr_f = arr.astype(np.float32)
        if not np.isfinite(arr_f).all():
            raise ValueError("image contains NaN or infinity")
        return mx.clip(mx.array(arr_f, dtype=mx.float32), 0.0, 1.0)

    if isinstance(image, mx.array):
        arr = image
        if arr.ndim == 3:
            if arr.shape[-1] == 3:
                arr = arr[None, ...]
            elif arr.shape[0] == 3:
                arr = mx.transpose(arr, (1, 2, 0))[None, ...]
        elif arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 3 and arr.shape[-1] != 3:
            arr = mx.transpose(arr, (0, 2, 3, 1))
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[-1] != 3:
            raise ValueError(f"expected one RGB image shaped (H,W,3), (3,H,W), or (1,H,W,3), got {tuple(image.shape)}")
        arr_f = arr.astype(mx.float32) / 255.0 if arr.dtype == mx.uint8 else arr.astype(mx.float32)
        if not bool(mx.all(mx.isfinite(arr_f))):
            raise ValueError("image contains NaN or infinity")
        return mx.clip(arr_f, 0.0, 1.0)

    raise TypeError(f"unsupported image type: {type(image).__name__}")


def array_to_pil(array: mx.array) -> Image.Image:
    """Convert a `(1, H, W, 3)` or `(H, W, 3)` float MLX array in `[0, 1]` to an 8-bit RGB PIL image."""
    if array.ndim == 4:
        array = array[0]
    u8 = mx.clip(array * 255.0, 0.0, 255.0).astype(mx.uint8)
    return Image.fromarray(np.asarray(u8), mode="RGB")
