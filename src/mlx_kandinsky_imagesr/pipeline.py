"""Pure-MLX tiled super-resolution pipeline for Kandinsky ImageSR 2.0."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from mlx_kandinsky_imagesr.config import (
    CREATIVITY_TIMESTEPS,
    DEFAULT_REPO_ID,
    PipelineConfig,
)
from mlx_kandinsky_imagesr.image_processor import array_to_pil, image_to_array
from mlx_kandinsky_imagesr.tiling import boundary_aware_window, pad_to_min_tile, tile_positions
from mlx_kandinsky_imagesr.transformer import KandinskyImageSRBakedTransformer3DModel
from mlx_kandinsky_imagesr.vae import AutoencoderKL
from mlx_kandinsky_imagesr.weights import QuantizeMode, load_configs, load_transformer, load_vae, resolve_model_dir


@dataclass
class KandinskyImageSROutput:
    """Pipeline output containing one super-resolved image."""

    images: list[Image.Image] | np.ndarray | mx.array


def _chunks(items: list[tuple[int, int]], size: int) -> Iterator[list[tuple[int, int]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class KandinskyImageSRPipeline:
    """Prompt-free one-step flow super-resolution pipeline on pure Apple Silicon MLX."""

    def __init__(
        self,
        transformer: KandinskyImageSRBakedTransformer3DModel,
        vae: AutoencoderKL,
        config: PipelineConfig | None = None,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.config = config or PipelineConfig()

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        vae_dtype: mx.Dtype | None = None,
        quantize: QuantizeMode = "none",
        group_size: int = 64,
    ) -> KandinskyImageSRPipeline:
        """Load the pure-MLX pipeline from a local directory or Hugging Face repo id."""
        model_dir = resolve_model_dir(model_id_or_path)
        pipeline_cfg, transformer_cfg, vae_cfg = load_configs(model_dir)
        resolved_vae_dtype = vae_dtype if vae_dtype is not None else (mx.bfloat16 if dtype == mx.bfloat16 else mx.float32)
        vae = load_vae(model_dir, vae_cfg, dtype=resolved_vae_dtype)
        transformer = load_transformer(
            model_dir,
            transformer_cfg,
            dtype=dtype,
            quantize=quantize,
            group_size=group_size,
        )
        return cls(transformer=transformer, vae=vae, config=pipeline_cfg)

    @property
    def upscale_factors(self) -> tuple[int, ...]:
        return self.config.upscale_factors

    def default_timestep(self, upscale_factor: int) -> float:
        t_map = self.config.one_step_t_by_factor or {}
        if upscale_factor not in t_map:
            raise ValueError(f"no default timestep configured for x{upscale_factor}")
        return float(t_map[upscale_factor])

    def _resolve_timestep(
        self, upscale_factor: int, one_step_t: float | None, creativity: int | None
    ) -> float:
        if one_step_t is not None and creativity is not None:
            raise ValueError("one_step_t and creativity are mutually exclusive")
        if creativity is not None:
            if type(creativity) is not int or not 0 <= creativity <= 8:
                raise ValueError(f"creativity must be an integer from 0 to 8, got {creativity!r}")
            values = CREATIVITY_TIMESTEPS.get(upscale_factor)
            if values is None:
                raise ValueError("creativity presets are available only for x2 and x4")
            timestep = values[creativity]
        else:
            timestep = self.default_timestep(upscale_factor) if one_step_t is None else float(one_step_t)
        if not 0.0 < timestep < 1.0:
            raise ValueError(f"one_step_t must lie in (0, 1), got {timestep}")
        baked_timesteps = getattr(self.transformer.config, "baked_timesteps", None)
        if baked_timesteps is not None and not any(abs(timestep - float(v)) <= 1e-6 for v in baked_timesteps):
            raise ValueError(
                f"one_step_t={timestep} is not present in this baked model; "
                f"available values: {[float(v) for v in baked_timesteps]}"
            )
        return timestep

    def _encode(self, pixels_nhwc: mx.array) -> mx.array:
        vae_in = pixels_nhwc * 2.0 - 1.0
        latents = self.vae.encode_mode(vae_in)
        return latents.astype(mx.float32) * float(self.vae.config.scaling_factor)

    def _decode(self, latents_nhwc: mx.array) -> mx.array:
        scaled = latents_nhwc / float(self.vae.config.scaling_factor)
        decoded = self.vae.decode(scaled)
        return (mx.clip(decoded.astype(mx.float32), -1.0, 1.0) + 1.0) * 0.5

    def _infer_tiles(self, pixels_nhwc: mx.array, timestep: float) -> mx.array:
        lq = self._encode(pixels_nhwc)
        batch, height, width, _ = lq.shape
        hidden_states = mx.expand_dims(lq, axis=1)
        if getattr(self.transformer.config, "visual_cond", False):
            mask = mx.ones((batch, 1, height, width, 1), dtype=hidden_states.dtype)
            hidden_states = mx.concatenate([hidden_states, hidden_states, mask], axis=-1)

        pt, ph, pw = self.transformer.config.patch_size
        visual_rope_pos = (
            mx.arange(1 // pt, dtype=mx.int32),
            mx.arange(height // ph, dtype=mx.int32),
            mx.arange(width // pw, dtype=mx.int32),
        )
        model_t = mx.full((batch,), timestep * 1000.0, dtype=mx.float32)
        prediction = self.transformer(
            hidden_states=hidden_states,
            timestep=model_t,
            visual_rope_pos=visual_rope_pos,
            scale_factor=self.config.scale_factor,
        )
        prediction = prediction.squeeze(1).astype(mx.float32)
        corrected = lq - float(timestep) * prediction
        return self._decode(corrected)

    def __call__(
        self,
        image: Image.Image | np.ndarray | mx.array | str | Path,
        *,
        upscale_factor: int = 4,
        one_step_t: float | None = None,
        creativity: int | None = None,
        tile_size: int | None = None,
        overlap: float | None = None,
        tile_batch_size: int = 1,
        output_type: str = "pil",
    ) -> KandinskyImageSROutput:
        """Super-resolve one image using 1024px boundary-aware Hanning-window tiling."""
        upscale_factor = int(upscale_factor)
        if upscale_factor not in self.upscale_factors:
            raise ValueError(f"upscale_factor must be one of {self.upscale_factors}, got {upscale_factor}")
        if tile_batch_size < 1:
            raise ValueError("tile_batch_size must be at least 1")
        tile_size = int(tile_size or self.config.tile_size)
        overlap = float(self.config.overlap if overlap is None else overlap)
        if tile_size <= 0 or tile_size % upscale_factor:
            raise ValueError("tile_size must be positive and divisible by upscale_factor")
        baked_latent_size = getattr(self.transformer.config, "baked_latent_size", None)
        if baked_latent_size is not None and tile_size != int(baked_latent_size) * 8:
            raise ValueError(f"this baked model requires tile_size={int(baked_latent_size) * 8}, got {tile_size}")
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must lie in [0, 1)")

        timestep = self._resolve_timestep(upscale_factor, one_step_t, creativity)
        input_arr = image_to_array(image)
        lq_tile = tile_size // upscale_factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        padded, original_h, original_w = pad_to_min_tile(input_arr, lq_tile)
        tops = tile_positions(padded.shape[1], lq_tile, stride)
        lefts = tile_positions(padded.shape[2], lq_tile, stride)
        cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]

        output_h, output_w = padded.shape[1] * upscale_factor, padded.shape[2] * upscale_factor
        acc_np = np.zeros((output_h, output_w, 3), dtype=np.float32)
        wgt_np = np.zeros((output_h, output_w, 1), dtype=np.float32)
        bicubic = nn.Upsample(scale_factor=upscale_factor, mode="cubic", align_corners=False)

        for chunk in _chunks(cells, tile_batch_size):
            tiles = []
            for row, col in chunk:
                top, left = tops[row], lefts[col]
                tile = padded[:, top : top + lq_tile, left : left + lq_tile, :]
                tiles.append(bicubic(tile))
            batch_in = mx.clip(mx.concatenate(tiles, axis=0), 0.0, 1.0)
            predictions = self._infer_tiles(batch_in, timestep)
            mx.eval(predictions)
            pred_np = np.asarray(predictions)

            for idx, (row, col) in enumerate(chunk):
                window = boundary_aware_window(
                    tile_size,
                    tile_size,
                    top=row == 0,
                    bottom=row == len(tops) - 1,
                    left=col == 0,
                    right=col == len(lefts) - 1,
                )
                win_np = np.asarray(window)[:, :, None]
                top_hr, left_hr = tops[row] * upscale_factor, lefts[col] * upscale_factor
                acc_np[top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += pred_np[idx] * win_np
                wgt_np[top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += win_np

        merged = acc_np / np.maximum(wgt_np, 1e-6)
        cropped = merged[: original_h * upscale_factor, : original_w * upscale_factor, :]
        out_arr = mx.array(cropped[None, ...], dtype=mx.float32)

        if output_type == "pil":
            result: Any = [array_to_pil(out_arr)]
        elif output_type == "np":
            result = cropped[None, ...]
        elif output_type == "mx":
            result = out_arr
        else:
            raise ValueError("output_type must be 'pil', 'np', or 'mx'")
        return KandinskyImageSROutput(images=result)
