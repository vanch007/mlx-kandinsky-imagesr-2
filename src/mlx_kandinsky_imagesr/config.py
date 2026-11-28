"""Configuration dataclasses and Hub metadata loaders for Kandinsky ImageSR 2.0 MLX."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_REPO_ID = "kandinskylab/Kandinsky-ImageSR-2.0"

DEFAULT_TIMESTEPS: dict[int, float] = {2: 0.15, 4: 0.244}
CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


@dataclass(frozen=True)
class TransformerConfig:
    """Configuration for `KandinskyImageSRBakedTransformer3DModel`."""

    in_visual_dim: int = 16
    out_visual_dim: int = 16
    time_dim: int = 512
    patch_size: tuple[int, int, int] = (1, 2, 2)
    model_dim: int = 2560
    ff_dim: int = 10240
    num_visual_blocks: int = 50
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    visual_cond: bool = False
    attention_type: str = "regular"
    baked_timesteps: tuple[float, ...] = (
        0.07,
        0.086,
        0.1,
        0.118,
        0.134,
        0.15,
        0.17,
        0.18,
        0.1885,
        0.207,
        0.21,
        0.2255,
        0.244,
        0.27,
        0.278,
        0.3,
        0.312,
        0.346,
        0.38,
    )
    baked_latent_size: int = 128
    quantization: dict[str, int] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransformerConfig:
        raw_quant = data.get("quantization")
        quant = {str(k): int(v) for k, v in raw_quant.items()} if isinstance(raw_quant, dict) else None
        return cls(
            in_visual_dim=int(data.get("in_visual_dim", 16)),
            out_visual_dim=int(data.get("out_visual_dim", 16)),
            time_dim=int(data.get("time_dim", 512)),
            patch_size=tuple(int(v) for v in data.get("patch_size", (1, 2, 2))),
            model_dim=int(data.get("model_dim", 2560)),
            ff_dim=int(data.get("ff_dim", 10240)),
            num_visual_blocks=int(data.get("num_visual_blocks", 50)),
            axes_dims=tuple(int(v) for v in data.get("axes_dims", (32, 48, 48))),
            visual_cond=bool(data.get("visual_cond", False)),
            attention_type=str(data.get("attention_type", "regular")),
            baked_timesteps=tuple(float(v) for v in data.get("baked_timesteps", (0.15, 0.244))),
            baked_latent_size=int(data.get("baked_latent_size", 128)),
            quantization=quant,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> TransformerConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class VAEConfig:
    """Configuration for the FLUX-compatible 16-channel `AutoencoderKL`."""

    in_channels: int = 3
    out_channels: int = 3
    down_block_types: tuple[str, ...] = (
        "DownEncoderBlock2D",
        "DownEncoderBlock2D",
        "DownEncoderBlock2D",
        "DownEncoderBlock2D",
    )
    up_block_types: tuple[str, ...] = (
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
    )
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    act_fn: str = "silu"
    latent_channels: int = 16
    norm_num_groups: int = 32
    sample_size: int = 1024
    scaling_factor: float = 0.3611
    shift_factor: float | None = 0.1159
    force_upcast: bool = True
    use_quant_conv: bool = False
    use_post_quant_conv: bool = False
    mid_block_add_attention: bool = True
    mlx_nhwc: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VAEConfig:
        return cls(
            in_channels=int(data.get("in_channels", 3)),
            out_channels=int(data.get("out_channels", 3)),
            down_block_types=tuple(str(v) for v in data.get("down_block_types", ("DownEncoderBlock2D",) * 4)),
            up_block_types=tuple(str(v) for v in data.get("up_block_types", ("UpDecoderBlock2D",) * 4)),
            block_out_channels=tuple(int(v) for v in data.get("block_out_channels", (128, 256, 512, 512))),
            layers_per_block=int(data.get("layers_per_block", 2)),
            act_fn=str(data.get("act_fn", "silu")),
            latent_channels=int(data.get("latent_channels", 16)),
            norm_num_groups=int(data.get("norm_num_groups", 32)),
            sample_size=int(data.get("sample_size", 1024)),
            scaling_factor=float(data.get("scaling_factor", 0.3611)),
            shift_factor=float(data["shift_factor"]) if data.get("shift_factor") is not None else None,
            force_upcast=bool(data.get("force_upcast", True)),
            use_quant_conv=bool(data.get("use_quant_conv", False)),
            use_post_quant_conv=bool(data.get("use_post_quant_conv", False)),
            mid_block_add_attention=bool(data.get("mid_block_add_attention", True)),
            mlx_nhwc=bool(data.get("mlx_nhwc", False)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> VAEConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class PipelineConfig:
    """Pipeline configuration corresponding to `model_index.json`."""

    upscale_factors: tuple[int, ...] = (2, 4)
    one_step_t_by_factor: dict[int, float] | None = None
    tile_size: int = 1024
    overlap: float = 0.25
    text_sequence_length: int = 4
    scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.one_step_t_by_factor is None:
            object.__setattr__(self, "one_step_t_by_factor", dict(DEFAULT_TIMESTEPS))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        raw_t = data.get("one_step_t_by_factor") or DEFAULT_TIMESTEPS
        return cls(
            upscale_factors=tuple(int(v) for v in data.get("upscale_factors", (2, 4))),
            one_step_t_by_factor={int(k): float(v) for k, v in raw_t.items()},
            tile_size=int(data.get("tile_size", 1024)),
            overlap=float(data.get("overlap", 0.25)),
            text_sequence_length=int(data.get("text_sequence_length", 4)),
            scale_factor=tuple(float(v) for v in data.get("scale_factor", (1.0, 1.0, 1.0))),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> PipelineConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
