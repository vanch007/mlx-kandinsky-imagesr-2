from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_kandinsky_imagesr.config import PipelineConfig, TransformerConfig, VAEConfig
from mlx_kandinsky_imagesr.pipeline import KandinskyImageSRPipeline
from mlx_kandinsky_imagesr.transformer import KandinskyImageSRBakedTransformer3DModel
from mlx_kandinsky_imagesr.vae import AutoencoderKL
from mlx_kandinsky_imagesr.weights import export_mlx_checkpoint, quantize_transformer


def _tiny_components() -> tuple[KandinskyImageSRBakedTransformer3DModel, AutoencoderKL, PipelineConfig]:
    vae_cfg = VAEConfig(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 32),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=32,
        sample_size=32,
        scaling_factor=0.3611,
        mid_block_add_attention=False,
    )
    tf_cfg = TransformerConfig(
        in_visual_dim=4,
        out_visual_dim=4,
        time_dim=8,
        patch_size=(1, 2, 2),
        model_dim=64,
        ff_dim=128,
        num_visual_blocks=1,
        axes_dims=(4, 6, 6),
        baked_timesteps=(0.15, 0.244),
        baked_latent_size=4,
    )
    pipe_cfg = PipelineConfig(tile_size=32, overlap=0.25)
    return KandinskyImageSRBakedTransformer3DModel(tf_cfg), AutoencoderKL(vae_cfg), pipe_cfg


@pytest.mark.parametrize("quantize", ["none", "8bit", "4bit"])
def test_export_and_reload_mlx_checkpoint_roundtrip(tmp_path: Path, quantize: str) -> None:
    mx.random.seed(0)
    tf, vae, pipe_cfg = _tiny_components()
    if quantize != "none":
        quantize_transformer(tf, quantize, group_size=64)  # type: ignore[arg-type]

    x_img = mx.random.uniform(0.0, 1.0, (1, 16, 16, 3), dtype=mx.float32)
    x_lat = mx.random.normal((1, 1, 4, 4, 4), dtype=mx.float32)
    t_arr = mx.array([244.0], dtype=mx.float32)
    expected_tf = np.asarray(tf(x_lat, t_arr).astype(mx.float32))
    expected_vae = np.asarray(vae.decode(vae.encode_mode(x_img * 2.0 - 1.0)))

    export_dir = tmp_path / f"export_{quantize}"
    export_mlx_checkpoint(
        tf,
        vae,
        pipe_cfg,
        export_dir,
        quantize=quantize,  # type: ignore[arg-type]
        save_vae_dtype=mx.float32,
        max_shard_bytes=8192,  # force multi-shard path too
    )

    loaded = KandinskyImageSRPipeline.from_pretrained(export_dir, dtype=mx.float32, vae_dtype=mx.float32)
    actual_tf = np.asarray(loaded.transformer(x_lat, t_arr).astype(mx.float32))
    actual_vae = np.asarray(loaded.vae.decode(loaded.vae.encode_mode(x_img * 2.0 - 1.0)))

    np.testing.assert_allclose(actual_tf, expected_tf, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_vae, expected_vae, rtol=1e-5, atol=1e-5)

    if quantize != "none":
        assert isinstance(loaded.transformer.visual_transformer_blocks[0].self_attention.to_query, nn.QuantizedLinear)
        wrong_mode = "4bit" if quantize == "8bit" else "8bit"
        with pytest.raises(ValueError, match="already pre-quantized"):
            KandinskyImageSRPipeline.from_pretrained(export_dir, quantize=wrong_mode)  # type: ignore[arg-type]
