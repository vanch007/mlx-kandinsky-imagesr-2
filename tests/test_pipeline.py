from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from mlx_kandinsky_imagesr.config import PipelineConfig, TransformerConfig, VAEConfig
from mlx_kandinsky_imagesr.pipeline import KandinskyImageSRPipeline
from mlx_kandinsky_imagesr.transformer import KandinskyImageSRBakedTransformer3DModel
from mlx_kandinsky_imagesr.vae import AutoencoderKL


def make_tiny_pipeline() -> KandinskyImageSRPipeline:
    vae_cfg = VAEConfig(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 32, 32, 32),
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
        model_dim=32,
        ff_dim=64,
        num_visual_blocks=1,
        axes_dims=(4, 6, 6),
        baked_timesteps=(0.07, 0.15, 0.244, 0.38),
        baked_latent_size=4,
    )
    pipe_cfg = PipelineConfig(tile_size=32, overlap=0.25)
    return KandinskyImageSRPipeline(
        transformer=KandinskyImageSRBakedTransformer3DModel(tf_cfg),
        vae=AutoencoderKL(vae_cfg),
        config=pipe_cfg,
    )


def test_timestep_and_creativity_validation() -> None:
    pipe = make_tiny_pipeline()
    assert pipe.default_timestep(2) == 0.15
    assert pipe.default_timestep(4) == 0.244
    with pytest.raises(ValueError, match="no default timestep"):
        pipe.default_timestep(1)

    assert pipe._resolve_timestep(2, None, 0) == 0.07
    assert pipe._resolve_timestep(4, None, 8) == 0.38
    with pytest.raises(ValueError, match="mutually exclusive"):
        pipe._resolve_timestep(4, 0.244, 4)
    with pytest.raises(ValueError, match="not present"):
        pipe._resolve_timestep(4, 0.2, None)


def test_tiny_pipeline_x2_and_x4_tiled_and_padded() -> None:
    mx.random.seed(0)
    pipe = make_tiny_pipeline()

    small = Image.fromarray(np.full((6, 5, 3), 128, dtype=np.uint8))
    out_x4 = pipe(small, upscale_factor=4, output_type="pil").images[0]
    assert out_x4.size == (20, 24)

    rect = Image.fromarray(np.random.default_rng(0).integers(0, 256, size=(20, 24, 3), dtype=np.uint8))
    out_x2 = pipe(rect, upscale_factor=2, output_type="np").images
    assert out_x2.shape == (1, 40, 48, 3)
    assert float(out_x2.min()) >= 0.0 and float(out_x2.max()) <= 1.0
