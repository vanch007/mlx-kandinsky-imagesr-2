from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_kandinsky_imagesr.config import VAEConfig
from mlx_kandinsky_imagesr.vae import AutoencoderKL


def tiny_vae_config() -> VAEConfig:
    return VAEConfig(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=32,
        sample_size=32,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        force_upcast=True,
        use_quant_conv=False,
        use_post_quant_conv=False,
        mid_block_add_attention=True,
    )


def test_tiny_vae_encode_decode_shapes_and_finiteness() -> None:
    mx.random.seed(0)
    vae = AutoencoderKL(tiny_vae_config())
    x = mx.random.normal((1, 32, 32, 3), dtype=mx.float32)
    z = vae.encode_mode(x)
    assert z.shape == (1, 16, 16, 4)
    rec = vae.decode(z)
    assert rec.shape == (1, 32, 32, 3)
    mx.eval(z, rec)
    assert np.isfinite(np.asarray(z)).all()
    assert np.isfinite(np.asarray(rec)).all()
