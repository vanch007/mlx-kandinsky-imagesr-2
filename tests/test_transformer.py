from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_kandinsky_imagesr.config import TransformerConfig
from mlx_kandinsky_imagesr.transformer import KandinskyImageSRBakedTransformer3DModel
from mlx_kandinsky_imagesr.weights import quantize_transformer


def tiny_transformer_config() -> TransformerConfig:
    return TransformerConfig(
        in_visual_dim=4,
        out_visual_dim=4,
        time_dim=16,
        patch_size=(1, 2, 2),
        model_dim=64,
        ff_dim=128,
        num_visual_blocks=1,
        axes_dims=(8, 12, 12),
        visual_cond=False,
        attention_type="regular",
        baked_timesteps=(0.1, 0.2),
        baked_latent_size=8,
    )


def test_tiny_transformer_forward_and_validation() -> None:
    mx.random.seed(0)
    tf = KandinskyImageSRBakedTransformer3DModel(tiny_transformer_config())
    tf.time_embed_table = mx.random.normal(tf.time_embed_table.shape, dtype=mx.float32)
    tf.visual_transformer_blocks[0].xattn_bias_table = mx.random.normal(
        tf.visual_transformer_blocks[0].xattn_bias_table.shape, dtype=mx.float32
    )
    x = mx.random.normal((1, 1, 8, 8, 4), dtype=mx.bfloat16)
    out = tf(x, mx.array([200.0], dtype=mx.float32))
    mx.eval(out)
    assert out.shape == (1, 1, 8, 8, 4)
    assert np.isfinite(np.asarray(out.astype(mx.float32))).all()

    with pytest.raises(ValueError, match="not baked"):
        tf(x, mx.array([150.0], dtype=mx.float32))

    with pytest.raises(ValueError, match="expects 8x8 latents"):
        tf(mx.zeros((1, 1, 4, 4, 4)), mx.array([200.0], dtype=mx.float32))


@pytest.mark.parametrize("mode", ["8bit", "4bit"])
def test_quantize_transformer_targets_attn_and_ffn_only(mode: str) -> None:
    mx.random.seed(1)
    tf = KandinskyImageSRBakedTransformer3DModel(tiny_transformer_config())
    x = mx.random.normal((1, 1, 8, 8, 4), dtype=mx.float32)
    ref = np.asarray(tf(x, mx.array([100.0], dtype=mx.float32)))

    quantize_transformer(tf, mode, group_size=64)  # type: ignore[arg-type]
    blk = tf.visual_transformer_blocks[0]
    assert isinstance(blk.self_attention.to_query, nn.QuantizedLinear)
    assert isinstance(blk.feed_forward.in_layer, nn.QuantizedLinear)
    assert isinstance(blk.visual_modulation.out_layer, nn.Linear)
    assert isinstance(tf.visual_embeddings.in_layer, nn.Linear)
    assert isinstance(tf.out_layer.out_layer, nn.Linear)

    q_out = np.asarray(tf(x, mx.array([100.0], dtype=mx.float32)))
    assert q_out.shape == ref.shape
    assert np.isfinite(q_out).all()


def test_metal_2d_fast_path_matches_generic_fp32() -> None:
    mx.random.seed(7)
    cfg = TransformerConfig(
        in_visual_dim=4,
        out_visual_dim=4,
        time_dim=16,
        patch_size=(1, 2, 2),
        model_dim=256,
        ff_dim=512,
        num_visual_blocks=2,
        axes_dims=(32, 48, 48),  # head_dim=128, half_dim=64 -> activates Metal 2D fast path
        visual_cond=False,
        attention_type="regular",
        baked_timesteps=(0.1, 0.2),
        baked_latent_size=4,
    )
    tf_fp32 = KandinskyImageSRBakedTransformer3DModel(cfg)
    tf_bf16 = KandinskyImageSRBakedTransformer3DModel(cfg)
    from mlx.utils import tree_flatten

    weights = []
    for k, v in tree_flatten(tf_fp32.parameters()):
        keep_fp32 = any(seg in k.split(".") for seg in ("modulation", "visual_modulation", "time_embed_table", "xattn_bias_table"))
        weights.append((k, v.astype(mx.float32 if keep_fp32 else mx.bfloat16)))
    tf_bf16.load_weights(weights, strict=True)
    mx.eval(tf_fp32.parameters(), tf_bf16.parameters())

    assert tf_bf16._can_use_fast_path()
    assert not tf_fp32._can_use_fast_path()

    for b in (1, 2):
        x = mx.random.normal((b, 1, 4, 4, 4), dtype=mx.float32) * 0.2
        t = mx.full((b,), 200.0, dtype=mx.float32)
        ref = np.asarray(tf_fp32(x, t))
        fast = np.asarray(tf_bf16(x, t).astype(mx.float32))
        assert fast.shape == ref.shape
        assert np.isfinite(fast).all()
        cos = float(np.dot(fast.ravel(), ref.ravel()) / (np.linalg.norm(fast) * np.linalg.norm(ref) + 1e-12))
        assert cos > 0.9999
        np.testing.assert_allclose(fast, ref, atol=2e-2, rtol=2e-2)
