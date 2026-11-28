"""Pure-MLX implementation of `KandinskyImageSRBakedTransformer3DModel`."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_kandinsky_imagesr.config import TransformerConfig

FP32_RMSNORM_EPS = float(np.finfo(np.float32).eps)


def _get_freqs(dim: int, max_period: float = 10000.0) -> mx.array:
    return mx.exp(-math.log(max_period) * mx.arange(0, dim, dtype=mx.float32) / float(dim))


class Kandinsky5VisualEmbeddings(nn.Module):
    """Patchifies `(B, T, H, W, C)` latents by `patch_size=(pt, ph, pw)` and projects to `model_dim`."""

    def __init__(self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        pt, ph, pw = self.patch_size
        x = x.reshape(b, t // pt, pt, h // ph, ph, w // pw, pw, c)
        x = x.transpose(0, 1, 3, 5, 2, 4, 6, 7)
        x = x.reshape(b, t // pt, h // ph, w // pw, pt * ph * pw * c)
        return self.in_layer(x)


class Kandinsky5RoPE3D(nn.Module):
    """3D axial RoPE precomputed in float32 matching `Kandinsky5RoPE3D`."""

    def __init__(
        self,
        axes_dims: tuple[int, int, int],
        max_pos: tuple[int, int, int] = (128, 128, 128),
        max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        self.axes_dims = axes_dims
        self.max_pos = max_pos
        self.max_period = max_period
        tables = []
        for axes_dim, ax_max_pos in zip(axes_dims, max_pos):
            freq = _get_freqs(axes_dim // 2, max_period)
            pos = mx.arange(ax_max_pos, dtype=mx.float32)
            tables.append(pos[:, None] * freq[None, :])
        # Store outside MLX parameter tree so strict checkpoint loading does not expect buffers.
        self._tables = SimpleNamespace(t=tables[0], h=tables[1], w=tables[2])

    def __call__(
        self,
        shape: tuple[int, int, int, int],
        pos: tuple[mx.array, mx.array, mx.array],
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> tuple[mx.array, mx.array]:
        b, t, h, w = shape
        args_t = self._tables.t[pos[0]] / float(scale_factor[0])
        args_h = self._tables.h[pos[1]] / float(scale_factor[1])
        args_w = self._tables.w[pos[2]] / float(scale_factor[2])

        args_t = mx.broadcast_to(args_t.reshape(1, t, 1, 1, -1), (b, t, h, w, args_t.shape[-1]))
        args_h = mx.broadcast_to(args_h.reshape(1, 1, h, 1, -1), (b, t, h, w, args_h.shape[-1]))
        args_w = mx.broadcast_to(args_w.reshape(1, 1, 1, w, -1), (b, t, h, w, args_w.shape[-1]))

        args = mx.concatenate([args_t, args_h, args_w], axis=-1).reshape(b, t * h * w, 1, -1)
        return mx.cos(args), mx.sin(args)


class Kandinsky5Modulation(nn.Module):
    """SiLU + Linear AdaLN parameter predictor (kept in fp32)."""

    def __init__(self, time_dim: int, model_dim: int, num_params: int) -> None:
        super().__init__()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(nn.silu(x))


def _apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply 2x2 interleaved rotary embeddings in float32 and cast back to `x.dtype`."""
    x_f = x.astype(mx.float32)
    x_even = x_f[..., 0::2]
    x_odd = x_f[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return mx.stack([out_even, out_odd], axis=-1).reshape(x.shape).astype(x.dtype)


class Kandinsky5Attention(nn.Module):
    """Multi-head self-attention with float32 QK RMSNorm and 3D RoPE."""

    def __init__(self, num_channels: int, head_dim: int) -> None:
        super().__init__()
        if num_channels % head_dim != 0:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by head_dim ({head_dim})")
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        self.to_query = nn.Linear(num_channels, num_channels, bias=True)
        self.to_key = nn.Linear(num_channels, num_channels, bias=True)
        self.to_value = nn.Linear(num_channels, num_channels, bias=True)
        self.query_norm = nn.RMSNorm(head_dim, eps=FP32_RMSNORM_EPS)
        self.key_norm = nn.RMSNorm(head_dim, eps=FP32_RMSNORM_EPS)
        self.out_layer = nn.Linear(num_channels, num_channels, bias=True)

    def __call__(self, hidden_states: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        b, n, _ = hidden_states.shape
        q = self.to_query(hidden_states).reshape(b, n, self.num_heads, self.head_dim)
        k = self.to_key(hidden_states).reshape(b, n, self.num_heads, self.head_dim)
        v = self.to_value(hidden_states).reshape(b, n, self.num_heads, self.head_dim)

        q = self.query_norm(q.astype(mx.float32)).astype(q.dtype)
        k = self.key_norm(k.astype(mx.float32)).astype(k.dtype)

        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(b, n, self.num_heads * self.head_dim)
        return self.out_layer(out)


class Kandinsky5FeedForward(nn.Module):
    """Bias-free GELU feedforward block."""

    def __init__(self, dim: int, ff_dim: int) -> None:
        super().__init__()
        self.in_layer = nn.Linear(dim, ff_dim, bias=False)
        self.activation = nn.GELU(approx="none")
        self.out_layer = nn.Linear(ff_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(self.activation(self.in_layer(x)))


class KandinskyImageSRBakedBlock(nn.Module):
    """Kandinsky 5 visual block with zero-text cross-attention replaced by `xattn_bias_table`."""

    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int, num_timesteps: int) -> None:
        super().__init__()
        self.visual_modulation = Kandinsky5Modulation(time_dim, model_dim, 9)
        self.self_attention_norm = nn.LayerNorm(model_dim, eps=1e-5, affine=False)
        self.self_attention = Kandinsky5Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, eps=1e-5, affine=False)
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
        self.xattn_bias_table = mx.zeros((num_timesteps, model_dim), dtype=mx.float32)

    def __call__(
        self,
        visual_embed: mx.array,
        time_embed: mx.array,
        cos: mx.array,
        sin: mx.array,
        timestep_indices: mx.array,
    ) -> mx.array:
        mod = self.visual_modulation(time_embed)[:, None, :]
        self_attn_params, _, ff_params = mx.split(mod, 3, axis=-1)

        shift, scale, gate = mx.split(self_attn_params, 3, axis=-1)
        visual_out = (
            self.self_attention_norm(visual_embed.astype(mx.float32)) * (scale.astype(mx.float32) + 1.0)
            + shift.astype(mx.float32)
        ).astype(visual_embed.dtype)
        visual_out = self.self_attention(visual_out, cos, sin)
        visual_embed = (
            visual_embed.astype(mx.float32) + gate.astype(mx.float32) * visual_out.astype(mx.float32)
        ).astype(visual_embed.dtype)

        baked_bias = self.xattn_bias_table[timestep_indices][:, None, :]
        visual_embed = (visual_embed.astype(mx.float32) + baked_bias.astype(mx.float32)).astype(visual_embed.dtype)

        shift, scale, gate = mx.split(ff_params, 3, axis=-1)
        visual_out = (
            self.feed_forward_norm(visual_embed.astype(mx.float32)) * (scale.astype(mx.float32) + 1.0)
            + shift.astype(mx.float32)
        ).astype(visual_embed.dtype)
        visual_out = self.feed_forward(visual_out)
        return (
            visual_embed.astype(mx.float32) + gate.astype(mx.float32) * visual_out.astype(mx.float32)
        ).astype(visual_embed.dtype)


class Kandinsky5OutLayer(nn.Module):
    """AdaLN output projection and patch unflatten."""

    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.modulation = Kandinsky5Modulation(time_dim, model_dim, 2)
        self.norm = nn.LayerNorm(model_dim, eps=1e-5, affine=False)
        self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def __call__(self, visual_embed: mx.array, time_embed: mx.array) -> mx.array:
        shift, scale = mx.split(self.modulation(time_embed)[:, None, None, None, :], 2, axis=-1)
        visual_embed = (
            self.norm(visual_embed.astype(mx.float32)) * (scale.astype(mx.float32) + 1.0)
            + shift.astype(mx.float32)
        ).astype(visual_embed.dtype)
        x = self.out_layer(visual_embed)
        b, t, h, w, _ = x.shape
        pt, ph, pw = self.patch_size
        x = x.reshape(b, t, h, w, -1, pt, ph, pw)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, t * pt, h * ph, w * pw, -1)


class KandinskyImageSRBakedTransformer3DModel(nn.Module):
    """Pure-MLX Kandinsky 5 ImageSR DiT with pre-baked zero-text conditioning tables."""

    def __init__(self, config: TransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or TransformerConfig()
        if not self.config.baked_timesteps:
            raise ValueError("baked_timesteps must not be empty")
        if self.config.attention_type != "regular":
            raise ValueError("baked ImageSR transformer supports regular attention only")

        head_dim = sum(self.config.axes_dims)
        visual_embed_dim = (
            2 * self.config.in_visual_dim + 1 if self.config.visual_cond else self.config.in_visual_dim
        )
        self.visual_embeddings = Kandinsky5VisualEmbeddings(
            visual_embed_dim, self.config.model_dim, self.config.patch_size
        )
        self.visual_rope_embeddings = Kandinsky5RoPE3D(self.config.axes_dims)
        self.visual_transformer_blocks = [
            KandinskyImageSRBakedBlock(
                self.config.model_dim,
                self.config.time_dim,
                self.config.ff_dim,
                head_dim,
                len(self.config.baked_timesteps),
            )
            for _ in range(self.config.num_visual_blocks)
        ]
        self.out_layer = Kandinsky5OutLayer(
            self.config.model_dim,
            self.config.time_dim,
            self.config.out_visual_dim,
            self.config.patch_size,
        )
        self.time_embed_table = mx.zeros((len(self.config.baked_timesteps), self.config.time_dim), dtype=mx.float32)

    @property
    def dtype(self) -> mx.Dtype:
        return self.visual_embeddings.in_layer.weight.dtype

    def _timestep_indices(self, timestep: mx.array) -> mx.array:
        requested = timestep.astype(mx.float32) / 1000.0
        available = mx.array(self.config.baked_timesteps, dtype=mx.float32)
        diffs = mx.abs(requested[:, None] - available[None, :])
        indices = mx.argmin(diffs, axis=1)
        distances = mx.min(diffs, axis=1)
        if bool(mx.any(distances > 1e-6)):
            bad = [float(v) for v in np.asarray(requested).tolist()]
            raise ValueError(f"timesteps {bad} are not baked; available values: {list(self.config.baked_timesteps)}")
        return indices

    def __call__(
        self,
        hidden_states: mx.array,
        timestep: mx.array,
        visual_rope_pos: tuple[mx.array, mx.array, mx.array] | None = None,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> mx.array:
        b, t, h, w, _ = hidden_states.shape
        expected = self.config.baked_latent_size
        if (h, w) != (expected, expected):
            raise ValueError(f"baked transformer expects {expected}x{expected} latents, got {(h, w)}")

        timestep_indices = self._timestep_indices(timestep)
        time_embed = self.time_embed_table[timestep_indices]
        visual_embed = self.visual_embeddings(hidden_states.astype(self.dtype))
        visual_shape = visual_embed.shape[:-1]

        if visual_rope_pos is None:
            pt, ph, pw = self.config.patch_size
            visual_rope_pos = (
                mx.arange(t // pt, dtype=mx.int32),
                mx.arange(h // ph, dtype=mx.int32),
                mx.arange(w // pw, dtype=mx.int32),
            )

        cos, sin = self.visual_rope_embeddings(visual_shape, visual_rope_pos, scale_factor)
        visual_embed = visual_embed.reshape(b, math.prod(visual_shape[1:]), -1)

        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, time_embed, cos, sin, timestep_indices)

        visual_embed = visual_embed.reshape(*visual_shape, -1)
        return self.out_layer(visual_embed, time_embed)
