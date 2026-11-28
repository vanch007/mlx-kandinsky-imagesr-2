"""Pure-MLX implementation of `KandinskyImageSRBakedTransformer3DModel`."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_kandinsky_imagesr.config import TransformerConfig

FP32_RMSNORM_EPS = float(np.finfo(np.float32).eps)

_FUSED_QKV_ROPE_SOURCE = """
uint p = thread_position_in_threadgroup.x; // 0..(HALF_D - 1)
uint nh = threadgroup_position_in_grid.x;  // 0..(B * N * H - 1)
uint bn = nh / H;
uint h = nh % H;
uint n = bn % N;
uint b = bn / N;
uint row_base = bn * (3 * C);
uint h_off = h * D;
uint d0 = p * 2;
uint d1 = d0 + 1;

float q0 = (float)qkv[row_base + h_off + d0] + (float)b_qkv[h_off + d0];
float q1 = (float)qkv[row_base + h_off + d1] + (float)b_qkv[h_off + d1];
float k0 = (float)qkv[row_base + C + h_off + d0] + (float)b_qkv[C + h_off + d0];
float k1 = (float)qkv[row_base + C + h_off + d1] + (float)b_qkv[C + h_off + d1];
float v0 = (float)qkv[row_base + 2 * C + h_off + d0] + (float)b_qkv[2 * C + h_off + d0];
float v1 = (float)qkv[row_base + 2 * C + h_off + d1] + (float)b_qkv[2 * C + h_off + d1];

threadgroup float sq_q[HALF_D];
threadgroup float sq_k[HALF_D];
sq_q[p] = q0 * q0 + q1 * q1;
sq_k[p] = k0 * k0 + k1 * k1;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint stride = HALF_D / 2; stride > 0; stride >>= 1) {
    if (p < stride) {
        sq_q[p] += sq_q[p + stride];
        sq_k[p] += sq_k[p + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float inv_q = rsqrt(sq_q[0] / (float)D + 1.1920929e-7f);
float inv_k = rsqrt(sq_k[0] / (float)D + 1.1920929e-7f);

q0 = q0 * inv_q * (float)qw[d0];
q1 = q1 * inv_q * (float)qw[d1];
k0 = k0 * inv_k * (float)kw[d0];
k1 = k1 * inv_k * (float)kw[d1];

float c = (float)cos[n * HALF_D + p];
float s = (float)sin[n * HALF_D + p];

uint out_base = ((b * H + h) * N + n) * D;
q_out[out_base + d0] = (T)(q0 * c - q1 * s);
q_out[out_base + d1] = (T)(q0 * s + q1 * c);
k_out[out_base + d0] = (T)(k0 * c - k1 * s);
k_out[out_base + d1] = (T)(k0 * s + k1 * c);
v_out[out_base + d0] = (T)v0;
v_out[out_base + d1] = (T)v1;
"""

_FUSED_QKV_ROPE_KERNEL = mx.fast.metal_kernel(
    name="kandinsky_fused_qkv_bias_rmsnorm_rope_transpose",
    input_names=["qkv", "b_qkv", "qw", "kw", "cos", "sin"],
    output_names=["q_out", "k_out", "v_out"],
    source=_FUSED_QKV_ROPE_SOURCE,
)


@mx.compile
def _fast_adaln(x: mx.array, shift: mx.array, scale_plus_one: mx.array) -> mx.array:
    x_f = x.astype(mx.float32)
    return (mx.fast.layer_norm(x_f, None, None, 1e-5) * scale_plus_one + shift).astype(x.dtype)


@mx.compile
def _fast_res_bias(x: mx.array, gate: mx.array, y: mx.array, folded_bias: mx.array) -> mx.array:
    return (x.astype(mx.float32) + gate * y.astype(mx.float32) + folded_bias).astype(x.dtype)


@mx.compile
def _fast_res(x: mx.array, gate: mx.array, y: mx.array) -> mx.array:
    return (x.astype(mx.float32) + gate * y.astype(mx.float32)).astype(x.dtype)


@mx.compile
def _fast_gelu(x: mx.array) -> mx.array:
    return nn.gelu(x)


def _expand_batch_mod(arr: mx.array, batch: int, seq_len: int) -> mx.array:
    if batch == 1:
        return arr
    return mx.repeat(arr, seq_len, axis=0)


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
        self._fast_cache: SimpleNamespace | None = None

    @property
    def dtype(self) -> mx.Dtype:
        return self.visual_embeddings.in_layer.weight.dtype

    def _can_use_fast_path(self) -> bool:
        dt = self.dtype
        if dt not in (mx.bfloat16, mx.float16):
            return False
        head_dim = sum(self.config.axes_dims)
        half_dim = head_dim // 2
        if head_dim % 2 != 0 or half_dim == 0 or (half_dim & (half_dim - 1)) != 0 or half_dim > 128:
            return False
        return all(
            type(blk.self_attention.to_query) is nn.Linear
            and type(blk.self_attention.to_key) is nn.Linear
            and type(blk.self_attention.to_value) is nn.Linear
            and type(blk.self_attention.out_layer) is nn.Linear
            and type(blk.feed_forward.in_layer) is nn.Linear
            and type(blk.feed_forward.out_layer) is nn.Linear
            for blk in self.visual_transformer_blocks
        )

    def _get_fast_blocks(self) -> list[tuple[mx.array, ...]]:
        dt = self.dtype
        sig = (
            dt,
            tuple(id(blk.self_attention.to_query.weight) for blk in self.visual_transformer_blocks),
            tuple(id(blk.self_attention.to_key.weight) for blk in self.visual_transformer_blocks),
            tuple(id(blk.self_attention.to_value.weight) for blk in self.visual_transformer_blocks),
            tuple(id(blk.self_attention.out_layer.weight) for blk in self.visual_transformer_blocks),
            tuple(id(blk.feed_forward.in_layer.weight) for blk in self.visual_transformer_blocks),
            tuple(id(blk.feed_forward.out_layer.weight) for blk in self.visual_transformer_blocks),
        )
        if self._fast_cache is not None and self._fast_cache.sig == sig:
            return self._fast_cache.blocks

        blocks_data: list[tuple[mx.array, ...]] = []
        for blk in self.visual_transformer_blocks:
            att = blk.self_attention
            w_qkv = mx.concatenate([att.to_query.weight, att.to_key.weight, att.to_value.weight], axis=0)
            b_qkv = mx.concatenate([att.to_query.bias, att.to_key.bias, att.to_value.bias], axis=0).astype(mx.float32)
            blocks_data.append(
                (
                    w_qkv.T,
                    b_qkv,
                    att.query_norm.weight.astype(mx.float32),
                    att.key_norm.weight.astype(mx.float32),
                    att.out_layer.weight.T,
                    att.out_layer.bias.astype(mx.float32),
                    blk.feed_forward.in_layer.weight.T,
                    blk.feed_forward.out_layer.weight.T,
                )
            )
        mx.eval(blocks_data)
        self._fast_cache = SimpleNamespace(sig=sig, blocks=blocks_data)
        return blocks_data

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
        seq_len = math.prod(visual_shape[1:])

        if self._can_use_fast_path():
            dt = self.dtype
            head_dim = sum(self.config.axes_dims)
            half_dim = head_dim // 2
            num_heads = self.config.model_dim // head_dim
            scale_sdpa = head_dim**-0.5
            cos_f = cos[0].reshape(seq_len, half_dim)
            sin_f = sin[0].reshape(seq_len, half_dim)
            ve2 = visual_embed.reshape(b * seq_len, self.config.model_dim)
            fast_blocks = self._get_fast_blocks()

            for blk, (w_qkv_t, b_qkv, qw, kw, ow_t, ob, f1w_t, f2w_t) in zip(
                self.visual_transformer_blocks, fast_blocks
            ):
                mod = blk.visual_modulation(time_embed).astype(mx.float32)
                sa_p, _, ff_p = mx.split(mod, 3, axis=-1)
                sh1, sc1, gt1 = mx.split(sa_p, 3, axis=-1)
                sh2, sc2, gt2 = mx.split(ff_p, 3, axis=-1)
                xb = blk.xattn_bias_table[timestep_indices].astype(mx.float32)
                ob_folded = gt1 * ob + xb

                h1 = _fast_adaln(
                    ve2,
                    _expand_batch_mod(sh1, b, seq_len),
                    _expand_batch_mod(sc1 + 1.0, b, seq_len),
                )
                qkv = h1 @ w_qkv_t
                q, k, v = _FUSED_QKV_ROPE_KERNEL(
                    inputs=[qkv, b_qkv, qw, kw, cos_f, sin_f],
                    template=[
                        ("T", dt),
                        ("H", num_heads),
                        ("N", seq_len),
                        ("D", head_dim),
                        ("HALF_D", half_dim),
                        ("C", self.config.model_dim),
                    ],
                    grid=(b * seq_len * num_heads * half_dim, 1, 1),
                    threadgroup=(half_dim, 1, 1),
                    output_shapes=[
                        (b, num_heads, seq_len, head_dim),
                        (b, num_heads, seq_len, head_dim),
                        (b, num_heads, seq_len, head_dim),
                    ],
                    output_dtypes=[dt, dt, dt],
                )
                attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale_sdpa)
                out2 = attn_out.transpose(0, 2, 1, 3).reshape(b * seq_len, self.config.model_dim) @ ow_t
                ve2 = _fast_res_bias(
                    ve2,
                    _expand_batch_mod(gt1, b, seq_len),
                    out2,
                    _expand_batch_mod(ob_folded, b, seq_len),
                )

                h2 = _fast_adaln(
                    ve2,
                    _expand_batch_mod(sh2, b, seq_len),
                    _expand_batch_mod(sc2 + 1.0, b, seq_len),
                )
                ff = _fast_gelu(h2 @ f1w_t) @ f2w_t
                ve2 = _fast_res(ve2, _expand_batch_mod(gt2, b, seq_len), ff)

            visual_embed = ve2.reshape(*visual_shape, self.config.model_dim)
            return self.out_layer(visual_embed, time_embed)

        visual_embed = visual_embed.reshape(b, seq_len, -1)

        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, time_embed, cos, sin, timestep_indices)

        visual_embed = visual_embed.reshape(*visual_shape, -1)
        return self.out_layer(visual_embed, time_embed)
