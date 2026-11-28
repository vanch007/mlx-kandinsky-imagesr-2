"""Pure-MLX FLUX-compatible 16-channel AutoencoderKL (NHWC layout)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from mlx_kandinsky_imagesr.config import VAEConfig


class ResnetBlock2D(nn.Module):
    """2D residual block with PyTorch-compatible GroupNorm and SiLU."""

    def __init__(self, in_channels: int, out_channels: int | None = None, *, groups: int = 32, eps: float = 1e-6) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = nn.GroupNorm(groups, in_channels, eps=eps, affine=True, pytorch_compatible=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=eps, affine=True, pytorch_compatible=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if in_channels != out_channels
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        # Only split intermediate graphs in fp32 so bf16 keeps Metal op fusion while staying memory-safe.
        large = x.dtype == mx.float32 and x.shape[1] >= 256
        h = self.conv1(nn.silu(self.norm1(x)))
        if large:
            mx.eval(h)
        h = self.conv2(nn.silu(self.norm2(h)))
        if large:
            mx.eval(h)
        residual = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        out = residual + h
        if large:
            mx.eval(out)
        return out


class VAEAttention(nn.Module):
    """Mid-block spatial self-attention matching Diffusers `AttnProcessor2_0`."""

    def __init__(self, channels: int, *, num_groups: int = 32, eps: float = 1e-6, heads: int = 1) -> None:
        super().__init__()
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim**-0.5
        self.group_norm = nn.GroupNorm(num_groups, channels, eps=eps, affine=True, pytorch_compatible=True)
        self.to_q = nn.Linear(channels, channels, bias=True)
        self.to_k = nn.Linear(channels, channels, bias=True)
        self.to_v = nn.Linear(channels, channels, bias=True)
        self.to_out = [nn.Linear(channels, channels, bias=True)]

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        b, h, w, c = x.shape
        normed = self.group_norm(x).reshape(b, h * w, c)
        q = self.to_q(normed).reshape(b, h * w, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(normed).reshape(b, h * w, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(normed).reshape(b, h * w, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(b, h * w, c)
        out = self.to_out[0](out).reshape(b, h, w, c)
        return out + residual


class Downsample2D(nn.Module):
    """Asymmetric-pad stride-2 3x3 convolution matching Diffusers VAE encoder downsampling."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])
        return self.conv(x)


class Upsample2D(nn.Module):
    """2x nearest-neighbor upsample followed by 3x3 convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(self.upsample(x))


class DownEncoderBlock2D(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, num_layers: int, add_downsample: bool, groups: int
    ) -> None:
        super().__init__()
        resnets = []
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            resnets.append(ResnetBlock2D(c_in, out_channels, groups=groups))
        self.resnets = resnets
        self.downsamplers = [Downsample2D(out_channels)] if add_downsample else None

    def __call__(self, x: mx.array) -> mx.array:
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                x = downsampler(x)
        if x.shape[1] >= (128 if x.dtype == mx.float32 else 512):
            mx.eval(x)
        return x


class UpDecoderBlock2D(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, num_layers: int, add_upsample: bool, groups: int
    ) -> None:
        super().__init__()
        resnets = []
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            resnets.append(ResnetBlock2D(c_in, out_channels, groups=groups))
        self.resnets = resnets
        self.upsamplers = [Upsample2D(out_channels)] if add_upsample else None

    def __call__(self, x: mx.array) -> mx.array:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x)
        if x.shape[1] >= (128 if x.dtype == mx.float32 else 512):
            mx.eval(x)
        return x


class UNetMidBlock2D(nn.Module):
    def __init__(self, channels: int, *, add_attention: bool, groups: int) -> None:
        super().__init__()
        self.resnets = [
            ResnetBlock2D(channels, channels, groups=groups),
            ResnetBlock2D(channels, channels, groups=groups),
        ]
        self.attentions = [VAEAttention(channels, num_groups=groups, eps=1e-6, heads=1)] if add_attention else [None]

    def __call__(self, x: mx.array) -> mx.array:
        x = self.resnets[0](x)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                x = attn(x)
            x = resnet(x)
        return x


class Encoder(nn.Module):
    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        ch = config.block_out_channels
        self.conv_in = nn.Conv2d(config.in_channels, ch[0], kernel_size=3, stride=1, padding=1)
        down_blocks = []
        out_ch = ch[0]
        for i in range(len(ch)):
            in_ch = out_ch
            out_ch = ch[i]
            is_last = i == len(ch) - 1
            down_blocks.append(
                DownEncoderBlock2D(
                    in_ch,
                    out_ch,
                    num_layers=config.layers_per_block,
                    add_downsample=not is_last,
                    groups=config.norm_num_groups,
                )
            )
        self.down_blocks = down_blocks
        self.mid_block = UNetMidBlock2D(
            ch[-1], add_attention=config.mid_block_add_attention, groups=config.norm_num_groups
        )
        self.conv_norm_out = nn.GroupNorm(config.norm_num_groups, ch[-1], eps=1e-6, affine=True, pytorch_compatible=True)
        self.conv_out = nn.Conv2d(ch[-1], 2 * config.latent_channels, kernel_size=3, stride=1, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        x = nn.silu(self.conv_norm_out(x))
        return self.conv_out(x)


class Decoder(nn.Module):
    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        rev_ch = list(reversed(config.block_out_channels))
        self.conv_in = nn.Conv2d(config.latent_channels, rev_ch[0], kernel_size=3, stride=1, padding=1)
        self.mid_block = UNetMidBlock2D(
            rev_ch[0], add_attention=config.mid_block_add_attention, groups=config.norm_num_groups
        )
        up_blocks = []
        out_ch = rev_ch[0]
        for i in range(len(rev_ch)):
            in_ch = out_ch
            out_ch = rev_ch[i]
            is_last = i == len(rev_ch) - 1
            up_blocks.append(
                UpDecoderBlock2D(
                    in_ch,
                    out_ch,
                    num_layers=config.layers_per_block + 1,
                    add_upsample=not is_last,
                    groups=config.norm_num_groups,
                )
            )
        self.up_blocks = up_blocks
        self.conv_norm_out = nn.GroupNorm(config.norm_num_groups, rev_ch[-1], eps=1e-6, affine=True, pytorch_compatible=True)
        self.conv_out = nn.Conv2d(rev_ch[-1], config.out_channels, kernel_size=3, stride=1, padding=1)

    def __call__(self, z: mx.array) -> mx.array:
        z = self.conv_in(z)
        z = self.mid_block(z)
        for block in self.up_blocks:
            z = block(z)
        z = nn.silu(self.conv_norm_out(z))
        return self.conv_out(z)


class AutoencoderKL(nn.Module):
    """Pure-MLX FLUX 16-channel VAE operating natively on NHWC tensors."""

    def __init__(self, config: VAEConfig | None = None) -> None:
        super().__init__()
        self.config = config or VAEConfig()
        self.encoder = Encoder(self.config)
        self.decoder = Decoder(self.config)

    @property
    def dtype(self) -> mx.Dtype:
        return self.decoder.conv_in.weight.dtype

    def encode_mode(self, x_nhwc: mx.array) -> mx.array:
        """Encode `(B, H, W, 3)` in `[-1, 1]` and return deterministic posterior mode `(B, H//8, W//8, 16)`."""
        moments = self.encoder(x_nhwc.astype(self.dtype))
        mean, _ = mx.split(moments, 2, axis=-1)
        return mean

    def decode(self, z_nhwc: mx.array) -> mx.array:
        """Decode `(B, H_lat, W_lat, 16)` latents to `(B, H, W, 3)` RGB in roughly `[-1, 1]`."""
        return self.decoder(z_nhwc.astype(self.dtype))
