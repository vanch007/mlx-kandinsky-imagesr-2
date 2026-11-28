# MLX Kandinsky ImageSR 2.0

Pure Apple Silicon MLX port of [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT) — 2× and 4× one-step flow image super-resolution running natively on Metal with **zero PyTorch or Diffusers runtime dependency**.

![Before/After Pure MLX Showcase](assets/demo_showcase_grid.png)

## Pre-Converted Hugging Face MLX Models

All quantization levels are ready for direct loading (or you can pass `kandinskylab/Kandinsky-ImageSR-2.0` directly):

| Model Repo | Precision / Quantization | Size | Recommended For |
|---|---|---:|---|
| [`vanch007/Kandinsky-ImageSR-2.0-mlx-bf16`](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-bf16) | `bf16` + `fp32` VAE | ~10.4 GB | Maximum fidelity (32 GB+ Unified Memory) |
| [`vanch007/Kandinsky-ImageSR-2.0-mlx-8bit`](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-8bit) | `8bit` (g64) + `fp32` VAE | ~6.7 GB | Near-lossless quality & memory balance (24 GB+ Macs) |
| [`vanch007/Kandinsky-ImageSR-2.0-mlx-4bit`](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-4bit) | `4bit` (g64) + `fp32` VAE | ~4.6 GB | Compact footprint (16 GB+ Macs) |

## Highlights

- **Pure MLX Architecture (`~4.53B` params, NHWC native)**:
  - `KandinskyImageSRBakedTransformer3DModel`: 50 visual DiT blocks (`model_dim=2560`, `ff_dim=10240`, `patch_size=(1, 2, 2)`), 3D axial RoPE (`axes_dims=(32, 48, 48)`), float32 AdaLN modulation & QK RMSNorm, and pre-baked zero-text conditioning lookup tables (`19` calibrated timesteps).
  - FLUX-compatible 16-channel `AutoencoderKL` (`block_out_channels=(128, 256, 512, 512)`, `scaling_factor=0.3611`) with graph-bounded `fp32` residual evaluation.
  - **1024px Boundary-Aware Hanning Tiling**: Replicate padding for small inputs, bicubic tile upsampling (`nn.Upsample(mode="cubic", align_corners=False)`), and seamless Hanning-window blending.
- **On-the-Fly or Pre-Quantized `8bit` / `4bit`**: Load pre-quantized MLX checkpoints directly (`vanch007/Kandinsky-ImageSR-2.0-mlx-4bit`), or quantize upstream weights on load with `--quantize 8bit` / `--quantize 4bit`.
- **Calibrated Creativity Control**: Supports `creativity` `0..8` at both `×2` (`0.07–0.30`, default `0.15`) and `×4` (`0.17–0.38`, default `0.244`), plus validated `one_step_t` overrides.

## Golden Parity vs PyTorch / Diffusers

Measured against the upstream PyTorch (`fp32` MPS) reference on identical inputs (`outputs/parity_report.json`):

| Benchmark | Precision | `max_abs_diff` | Cosine Sim | PSNR | SSIM |
|---|---|---:|---:|---:|---:|
| VAE Encode (`1024×1024`) | `fp32` | `5.45e-3` | `0.9999999993` | 85.19 dB | — |
| VAE Decode (`128×128×16`) | `fp32` | `1.67e-6` | `0.9999999999999` | 120.00 dB | — |
| Transformer Tile (`128×128×16`) | `fp32` | `7.24e-2` | `0.9999959` | 47.26 dB | — |
| End-to-End `×4` (`256→1024`) | `fp32` | `1.36e-2` | `0.99999995` | 75.36 dB | `0.999993` |
| End-to-End `×2` Tiled (`640×480→1280×960`) | `fp32` | `7.58e-3` | `0.99999996` | 75.95 dB | `0.999996` |
| End-to-End `×4` (`256→1024`) | `bf16` | `1.31e-2` | `0.9999981` | 59.28 dB | `0.999740` |
| End-to-End `×4` (`256→1024`) | `bf16 + 8bit` | `1.58e-2` | `0.9999965` | 56.48 dB | `0.999590` |
| End-to-End `×4` (`256→1024`) | `bf16 + 4bit` | `1.03e-1` | `0.9996446` | 36.31 dB | `0.987985` |

## Apple M3 Max Benchmarks

Measured via `scripts/benchmark.py` (`outputs/benchmark_m3max.json`, Apple M3 Max 128 GB, MLX `0.32.5`, `vae_dtype=float32`, `tile_batch_size=1`):

| Mode | Load Time | Resolution | Tile Grid | Total Time | Per Tile | Peak Metal RAM |
|---|---:|---|---|---:|---:|---:|
| `bf16` | 1.77 s | `512×512 → 2048×2048 (×4)` | 3 × 3 (9) | 133.65 s | 14.85 s | 19.06 GB |
| `bf16` | 1.77 s | `1024×1024 → 2048×2048 (×2)` | 3 × 3 (9) | 121.19 s | 13.47 s | 19.12 GB |
| `bf16` | 1.77 s | `1024×1024 → 4096×4096 (×4)` | 5 × 5 (25) | 408.54 s | 16.34 s | 19.91 GB |
| `8bit` | 1.83 s | `512×512 → 2048×2048 (×4)` | 3 × 3 (9) | 121.54 s | 13.50 s | 16.17 GB |
| `8bit` | 1.83 s | `1024×1024 → 2048×2048 (×2)` | 3 × 3 (9) | 117.92 s | 13.10 s | 20.74 GB |
| `8bit` | 1.83 s | `1024×1024 → 4096×4096 (×4)` | 5 × 5 (25) | 394.76 s | 15.79 s | 20.74 GB |
| `4bit` | 2.10 s | `512×512 → 2048×2048 (×4)` | 3 × 3 (9) | 135.10 s | 15.01 s | 15.71 GB |
| `4bit` | 2.10 s | `1024×1024 → 2048×2048 (×2)` | 3 × 3 (9) | 120.26 s | 13.36 s | 15.77 GB |
| `4bit` | 2.10 s | `1024×1024 → 4096×4096 (×4)` | 5 × 5 (25) | 386.88 s | 15.48 s | 15.77 GB |

## Quickstart

```bash
git clone https://github.com/vanch007/mlx-kandinsky-imagesr-2.git
cd mlx-kandinsky-imagesr-2
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate

# 1. Load pre-quantized 4-bit MLX checkpoint (~4.6 GB download)
mlx-kandinsky-sr assets/samples/01_portrait_256.png \
  -o outputs/portrait_4x_4bit.png \
  --model vanch007/Kandinsky-ImageSR-2.0-mlx-4bit \
  --upscale-factor 4 --creativity 4

# Or load bf16 / 8-bit MLX checkpoints (or upstream kandinskylab/Kandinsky-ImageSR-2.0)
mlx-kandinsky-sr assets/samples/02_architecture_512x320.png \
  -o outputs/arch_4x_bf16.png \
  --model vanch007/Kandinsky-ImageSR-2.0-mlx-bf16 \
  --upscale-factor 4 --creativity 4

# 2. Run unit & roundtrip tests (24 tests)
pytest -v

# 3. Launch local interactive Web A/B Slider Demo
python scripts/web_demo.py --port 7869
```

### Python API

```python
from mlx_kandinsky_imagesr import KandinskyImageSRPipeline

# Directly load pre-quantized MLX checkpoint (bf16, 8bit, or 4bit)
pipe = KandinskyImageSRPipeline.from_pretrained("vanch007/Kandinsky-ImageSR-2.0-mlx-4bit")

result = pipe(
    "assets/samples/01_portrait_256.png",
    upscale_factor=4,
    creativity=4,  # 0..8
)
result.images[0].save("outputs/portrait_4x.png")
```

## License

Code in this repository is licensed under the [MIT License](LICENSE), matching [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr) and `kandinskylab/Kandinsky-ImageSR-2.0`. The bundled FLUX-compatible VAE follows the Apache-2.0 license of `black-forest-labs/FLUX.1-schnell`.
