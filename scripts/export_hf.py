#!/usr/bin/env python3
"""Export pre-converted MLX (bf16, 8bit, 4bit) Kandinsky ImageSR 2.0 checkpoints and upload to Hugging Face."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time

import mlx.core as mx
import numpy as np
from huggingface_hub import HfApi
from PIL import Image

from mlx_kandinsky_imagesr import KandinskyImageSRPipeline
from mlx_kandinsky_imagesr.config import DEFAULT_REPO_ID
from mlx_kandinsky_imagesr.weights import (
    export_mlx_checkpoint,
    load_configs,
    load_transformer,
    load_vae,
    resolve_model_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
GITHUB_URL = "https://github.com/vanch007/mlx-kandinsky-imagesr-2"
UPSTREAM_URL = "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0"

VARIANTS = [
    ("none", "Kandinsky-ImageSR-2.0-mlx-bf16", "bfloat16", "Full bfloat16 transformer (~10.2 GB) + FLUX 16-ch VAE (~0.17 GB)."),
    ("8bit", "Kandinsky-ImageSR-2.0-mlx-8bit", "8-bit quantized (group_size=64)", "8-bit MLX affine quantized transformer (attention & FFN) + fp32 modulation/tables + FLUX 16-ch VAE."),
    ("4bit", "Kandinsky-ImageSR-2.0-mlx-4bit", "4-bit quantized (group_size=64)", "4-bit MLX affine quantized transformer (attention & FFN) + fp32 modulation/tables + FLUX 16-ch VAE (~4.6 GB total)."),
]


def dir_size_gb(path: pathlib.Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e9


def build_model_card(
    repo_id: str,
    quantize: str,
    title_desc: str,
    size_gb: float,
    bench_rows: list[dict],
    parity_data: dict,
) -> str:
    tag_prec = "bf16" if quantize == "none" else quantize
    key_parity = "bf16" if quantize == "none" else f"bf16_{quantize}"
    p_x4 = parity_data.get("end_to_end_pipeline", {}).get(key_parity, {}).get("pipeline_x4", {})
    p_line = (
        f"- **PyTorch Reference Parity (`x4`, `256→1024`)**: Cosine `{p_x4['cosine_sim']:.7f}` · "
        f"PSNR `{p_x4['psnr_db']:.2f} dB` · SSIM `{p_x4['ssim']:.6f}`"
        if p_x4
        else ""
    )

    bench_md = ""
    if bench_rows:
        lines = [
            "| Resolution | Upscale | Tile Grid | Time (M3 Max) | Per Tile | Peak Metal RAM |",
            "|---|:---:|:---:|---:|---:|---:|",
        ]
        for r in bench_rows:
            lines.append(
                f"| `{r['input_resolution']} → {r['output_resolution']}` | ×{r['upscale_factor']} | "
                f"{r['tile_grid']} ({r['num_tiles']}) | {r['median_seconds']:.2f} s | "
                f"{r['per_tile_seconds']:.2f} s | {r['peak_memory_gb']:.2f} GB |"
            )
        bench_md = "\n".join(lines)

    return f"""---
library_name: mlx
license: mit
base_model:
- kandinskylab/Kandinsky-ImageSR-2.0
pipeline_tag: image-to-image
tags:
- mlx
- apple-silicon
- super-resolution
- kandinsky
- image-sr
- {tag_prec}
---

# {repo_id.split('/')[-1]}

Pure Apple Silicon MLX conversion of [`kandinskylab/Kandinsky-ImageSR-2.0`]({UPSTREAM_URL}) (**{title_desc}**) for [`mlx-kandinsky-imagesr-2`]({GITHUB_URL}).

- **Format**: Native MLX safetensors (NHWC VAE weights + pre-converted Transformer, zero PyTorch/Diffusers runtime)
- **Total Checkpoint Size**: `{size_gb:.2f} GB`
- **Precision**: `{tag_prec}` (`fp32` AdaLN modulation, baked conditioning tables, and `force_upcast=true` VAE compute)
{p_line}

![Before/After Showcase](assets/demo_showcase_grid.png)

## Quick Start

```bash
git clone {GITHUB_URL}.git
cd mlx-kandinsky-imagesr-2
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .

# CLI super-resolution (downloads this exact {tag_prec} checkpoint)
.venv/bin/mlx-kandinsky-sr assets/samples/01_portrait_256.png \\
  -o outputs/portrait_4x.png \\
  --model {repo_id} \\
  --upscale-factor 4 --creativity 4
```

```python
from mlx_kandinsky_imagesr import KandinskyImageSRPipeline

pipe = KandinskyImageSRPipeline.from_pretrained("{repo_id}")
result = pipe("assets/samples/01_portrait_256.png", upscale_factor=4, creativity=4)
result.images[0].save("portrait_4x.png")
```

## Apple M3 Max Benchmarks

Measured on Apple M3 Max (128 GB), MLX `0.32.5`, `vae_dtype=float32`, `tile_batch_size=1`:

{bench_md}

## All Quantization Variants

| Repo | Quantization | Size | Recommended For |
|---|---|---:|---|
| [`vanch007/Kandinsky-ImageSR-2.0-mlx-bf16`](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-bf16) | `bf16` | ~10.4 GB | Max fidelity (32 GB+ Unified Memory) |
| [`vanch007/Kandinsky-ImageSR-2.0-mlx-8bit`](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-8bit) | `8bit` (g64) | ~6.7 GB | Near-lossless speed/memory balance (24 GB+ Macs) |
| [`vanch007/Kandinsky-ImageSR-2.0-mlx-4bit`](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-4bit) | `4bit` (g64) | ~4.6 GB | Compact footprint (16 GB+ Macs) |

## License

MIT License (matching [`kandinskylab/Kandinsky-ImageSR-2.0`]({UPSTREAM_URL})). The bundled FLUX-compatible 16-channel VAE follows the Apache-2.0 license of `black-forest-labs/FLUX.1-schnell`.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=pathlib.Path, default=pathlib.Path("/tmp/hf_exports"))
    parser.add_argument("--namespace", default="vanch007")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--variants", nargs="+", default=["none", "8bit", "4bit"], choices=["none", "8bit", "4bit"])
    args = parser.parse_args()

    src_dir = resolve_model_dir(DEFAULT_REPO_ID)
    pipeline_cfg, transformer_cfg, vae_cfg = load_configs(src_dir)
    bench_data = json.loads((ROOT / "outputs" / "benchmark_m3max.json").read_text(encoding="utf-8"))
    parity_data = json.loads((ROOT / "outputs" / "parity_report.json").read_text(encoding="utf-8"))

    # Copy demo visuals into each exported HF repo so model card renders immediately
    demo_files = [
        ROOT / "outputs" / "demo_showcase_grid.png",
        ROOT / "outputs" / "demo_compare_portrait.png",
        ROOT / "outputs" / "demo_compare_architecture.png",
        ROOT / "outputs" / "demo_compare_cat.png",
        ROOT / "outputs" / "demo_compare_typography.png",
        ROOT / "outputs" / "demo_sr_comparison_15s.mp4",
    ]
    sample_img = Image.open(ROOT / "assets" / "samples" / "01_portrait_256.png").convert("RGB")

    api = HfApi() if args.upload else None

    for quant, repo_name, prec_label, title_desc in VARIANTS:
        if quant not in args.variants:
            continue
        repo_id = f"{args.namespace}/{repo_name}"
        export_dir = args.out_root / repo_name
        if export_dir.exists():
            shutil.rmtree(export_dir)

        print(f"\n=== Exporting {repo_id} ({quant}) ===", flush=True)
        mx.clear_cache()
        t0 = time.perf_counter()
        vae = load_vae(src_dir, vae_cfg, dtype=mx.float32)
        tf = load_transformer(src_dir, transformer_cfg, dtype=mx.bfloat16, quantize=quant)  # type: ignore[arg-type]
        export_mlx_checkpoint(
            tf,
            vae,
            pipeline_cfg,
            export_dir,
            quantize=quant,  # type: ignore[arg-type]
            save_vae_dtype=mx.bfloat16,
        )
        del tf, vae
        mx.clear_cache()

        assets_out = export_dir / "assets"
        assets_out.mkdir(parents=True, exist_ok=True)
        for df in demo_files:
            if df.is_file():
                shutil.copy2(df, assets_out / df.name)

        size_gb = dir_size_gb(export_dir)
        bench_rows = [r for r in bench_data.get("benchmarks", []) if r["quantize"] == quant]
        (export_dir / "README.md").write_text(
            build_model_card(repo_id, quant, title_desc, size_gb, bench_rows, parity_data),
            encoding="utf-8",
        )
        print(f"Exported {export_dir} ({size_gb:.2f} GB) in {time.perf_counter() - t0:.2f}s", flush=True)

        # Smoke-test reload & inference directly from exported directory
        t_reload = time.perf_counter()
        pipe = KandinskyImageSRPipeline.from_pretrained(export_dir)
        out = pipe(sample_img, upscale_factor=4, creativity=4, output_type="np").images
        assert out.shape == (1, 1024, 1024, 3) and np.isfinite(out).all()
        print(f"Verified reload + x4 inference from {export_dir} in {time.perf_counter() - t_reload:.2f}s", flush=True)
        del pipe
        mx.clear_cache()

        if api is not None:
            print(f"Uploading {repo_id} to Hugging Face Hub...", flush=True)
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(export_dir),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {prec_label} MLX conversion of Kandinsky-ImageSR-2.0",
            )
            print(f"Uploaded https://huggingface.co/{repo_id}", flush=True)
            shutil.rmtree(export_dir)
            print(f"Cleaned temporary export dir {export_dir}", flush=True)


if __name__ == "__main__":
    main()
