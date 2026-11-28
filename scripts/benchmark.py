#!/usr/bin/env python3
"""Benchmark pure-MLX Kandinsky ImageSR 2.0 across bf16, 8-bit, and 4-bit on Apple Silicon."""

from __future__ import annotations

import json
import pathlib
import statistics
import subprocess
import time

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_kandinsky_imagesr import KandinskyImageSRPipeline
from mlx_kandinsky_imagesr.tiling import tile_positions

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "outputs" / "benchmark_m3max.json"


def chip_name() -> str:
    return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()


def make_synthetic_image(side: int) -> Image.Image:
    yy, xx = np.mgrid[0:side, 0:side]
    arr = np.stack(
        [
            0.5 + 0.4 * np.sin(xx * 0.08) * np.cos(yy * 0.07),
            0.5 + 0.4 * np.cos(xx * 0.05 + yy * 0.06),
            0.25 + 0.55 * (xx / max(side, 1)),
        ],
        axis=-1,
    ).clip(0.0, 1.0)
    return Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")


def count_tiles(input_side: int, upscale_factor: int, tile_size: int = 1024, overlap: float = 0.25) -> tuple[int, int]:
    lq_tile = tile_size // upscale_factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    n = len(tile_positions(max(input_side, lq_tile), lq_tile, stride))
    return n, n


def bench_variant(quantize: str, cases: list[tuple[int, int]], *, runs: int = 1) -> list[dict]:
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    pipe = KandinskyImageSRPipeline.from_pretrained(
        "kandinskylab/Kandinsky-ImageSR-2.0",
        dtype=mx.bfloat16,
        vae_dtype=mx.float32,
        quantize=quantize,  # type: ignore[arg-type]
    )
    load_s = time.perf_counter() - t0
    load_peak_gb = mx.get_peak_memory() / 1e9

    # Single-tile warmup to compile Metal shaders
    warmup_img = make_synthetic_image(256)
    _ = pipe(warmup_img, upscale_factor=4, output_type="mx")
    mx.eval(_.images)

    records: list[dict] = []
    for input_side, factor in cases:
        img = make_synthetic_image(input_side)
        grid_h, grid_w = count_tiles(input_side, factor)
        num_tiles = grid_h * grid_w
        mx.reset_peak_memory()
        times = []
        for _ in range(runs):
            t1 = time.perf_counter()
            out = pipe(img, upscale_factor=factor, output_type="mx")
            mx.eval(out.images)
            times.append(time.perf_counter() - t1)
        peak_gb = mx.get_peak_memory() / 1e9
        med_s = float(statistics.median(times))
        records.append(
            {
                "quantize": quantize,
                "precision": f"bf16+{quantize}" if quantize != "none" else "bf16",
                "input_resolution": f"{input_side}x{input_side}",
                "upscale_factor": factor,
                "output_resolution": f"{input_side * factor}x{input_side * factor}",
                "tile_grid": f"{grid_h}x{grid_w}",
                "num_tiles": num_tiles,
                "load_seconds": round(load_s, 3),
                "load_peak_memory_gb": round(load_peak_gb, 3),
                "median_seconds": round(med_s, 3),
                "per_tile_seconds": round(med_s / num_tiles, 3),
                "run_seconds": [round(t, 3) for t in times],
                "peak_memory_gb": round(peak_gb, 3),
            }
        )
        print(
            f"[{quantize:4s}] {input_side}->{input_side * factor} (x{factor}, {grid_h}x{grid_w}={num_tiles} tiles): "
            f"total={med_s:.2f}s ({med_s / num_tiles:.2f}s/tile), peak={peak_gb:.2f} GB",
            flush=True,
        )
    del pipe
    mx.clear_cache()
    return records


def main() -> None:
    cases = [
        (512, 4),
        (1024, 2),
        (1024, 4),
    ]
    all_records: list[dict] = []
    for quant in ("none", "8bit", "4bit"):
        all_records.extend(bench_variant(quant, cases, runs=1))

    payload = {
        "device": chip_name(),
        "mlx_version": mx.__version__,
        "vae_dtype": "float32",
        "benchmarks": all_records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
