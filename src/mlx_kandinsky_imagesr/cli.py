"""Command-line interface (`mlx-kandinsky-sr`) for Kandinsky ImageSR 2.0 on MLX."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mlx.core as mx

from mlx_kandinsky_imagesr.config import DEFAULT_REPO_ID
from mlx_kandinsky_imagesr.pipeline import KandinskyImageSRPipeline

DTYPE_MAP: dict[str, mx.Dtype] = {
    "bf16": mx.bfloat16,
    "fp16": mx.float16,
    "fp32": mx.float32,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-kandinsky-sr",
        description="Super-resolve images 2x or 4x using Kandinsky ImageSR 2.0 on pure Apple Silicon MLX.",
    )
    parser.add_argument("input", type=Path, help="Input image path.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output image path.")
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face repo id or local snapshot directory (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--upscale-factor",
        type=int,
        choices=(2, 4),
        default=4,
        help="Super-resolution factor (2 or 4, default: 4).",
    )
    parser.add_argument(
        "--creativity",
        type=int,
        choices=range(0, 9),
        default=None,
        help="Calibrated creativity level 0..8 (mutually exclusive with --one-step-t).",
    )
    parser.add_argument(
        "--one-step-t",
        type=float,
        default=None,
        help="Baked flow timestep (mutually exclusive with --creativity).",
    )
    parser.add_argument(
        "--quantize",
        choices=("none", "8bit", "4bit"),
        default="none",
        help="Optional transformer linear quantization (default: none).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Transformer compute/weight dtype before quantization (default: bf16).",
    )
    parser.add_argument(
        "--vae-dtype",
        choices=("auto", "fp32", "bf16"),
        default="auto",
        help="VAE dtype ('auto' uses bf16 when --dtype bf16, else fp32).",
    )
    parser.add_argument(
        "--tile-batch-size",
        type=int,
        default=1,
        help="Number of 1024px tiles to evaluate per batch (default: 1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file does not exist: {args.input}")

    t_load0 = time.perf_counter()
    vae_dtype = None if args.vae_dtype == "auto" else DTYPE_MAP[args.vae_dtype]
    pipe = KandinskyImageSRPipeline.from_pretrained(
        args.model,
        dtype=DTYPE_MAP[args.dtype],
        vae_dtype=vae_dtype,
        quantize=args.quantize,
    )
    load_s = time.perf_counter() - t_load0

    mx.reset_peak_memory()
    t_inf0 = time.perf_counter()
    result = pipe(
        args.input,
        upscale_factor=args.upscale_factor,
        one_step_t=args.one_step_t,
        creativity=args.creativity,
        tile_batch_size=args.tile_batch_size,
        output_type="pil",
    )
    infer_s = time.perf_counter() - t_inf0
    peak_gb = mx.get_peak_memory() / 1e9

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_img = result.images[0]
    out_img.save(args.output)
    print(
        f"Saved {args.output} ({out_img.width}x{out_img.height}, x{args.upscale_factor}) | "
        f"load={load_s:.2f}s infer={infer_s:.2f}s peak_metal={peak_gb:.2f} GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
