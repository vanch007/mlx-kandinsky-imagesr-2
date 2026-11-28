#!/usr/bin/env python3
"""Generate Before/After comparison PNGs and a 16.0s X-ready speedup + split-wipe MP4 on Pure-MLX Kandinsky ImageSR 2.0."""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import time

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mlx_kandinsky_imagesr import KandinskyImageSRPipeline

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "assets" / "samples"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 30

FONT_BOLD = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]
FONT_REG = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
FONT_MONO = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
]


def load_font(candidates: list[str], size: int, index: int = 0) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size, index=index)
            except Exception:
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    continue
    return ImageFont.load_default()


F_TITLE = load_font(FONT_BOLD, 34, index=1)
F_SUB = load_font(FONT_REG, 18, index=0)
F_STAGE = load_font(FONT_BOLD, 22, index=1)
F_LABEL = load_font(FONT_BOLD, 17, index=1)
F_MONO = load_font(FONT_MONO, 16, index=0)
F_SMALL = load_font(FONT_MONO, 14, index=0)
F_PILL = load_font(FONT_BOLD, 15, index=1)

SHOWCASE_ITEMS = [
    {
        "file": "01_portrait_256.png",
        "key": "portrait",
        "title": "01 / 05 · PORTRAIT RESTORATION",
        "pill": "1. PORTRAIT 4×",
        "color": (56, 189, 248),
        "crop_rel": (0.48, 0.50, 0.36),
    },
    {
        "file": "02_architecture_512x320.png",
        "key": "architecture",
        "title": "02 / 05 · ARCHITECTURE · 6 HANNING TILES",
        "pill": "2. ARCH 4×",
        "color": (16, 185, 129),
        "crop_rel": (0.49, 0.36, 0.28),
    },
    {
        "file": "03_cat_384x256.png",
        "key": "cat",
        "title": "03 / 05 · FUR & WHISKERS RESTORATION",
        "pill": "3. FUR 4×",
        "color": (245, 158, 11),
        "crop_rel": (0.50, 0.42, 0.34),
    },
    {
        "file": "04_typography_table.png",
        "key": "typography",
        "title": "04 / 05 · TYPOGRAPHY & TABLE EDGES",
        "pill": "4. TEXT 4×",
        "color": (167, 139, 250),
        "crop_rel": (0.37, 0.49, 0.36),
    },
]


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_base_stage() -> Image.Image:
    bg = Image.new("RGB", (W, H), (11, 15, 25))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for r, a in [(540, 12), (360, 16), (200, 20)]:
        gd.ellipse((W // 2 - r, int(H * 0.45) - r // 2, W // 2 + r, int(H * 0.45) + r // 2), fill=(56, 189, 248, a))
    bg = Image.alpha_composite(bg.convert("RGBA"), glow).convert("RGB")
    d = ImageDraw.Draw(bg)
    for gx in range(0, W, 80):
        d.line([(gx, 0), (gx, H)], fill=(18, 25, 40), width=1)
    for gy in range(0, H, 80):
        d.line([(0, gy), (W, gy)], fill=(18, 25, 40), width=1)
    d.rounded_rectangle([16, 16, W - 16, H - 16], radius=18, outline=(36, 48, 72), width=2)
    return bg


def fit_box(img: Image.Image, box_w: int, box_h: int) -> tuple[Image.Image, int, int]:
    scale = min(box_w / img.width, box_h / img.height)
    nw = max(1, int(round(img.width * scale)))
    nh = max(1, int(round(img.height * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    return resized, (box_w - nw) // 2, (box_h - nh) // 2


def compute_crop_coords(w: int, h: int, cx_rel: float, cy_rel: float, frac_w: float, target_aspect: float) -> tuple[int, int, int, int]:
    cw = max(64, int(round(w * frac_w)))
    ch = max(64, int(round(cw / target_aspect)))
    if ch > h:
        ch = h
        cw = int(round(ch * target_aspect))
    cx = int(round(w * cx_rel))
    cy = int(round(h * cy_rel))
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return x0, y0, x0 + cw, y0 + ch


def _draw_right_text(d: ImageDraw.ImageDraw, x_right: int, y: int, txt: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, fill: tuple[int, int, int]) -> None:
    bb = d.textbbox((0, 0), txt, font=font)
    d.text((x_right - (bb[2] - bb[0]), y), txt, font=font, fill=fill)


def _draw_centered_pill(
    d: ImageDraw.ImageDraw,
    box: list[int],
    txt: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill_bg: tuple[int, int, int],
    outline: tuple[int, int, int],
    fill_txt: tuple[int, int, int],
    radius: int = 8,
    width: int = 1,
) -> None:
    d.rounded_rectangle(box, radius=radius, fill=fill_bg, outline=outline, width=width)
    bb = d.textbbox((0, 0), txt, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx = (box[0] + box[2] - tw) // 2 - bb[0]
    ty = (box[1] + box[3] - th) // 2 - bb[1]
    d.text((tx, ty), txt, font=font, fill=fill_txt)


def load_pt_vs_mlx_data() -> dict | None:
    p = OUT_DIR / "benchmark_pytorch_vs_mlx.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_comparison_png(
    item: dict,
    before: Image.Image,
    after: Image.Image,
    in_size: tuple[int, int],
    infer_s: float,
    peak_gb: float,
    pt_info: dict | None,
    out_path: pathlib.Path,
) -> None:
    cw, ch = 1600, 960
    canvas = Image.new("RGB", (cw, ch), (11, 15, 25))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([14, 14, cw - 14, ch - 14], radius=16, outline=(36, 48, 72), width=2)
    scene_name = item["title"].split("·", 1)[-1].strip()
    d.text((34, 28), f"Kandinsky ImageSR 2.0 (Pure MLX) · {scene_name}", font=F_STAGE, fill=(241, 245, 249))

    pt_suffix = ""
    if pt_info:
        pt_s = float(pt_info["pytorch_seconds"])
        mlx_s = float(pt_info["mlx_seconds"])
        spd = float(pt_info["speedup"])
        pt_suffix = f"  |  {mlx_s:.2f}s vs PyTorch MPS {pt_s:.2f}s ({spd:.2f}× faster)"
    meta = f"{in_size[0]}×{in_size[1]} → {after.width}×{after.height} (4×)  |  bf16 on M3 Max  |  {infer_s:.2f}s  |  {peak_gb:.2f} GB Metal{pt_suffix}"
    d.text((34, 58), meta, font=F_SMALL, fill=(148, 163, 184))

    panel_w = 750
    full_h = 470
    crop_h = 310
    crop_box = compute_crop_coords(after.width, after.height, *item["crop_rel"], panel_w / crop_h)

    for col_idx, (title_txt, img_src, border_col, tag_col) in enumerate([
        ("BEFORE · 4× BICUBIC BASELINE", before, (245, 158, 11), (252, 211, 77)),
        ("AFTER · PURE APPLE SILICON MLX", after, (16, 185, 129), (110, 231, 183)),
    ]):
        px0 = 34 + col_idx * (panel_w + 32)
        d.rounded_rectangle([px0, 96, px0 + panel_w, 96 + full_h], radius=12, fill=(8, 12, 20), outline=border_col, width=2)
        fit_im, ox, oy = fit_box(img_src, panel_w - 16, full_h - 46)
        canvas.paste(fit_im, (px0 + 8 + ox, 134 + oy))
        d.text((px0 + 14, 106), title_txt, font=F_LABEL, fill=tag_col)

        sx = fit_im.width / img_src.width
        sy = fit_im.height / img_src.height
        rx0 = px0 + 8 + ox + int(crop_box[0] * sx)
        ry0 = 134 + oy + int(crop_box[1] * sy)
        rx1 = px0 + 8 + ox + int(crop_box[2] * sx)
        ry1 = 134 + oy + int(crop_box[3] * sy)
        d.rectangle([rx0, ry0, rx1, ry1], outline=border_col, width=3)

        cy0 = 584
        d.rounded_rectangle([px0, cy0, px0 + panel_w, cy0 + crop_h], radius=12, fill=(8, 12, 20), outline=border_col, width=2)
        crop_im = img_src.crop(crop_box).resize((panel_w - 16, crop_h - 42), Image.Resampling.NEAREST)
        canvas.paste(crop_im, (px0 + 8, cy0 + 34))
        d.text((px0 + 14, cy0 + 9), f"DETAIL ZOOM ({crop_box[2]-crop_box[0]}×{crop_box[3]-crop_box[1]} px)", font=F_SMALL, fill=tag_col)

    d.text(
        (34, ch - 42),
        "github.com/vanch007/mlx-kandinsky-imagesr-2  ·  Upstream: huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0  ·  Zero PyTorch Runtime",
        font=F_SMALL,
        fill=(100, 116, 139),
    )
    canvas.save(out_path)


def build_showcase_grid(comp_paths: list[pathlib.Path], out_path: pathlib.Path) -> None:
    thumbs = [Image.open(p).resize((940, 564), Image.Resampling.LANCZOS) for p in comp_paths]
    grid = Image.new("RGB", (1920, 1160), (11, 15, 25))
    positions = [(14, 12), (966, 12), (14, 584), (966, 584)]
    for im, pos in zip(thumbs, positions):
        grid.paste(im, pos)
    grid.save(out_path)


def draw_progress_bar(d: ImageDraw.ImageDraw, labels: list[str], colors: list[tuple[int, int, int]], active_idx: int, frac: float) -> None:
    bar_x0, bar_y0, bar_x1, bar_y1 = 38, 932, W - 38, 990
    d.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=10, fill=(15, 22, 36), outline=(36, 48, 72), width=1)
    n = len(labels)
    seg_w = (bar_x1 - bar_x0 - 24) / float(n)
    for idx_s, (lbl, scol) in enumerate(zip(labels, colors)):
        sx0 = int(bar_x0 + 12 + idx_s * seg_w)
        sx1 = int(sx0 + seg_w - 8)
        is_cur = idx_s == active_idx
        d.rounded_rectangle(
            [sx0, bar_y0 + 10, sx1, bar_y1 - 10],
            radius=6,
            fill=(26, 36, 56) if is_cur else (18, 25, 40),
            outline=scol if is_cur else (40, 52, 76),
            width=2 if is_cur else 1,
        )
        if is_cur:
            fill_w = int((sx1 - sx0) * frac)
            if fill_w > 4:
                d.rounded_rectangle([sx0, bar_y0 + 10, sx0 + fill_w, bar_y1 - 10], radius=6, fill=(scol[0] // 3, scol[1] // 3, scol[2] // 3))
        d.text((sx0 + 14, bar_y0 + 20), lbl, font=F_SMALL, fill=scol if is_cur else (148, 163, 184))


def draw_race_widget(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    pt_s: float,
    mlx_s: float,
    pt_gb: float,
    mlx_gb: float,
    speedup: float,
    cold_pt: float,
    cold_mlx: float,
    cold_spd: float,
    anim_frac: float,
) -> None:
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(8, 12, 20), outline=(56, 189, 248), width=2)
    d.text((x0 + 14, y0 + 10), "SAME-MAC SPEED · M3 MAX (PyTorch MPS vs MLX)", font=F_LABEL, fill=(125, 211, 252))
    _draw_centered_pill(
        d,
        [x1 - 156, y0 + 8, x1 - 12, y0 + 34],
        f"{speedup:.2f}× FASTER",
        F_PILL,
        (6, 46, 36),
        (16, 185, 129),
        (110, 231, 183),
        radius=7,
    )

    p = _ease_out_cubic(min(1.0, anim_frac / 0.55))
    max_s = max(pt_s, mlx_s, 0.1)
    bx0, bx1 = x0 + 16, x1 - 16
    bw = bx1 - bx0

    # Row 1: PyTorch MPS
    d.text((bx0, y0 + 44), "PyTorch 2.15 MPS (bf16)", font=F_SMALL, fill=(252, 211, 77))
    _draw_right_text(d, bx1, y0 + 44, f"{pt_s:.2f}s · {pt_gb:.1f} GB MPS", F_SMALL, (252, 211, 77))
    d.rounded_rectangle([bx0, y0 + 64, bx1, y0 + 84], radius=6, fill=(20, 28, 44))
    w_pt = max(14, int(bw * (pt_s / max_s) * p))
    d.rounded_rectangle([bx0, y0 + 64, bx0 + w_pt, y0 + 84], radius=6, fill=(217, 119, 6))

    # Row 2: Pure MLX
    d.text((bx0, y0 + 95), "Pure Apple MLX (2D Metal + bf16)", font=F_SMALL, fill=(110, 231, 183))
    _draw_right_text(d, bx1, y0 + 95, f"{mlx_s:.2f}s · {mlx_gb:.1f} GB Metal", F_SMALL, (110, 231, 183))
    d.rounded_rectangle([bx0, y0 + 115, bx1, y0 + 135], radius=6, fill=(20, 28, 44))
    w_mlx = max(14, int(bw * (mlx_s / max_s) * p))
    d.rounded_rectangle([bx0, y0 + 115, bx0 + w_mlx, y0 + 135], radius=6, fill=(16, 185, 129))

    # Footer separator inside speed widget
    d.line([(bx0, y0 + 150), (bx1, y0 + 150)], fill=(30, 41, 59), width=1)
    d.text(
        (bx0, y0 + 162),
        f"Cold 1-Tile CLI: {cold_mlx:.2f}s MLX vs {cold_pt:.2f}s PT ({cold_spd:.2f}×) · 4-bit: 10.5 GB",
        font=F_SMALL,
        fill=(148, 163, 184),
    )


def render_finale_speedup_frame(
    base: Image.Image,
    pt_vs_mlx: dict,
    bar_labels: list[str],
    bar_colors: list[tuple[int, int, int]],
    anim_frac: float,
) -> Image.Image:
    im = base.copy()
    d = ImageDraw.Draw(im)
    col = (56, 189, 248)
    d.rounded_rectangle([38, 110, W - 38, 156], radius=10, fill=(17, 24, 39), outline=col, width=2)
    d.text((54, 120), "05 / 05 · PYTORCH MPS vs PURE MLX — SAME-MAC APPLE M3 MAX SPEEDUP", font=F_STAGE, fill=col)
    _draw_right_text(d, W - 54, 124, "Same Machine · Identical Weights · Zero PyTorch Runtime", F_MONO, (226, 232, 240))

    card = [38, 174, W - 38, 914]
    d.rounded_rectangle(card, radius=14, fill=(8, 12, 20), outline=(44, 58, 86), width=2)
    d.text(
        (68, 194),
        "MEASURED LIVE ON APPLE M3 MAX (128 GB):  MLX 0.32.5 (CUSTOM METAL 2D + bf16 VAE)  vs  PYTORCH 2.15.0 MPS (bfloat16)",
        font=F_MONO,
        fill=(148, 163, 184),
    )

    pt = pt_vs_mlx["pytorch_mps"]
    mlx_bf16 = pt_vs_mlx["pure_mlx"]["runs"]["bf16"]
    mlx_4bit = pt_vs_mlx["pure_mlx"]["runs"]["4bit"]
    comp = pt_vs_mlx["comparisons"]["mlx_bf16_vs_pytorch_bfloat16"]
    parity = pt_vs_mlx["parity_bf16_vs_pytorch_bfloat16"]

    rows = [
        {
            "title": "Model Load (Cold Start)",
            "sub": "Cached 10.45 GB Weights -> GPU Ready",
            "pt_val": pt["load_seconds"],
            "mlx_val": mlx_bf16["load_seconds"],
            "pt_txt": f"{pt['load_seconds']:.2f}s (PyTorch MPS)",
            "mlx_txt": f"{mlx_bf16['load_seconds']:.2f}s (Pure MLX)",
            "badge": f"{comp['load_speedup']:.2f}× FASTER",
            "badge_col": (56, 189, 248),
        },
        {
            "title": "Cold 1-Image CLI (Load + 4×)",
            "sub": "256×256 -> 1024×1024 Single Command",
            "pt_val": pt["cold_1tile_total_seconds"],
            "mlx_val": mlx_bf16["cold_1tile_total_seconds"],
            "pt_txt": f"{pt['cold_1tile_total_seconds']:.2f}s (PyTorch MPS)",
            "mlx_txt": f"{mlx_bf16['cold_1tile_total_seconds']:.2f}s (Pure MLX)",
            "badge": f"{comp['cold_1tile_total_speedup']:.2f}× FASTER",
            "badge_col": (16, 185, 129),
        },
        {
            "title": "Typography 4× (3 Tiles)",
            "sub": "584×224 -> 2336×896 Hanning Blended",
            "pt_val": comp["samples"]["typography"]["pytorch_seconds"],
            "mlx_val": comp["samples"]["typography"]["mlx_seconds"],
            "pt_txt": f"{comp['samples']['typography']['pytorch_seconds']:.2f}s (PyTorch MPS)",
            "mlx_txt": f"{comp['samples']['typography']['mlx_seconds']:.2f}s (Pure MLX)",
            "badge": f"{comp['samples']['typography']['speedup']:.2f}× FASTER",
            "badge_col": (16, 185, 129),
        },
        {
            "title": "Architecture 4× (6 Tiles)",
            "sub": "512×320 -> 2048×1280 Multi-Tile Blend",
            "pt_val": comp["samples"]["architecture"]["pytorch_seconds"],
            "mlx_val": comp["samples"]["architecture"]["mlx_seconds"],
            "pt_txt": f"{comp['samples']['architecture']['pytorch_seconds']:.2f}s (PyTorch MPS)",
            "mlx_txt": f"{comp['samples']['architecture']['mlx_seconds']:.2f}s (Pure MLX)",
            "badge": f"{comp['samples']['architecture']['speedup']:.2f}× FASTER",
            "badge_col": (16, 185, 129),
        },
        {
            "title": "Peak GPU Memory (4× Inference)",
            "sub": "PyTorch MPS bf16 vs MLX bf16 / 4-bit",
            "pt_val": comp["samples"]["architecture"]["pytorch_driver_gb"],
            "mlx_val": mlx_4bit["samples"]["architecture"]["peak_memory_gb"],
            "mlx_bf16_val": comp["samples"]["architecture"]["mlx_peak_gb"],
            "pt_txt": f"{comp['samples']['architecture']['pytorch_driver_gb']:.2f} GB (PyTorch MPS)",
            "mlx_txt": f"{mlx_4bit['samples']['architecture']['peak_memory_gb']:.2f} GB (MLX 4-bit) · {comp['samples']['architecture']['mlx_peak_gb']:.2f} GB (bf16)",
            "badge": "46% LESS RAM (4-BIT)",
            "badge_col": (167, 139, 250),
        },
    ]

    p = _ease_out_cubic(min(1.0, anim_frac / 0.45))
    bar_x0, bar_x1 = 530, 1595
    max_bar_w = bar_x1 - bar_x0

    for i, row in enumerate(rows):
        ry = 242 + i * 118
        d.rounded_rectangle([62, ry - 8, W - 62, ry + 94], radius=10, fill=(13, 19, 32), outline=(30, 41, 59), width=1)
        d.text((82, ry + 6), row["title"], font=F_LABEL, fill=(241, 245, 249))
        d.text((82, ry + 34), row["sub"], font=F_SMALL, fill=(148, 163, 184))

        max_v = max(row["pt_val"], row["mlx_val"], row.get("mlx_bf16_val", 0.0), 1e-6)
        # Reserve space inside right end of track for label clarity by capping track length at 62% of width
        usable_w = int(max_bar_w * 0.62)

        # PyTorch bar
        d.rounded_rectangle([bar_x0, ry + 10, bar_x1, ry + 34], radius=6, fill=(20, 28, 44))
        w_pt = max(16, int(usable_w * (row["pt_val"] / max_v) * p))
        d.rounded_rectangle([bar_x0, ry + 10, bar_x0 + w_pt, ry + 34], radius=6, fill=(217, 119, 6))
        d.text((bar_x0 + w_pt + 12, ry + 13), row["pt_txt"], font=F_SMALL, fill=(252, 211, 77))

        # MLX bar
        d.rounded_rectangle([bar_x0, ry + 48, bar_x1, ry + 72], radius=6, fill=(20, 28, 44))
        if "mlx_bf16_val" in row:
            w_bf = max(16, int(usable_w * (row["mlx_bf16_val"] / max_v) * p))
            d.rounded_rectangle([bar_x0, ry + 48, bar_x0 + w_bf, ry + 72], radius=6, fill=(22, 101, 52))
            w_q4 = max(16, int(usable_w * (row["mlx_val"] / max_v) * p))
            d.rounded_rectangle([bar_x0, ry + 48, bar_x0 + w_q4, ry + 72], radius=6, fill=(16, 185, 129))
            d.text((bar_x0 + w_bf + 12, ry + 51), row["mlx_txt"], font=F_SMALL, fill=(110, 231, 183))
        else:
            w_m = max(16, int(usable_w * (row["mlx_val"] / max_v) * p))
            d.rounded_rectangle([bar_x0, ry + 48, bar_x0 + w_m, ry + 72], radius=6, fill=(16, 185, 129))
            d.text((bar_x0 + w_m + 12, ry + 51), row["mlx_txt"], font=F_SMALL, fill=(110, 231, 183))

        bcol = row["badge_col"]
        _draw_centered_pill(
            d,
            [1625, ry + 18, W - 82, ry + 66],
            row["badge"],
            F_PILL,
            (bcol[0] // 8, bcol[1] // 8, bcol[2] // 8),
            bcol,
            bcol,
            radius=9,
            width=2,
        )

    d.rounded_rectangle([62, 848, W - 62, 896], radius=10, fill=(12, 28, 36), outline=(16, 185, 129), width=1)
    d.text(
        (82, 863),
        f"Parity Verified: SSIM {parity['ssim']:.4f} (bf16 vs PyTorch MPS) · 75.4 dB / SSIM 0.99999 (fp32 Golden) · 25/25 Pytest Pass · 4-bit Fits 16GB Macs",
        font=F_MONO,
        fill=(110, 231, 183),
    )

    draw_progress_bar(d, bar_labels, bar_colors, 4, anim_frac)
    return im


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-upscaled", action="store_true", help="Reuse cached demo_after_*.png + demo_timings.json")
    args = parser.parse_args()

    timings_path = OUT_DIR / "demo_timings.json"
    timings: dict[str, dict] = json.loads(timings_path.read_text(encoding="utf-8")) if (args.reuse_upscaled and timings_path.is_file()) else {}

    pipe = None
    if not args.reuse_upscaled or not all((OUT_DIR / f"demo_after_{item['key']}.png").is_file() and item["key"] in timings for item in SHOWCASE_ITEMS):
        print("Loading Optimized Pure-MLX Kandinsky ImageSR 2.0 (bf16 Transformer + bf16 VAE)...", flush=True)
        pipe = KandinskyImageSRPipeline.from_pretrained(
            "kandinskylab/Kandinsky-ImageSR-2.0",
            dtype=mx.bfloat16,
            vae_dtype=None,
            quantize="none",
        )
        _ = pipe(Image.new("RGB", (256, 256), (128, 128, 128)), upscale_factor=4, output_type="pil")

    pt_vs_mlx = load_pt_vs_mlx_data()
    assert pt_vs_mlx is not None, f"Missing {OUT_DIR / 'benchmark_pytorch_vs_mlx.json'}"
    comp_bf16 = pt_vs_mlx["comparisons"]["mlx_bf16_vs_pytorch_bfloat16"]
    pt_data = pt_vs_mlx["pytorch_mps"]
    mlx_bf16_run = pt_vs_mlx["pure_mlx"]["runs"]["bf16"]
    mlx_8bit_run = pt_vs_mlx["pure_mlx"]["runs"]["8bit"]
    mlx_4bit_run = pt_vs_mlx["pure_mlx"]["runs"]["4bit"]

    bench_summary = (
        f"M3 Max Same-Mac:  Load {mlx_bf16_run['load_seconds']:.2f}s vs PT {pt_data['load_seconds']:.2f}s ({comp_bf16['load_speedup']:.2f}×)  |  "
        f"Cold CLI {mlx_bf16_run['cold_1tile_total_seconds']:.2f}s vs PT {pt_data['cold_1tile_total_seconds']:.2f}s ({comp_bf16['cold_1tile_total_speedup']:.2f}×)  |  "
        f"Warm 1.19×–1.30×  |  4-bit Peak {mlx_4bit_run['samples']['architecture']['peak_memory_gb']:.1f} GB (8-bit {mlx_8bit_run['samples']['architecture']['peak_memory_gb']:.1f} GB)"
    )

    prepared: list[dict] = []
    comp_paths: list[pathlib.Path] = []
    for item in SHOWCASE_ITEMS:
        in_path = SAMPLES_DIR / item["file"]
        in_img = Image.open(in_path).convert("RGB")
        after_path = OUT_DIR / f"demo_after_{item['key']}.png"
        if args.reuse_upscaled and after_path.is_file() and item["key"] in timings:
            after = Image.open(after_path).convert("RGB")
            infer_s = float(timings[item["key"]]["infer_s"])
            peak_gb = float(timings[item["key"]]["peak_gb"])
        else:
            assert pipe is not None
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            after = pipe(in_img, upscale_factor=4, creativity=4, output_type="pil").images[0]
            infer_s = time.perf_counter() - t0
            peak_gb = mx.get_peak_memory() / 1e9
            after.save(after_path)
            timings[item["key"]] = {"infer_s": round(infer_s, 3), "peak_gb": round(peak_gb, 3)}
            timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

        before = in_img.resize(after.size, Image.Resampling.BICUBIC)
        comp_path = OUT_DIR / f"demo_compare_{item['key']}.png"
        pt_info = comp_bf16["samples"].get(item["key"])
        save_comparison_png(item, before, after, in_img.size, infer_s, peak_gb, pt_info, comp_path)
        comp_paths.append(comp_path)
        print(f"Generated {comp_path.name}: {in_img.size} -> {after.size} in {infer_s:.2f}s (peak {peak_gb:.2f} GB)", flush=True)

        prepared.append(
            {
                **item,
                "in_size": in_img.size,
                "out_size": after.size,
                "infer_s": infer_s,
                "peak_gb": peak_gb,
                "pt_info": pt_info,
                "before": before,
                "after": after,
            }
        )

    build_showcase_grid(comp_paths, OUT_DIR / "demo_showcase_grid.png")

    # Render 16.00s (480 frames @ 30fps) X-ready H.264 MP4
    base = make_base_stage()
    bd = ImageDraw.Draw(base)
    bd.text((38, 28), "Kandinsky ImageSR 2.0 -> Pure Apple Silicon MLX", font=F_TITLE, fill=(241, 245, 249))
    bd.text(
        (38, 70),
        "4.53B Baked DiT + FLUX 16-ch VAE · Custom Metal 2D Kernel · Same-Mac Benchmark vs PyTorch MPS",
        font=F_SUB,
        fill=(148, 163, 184),
    )

    pills = [
        ("Apple M3 Max", (56, 189, 248)),
        (f"{comp_bf16['cold_1tile_total_speedup']:.2f}× Faster CLI", (16, 185, 129)),
        (f"{comp_bf16['load_speedup']:.2f}× Faster Load", (125, 211, 252)),
        ("MIT License", (167, 139, 250)),
    ]
    px = W - 38
    for txt, col in reversed(pills):
        bb = bd.textbbox((0, 0), txt, font=F_SMALL)
        tw = bb[2] - bb[0] + 24
        px -= tw
        bd.rounded_rectangle([px, 34, px + tw, 64], radius=14, fill=(18, 28, 46), outline=col, width=1)
        bd.text((px + 12, 41), txt, font=F_SMALL, fill=col)
        px -= 10

    bd.rounded_rectangle([38, 1006, W - 38, 1054], radius=10, fill=(15, 22, 36), outline=(36, 48, 72), width=1)
    bd.text((54, 1022), bench_summary, font=F_SMALL, fill=(148, 163, 184))

    MAIN_BOX = (38, 174, 1188, 914)   # 1150 x 740
    LOUPE_TOP = (1212, 174, W - 38, 432)  # 670 x 258
    LOUPE_BOT = (1212, 446, W - 38, 704)  # 670 x 258
    SPEED_BOX = (1212, 718, W - 38, 914)  # 670 x 196

    bar_labels = [it["pill"] for it in prepared] + ["5. SPEEDUP"]
    bar_colors = [it["color"] for it in prepared] + [(56, 189, 248)]

    out_mp4 = OUT_DIR / "demo_sr_comparison_15s.mp4"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frames_per_seg = [92, 92, 92, 92]  # 4 x 92 = 368 frames + 112 finale = 480 frames = 16.00s
    frame_idx = 0
    for seg_i, (seg, n_f) in enumerate(zip(prepared, frames_per_seg)):
        main_w = MAIN_BOX[2] - MAIN_BOX[0]
        main_h = MAIN_BOX[3] - MAIN_BOX[1]
        fit_before, ox, oy = fit_box(seg["before"], main_w - 16, main_h - 16)
        fit_after, _, _ = fit_box(seg["after"], main_w - 16, main_h - 16)

        loupe_w = LOUPE_TOP[2] - LOUPE_TOP[0] - 16
        loupe_h = LOUPE_TOP[3] - LOUPE_TOP[1] - 44
        crop_box = compute_crop_coords(seg["after"].width, seg["after"].height, *seg["crop_rel"], loupe_w / loupe_h)
        crop_before = seg["before"].crop(crop_box).resize((loupe_w, loupe_h), Image.Resampling.NEAREST)
        crop_after = seg["after"].crop(crop_box).resize((loupe_w, loupe_h), Image.Resampling.NEAREST)

        chap_bg = base.copy()
        cd = ImageDraw.Draw(chap_bg)
        col = seg["color"]
        cd.rounded_rectangle([38, 110, W - 38, 156], radius=10, fill=(17, 24, 39), outline=col, width=2)

        pt_info = seg["pt_info"]
        pt_s = float(pt_info["pytorch_seconds"])
        mlx_s = float(pt_info["mlx_seconds"])
        spd = float(pt_info["speedup"])
        pt_gb = float(pt_info["pytorch_driver_gb"])
        mlx_gb = float(pt_info["mlx_peak_gb"])

        badge = f"{seg['in_size'][0]}×{seg['in_size'][1]} → {seg['out_size'][0]}×{seg['out_size'][1]} · MLX {mlx_s:.2f}s vs PyTorch {pt_s:.2f}s ({spd:.2f}×) · {mlx_gb:.1f} GB"
        cd.text((54, 120), seg["title"], font=F_STAGE, fill=col)
        _draw_right_text(cd, W - 54, 124, badge, F_MONO, (226, 232, 240))

        cd.rounded_rectangle(MAIN_BOX, radius=12, fill=(8, 12, 20), outline=(44, 58, 86), width=2)
        cd.rounded_rectangle(LOUPE_TOP, radius=12, fill=(8, 12, 20), outline=(245, 158, 11), width=2)
        cd.rounded_rectangle(LOUPE_BOT, radius=12, fill=(8, 12, 20), outline=(16, 185, 129), width=2)
        chap_bg.paste(crop_before, (LOUPE_TOP[0] + 8, LOUPE_TOP[1] + 36))
        chap_bg.paste(crop_after, (LOUPE_BOT[0] + 8, LOUPE_BOT[1] + 36))
        cd.text((LOUPE_TOP[0] + 14, LOUPE_TOP[1] + 10), "BEFORE · 4× BICUBIC (ZOOM)", font=F_LABEL, fill=(252, 211, 77))
        cd.text((LOUPE_BOT[0] + 14, LOUPE_BOT[1] + 10), "AFTER · PURE MLX (ZOOM)", font=F_LABEL, fill=(110, 231, 183))

        img_x0 = MAIN_BOX[0] + 8 + ox
        img_y0 = MAIN_BOX[1] + 8 + oy
        img_w, img_h = fit_after.size
        sx = img_w / seg["after"].width
        sy = img_h / seg["after"].height
        rect_crop = [
            img_x0 + int(crop_box[0] * sx),
            img_y0 + int(crop_box[1] * sy),
            img_x0 + int(crop_box[2] * sx),
            img_y0 + int(crop_box[3] * sy),
        ]

        for f in range(n_f):
            frac = f / max(n_f - 1, 1)
            split_frac = 0.50 - 0.36 * math.cos(frac * 1.5 * math.pi)
            split_x = int(img_w * split_frac)

            im = chap_bg.copy()
            im.paste(fit_after, (img_x0, img_y0))
            if split_x > 0:
                left_slice = fit_before.crop((0, 0, split_x, img_h))
                im.paste(left_slice, (img_x0, img_y0))

            d = ImageDraw.Draw(im)
            d.rectangle(rect_crop, outline=col, width=2)
            lx = img_x0 + split_x
            d.line([(lx, img_y0), (lx, img_y0 + img_h)], fill=(255, 255, 255), width=3)
            d.ellipse([lx - 14, img_y0 + img_h // 2 - 14, lx + 14, img_y0 + img_h // 2 + 14], fill=(255, 255, 255), outline=(15, 23, 42), width=2)

            d.rounded_rectangle([MAIN_BOX[0] + 18, MAIN_BOX[1] + 16, MAIN_BOX[0] + 224, MAIN_BOX[1] + 48], radius=8, fill=(245, 158, 11))
            d.text((MAIN_BOX[0] + 28, MAIN_BOX[1] + 23), "BEFORE · BICUBIC 4×", font=F_SMALL, fill=(11, 15, 25))
            d.rounded_rectangle([MAIN_BOX[2] - 210, MAIN_BOX[1] + 16, MAIN_BOX[2] - 18, MAIN_BOX[1] + 48], radius=8, fill=(16, 185, 129))
            d.text((MAIN_BOX[2] - 198, MAIN_BOX[1] + 23), "AFTER · PURE MLX", font=F_SMALL, fill=(5, 16, 26))

            draw_race_widget(
                d,
                SPEED_BOX,
                pt_s=pt_s,
                mlx_s=mlx_s,
                pt_gb=pt_gb,
                mlx_gb=mlx_gb,
                speedup=spd,
                cold_pt=pt_data["cold_1tile_total_seconds"],
                cold_mlx=mlx_bf16_run["cold_1tile_total_seconds"],
                cold_spd=comp_bf16["cold_1tile_total_speedup"],
                anim_frac=frac,
            )
            draw_progress_bar(d, bar_labels, bar_colors, seg_i, frac)

            proc.stdin.write(im.tobytes())
            frame_idx += 1

    # Segment 5: Full-screen PyTorch MPS vs Pure MLX Speedup Summary Card (112 frames = 3.73s)
    finale_frames = 112
    for f in range(finale_frames):
        frac = f / max(finale_frames - 1, 1)
        im = render_finale_speedup_frame(base, pt_vs_mlx, bar_labels, bar_colors, frac)
        proc.stdin.write(im.tobytes())
        frame_idx += 1

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")
    print(f"Generated {out_mp4} ({frame_idx} frames = {frame_idx / FPS:.2f}s, {out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
