#!/usr/bin/env python3
"""Interactive local Web A/B Slider Demo for Pure-MLX Kandinsky ImageSR 2.0."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import pathlib
import threading
import time
import urllib.parse

import mlx.core as mx
from PIL import Image

from mlx_kandinsky_imagesr import KandinskyImageSRPipeline

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "assets" / "samples"

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, KandinskyImageSRPipeline] = {}


def get_pipeline(quantize: str) -> KandinskyImageSRPipeline:
    with _MODEL_LOCK:
        if quantize not in _MODELS:
            pipe = KandinskyImageSRPipeline.from_pretrained(
                "kandinskylab/Kandinsky-ImageSR-2.0",
                dtype=mx.bfloat16,
                vae_dtype=mx.float32,
                quantize=quantize,  # type: ignore[arg-type]
            )
            warmup = Image.new("RGB", (256, 256), color=(128, 128, 128))
            _ = pipe(warmup, upscale_factor=4, output_type="pil")
            _MODELS[quantize] = pipe
        return _MODELS[quantize]


def pil_to_b64_png(img: Image.Image) -> str:
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return base64.b64encode(bio.getvalue()).decode("ascii")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MLX Kandinsky ImageSR 2.0 · Pure Apple Silicon Demo</title>
<style>
  :root {
    --bg: #0b0f19; --card: #121826; --border: #243048; --text: #e2e8f0; --muted: #94a3b8;
    --cyan: #38bdf8; --emerald: #10b981; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
    background: radial-gradient(circle at 50% 0%, #152238 0%, var(--bg) 60%); color: var(--text); min-height: 100vh; padding: 24px 20px; }
  .wrap { max-width: 1120px; margin: 0 auto; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }
  h1 { font-size: 24px; margin: 0; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill { font-family: ui-monospace, Menlo, monospace; font-size: 12px; padding: 5px 10px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.35); color: var(--cyan); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 16px; }
  .controls { display: grid; grid-template-columns: 1.4fr 0.8fr 0.8fr 0.9fr auto; gap: 12px; align-items: end; }
  @media (max-width: 860px) { .controls { grid-template-columns: 1fr; } }
  label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 6px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
  select, input[type=file] { width: 100%; background: #0d1320; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px; }
  .btn-primary { cursor: pointer; border: none; border-radius: 9px; font-weight: 600; font-size: 13px;
    background: linear-gradient(135deg, #0ea5e9, #10b981); color: #05101a; padding: 11px 18px; }
  .btn-primary:disabled { opacity: 0.5; cursor: wait; }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  @media (max-width: 700px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
  .metric { background: #0d1320; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .metric .v { font-family: ui-monospace, Menlo, monospace; font-size: 19px; font-weight: 700; margin-top: 4px; color: var(--cyan); }
  .compare-box { position: relative; width: 100%; max-height: 70vh; overflow: hidden; border-radius: 12px;
    border: 1px solid var(--border); background: #080c14; user-select: none; cursor: ew-resize; display: none; }
  .compare-box img { display: block; width: 100%; height: auto; pointer-events: none; }
  .compare-before { position: absolute; inset: 0; overflow: hidden; }
  .compare-before img { width: 100%; height: 100%; object-fit: cover; }
  .divider { position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; box-shadow: 0 0 10px rgba(0,0,0,0.8); pointer-events: none; }
  .knob { position: absolute; top: 50%; transform: translate(-50%, -50%); width: 34px; height: 34px; border-radius: 50%;
    background: #fff; color: #0b0f19; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 13px; box-shadow: 0 4px 14px rgba(0,0,0,0.5); }
  .badge-l, .badge-r { position: absolute; top: 12px; padding: 5px 10px; border-radius: 8px; font-family: ui-monospace, Menlo, monospace; font-size: 12px; font-weight: 700; }
  .badge-l { left: 12px; background: rgba(245, 158, 11, 0.9); color: #090d16; }
  .badge-r { right: 12px; background: rgba(16, 185, 129, 0.92); color: #05101a; }
  .status { font-size: 13px; color: var(--muted); }
  .dl-row { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; flex-wrap: wrap; gap: 10px; }
  .dl-row a { color: var(--cyan); text-decoration: none; font-weight: 600; font-size: 13px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Kandinsky ImageSR 2.0 → Pure Apple Silicon MLX</h1>
      <div class="sub">4.53B Baked DiT + FLUX 16-ch VAE · 1024px Hanning Tiling · Zero PyTorch</div>
    </div>
    <div class="pills">
      <span class="pill">MLX Metal GPU</span>
      <span class="pill">x2 / x4 Super-Resolution</span>
      <span class="pill">bf16 / 8-bit / 4-bit</span>
    </div>
  </header>

  <div class="card">
    <div class="controls">
      <div>
        <label>Sample Image (or Upload)</label>
        <select id="sampleSelect"></select>
        <input id="fileInput" type="file" accept="image/*" style="margin-top:8px">
      </div>
      <div>
        <label>Upscale Factor</label>
        <select id="factorSelect">
          <option value="4">4× Super-Resolution</option>
          <option value="2">2× Super-Resolution</option>
        </select>
      </div>
      <div>
        <label>Creativity (0–8)</label>
        <select id="creativitySelect">
          <option value="4" selected>4 (Default)</option>
          <option value="0">0 (Faithful)</option>
          <option value="2">2 (Subtle)</option>
          <option value="6">6 (Sharp)</option>
          <option value="8">8 (Max Detail)</option>
        </select>
      </div>
      <div>
        <label>Quantization</label>
        <select id="quantSelect">
          <option value="none" selected>None (bf16)</option>
          <option value="8bit">8-bit MLX</option>
          <option value="4bit">4-bit MLX</option>
        </select>
      </div>
      <button id="runBtn" class="btn-primary">Upscale on MLX</button>
    </div>
  </div>

  <div class="metrics">
    <div class="metric"><div class="k">Input → Output</div><div class="v" id="mRes">—</div></div>
    <div class="metric"><div class="k">Inference Time</div><div class="v" id="mTime">—</div></div>
    <div class="metric"><div class="k">Peak Metal RAM</div><div class="v" id="mMem">—</div></div>
    <div class="metric"><div class="k">Mode</div><div class="v" id="mMode">—</div></div>
  </div>

  <div class="card">
    <div id="compareBox" class="compare-box">
      <img id="imgAfter" alt="After MLX">
      <div id="beforeWrap" class="compare-before">
        <img id="imgBefore" alt="Before Bicubic">
      </div>
      <div id="divider" class="divider"><div class="knob">⇄</div></div>
      <span class="badge-l">BEFORE (Bicubic)</span>
      <span class="badge-r">AFTER (Pure MLX)</span>
    </div>
    <div class="dl-row">
      <span class="status" id="statusTxt">Select a sample or upload an image, then click Upscale on MLX.</span>
      <a id="dlLink" style="display:none" download="kandinsky_sr_mlx.png">⬇ Download Upscaled PNG</a>
    </div>
  </div>
</div>

<script>
const sampleSelect = document.getElementById('sampleSelect');
const fileInput = document.getElementById('fileInput');
const factorSelect = document.getElementById('factorSelect');
const creativitySelect = document.getElementById('creativitySelect');
const quantSelect = document.getElementById('quantSelect');
const runBtn = document.getElementById('runBtn');
const compareBox = document.getElementById('compareBox');
const beforeWrap = document.getElementById('beforeWrap');
const divider = document.getElementById('divider');
const imgBefore = document.getElementById('imgBefore');
const imgAfter = document.getElementById('imgAfter');
const statusTxt = document.getElementById('statusTxt');
const dlLink = document.getElementById('dlLink');

let splitPct = 50;
function updateSlider(pct) {
  splitPct = Math.max(2, Math.min(98, pct));
  beforeWrap.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
  divider.style.left = `${splitPct}%`;
}

let dragging = false;
compareBox.addEventListener('pointerdown', (e) => { dragging = true; moveSplit(e); });
window.addEventListener('pointerup', () => { dragging = false; });
window.addEventListener('pointermove', (e) => { if (dragging) moveSplit(e); });
function moveSplit(e) {
  const rect = compareBox.getBoundingClientRect();
  updateSlider(((e.clientX - rect.left) / rect.width) * 100);
}

async function initSamples() {
  const res = await fetch('/api/samples');
  const data = await res.json();
  sampleSelect.innerHTML = data.samples.map(s => `<option value="${s}">${s}</option>`).join('');
}
initSamples();

runBtn.onclick = async () => {
  runBtn.disabled = true;
  statusTxt.textContent = 'Running pure-MLX Metal super-resolution...';
  try {
    const factor = factorSelect.value;
    const creativity = creativitySelect.value;
    const quantize = quantSelect.value;
    let resp;
    if (fileInput.files && fileInput.files.length > 0) {
      const f = fileInput.files[0];
      const q = new URLSearchParams({ factor, creativity, quantize });
      resp = await fetch(`/api/upscale?${q}`, { method: 'POST', body: await f.arrayBuffer() });
    } else {
      resp = await fetch('/api/upscale', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample: sampleSelect.value, factor: Number(factor), creativity: Number(creativity), quantize }),
      });
    }
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Upscale failed');

    imgBefore.src = 'data:image/png;base64,' + data.before_b64;
    imgAfter.src = 'data:image/png;base64,' + data.after_b64;
    compareBox.style.display = 'block';
    updateSlider(50);

    document.getElementById('mRes').textContent = `${data.metrics.in_res} → ${data.metrics.out_res}`;
    document.getElementById('mTime').textContent = `${data.metrics.infer_s}s`;
    document.getElementById('mMem').textContent = `${data.metrics.peak_gb} GB`;
    document.getElementById('mMode').textContent = `x${factor} · ${quantize}`;

    dlLink.href = 'data:image/png;base64,' + data.after_b64;
    dlLink.style.display = 'inline';
    statusTxt.textContent = 'Drag across the image to compare Before (Bicubic) vs After (Pure MLX).';
  } catch (err) {
    statusTxt.textContent = 'Error: ' + err.message;
  } finally {
    runBtn.disabled = false;
  }
};
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/samples":
            SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
            files = sorted([p.name for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")])
            self._send_json(200, {"samples": files})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/upscale":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            if "application/json" in ctype:
                req = json.loads(body.decode("utf-8"))
                factor = int(req.get("factor", 4))
                creativity = int(req.get("creativity", 4))
                quantize = str(req.get("quantize", "none"))
                sample_name = pathlib.Path(req["sample"]).name
                img = Image.open(SAMPLES_DIR / sample_name).convert("RGB")
            else:
                qs = urllib.parse.parse_qs(parsed.query)
                factor = int(qs.get("factor", ["4"])[0])
                creativity = int(qs.get("creativity", ["4"])[0])
                quantize = qs.get("quantize", ["none"])[0]
                img = Image.open(io.BytesIO(body)).convert("RGB")

            pipe = get_pipeline(quantize)
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            out_img = pipe(img, upscale_factor=factor, creativity=creativity, output_type="pil").images[0]
            infer_s = time.perf_counter() - t0
            peak_gb = mx.get_peak_memory() / 1e9

            bicubic_before = img.resize(out_img.size, Image.Resampling.BICUBIC)
            self._send_json(
                200,
                {
                    "metrics": {
                        "in_res": f"{img.width}×{img.height}",
                        "out_res": f"{out_img.width}×{out_img.height}",
                        "infer_s": round(infer_s, 2),
                        "peak_gb": round(peak_gb, 2),
                    },
                    "before_b64": pil_to_b64_png(bicubic_before),
                    "after_b64": pil_to_b64_png(out_img),
                },
            )
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web A/B Slider Demo for MLX Kandinsky ImageSR 2.0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7869)
    parser.add_argument("--quantize", choices=("none", "8bit", "4bit"), default="none")
    args = parser.parse_args()

    print(f"Preloading pure-MLX pipeline (quantize={args.quantize})...", flush=True)
    get_pipeline(args.quantize)
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"Web A/B demo ready at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
