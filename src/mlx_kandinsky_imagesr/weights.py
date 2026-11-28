"""Safetensors weight loading, Hub resolution, pre-quantized MLX support, and export."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten

from mlx_kandinsky_imagesr.config import DEFAULT_REPO_ID, PipelineConfig, TransformerConfig, VAEConfig
from mlx_kandinsky_imagesr.transformer import KandinskyImageSRBakedTransformer3DModel
from mlx_kandinsky_imagesr.vae import AutoencoderKL

QuantizeMode = Literal["none", "8bit", "4bit"]

FP32_TRANSFORMER_SEGMENTS = frozenset({"modulation", "visual_modulation", "time_embed_table", "xattn_bias_table"})


def resolve_model_dir(model_id_or_path: str | Path = DEFAULT_REPO_ID) -> Path:
    """Resolve a local snapshot directory or download from Hugging Face Hub."""
    path = Path(model_id_or_path).expanduser()
    if path.is_dir():
        return path
    try:
        return Path(snapshot_download(repo_id=str(model_id_or_path), local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=str(model_id_or_path)))


def load_configs(model_dir: Path) -> tuple[PipelineConfig, TransformerConfig, VAEConfig]:
    """Load `model_index.json`, `transformer/config.json`, and `vae/config.json`."""
    pipeline_cfg = (
        PipelineConfig.from_json(model_dir / "model_index.json")
        if (model_dir / "model_index.json").is_file()
        else PipelineConfig()
    )
    transformer_cfg = TransformerConfig.from_json(model_dir / "transformer" / "config.json")
    vae_cfg = VAEConfig.from_json(model_dir / "vae" / "config.json")
    return pipeline_cfg, transformer_cfg, vae_cfg


def load_vae(model_dir: Path, config: VAEConfig, *, dtype: mx.Dtype | None = None) -> AutoencoderKL:
    """Load `AutoencoderKL` weights and convert NCHW conv kernels to MLX NHWC unless `mlx_nhwc=True`."""
    target_dtype = dtype if dtype is not None else (mx.float32 if config.force_upcast else mx.bfloat16)
    vae = AutoencoderKL(config)
    raw = mx.load(str(model_dir / "vae" / "diffusion_pytorch_model.safetensors"))
    weights: list[tuple[str, mx.array]] = []
    for key, arr in raw.items():
        if arr.ndim == 4 and not config.mlx_nhwc:
            arr = arr.transpose(0, 2, 3, 1)
        weights.append((key, arr.astype(target_dtype)))
    vae.load_weights(weights, strict=True)
    mx.eval(vae.parameters())
    return vae


def _is_fp32_transformer_key(key: str) -> bool:
    return any(part in FP32_TRANSFORMER_SEGMENTS for part in key.split("."))


def _transformer_shard_paths(tf_dir: Path) -> list[Path]:
    index_path = tf_dir / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data["weight_map"].values()))
        return [tf_dir / name for name in shard_names]
    single = tf_dir / "diffusion_pytorch_model.safetensors"
    if single.is_file():
        return [single]
    shards = sorted(tf_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no safetensors files found in {tf_dir}")
    return shards


def _quant_predicate(path: str, module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) and ("self_attention." in path or "feed_forward." in path)


def quantize_transformer(
    transformer: KandinskyImageSRBakedTransformer3DModel,
    quantize: QuantizeMode,
    *,
    group_size: int = 64,
) -> None:
    """Apply in-place affine weight quantization to transformer attention & FFN linears."""
    if quantize == "none":
        return
    if quantize not in ("8bit", "4bit"):
        raise ValueError(f"quantize must be 'none', '8bit', or '4bit', got {quantize!r}")
    bits = 8 if quantize == "8bit" else 4
    nn.quantize(transformer, group_size=group_size, bits=bits, class_predicate=_quant_predicate)
    mx.eval(transformer.parameters())


def load_transformer(
    model_dir: Path,
    config: TransformerConfig,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    quantize: QuantizeMode = "none",
    group_size: int = 64,
) -> KandinskyImageSRBakedTransformer3DModel:
    """Load sharded `KandinskyImageSRBakedTransformer3DModel` weights (upstream or pre-quantized MLX)."""
    transformer = KandinskyImageSRBakedTransformer3DModel(config)
    pre_quant = config.quantization
    if pre_quant is not None:
        pre_bits = int(pre_quant["bits"])
        pre_group = int(pre_quant.get("group_size", 64))
        expected_mode: QuantizeMode = "8bit" if pre_bits == 8 else "4bit"
        if quantize not in ("none", expected_mode):
            raise ValueError(
                f"checkpoint is already pre-quantized to {expected_mode}; cannot apply quantize={quantize!r}"
            )
        quantize_transformer(transformer, expected_mode, group_size=pre_group)

    tf_dir = model_dir / "transformer"
    weights: list[tuple[str, mx.array]] = []
    for shard_path in _transformer_shard_paths(tf_dir):
        raw = mx.load(str(shard_path))
        for key, arr in raw.items():
            if arr.dtype == mx.uint32:
                weights.append((key, arr))
            elif _is_fp32_transformer_key(key):
                weights.append((key, arr.astype(mx.float32)))
            else:
                weights.append((key, arr.astype(dtype)))
    transformer.load_weights(weights, strict=True)
    mx.eval(transformer.parameters())

    if pre_quant is None and quantize != "none":
        quantize_transformer(transformer, quantize, group_size=group_size)
    return transformer


def save_sharded_safetensors(
    tensors: dict[str, mx.array],
    out_dir: Path,
    *,
    max_shard_bytes: int = 4_500_000_000,
) -> list[Path]:
    """Save a tensor dict as single or sharded safetensors with Diffusers-style index JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = sum(arr.nbytes for arr in tensors.values())
    if total_bytes <= max_shard_bytes:
        target = out_dir / "diffusion_pytorch_model.safetensors"
        mx.save_safetensors(str(target), tensors)
        return [target]

    shards: list[dict[str, mx.array]] = []
    current: dict[str, mx.array] = {}
    current_bytes = 0
    for key, arr in tensors.items():
        nbytes = arr.nbytes
        if current and current_bytes + nbytes > max_shard_bytes:
            shards.append(current)
            current = {}
            current_bytes = 0
        current[key] = arr
        current_bytes += nbytes
    if current:
        shards.append(current)

    n_shards = len(shards)
    written: list[Path] = []
    weight_map: dict[str, str] = {}
    for idx, shard in enumerate(shards, start=1):
        fname = f"diffusion_pytorch_model-{idx:05d}-of-{n_shards:05d}.safetensors"
        fpath = out_dir / fname
        mx.save_safetensors(str(fpath), shard)
        written.append(fpath)
        for key in shard:
            weight_map[key] = fname

    index_payload = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": weight_map,
    }
    (out_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2), encoding="utf-8"
    )
    return written


def export_mlx_checkpoint(
    transformer: KandinskyImageSRBakedTransformer3DModel,
    vae: AutoencoderKL,
    pipeline_cfg: PipelineConfig,
    export_dir: Path,
    *,
    quantize: QuantizeMode = "none",
    group_size: int = 64,
    save_vae_dtype: mx.Dtype = mx.bfloat16,
    max_shard_bytes: int = 4_500_000_000,
) -> Path:
    """Export an MLX-native (NHWC VAE + optional pre-quantized Transformer) checkpoint directory."""
    export_dir.mkdir(parents=True, exist_ok=True)

    # 1. model_index.json
    model_index = {
        "_class_name": "KandinskyImageSRPipeline",
        "_mlx_port": "vanch007/mlx-kandinsky-imagesr-2",
        "upscale_factors": list(pipeline_cfg.upscale_factors),
        "one_step_t_by_factor": {str(k): float(v) for k, v in (pipeline_cfg.one_step_t_by_factor or {}).items()},
        "tile_size": int(pipeline_cfg.tile_size),
        "overlap": float(pipeline_cfg.overlap),
        "text_sequence_length": int(pipeline_cfg.text_sequence_length),
        "scale_factor": list(pipeline_cfg.scale_factor),
    }
    (export_dir / "model_index.json").write_text(json.dumps(model_index, indent=2), encoding="utf-8")

    # 2. VAE (already NHWC in memory)
    vae_dir = export_dir / "vae"
    vae_dir.mkdir(parents=True, exist_ok=True)
    vae_dict = asdict(vae.config)
    vae_dict["mlx_nhwc"] = True
    vae_dict["down_block_types"] = list(vae_dict["down_block_types"])
    vae_dict["up_block_types"] = list(vae_dict["up_block_types"])
    vae_dict["block_out_channels"] = list(vae_dict["block_out_channels"])
    (vae_dir / "config.json").write_text(json.dumps(vae_dict, indent=2), encoding="utf-8")
    vae_tensors = {k: v.astype(save_vae_dtype) for k, v in tree_flatten(vae.parameters())}
    mx.save_safetensors(str(vae_dir / "diffusion_pytorch_model.safetensors"), vae_tensors)

    # 3. Transformer
    tf_dir = export_dir / "transformer"
    tf_dir.mkdir(parents=True, exist_ok=True)
    tf_dict = asdict(transformer.config)
    tf_dict["patch_size"] = list(tf_dict["patch_size"])
    tf_dict["axes_dims"] = list(tf_dict["axes_dims"])
    tf_dict["baked_timesteps"] = list(tf_dict["baked_timesteps"])
    if quantize != "none":
        bits = 8 if quantize == "8bit" else 4
        tf_dict["quantization"] = {"group_size": int(group_size), "bits": bits}
    else:
        tf_dict["quantization"] = None
    (tf_dir / "config.json").write_text(json.dumps(tf_dict, indent=2), encoding="utf-8")

    tf_tensors = {k: v for k, v in tree_flatten(transformer.parameters())}
    save_sharded_safetensors(tf_tensors, tf_dir, max_shard_bytes=max_shard_bytes)
    return export_dir
