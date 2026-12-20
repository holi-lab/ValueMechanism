"""Model loading and architecture accessors for Qwen2.5 / Qwen3 / Llama-3.1 / Gemma-2 HF models."""

from __future__ import annotations

from typing import Any

import torch
import yaml
from torch import nn

from .constants import CONFIGS_DIR

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_model_config(name: str, path: str | None = None) -> dict[str, Any]:
    """Return the entry for `name` (a key or an HF id) from configs/models.yaml."""
    with open(path or CONFIGS_DIR / "models.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["models"]
    if name in cfg:
        return {"key": name, **cfg[name]}
    for key, entry in cfg.items():
        if entry.get("hf_id") == name:
            return {"key": key, **entry}
    raise KeyError(f"model {name!r} not found in models.yaml")


def resolve_hf_id(name: str) -> str:
    """Map a models.yaml key to its HF id; HF ids / local paths are returned unchanged."""
    try:
        return str(load_model_config(name)["hf_id"])
    except (KeyError, FileNotFoundError):
        return name


def load_model(name: str, dtype: str = "bfloat16", device_map: str | None = "auto"
               ) -> tuple[Any, Any]:
    """Load an HF causal LM and its tokenizer (left padding, pad token set) in eval mode.

    Returns (model, tokenizer); `name` is a models.yaml key, an HF id or a local path."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_id = resolve_hf_id(name)
    tokenizer = AutoTokenizer.from_pretrained(hf_id)  # type: ignore[no-untyped-call]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model: Any = AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=_DTYPES[dtype], device_map=device_map
    )
    model.eval()
    return model, tokenizer


def get_layers(model: nn.Module) -> nn.ModuleList:
    """Return the decoder blocks; block i's output is the residual stream after layer i."""
    for path in ("model.layers", "model.language_model.layers", "transformer.h", "layers"):
        obj: Any = model
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList):
            return obj
    raise TypeError(f"cannot locate decoder layers in {type(model).__name__}")


def get_down_proj(model: nn.Module, layer: int) -> nn.Linear:
    """Return the MLP output projection W_out of `layer` (weight shape [d_model, d_mlp])."""
    mlp = getattr(get_layers(model)[layer], "mlp", None)
    down = getattr(mlp, "down_proj", None)
    if not isinstance(down, nn.Linear):
        raise TypeError("expected a gated MLP with `mlp.down_proj` (Qwen/Llama/Gemma)")
    return down


def input_device(model: Any) -> torch.device:
    """Device of the input embedding (first shard under a device map)."""
    device: torch.device = model.get_input_embeddings().weight.device
    return device
