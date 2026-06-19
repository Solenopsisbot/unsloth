# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Adapter merging and export for the MLX backend.

  * ``merge_lora``            - fuse LoRA adapters back into the base linears
  * ``save_pretrained_merged`` - save a standalone merged model (16-bit or de-quant)
  * ``save_pretrained_gguf``   - merge then convert to GGUF for llama.cpp / Ollama
"""

from pathlib import Path
from typing import Optional

from mlx.utils import tree_flatten, tree_unflatten

__all__ = [
    "merge_lora",
    "save_pretrained_merged",
    "save_pretrained_gguf",
    "attach_export_methods",
]

_GGUF_SUPPORTED = {"llama", "mistral", "mixtral"}


def _resolve_config(model, config: Optional[dict]) -> dict:
    if config is not None:
        return dict(config)
    cfg = getattr(model, "_unsloth_quant_config", None)
    if cfg:
        return dict(cfg)
    ucfg = getattr(model, "_unsloth", None)
    if ucfg is not None and getattr(ucfg, "quant_config", None):
        return dict(ucfg.quant_config)
    return {}


def _base_model_path(model, base_model_path: Optional[str]) -> str:
    if base_model_path:
        return base_model_path
    ucfg = getattr(model, "_unsloth", None)
    name = getattr(ucfg, "model_name", None)
    if not name:
        raise ValueError(
            "Unsloth-MLX: cannot determine base model path for export; pass "
            "`base_model_path=...`."
        )
    return name


def merge_lora(model, dequantize: bool = False):
    """
    Fuse every LoRA/DoRA adapter back into its base layer, in place.

    With ``dequantize=True`` quantized bases are expanded to full precision so
    the merged result is a plain dense model (needed for GGUF / portability).
    Returns the same ``model`` for chaining.
    """
    fused = [
        (name, module.fuse(dequantize=dequantize))
        for name, module in model.named_modules()
        if hasattr(module, "fuse")
    ]
    if fused:
        model.update_modules(tree_unflatten(fused))
        print(f"Unsloth-MLX: fused {len(fused)} LoRA layers into the base model.")
    else:
        print("Unsloth-MLX: no LoRA layers found to merge (already merged / full FT).")
    return model


def save_pretrained_merged(
    model,
    save_directory,
    tokenizer=None,
    save_method: str = "merged_16bit",
    base_model_path: Optional[str] = None,
    config: Optional[dict] = None,
):
    """
    Merge adapters and save a standalone model.

    ``save_method``:
        ``"merged_16bit"`` / ``"merged"`` - keep base precision, fuse adapters
        ``"merged_dequant"`` / ``"forced_merged_16bit"`` - de-quantize then fuse
    """
    import mlx.core as mx
    from mlx_lm.utils import dequantize_model, save

    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)
    cfg = _resolve_config(model, config)
    src = _base_model_path(model, base_model_path)

    dequant = save_method in ("merged_dequant", "forced_merged_16bit", "merged_16bit_dequant")

    merge_lora(model, dequantize=dequant)

    if dequant:
        model = dequantize_model(model)
        cfg.pop("quantization", None)
        cfg.pop("quantization_config", None)

    mx.eval(model.parameters())
    save(save_directory, src, model, tokenizer, cfg, donate_model=False)
    print(f"Unsloth-MLX: merged model saved -> {save_directory}")
    return str(save_directory)


def save_pretrained_gguf(
    model,
    save_directory,
    tokenizer=None,
    quantization_method: str = "f16",
    base_model_path: Optional[str] = None,
    config: Optional[dict] = None,
    gguf_filename: Optional[str] = None,
):
    """
    Merge adapters, de-quantize, save the model, then export a GGUF file for
    llama.cpp / Ollama. Only llama/mistral/mixtral architectures are supported
    by the MLX GGUF writer.
    """
    import mlx.core as mx
    from mlx_lm.utils import dequantize_model, save

    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)
    cfg = _resolve_config(model, config)
    src = _base_model_path(model, base_model_path)

    model_type = cfg.get("model_type", "")
    if model_type not in _GGUF_SUPPORTED:
        raise ValueError(
            f"Unsloth-MLX: GGUF export supports {sorted(_GGUF_SUPPORTED)}, but this "
            f"model is '{model_type or 'unknown'}'. Use save_pretrained_merged instead."
        )

    # GGUF needs dense weights.
    merge_lora(model, dequantize=True)
    model = dequantize_model(model)
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)
    mx.eval(model.parameters())

    # IMPORTANT: build the GGUF tensors *before* save(). In this mlx-lm version
    # ``utils.save`` frees the model's parameter buffers (even with
    # donate_model=False), so reading them afterwards yields empty arrays. The
    # cast below allocates fresh, independent arrays that survive save().
    gguf_weights = _prepare_gguf_weights(dict(tree_flatten(model.parameters())), cfg)

    # Persist the merged HF-style model (writes config.json + tokenizer.json,
    # which the GGUF metadata builder needs).
    save(save_directory, src, model, tokenizer, cfg, donate_model=False)

    gguf_filename = gguf_filename or f"unsloth-merged-{quantization_method}.gguf"
    out_path = save_directory / gguf_filename
    _write_gguf(save_directory, gguf_weights, cfg, str(out_path))
    print(f"Unsloth-MLX: GGUF exported -> {out_path}")
    return str(out_path)


def _prepare_gguf_weights(weights, config):
    """
    Permute attention q/k, rename to GGUF tensor names, cast to GGUF-friendly
    dtypes and force row-major layout.

    mlx-lm's converter permutes q/k via ``reshape -> swapaxes -> reshape`` which
    yields non-contiguous views; ``mx.save_gguf`` rejects those ("can only
    serialize row-major arrays"), so we add the missing ``mx.contiguous`` pass.
    Returns brand-new arrays independent of ``model``.
    """
    import mlx.core as mx
    from mlx_lm.gguf import permute_weights, translate_weight_names

    if config.get("quantization", None):
        raise NotImplementedError(
            "Unsloth-MLX: GGUF conversion of still-quantized models is unsupported; "
            "the exporter de-quantizes first, so this indicates leftover quant config."
        )

    n_head = config["num_attention_heads"]
    n_kv = config.get("num_key_value_heads", n_head)
    weights = {
        k: (
            permute_weights(v, n_head, n_head)
            if "self_attn.q_proj.weight" in k
            else permute_weights(v, n_head, n_kv)
            if "self_attn.k_proj.weight" in k
            else v
        )
        for k, v in weights.items()
    }
    weights = {translate_weight_names(k): v for k, v in weights.items()}

    def _cast(k, v):
        if v.dtype == mx.bfloat16:
            v = v.astype(mx.float32).astype(mx.float16)
        elif "norm" in k:
            v = v.astype(mx.float32)
        else:
            v = v.astype(mx.float16)
        return mx.contiguous(v)

    weights = {k: _cast(k, v) for k, v in weights.items()}
    mx.eval(weights)
    return weights


def _write_gguf(model_path, gguf_weights, config, output_file_path):
    """Build GGUF metadata from the saved tokenizer and serialize the tensors."""
    from pathlib import Path

    import mlx.core as mx
    from mlx_lm.gguf import HfVocab, prepare_metadata

    model_path = Path(model_path)
    if not (model_path / "tokenizer.json").exists():
        raise ValueError("Unsloth-MLX: tokenizer.json not found for GGUF metadata.")
    vocab = HfVocab.load(model_path)
    metadata = prepare_metadata(config, vocab)
    mx.save_gguf(output_file_path, gguf_weights, metadata)
    print(f"Unsloth-MLX: converted GGUF model saved as {output_file_path}")


def attach_export_methods(model):
    """Bind ``save_pretrained_merged`` / ``save_pretrained_gguf`` onto a model."""
    import types

    model.save_pretrained_merged = types.MethodType(
        lambda self, save_directory, tokenizer=None, **kw: save_pretrained_merged(
            self, save_directory, tokenizer, **kw
        ),
        model,
    )
    model.save_pretrained_gguf = types.MethodType(
        lambda self, save_directory, tokenizer=None, **kw: save_pretrained_gguf(
            self, save_directory, tokenizer, **kw
        ),
        model,
    )
    model.merge_lora = types.MethodType(
        lambda self, dequantize=False: merge_lora(self, dequantize), model
    )
    return model
