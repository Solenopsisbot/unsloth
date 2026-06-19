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
``FastMLXModel`` - the MLX equivalent of Unsloth's ``FastLanguageModel``.

Loads a HF / MLX model with Apple's MLX runtime, optionally quantizes it for
QLoRA, and attaches LoRA adapters (or unfreezes everything for full
fine-tuning). The objects returned here are plain ``mlx.nn.Module`` /
``TokenizerWrapper`` instances decorated with an ``._unsloth`` config dict so
the trainer and exporter know what was loaded.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from . import runtime
from .export import attach_export_methods
from .lora import DEFAULT_TARGET_MODULES, apply_lora, count_parameters, mark_full_finetuning
from .quant import is_quantized, quantize_for_qlora

__all__ = ["FastMLXModel", "UnslothMLXConfig"]


_DTYPE_ALIASES = {
    None: None,
    "auto": None,
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "torch.float16": "float16",
    "fp32": "float32",
    "float32": "float32",
    "torch.float32": "float32",
}


def _resolve_dtype(dtype):
    if dtype is None:
        return None
    key = dtype if isinstance(dtype, str) else getattr(dtype, "__name__", str(dtype))
    key = key.replace("torch.", "") if isinstance(key, str) else key
    name = _DTYPE_ALIASES.get(dtype, _DTYPE_ALIASES.get(key, None))
    if name is None and isinstance(dtype, str):
        raise ValueError(f"Unsloth-MLX: unknown dtype '{dtype}'.")
    if name is None:
        return None
    import mlx.core as mx

    return getattr(mx, name)


@dataclass
class UnslothMLXConfig:
    """Bookkeeping attached to a loaded model as ``model._unsloth``."""

    model_name: str = ""
    max_seq_length: int = 2048
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    full_finetuning: bool = False
    quantized: bool = False
    use_gradient_checkpointing: Union[bool, str] = True
    has_lora: bool = False
    quant_config: dict = field(default_factory=dict)


def _banner(model_name, dtype_name, quantized, n_params=None):
    dev = runtime.device_name()
    mem = runtime.get_memory_stats()
    print("==((  Unsloth-MLX: Apple Silicon fine-tuning  ))==")
    print(f"   \\\\  Device: {dev}  |  MLX GPU backend")
    print(f"   //  Model:  {model_name}")
    bits = "4-bit (QLoRA)" if quantized else (dtype_name or "native")
    line = f"   \\\\  Precision: {bits}"
    if n_params is not None:
        line += f"  |  {n_params/1e9:.2f}B params"
    print(line)
    print(f"   //  Memory: {mem['active_gb']:.2f} GB active")


class FastMLXModel:
    @staticmethod
    def from_pretrained(
        model_name: str = "unsloth/Llama-3.2-1B-Instruct",
        max_seq_length: int = 2048,
        dtype=None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        full_finetuning: bool = False,
        token: Optional[str] = None,
        revision: Optional[str] = None,
        trust_remote_code: bool = False,  # accepted for API parity
        quantize_group_size: int = 64,
        quantize_bits: Optional[int] = None,
        verbose: bool = True,
        **kwargs,
    ):
        """
        Load a model + tokenizer onto the MLX GPU.

        Returns ``(model, tokenizer)`` just like ``FastLanguageModel``.
        """
        if not runtime.is_mlx_available():
            raise RuntimeError(
                "Unsloth-MLX: MLX is not available. This backend only runs on "
                "Apple Silicon with the `mlx` package installed."
            )

        import mlx.core as mx
        from mlx_lm.utils import load as mlx_load

        if token:
            os.environ.setdefault("HF_TOKEN", token)
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)

        if load_in_8bit:
            print(
                "Unsloth-MLX: 8-bit base weights are mapped to MLX 8-bit "
                "quantization (group-wise affine)."
            )

        model, tokenizer, config = mlx_load(
            model_name, return_config=True, revision=revision
        )

        # Optional dtype cast for non-quantized weights.
        resolved = _resolve_dtype(dtype)
        already_quant = is_quantized(config)
        if resolved is not None and not already_quant:
            model.set_dtype(resolved)

        # Quantize for QLoRA if requested and not already quantized.
        quantized = already_quant
        if (load_in_4bit or load_in_8bit) and not already_quant and not full_finetuning:
            bits = quantize_bits or (8 if load_in_8bit else 4)
            model, config = quantize_for_qlora(
                model, config, bits=bits, group_size=quantize_group_size
            )
            quantized = True
        elif (load_in_4bit or load_in_8bit) and full_finetuning:
            print(
                "Unsloth-MLX: `full_finetuning=True` overrides 4/8-bit loading; "
                "keeping full-precision weights."
            )

        mx.eval(model.parameters())

        cfg = UnslothMLXConfig(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            full_finetuning=full_finetuning,
            quantized=quantized,
            quant_config=config,
        )
        model._unsloth = cfg
        # Stash for the exporter / fuse path.
        model._unsloth_quant_config = config
        attach_export_methods(model)
        # Tokenizer convenience: expose max length.
        try:
            tokenizer.model_max_length = max_seq_length
        except Exception:
            pass

        if verbose:
            _, total = count_parameters(model)
            dtype_name = resolved.__name__ if resolved is not None else None
            _banner(model_name, dtype_name, quantized, total)

        return model, tokenizer

    @staticmethod
    def get_peft_model(
        model,
        r: int = 16,
        target_modules: Union[str, Sequence[str], None] = DEFAULT_TARGET_MODULES,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        bias: str = "none",
        use_gradient_checkpointing: Union[bool, str] = True,
        random_state: int = 3407,
        use_rslora: bool = False,
        use_dora: bool = False,
        loftq_config=None,
        full_finetuning: Optional[bool] = None,
        num_lora_layers: Optional[int] = None,
        verbose: bool = True,
        **kwargs,
    ):
        """Attach LoRA adapters (or unfreeze all weights for full fine-tuning)."""
        import mlx.core as mx

        mx.random.seed(random_state)

        cfg: UnslothMLXConfig = getattr(model, "_unsloth", None) or UnslothMLXConfig()
        if full_finetuning is None:
            full_finetuning = cfg.full_finetuning

        if bias not in ("none", None):
            print(
                f"Unsloth-MLX: LoRA `bias='{bias}'` is not supported on MLX; "
                "using bias='none'."
            )
        if loftq_config:
            print("Unsloth-MLX: LoftQ initialization is not supported on MLX; ignoring.")

        cfg.use_gradient_checkpointing = use_gradient_checkpointing

        if full_finetuning:
            mark_full_finetuning(model)
            cfg.full_finetuning = True
            cfg.has_lora = False
            if verbose:
                trainable, total = count_parameters(model)
                print(
                    f"Unsloth-MLX: full fine-tuning -> {trainable:,} / {total:,} "
                    f"trainable params (100%)."
                )
        else:
            if cfg.quantized:
                print("Unsloth-MLX: applying QLoRA adapters over 4-bit base weights.")
            apply_lora(
                model,
                r=r,
                target_modules=target_modules,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                use_rslora=use_rslora,
                use_dora=use_dora,
                num_layers=num_lora_layers,
                verbose=verbose,
            )
            cfg.has_lora = True

        model._unsloth = cfg
        return model
