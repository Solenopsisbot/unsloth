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
LoRA / QLoRA / DoRA adapter injection for MLX models.

Translates Unsloth's PEFT-style configuration (``r``, ``lora_alpha``,
``target_modules`` short names, ``use_rslora`` ...) into the layer-key + scale
config that ``mlx_lm.tuner.utils.linear_to_lora_layers`` expects, then injects
the adapters and reports trainable parameter counts.
"""

import math
from typing import Iterable, List, Optional, Sequence, Union

import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters

__all__ = [
    "DEFAULT_TARGET_MODULES",
    "apply_lora",
    "build_lora_keys",
    "count_parameters",
    "mark_full_finetuning",
]

# The classic Unsloth LoRA target set: attention + MLP projections.
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _layers_of(model: nn.Module):
    if hasattr(model, "layers"):
        return model.layers
    # Some MLX architectures nest transformer blocks under ``model``.
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(
        "Unsloth-MLX: could not locate transformer blocks (`.layers`) on this "
        "model; LoRA injection needs them to enumerate target modules."
    )


def build_lora_keys(
    model: nn.Module,
    target_modules: Union[str, Sequence[str], None],
) -> Optional[List[str]]:
    """
    Resolve Unsloth's short target-module names (e.g. ``"q_proj"``) into the
    full per-block module paths MLX matches against (e.g.
    ``"self_attn.q_proj"``).

    Returns ``None`` to mean "auto-detect every linear layer" (mlx-lm default).
    """
    if target_modules is None or target_modules == "all-linear":
        return None

    if isinstance(target_modules, str):
        target_modules = [target_modules]
    wanted = set(target_modules)

    keys: set = set()
    quantizable = (nn.Linear, nn.QuantizedLinear, nn.Embedding, nn.QuantizedEmbedding)
    for layer in _layers_of(model):
        for path, module in layer.named_modules():
            if not path:
                continue
            leaf = path.split(".")[-1]
            if leaf in wanted and (
                hasattr(module, "to_lora") or isinstance(module, quantizable)
            ):
                keys.add(path)
    return sorted(keys)


def count_parameters(model: nn.Module):
    """Return ``(trainable, total)`` parameter counts."""
    trainable = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    total = sum(p.size for _, p in tree_flatten(model.parameters()))
    return trainable, total


def mark_full_finetuning(model: nn.Module) -> nn.Module:
    """Unfreeze every parameter for full fine-tuning."""
    model.unfreeze()
    model.train()
    return model


def apply_lora(
    model: nn.Module,
    r: int = 16,
    target_modules: Union[str, Sequence[str], None] = DEFAULT_TARGET_MODULES,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    use_rslora: bool = False,
    use_dora: bool = False,
    num_layers: Optional[int] = None,
    verbose: bool = True,
) -> nn.Module:
    """
    Freeze the base model and inject LoRA adapters.

    The LoRA scale follows the PEFT convention ``alpha / r`` (or
    ``alpha / sqrt(r)`` for rank-stabilized LoRA).
    """
    if r <= 0:
        raise ValueError(f"Unsloth-MLX: LoRA rank `r` must be > 0, got {r}.")

    layers = _layers_of(model)
    if num_layers is None:
        num_layers = len(layers)

    if use_rslora:
        scale = lora_alpha / math.sqrt(r)
    else:
        scale = lora_alpha / r

    config = {
        "rank": r,
        "scale": scale,
        "dropout": float(lora_dropout),
    }
    keys = build_lora_keys(model, target_modules)
    if keys is not None:
        config["keys"] = keys

    # Freeze everything first; the freshly-created LoRA params come back
    # unfrozen (and thus trainable) because they did not exist at freeze time.
    model.freeze()
    linear_to_lora_layers(model, num_layers, config, use_dora=use_dora)
    model.train()

    if verbose:
        print_trainable_parameters(model)
    return model
