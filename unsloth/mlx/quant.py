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
In-memory weight quantization for QLoRA on Apple Silicon.

MLX quantizes ``nn.Linear`` / ``nn.Embedding`` weights into a packed integer
representation plus per-group scales/biases. A LoRA adapter applied on top of a
``QuantizedLinear`` gives us QLoRA: the frozen base stays 4-bit, only the small
fp16 adapters train.
"""

from typing import Optional

import mlx.nn as nn

from mlx_lm.utils import quantize_model as _mlx_quantize_model

__all__ = ["quantize_for_qlora", "is_quantized"]


def is_quantized(config: dict) -> bool:
    return bool(config) and ("quantization" in config or "quantization_config" in config)


def _make_quant_predicate(group_size: int):
    """
    Only quantize Linear/Embedding layers whose feature dim is divisible by the
    group size. MLX raises if it isn't, so we silently skip those (typically the
    lm_head on odd vocab sizes, or fused router projections).
    """

    def predicate(path: str, module: nn.Module) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        weight = getattr(module, "weight", None)
        if weight is None:
            return False
        # weight shape is (out_features, in_features) for Linear; the quantized
        # dimension is the last one (in_features).
        if weight.shape[-1] % group_size != 0:
            return False
        return True

    return predicate


def quantize_for_qlora(
    model: nn.Module,
    config: dict,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
    quant_predicate: Optional[callable] = None,
):
    """
    Quantize ``model`` in place to ``bits`` precision and return
    ``(model, updated_config)``. ``updated_config`` carries the ``quantization``
    block so the model can be re-loaded / saved correctly later.
    """
    if quant_predicate is None:
        quant_predicate = _make_quant_predicate(group_size)

    model, config = _mlx_quantize_model(
        model,
        dict(config) if config else {},
        group_size=group_size,
        bits=bits,
        mode=mode,
        quant_predicate=quant_predicate,
    )
    return model, config
