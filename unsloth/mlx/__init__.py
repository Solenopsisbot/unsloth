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
Unsloth MLX backend - pure-MLX fine-tuning for Apple Silicon.

This subpackage is the in-tree replacement for ``unsloth_zoo.mlx``: it provides
the model loader, LoRA/QLoRA injection, the from-scratch SFT trainer and the
merge/GGUF exporter that ``unsloth/__init__.py`` dispatches to on Apple Silicon.

Keep the top-level import light: ``is_mlx_available`` must be callable on hosts
without MLX, so the heavy submodules are imported lazily via ``__getattr__``.
"""

from .runtime import is_apple_silicon, is_bfloat16_supported, is_mlx_available

__all__ = [
    "is_mlx_available",
    "is_apple_silicon",
    "is_bfloat16_supported",
    "FastMLXModel",
    "MLXTrainer",
    "MLXTrainingConfig",
    "TrainStats",
    "SFTDataset",
    "merge_lora",
    "save_pretrained_merged",
    "save_pretrained_gguf",
]


def __getattr__(name):
    # Lazy re-exports so importing this package never eagerly pulls in MLX.
    if name == "FastMLXModel":
        from .loader import FastMLXModel

        return FastMLXModel
    if name in ("MLXTrainer", "MLXTrainingConfig", "TrainStats"):
        from . import trainer

        return getattr(trainer, name)
    if name == "SFTDataset":
        from .data import SFTDataset

        return SFTDataset
    if name in ("merge_lora", "save_pretrained_merged", "save_pretrained_gguf"):
        from . import export

        return getattr(export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
