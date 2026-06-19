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

import os, importlib.util, platform

os.environ["UNSLOTH_IS_PRESENT"] = "1"

# ── Windows console UTF-8 safety ─────────────────────────────────────────────
# Legacy Windows consoles (cp1252) can't encode Unsloth's emoji/box-drawing
# glyphs and crash with UnicodeEncodeError. Force stdout/stderr to UTF-8 only on
# Windows and only when not already UTF-8; no-op elsewhere. errors="replace"
# guarantees we never crash on an unencodable glyph.
if platform.system() == "Windows":
    import sys as _sys
    for _name in ("stdout", "stderr"):
        _s = getattr(_sys, _name, None)
        try:
            _enc = (getattr(_s, "encoding", None) or "").lower()
            if _s is not None and hasattr(_s, "reconfigure") and "utf" not in _enc:
                _s.reconfigure(encoding = "utf-8", errors = "replace")
        except Exception:
            pass


def _is_mlx_available():
    # MLX path is gated on Apple Silicon + an importable `mlx`. The actual
    # implementation lives *in-tree* under `unsloth.mlx` (this fork replaces the
    # external `unsloth_zoo.mlx` dependency so the MLX backend is self-contained).
    if (
        os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") == "1"
        or platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or importlib.util.find_spec("mlx") is None
    ):
        return False
    try:
        from unsloth.mlx.runtime import is_mlx_available
    except ImportError:
        return False
    return is_mlx_available()


# Detect Apple Silicon + MLX before any torch/numpy imports
_IS_MLX = _is_mlx_available()

if _IS_MLX:
    # In-tree, torch-free MLX backend.
    from unsloth.mlx.loader import FastMLXModel
    from unsloth.mlx.trainer import MLXTrainer, MLXTrainingConfig, TrainStats
    from unsloth.mlx.data import SFTDataset
    from unsloth.mlx.export import (
        merge_lora,
        save_pretrained_merged,
        save_pretrained_gguf,
    )
    from unsloth.mlx import runtime as _mlx_runtime

    # Best-effort raw-text dataprep helpers (torch-free); optional on MLX.
    try:
        from pathlib import Path as _Path

        _raw_text_path = _Path(__file__).resolve().parent / "dataprep" / "raw_text.py"
        _raw_text_spec = importlib.util.spec_from_file_location(
            "unsloth._mlx_raw_text", _raw_text_path
        )
        if _raw_text_spec is not None and _raw_text_spec.loader is not None:
            _raw_text = importlib.util.module_from_spec(_raw_text_spec)
            _raw_text_spec.loader.exec_module(_raw_text)
            RawTextDataLoader = getattr(_raw_text, "RawTextDataLoader", None)
            TextPreprocessor = getattr(_raw_text, "TextPreprocessor", None)
            del _raw_text, _raw_text_spec, _raw_text_path, _Path
    except Exception:
        RawTextDataLoader = None
        TextPreprocessor = None

    __version__ = "2026.6.6-mlx"
    DEVICE_TYPE = "mlx"

    class FastLanguageModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FastMLXModel.from_pretrained(*args, **kwargs)

        @staticmethod
        def get_peft_model(*args, **kwargs):
            return FastMLXModel.get_peft_model(*args, **kwargs)

        @staticmethod
        def for_inference(*args, **kwargs):
            return args[0] if args else None

        @staticmethod
        def for_training(*args, **kwargs):
            return args[0] if args else None

    class FastVisionModel(FastLanguageModel):
        @staticmethod
        def from_pretrained(*args, **kwargs):
            kwargs.setdefault("text_only", False)
            return FastMLXModel.from_pretrained(*args, **kwargs)

    FastTextModel = FastLanguageModel
    FastModel = FastLanguageModel

    class FastSentenceTransformer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise NotImplementedError(
                "Unsloth: FastSentenceTransformer is not yet supported on MLX."
            )

        @staticmethod
        def get_peft_model(*args, **kwargs):
            raise NotImplementedError(
                "Unsloth: FastSentenceTransformer is not yet supported on MLX."
            )

    def is_bfloat16_supported():
        return _mlx_runtime.is_bfloat16_supported()

    is_bf16_supported = is_bfloat16_supported

    class UnslothVisionDataCollator:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(
                "Unsloth: UnslothVisionDataCollator is not used on MLX. "
                "Use the MLX trainer/data path instead."
            )

else:
    # GPU path: load everything from _gpu_init
    from ._gpu_init import *
    from ._gpu_init import __version__
