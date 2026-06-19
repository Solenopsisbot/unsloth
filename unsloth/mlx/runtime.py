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
Runtime / device detection for the Unsloth MLX backend.

This module is intentionally dependency-light: it must be importable on hosts
that do *not* have MLX (e.g. the dispatcher in ``unsloth/__init__.py`` calls
``is_mlx_available`` before committing to the MLX path), so the heavy MLX
imports are all done lazily inside the functions that need them.
"""

import functools
import importlib.util
import platform

__all__ = [
    "is_mlx_available",
    "is_apple_silicon",
    "device_name",
    "is_bfloat16_supported",
    "get_memory_stats",
]


@functools.cache
def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@functools.cache
def is_mlx_available() -> bool:
    """True only when we are on Apple Silicon *and* the ``mlx`` package imports."""
    if not is_apple_silicon():
        return False
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx  # noqa: F401
    except Exception:
        return False
    return True


@functools.cache
def device_name() -> str:
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        return info.get("device_name", "Apple Silicon") or "Apple Silicon"
    except Exception:
        return "Apple Silicon"


@functools.cache
def is_bfloat16_supported() -> bool:
    """
    bf16 is unreliable on the very first Apple GPUs (M1/M2 families). Newer
    chips (M3+) handle it cleanly, so prefer bf16 there and fall back to fp16.
    """
    name = device_name()
    return not name.startswith(("Apple M1", "Apple M2"))


def get_memory_stats() -> dict:
    """Return MLX GPU memory usage in GB (best-effort)."""
    try:
        import mlx.core as mx

        scale = 1.0 / (1024 ** 3)
        return {
            "active_gb": mx.get_active_memory() * scale,
            "peak_gb": mx.get_peak_memory() * scale,
            "cache_gb": mx.get_cache_memory() * scale,
        }
    except Exception:
        return {"active_gb": 0.0, "peak_gb": 0.0, "cache_gb": 0.0}
