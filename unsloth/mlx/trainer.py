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
A from-scratch, pure-MLX SFT trainer.

No PyTorch, no Triton, no CUDA - just ``mlx.core`` / ``mlx.nn`` /
``mlx.optimizers``. Implements the bits Unsloth users expect:

  * configurable optimizer (AdamW / Adam / Lion / SGD)
  * warmup + cosine / linear / constant LR schedules
  * gradient accumulation (token-weighted)
  * gradient clipping
  * optional gradient checkpointing
  * completion-only loss masking (via the data pipeline)
  * periodic checkpointing of LoRA adapters (or full weights)
"""

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .data import SFTDataset, iterate_sft_batches

__all__ = ["MLXTrainingConfig", "MLXTrainer", "TrainStats"]


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #
@dataclass
class MLXTrainingConfig:
    """
    Mirrors the subset of HF ``TrainingArguments`` / TRL ``SFTConfig`` that maps
    cleanly onto MLX. Unknown kwargs are accepted and ignored so existing
    Unsloth scripts mostly work unchanged.
    """

    output_dir: str = "outputs"
    # optimization
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    optim: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    # schedule
    lr_scheduler_type: str = "linear"  # linear | cosine | constant | constant_with_warmup
    warmup_steps: int = 0
    warmup_ratio: float = 0.0
    # duration
    num_train_epochs: float = 1.0
    max_steps: int = -1
    # batching
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    max_seq_length: int = 2048
    packing: bool = False
    # data formatting
    dataset_text_field: str = "text"
    train_on_responses_only: bool = False
    add_eos_token: bool = True
    # misc
    seed: int = 3407
    shuffle: bool = True
    logging_steps: int = 1
    save_steps: int = 0  # 0 -> only save at the end
    grad_checkpoint: Optional[bool] = None  # None -> follow model config
    report_to: Optional[Union[str, list]] = None

    # extra kwargs bucket (so SFTConfig-style unknowns don't explode)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_kwargs(cls, **kwargs):
        known = {f.name for f in cls.__dataclass_fields__.values()}
        # accept a couple of common aliases
        if "per_device_train_batch_size" not in kwargs and "batch_size" in kwargs:
            kwargs["per_device_train_batch_size"] = kwargs.pop("batch_size")
        clean = {k: v for k, v in kwargs.items() if k in known}
        extra = {k: v for k, v in kwargs.items() if k not in known}
        cfg = cls(**clean)
        cfg.extra = extra
        return cfg


@dataclass
class TrainStats:
    steps: int
    train_loss: float
    train_runtime: float
    samples_per_second: float
    peak_memory_gb: float
    history: list = field(default_factory=list)

    # TRL-compatible accessor
    @property
    def metrics(self):
        return {
            "train_loss": self.train_loss,
            "train_runtime": self.train_runtime,
            "train_steps_per_second": self.steps / max(self.train_runtime, 1e-9),
        }


# --------------------------------------------------------------------------- #
#  Loss
# --------------------------------------------------------------------------- #
def sft_loss(model, inputs, loss_mask):
    """
    Causal-LM cross entropy with per-token weighting.

    ``inputs`` (B, T) ; we predict token ``t+1`` from positions ``0..T-2``.
    Returns ``(loss, num_tokens)`` where ``loss`` is the token-mean.
    """
    logits = model(inputs)
    logits = logits[:, :-1, :].astype(mx.float32)
    targets = inputs[:, 1:]
    weights = loss_mask[:, 1:]

    ce = nn.losses.cross_entropy(logits, targets)  # (B, T-1)
    ntoks = weights.sum()
    loss = (ce * weights).sum() / mx.maximum(ntoks, 1.0)
    return loss, ntoks


# --------------------------------------------------------------------------- #
#  Trainer
# --------------------------------------------------------------------------- #
class MLXTrainer:
    def __init__(
        self,
        model,
        tokenizer=None,
        train_dataset=None,
        eval_dataset=None,
        args: Optional[MLXTrainingConfig] = None,
        formatting_func: Optional[Callable] = None,
        data_collator=None,  # accepted for API parity, unused
        **kwargs,
    ):
        if args is None:
            args = MLXTrainingConfig.from_kwargs(**kwargs)
        elif not isinstance(args, MLXTrainingConfig):
            # Allow a HF TrainingArguments / SFTConfig-like object.
            args = MLXTrainingConfig.from_kwargs(**_as_dict(args))
        self.args = args
        self.model = model
        self.tokenizer = tokenizer

        ucfg = getattr(model, "_unsloth", None)
        max_len = args.max_seq_length or getattr(ucfg, "max_seq_length", 2048)

        if args.packing:
            print(
                "Unsloth-MLX: packing=True is not yet supported; falling back to "
                "padded batching."
            )

        # Build / wrap datasets.
        self.train_dataset = self._ensure_dataset(
            train_dataset, tokenizer, max_len, formatting_func
        )
        self.eval_dataset = (
            self._ensure_dataset(eval_dataset, tokenizer, max_len, formatting_func)
            if eval_dataset is not None
            else None
        )

        # Gradient checkpointing.
        use_gc = args.grad_checkpoint
        if use_gc is None:
            use_gc = bool(getattr(ucfg, "use_gradient_checkpointing", False))
        if use_gc:
            self._enable_grad_checkpoint()

        self._optimizer = None
        self._stats = None

    # ----------------------------------------------------------- dataset prep
    def _ensure_dataset(self, dataset, tokenizer, max_len, formatting_func):
        if dataset is None:
            return None
        if isinstance(dataset, SFTDataset):
            return dataset
        return SFTDataset(
            dataset,
            tokenizer,
            max_seq_length=max_len,
            dataset_text_field=self.args.dataset_text_field,
            formatting_func=formatting_func,
            train_on_responses_only=self.args.train_on_responses_only,
            add_eos_token=self.args.add_eos_token,
        )

    def _enable_grad_checkpoint(self):
        from mlx_lm.tuner.trainer import grad_checkpoint

        layers = getattr(self.model, "layers", None)
        if layers is None and hasattr(self.model, "model"):
            layers = getattr(self.model.model, "layers", None)
        if layers:
            grad_checkpoint(layers[0])
            print("Unsloth-MLX: gradient checkpointing enabled.")

    # ----------------------------------------------------------- optimization
    def _build_schedule(self, total_steps):
        a = self.args
        lr = a.learning_rate
        warmup = a.warmup_steps
        if warmup == 0 and a.warmup_ratio > 0:
            warmup = int(total_steps * a.warmup_ratio)
        warmup = max(0, min(warmup, max(total_steps - 1, 0)))

        sched_type = (a.lr_scheduler_type or "linear").lower()
        decay_steps = max(total_steps - warmup, 1)

        if sched_type in ("constant", "constant_with_warmup"):
            main = optim.schedulers.step_decay(lr, 1.0, 10_000_000) if hasattr(optim, "schedulers") else lr
            main = lr
        elif sched_type == "cosine":
            main = optim.cosine_decay(lr, decay_steps, end=lr * 0.1)
        else:  # linear (decay to ~0)
            main = optim.linear_schedule(lr, lr * 0.0, decay_steps)

        if warmup > 0:
            warm = optim.linear_schedule(0.0, lr, warmup)
            if isinstance(main, float):
                main = optim.linear_schedule(lr, lr, decay_steps)
            return optim.join_schedules([warm, main], [warmup])
        return main

    def _build_optimizer(self, total_steps):
        a = self.args
        schedule = self._build_schedule(total_steps)
        name = (a.optim or "adamw").lower().replace("_8bit", "").replace("_torch", "")
        if name in ("adamw", "adamw_hf", "paged_adamw"):
            opt = optim.AdamW(
                learning_rate=schedule,
                betas=[a.adam_beta1, a.adam_beta2],
                eps=a.adam_epsilon,
                weight_decay=a.weight_decay,
            )
        elif name == "adam":
            opt = optim.Adam(
                learning_rate=schedule, betas=[a.adam_beta1, a.adam_beta2], eps=a.adam_epsilon
            )
        elif name == "lion":
            opt = optim.Lion(
                learning_rate=schedule,
                betas=[a.adam_beta1, a.adam_beta2],
                weight_decay=a.weight_decay,
            )
        elif name in ("sgd", "sgd_momentum"):
            opt = optim.SGD(learning_rate=schedule, weight_decay=a.weight_decay, momentum=0.9)
        else:
            print(f"Unsloth-MLX: unknown optimizer '{a.optim}', using AdamW.")
            opt = optim.AdamW(learning_rate=schedule, weight_decay=a.weight_decay)
        return opt

    def _compute_total_steps(self):
        a = self.args
        n = len(self.train_dataset)
        eff_batch = a.per_device_train_batch_size * a.gradient_accumulation_steps
        updates_per_epoch = max(n // eff_batch, 1)
        if a.max_steps and a.max_steps > 0:
            return a.max_steps, updates_per_epoch
        total = int(math.ceil(a.num_train_epochs * updates_per_epoch))
        return max(total, 1), updates_per_epoch

    # ------------------------------------------------------------------- train
    def train(self, resume_from_checkpoint=None):
        a = self.args
        model = self.model
        mx.random.seed(a.seed)

        total_steps, updates_per_epoch = self._compute_total_steps()
        optimizer = self._build_optimizer(total_steps)
        self._optimizer = optimizer

        loss_and_grad = nn.value_and_grad(model, sft_loss)

        data_iter = iterate_sft_batches(
            self.train_dataset,
            batch_size=a.per_device_train_batch_size,
            max_seq_length=a.max_seq_length,
            shuffle=a.shuffle,
            seed=a.seed,
        )

        ga = a.gradient_accumulation_steps
        trainable, total_params = _param_counts(model)
        print(
            f"\nUnsloth-MLX: starting training\n"
            f"   steps={total_steps}  effective_batch="
            f"{a.per_device_train_batch_size * ga}  "
            f"(bs={a.per_device_train_batch_size} x ga={ga})\n"
            f"   trainable params={trainable:,} / {total_params:,}\n"
        )

        model.train()
        history = []
        running_loss = 0.0
        running_steps = 0
        t0 = time.perf_counter()
        n_seen = 0

        for step in range(1, total_steps + 1):
            accum_grads = None
            accum_tokens = 0.0
            step_loss = 0.0

            for _ in range(ga):
                batch = next(data_iter)
                (loss, ntoks), grads = loss_and_grad(
                    model, batch["inputs"], batch["loss_mask"]
                )
                ntoks_f = float(ntoks.item())
                # token-weighted accumulation
                if accum_grads is None:
                    accum_grads = tree_map(lambda g: g * ntoks_f, grads)
                else:
                    accum_grads = tree_map(
                        lambda a_, g: a_ + g * ntoks_f, accum_grads, grads
                    )
                accum_tokens += ntoks_f
                step_loss += float(loss.item()) * ntoks_f
                n_seen += batch["inputs"].shape[0]
                mx.eval(accum_grads)

            denom = max(accum_tokens, 1.0)
            grads = tree_map(lambda g: g / denom, accum_grads)
            step_loss /= denom

            if a.max_grad_norm and a.max_grad_norm > 0:
                grads, _ = optim.clip_grad_norm(grads, a.max_grad_norm)

            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

            running_loss += step_loss
            running_steps += 1

            if step % a.logging_steps == 0 or step == total_steps:
                lr_now = _current_lr(optimizer)
                avg = running_loss / max(running_steps, 1)
                mem = mx.get_peak_memory() / (1024 ** 3)
                print(
                    f"   step {step:>5}/{total_steps}  loss={avg:.4f}  "
                    f"lr={lr_now:.2e}  ppl={math.exp(min(avg, 20)):.2f}  "
                    f"peak_mem={mem:.2f}GB"
                )
                history.append({"step": step, "loss": avg, "lr": lr_now})
                running_loss = 0.0
                running_steps = 0

            if a.save_steps and step % a.save_steps == 0 and step != total_steps:
                self.save_model(Path(a.output_dir) / f"checkpoint-{step}")

        runtime = time.perf_counter() - t0
        final_loss = history[-1]["loss"] if history else float("nan")
        stats = TrainStats(
            steps=total_steps,
            train_loss=final_loss,
            train_runtime=runtime,
            samples_per_second=n_seen / max(runtime, 1e-9),
            peak_memory_gb=mx.get_peak_memory() / (1024 ** 3),
            history=history,
        )
        self._stats = stats
        print(
            f"\nUnsloth-MLX: done in {runtime:.1f}s  "
            f"({stats.samples_per_second:.1f} samples/s, "
            f"peak {stats.peak_memory_gb:.2f}GB)"
        )

        # Always persist the final adapters / weights.
        self.save_model(a.output_dir)
        return stats

    # ------------------------------------------------------------------- save
    def save_model(self, output_dir=None):
        """Save trainable params (LoRA adapters) or full weights to ``output_dir``."""
        output_dir = Path(output_dir or self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        ucfg = getattr(self.model, "_unsloth", None)
        full = bool(getattr(ucfg, "full_finetuning", False)) and not getattr(
            ucfg, "has_lora", False
        )

        if full:
            from mlx_lm.utils import save_model

            save_model(output_dir, self.model, donate_model=False)
            print(f"Unsloth-MLX: saved full model weights -> {output_dir}")
        else:
            adapters = dict(tree_flatten(self.model.trainable_parameters()))
            mx.save_safetensors(
                str(output_dir / "adapters.safetensors"), adapters
            )
            self._write_adapter_config(output_dir)
            print(f"Unsloth-MLX: saved LoRA adapters -> {output_dir/'adapters.safetensors'}")
        if self.tokenizer is not None:
            try:
                self.tokenizer.save_pretrained(str(output_dir))
            except Exception:
                pass
        return str(output_dir)

    def _write_adapter_config(self, output_dir: Path):
        ucfg = getattr(self.model, "_unsloth", None)
        config = {
            "fine_tune_type": "lora",
            "base_model": getattr(ucfg, "model_name", ""),
            "quantized": bool(getattr(ucfg, "quantized", False)),
            "trainer": "unsloth-mlx",
        }
        with open(output_dir / "adapter_config.json", "w") as f:
            json.dump(config, f, indent=2)


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
def _param_counts(model):
    trainable = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    total = sum(p.size for _, p in tree_flatten(model.parameters()))
    return trainable, total


def _current_lr(optimizer):
    lr = optimizer.learning_rate
    try:
        return float(lr.item())
    except Exception:
        return float(lr)


def _as_dict(obj):
    if isinstance(obj, dict):
        return obj
    out = {}
    for k in dir(obj):
        if k.startswith("_"):
            continue
        try:
            v = getattr(obj, k)
        except Exception:
            continue
        if callable(v):
            continue
        out[k] = v
    return out
