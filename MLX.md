# Unsloth on Apple Silicon (MLX backend)

This fork adds a **self-contained, pure-MLX backend** so you can fine-tune LLMs
on Apple Silicon (M-series) with the same `unsloth` API you already use on
NVIDIA GPUs. No CUDA, no Triton, no PyTorch on the hot path — just Apple's
[MLX](https://github.com/ml-explore/mlx) running on the Metal GPU.

```python
from unsloth import FastLanguageModel, MLXTrainer, MLXTrainingConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", max_seq_length=1024, load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16)

trainer = MLXTrainer(
    model, tokenizer, train_dataset=my_dataset,
    args=MLXTrainingConfig(max_steps=60, learning_rate=2e-4,
                           train_on_responses_only=True),
)
trainer.train()
model.save_pretrained_merged("outputs/merged", tokenizer)
```

## How it works

`import unsloth` detects the platform **before importing torch**:

```
unsloth/__init__.py
  └─ on Darwin/arm64 + `mlx` installed  →  unsloth.mlx  (this backend)
  └─ otherwise                          →  unsloth._gpu_init (CUDA/ROCm/XPU)
```

The MLX backend lives entirely in-tree under `unsloth/mlx/`:

| Module                | Responsibility                                                        |
|-----------------------|-----------------------------------------------------------------------|
| `runtime.py`          | Device / MLX detection, bf16 capability, memory stats                 |
| `loader.py`           | `FastMLXModel.from_pretrained` / `get_peft_model`                     |
| `quant.py`            | In-memory 4-bit/8-bit quantization for QLoRA                          |
| `lora.py`             | LoRA / QLoRA / DoRA injection, target-module mapping                  |
| `data.py`             | Chat-template / alpaca / text formatting + completion-only masking    |
| `trainer.py`          | From-scratch MLX SFT loop (optimizer, schedule, grad-accum, clipping) |
| `export.py`           | Adapter merge, merged-safetensors save, GGUF export                   |

Model *architectures*, weight loading and quantization reuse the maintained
`mlx-lm` library; everything Unsloth-specific (the trainer, LoRA wiring, data
pipeline, exporter) is implemented here.

## Features

- **LoRA SFT** — low-rank adapters on attention + MLP projections.
- **QLoRA (4-bit / 8-bit)** — adapters over a quantized frozen base; `load_in_4bit=True`.
- **Full fine-tuning** — `full_finetuning=True` updates every weight.
- **Completion-only loss** — `train_on_responses_only=True` masks prompt tokens.
- **Data formats** — chat `messages`/`conversations`, alpaca `instruction/input/output`,
  `prompt`/`completion`, plain `text`, or a custom `formatting_func`.
- **Optimizers** — AdamW, Adam, Lion, SGD; warmup + cosine/linear/constant schedules;
  gradient accumulation (token-weighted) and gradient clipping.
- **Gradient checkpointing** — `use_gradient_checkpointing=True`.
- **Export** — `save_pretrained_merged` (16-bit / de-quantized) and
  `save_pretrained_gguf` (llama/mistral/mixtral) for llama.cpp / Ollama.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install mlx mlx-lm
pip install -e .          # this fork
```

Requirements: macOS on Apple Silicon (arm64) and `mlx`. The MLX path never
imports PyTorch.

## API notes / mapping from CUDA Unsloth

- `FastLanguageModel.from_pretrained(...)` → `(model, tokenizer)` (same as upstream).
- `get_peft_model(...)` accepts `r`, `target_modules`, `lora_alpha`, `lora_dropout`,
  `use_rslora`, `use_dora`, `use_gradient_checkpointing`, `random_state`,
  `full_finetuning`. (`bias`, `loftq_config` are accepted but no-op on MLX.)
- Instead of TRL's `SFTTrainer`/`SFTConfig`, use `MLXTrainer` / `MLXTrainingConfig`.
  `MLXTrainingConfig` accepts the common HF `TrainingArguments` field names
  (`per_device_train_batch_size`, `gradient_accumulation_steps`, `learning_rate`,
  `num_train_epochs`, `max_steps`, `warmup_steps`/`warmup_ratio`,
  `lr_scheduler_type`, `weight_decay`, `logging_steps`, `save_steps`, ...) and
  ignores unknown kwargs.

## Limitations

- Vision / sentence-transformer / RL (GRPO/DPO) models are not yet wired into the
  MLX path.
- `packing=True` falls back to padded batching.
- GGUF export covers llama/mistral/mixtral (the architectures MLX's GGUF writer
  supports); other models export as merged safetensors.
- Multi-GPU is N/A (single unified-memory device).

## Tests

```bash
# Fast, offline (tiny synthetic model) — validates the whole pipeline:
PYTHONPATH=. .venv/bin/python tests/test_mlx_backend.py

# Real models (downloads weights):
PYTHONPATH=. .venv/bin/python tests/e2e_real_model.py   # LoRA + QLoRA on Qwen2.5-0.5B
PYTHONPATH=. .venv/bin/python tests/e2e_gguf.py         # GGUF export on TinyLlama-1.1B
```

Verified on an Apple M5: Qwen2.5-0.5B LoRA + QLoRA train, merge, and generate
correctly; TinyLlama-1.1B exports a valid ~2.2GB f16 GGUF.
