# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""
Offline tests for the Unsloth MLX backend.

These build a tiny real MLX Llama model + a char-level tokenizer so the full
LoRA / dataset / trainer / merge pipeline can be exercised without any network
access or large weights. Run directly:

    PYTHONPATH=. .venv/bin/python tests/test_mlx_backend.py
"""

import os
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

# Ensure the fork is importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unsloth.mlx import data as data_mod
from unsloth.mlx import lora as lora_mod
from unsloth.mlx import trainer as trainer_mod
from unsloth.mlx import export as export_mod
from unsloth.mlx.loader import UnslothMLXConfig

VOCAB = 256
EOS = 255
PAD = 0


def build_tiny_model(n_layers=2, hidden=64, vocab=VOCAB):
    from mlx_lm.models import llama

    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        intermediate_size=hidden * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
    )
    model = llama.Model(args)
    mx.eval(model.parameters())
    model._unsloth = UnslothMLXConfig(model_name="tiny-llama-test", max_seq_length=64)
    model._unsloth_quant_config = {"model_type": "llama"}
    return model


class CharTokenizer:
    """Minimal byte-level tokenizer; no chat template (exercises text paths)."""

    chat_template = None
    eos_token_id = EOS
    pad_token_id = PAD

    def encode(self, text, add_special_tokens=True):
        ids = [min(b, VOCAB - 2) for b in text.encode("utf-8")][:60]
        return ids

    def save_pretrained(self, path):
        with open(os.path.join(path, "tokenizer_marker.txt"), "w") as f:
            f.write("char tokenizer")


def ok(name):
    print(f"  [PASS] {name}")


def test_lora_keys_and_injection():
    model = build_tiny_model()
    keys = lora_mod.build_lora_keys(model, lora_mod.DEFAULT_TARGET_MODULES)
    assert any("q_proj" in k for k in keys), keys
    assert any("gate_proj" in k for k in keys), keys
    ok(f"build_lora_keys -> {len(keys)} keys incl {keys[0]}")

    trainable_before, total = lora_mod.count_parameters(model)
    lora_mod.apply_lora(model, r=8, lora_alpha=16, verbose=False)
    trainable_after, total2 = lora_mod.count_parameters(model)
    # LoRA adds a small number of A/B params, so total grows slightly.
    assert total2 >= total, (total, total2)
    assert 0 < trainable_after < total2, (trainable_after, total2)
    # Only the LoRA params should be trainable now (far fewer than the base).
    assert trainable_after < trainable_before, (trainable_after, trainable_before)
    ok(f"apply_lora -> trainable {trainable_after:,}/{total2:,} ({100*trainable_after/total2:.2f}%)")


def test_full_finetuning():
    model = build_tiny_model()
    lora_mod.mark_full_finetuning(model)
    trainable, total = lora_mod.count_parameters(model)
    assert trainable == total, (trainable, total)
    ok(f"full finetuning -> {trainable:,}/{total:,} (100%)")


def make_text_dataset(n=24):
    samples = []
    for i in range(n):
        samples.append({"text": f"The capital of country {i % 5} is city number {i}."})
    return samples


def make_alpaca_dataset(n=24):
    rows = []
    for i in range(n):
        rows.append(
            {
                "instruction": f"Add {i} and 1.",
                "input": "",
                "output": f"The answer is {i+1}.",
            }
        )
    return rows


def test_dataset_text():
    tok = CharTokenizer()
    ds = data_mod.SFTDataset(make_text_dataset(), tok, max_seq_length=64)
    assert len(ds) == 24
    ids, mask = ds[0]
    assert len(ids) == len(mask)
    assert ids[-1] == EOS
    assert all(m == 1.0 for m in mask)  # full-text loss
    ok(f"SFTDataset(text) -> {len(ds)} examples, stats={ds.stats()}")


def test_dataset_alpaca_completion_only():
    tok = CharTokenizer()
    ds = data_mod.SFTDataset(
        make_alpaca_dataset(), tok, max_seq_length=128, train_on_responses_only=True
    )
    ids, mask = ds[0]
    # Some prompt tokens must be masked to 0, some response tokens must be 1.
    assert 0.0 in mask, "no masked prompt tokens"
    assert any(m == 1.0 for m in mask), "no unmasked response tokens"
    n_masked = sum(1 for m in mask if m == 0.0)
    ok(f"SFTDataset(alpaca, completion-only) -> {n_masked}/{len(mask)} tokens masked")


def test_batch_iteration():
    tok = CharTokenizer()
    ds = data_mod.SFTDataset(make_text_dataset(), tok, max_seq_length=64)
    it = data_mod.iterate_sft_batches(ds, batch_size=4, max_seq_length=64, shuffle=True, seed=0)
    batch = next(it)
    assert batch["inputs"].shape[0] == 4
    assert batch["inputs"].shape == batch["loss_mask"].shape
    assert batch["inputs"].dtype == mx.int32
    ok(f"iterate_sft_batches -> inputs {batch['inputs'].shape}, mask {batch['loss_mask'].shape}")


def test_loss_and_grad():
    model = build_tiny_model()
    lora_mod.apply_lora(model, r=8, verbose=False)
    inputs = mx.array([[1, 2, 3, 4, 5, 6]])
    mask = mx.ones((1, 6))
    loss, ntoks = trainer_mod.sft_loss(model, inputs, mask)
    assert mx.isfinite(loss).item(), loss
    lvg = nn.value_and_grad(model, trainer_mod.sft_loss)
    (loss2, _), grads = lvg(model, inputs, mask)
    flat = dict(tree_flatten(grads))
    assert len(flat) > 0
    ok(f"sft_loss={float(loss):.4f}, grads computed for {len(flat)} tensors")


def test_trainer_loss_decreases():
    model = build_tiny_model()
    lora_mod.apply_lora(model, r=8, lora_alpha=16, verbose=False)
    tok = CharTokenizer()
    # Repeat a tiny set so the model can actually memorize -> loss should drop.
    data = [{"text": "hello world this is unsloth on mlx"}] * 16
    with tempfile.TemporaryDirectory() as tmp:
        cfg = trainer_mod.MLXTrainingConfig(
            output_dir=tmp,
            learning_rate=1e-3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            max_steps=20,
            warmup_steps=2,
            logging_steps=10,
            max_seq_length=64,
            lr_scheduler_type="cosine",
        )
        tr = trainer_mod.MLXTrainer(model, tokenizer=tok, train_dataset=data, args=cfg)
        first_loss = trainer_mod.sft_loss(
            model, mx.array([tok.encode("hello world this is unsloth on mlx")]), 
            mx.ones((1, len(tok.encode("hello world this is unsloth on mlx")))),
        )[0].item()
        stats = tr.train()
        last_loss = stats.history[-1]["loss"]
        assert last_loss < first_loss, (first_loss, last_loss)
        assert os.path.exists(os.path.join(tmp, "adapters.safetensors"))
        assert os.path.exists(os.path.join(tmp, "adapter_config.json"))
    ok(f"trainer: loss {first_loss:.3f} -> {last_loss:.3f}, adapters saved")


def test_merge_lora():
    model = build_tiny_model()
    lora_mod.apply_lora(model, r=8, verbose=False)
    # Quick check that LoRA modules exist, then fuse them away.
    has_lora_before = any(
        type(m).__name__.startswith(("LoRA", "DoRA"))
        for _, m in model.named_modules()
    )
    assert has_lora_before
    export_mod.merge_lora(model, dequantize=False)
    has_lora_after = any(
        type(m).__name__.startswith(("LoRA", "DoRA"))
        for _, m in model.named_modules()
    )
    assert not has_lora_after, "LoRA layers remained after merge"
    # Forward still works post-merge.
    out = model(mx.array([[1, 2, 3, 4]]))
    assert out.shape == (1, 4, VOCAB)
    ok("merge_lora: adapters fused, forward pass intact")


def test_config_from_kwargs_aliases():
    cfg = trainer_mod.MLXTrainingConfig.from_kwargs(
        batch_size=8, learning_rate=5e-5, unknown_arg="ignored", num_train_epochs=2
    )
    assert cfg.per_device_train_batch_size == 8
    assert cfg.learning_rate == 5e-5
    assert "unknown_arg" in cfg.extra
    ok("MLXTrainingConfig.from_kwargs: aliases + unknown-kwarg passthrough")


def main():
    tests = [
        test_lora_keys_and_injection,
        test_full_finetuning,
        test_dataset_text,
        test_dataset_alpaca_completion_only,
        test_batch_iteration,
        test_loss_and_grad,
        test_config_from_kwargs_aliases,
        test_merge_lora,
        test_trainer_loss_decreases,
    ]
    print(f"Running {len(tests)} MLX backend tests...\n")
    for t in tests:
        print(f"- {t.__name__}")
        t()
    print("\nAll MLX backend tests passed.")


if __name__ == "__main__":
    main()
