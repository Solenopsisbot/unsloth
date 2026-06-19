"""
End-to-end real-model smoke test for the Unsloth MLX backend.

Downloads a small ungated model and runs LoRA + QLoRA fine-tuning for a handful
of steps, then merges + (optionally) generates. Network required.

    PYTHONPATH=. .venv/bin/python tests/e2e_real_model.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unsloth  # noqa: E402  (must precede heavy imports on the MLX path)
from unsloth import FastLanguageModel, MLXTrainer, MLXTrainingConfig  # noqa: E402

MODEL = os.environ.get("E2E_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def tiny_chat_dataset(n=32):
    facts = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What color is the sky on a clear day?", "On a clear day the sky is blue."),
        ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare."),
        ("What is 2 plus 2?", "2 plus 2 equals 4."),
    ]
    rows = []
    for i in range(n):
        q, a = facts[i % len(facts)]
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        )
    return rows


def run(load_in_4bit: bool):
    tag = "QLoRA (4-bit)" if load_in_4bit else "LoRA (16-bit)"
    print(f"\n{'='*70}\n  {tag} run on {MODEL}\n{'='*70}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=512,
        load_in_4bit=load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
    )

    with tempfile.TemporaryDirectory() as tmp:
        cfg = MLXTrainingConfig(
            output_dir=os.path.join(tmp, "adapters"),
            learning_rate=2e-4,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            max_steps=8,
            warmup_steps=2,
            logging_steps=2,
            max_seq_length=512,
            train_on_responses_only=True,
            lr_scheduler_type="cosine",
        )
        trainer = MLXTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=tiny_chat_dataset(),
            args=cfg,
        )
        stats = trainer.train()
        assert stats.history, "no training history recorded"
        first, last = stats.history[0]["loss"], stats.history[-1]["loss"]
        print(f"  loss: {first:.3f} -> {last:.3f}")

        # Merge adapters into a standalone model.
        merged_dir = os.path.join(tmp, "merged")
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        assert os.path.exists(os.path.join(merged_dir, "config.json"))
        print(f"  merged model written to {merged_dir}")

        # Quick generation sanity check from the merged model.
        from mlx_lm import generate, load

        m2, t2 = load(merged_dir)
        prompt = t2.apply_chat_template(
            [{"role": "user", "content": "What is the capital of France?"}],
            add_generation_prompt=True,
            tokenize=False,
        )
        out = generate(m2, t2, prompt=prompt, max_tokens=24, verbose=False)
        print(f"  sample generation: {out!r}")
    print(f"  [PASS] {tag}")


if __name__ == "__main__":
    run(load_in_4bit=False)
    run(load_in_4bit=True)
    print("\nAll end-to-end real-model runs passed.")
