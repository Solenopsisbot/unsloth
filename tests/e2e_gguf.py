"""
End-to-end GGUF export test (llama architecture required by the MLX GGUF
writer). Uses a tiny random llama so the download is small. Network required.

    PYTHONPATH=. .venv/bin/python tests/e2e_gguf.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unsloth  # noqa: E402
from unsloth import FastLanguageModel, MLXTrainer, MLXTrainingConfig  # noqa: E402

# Small llama-architecture models for exercising the GGUF writer.
CANDIDATES = [
    os.environ.get("GGUF_MODEL"),
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]


def main():
    last_err = None
    for model_name in [c for c in CANDIDATES if c]:
        try:
            print(f"\n=== GGUF export run on {model_name} ===")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name, max_seq_length=256, load_in_4bit=True
            )
            model = FastLanguageModel.get_peft_model(model, r=8, lora_alpha=16)

            data = [{"text": "Unsloth runs on Apple Silicon with MLX."}] * 8
            with tempfile.TemporaryDirectory() as tmp:
                cfg = MLXTrainingConfig(
                    output_dir=os.path.join(tmp, "adapters"),
                    max_steps=3,
                    per_device_train_batch_size=2,
                    logging_steps=3,
                    max_seq_length=256,
                )
                MLXTrainer(model, tokenizer, data, args=cfg).train()

                gguf_dir = os.path.join(tmp, "gguf")
                out = model.save_pretrained_gguf(
                    gguf_dir, tokenizer, quantization_method="f16"
                )
                assert os.path.exists(out), out
                size_mb = os.path.getsize(out) / (1024 ** 2)
                print(f"  [PASS] GGUF written: {out} ({size_mb:.1f} MB)")
            return
        except Exception as e:  # try next candidate
            print(f"  model {model_name} failed: {type(e).__name__}: {e}")
            last_err = e
    raise SystemExit(f"GGUF export test could not run: {last_err}")


if __name__ == "__main__":
    main()
