"""
Unsloth on Apple Silicon (MLX) - end-to-end SFT example.

Runs on any M-series Mac. The exact same `unsloth` API you use on an NVIDIA box
transparently dispatches to the in-tree MLX backend here.

    python examples/mlx_sft_example.py

Switch QLoRA / full-finetuning / GGUF export with the flags at the bottom.
"""

# `import unsloth` first: on Apple Silicon it selects the torch-free MLX path.
from unsloth import FastLanguageModel, MLXTrainer, MLXTrainingConfig

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # any HF / MLX model; ungated recommended


def build_dataset():
    """A tiny chat dataset. Swap this for `datasets.load_dataset(...)`."""
    qa = [
        ("What is Unsloth?", "Unsloth is a library for fast, memory-efficient LLM fine-tuning."),
        ("What hardware does this run on?", "This runs on Apple Silicon using the MLX backend."),
        ("What is LoRA?", "LoRA trains small low-rank adapter matrices instead of full weights."),
        ("What is QLoRA?", "QLoRA fine-tunes LoRA adapters on top of a 4-bit quantized base model."),
    ]
    return [
        {
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
        }
        for q, a in qa * 16
    ]


def main(load_in_4bit=True, full_finetuning=False, export_gguf=False):
    # 1) Load (4-bit => QLoRA). For full fine-tuning set full_finetuning=True.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=1024,
        load_in_4bit=load_in_4bit and not full_finetuning,
        full_finetuning=full_finetuning,
    )

    # 2) Attach adapters (skipped automatically for full fine-tuning).
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0.0,
        use_gradient_checkpointing=True,
        use_rslora=False,
        full_finetuning=full_finetuning,
    )

    # 3) Configure + train. MLXTrainingConfig mirrors HF TrainingArguments.
    args = MLXTrainingConfig(
        output_dir="outputs/mlx-sft",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=60,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        logging_steps=5,
        max_seq_length=1024,
        train_on_responses_only=True,  # loss only on assistant turns
        seed=3407,
    )
    trainer = MLXTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=build_dataset(),
        args=args,
    )
    trainer.train()

    # 4) Try the fine-tuned model.
    from mlx_lm import generate

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is QLoRA?"}],
        add_generation_prompt=True,
        tokenize=False,
    )
    print("\nGeneration:\n", generate(model, tokenizer, prompt=prompt, max_tokens=64, verbose=False))

    # 5) Export.
    #    - merged 16-bit (works for any architecture)
    model.save_pretrained_merged("outputs/mlx-merged", tokenizer, save_method="merged_16bit")
    #    - GGUF for llama.cpp / Ollama (llama/mistral/mixtral only)
    if export_gguf:
        model.save_pretrained_gguf("outputs/mlx-gguf", tokenizer, quantization_method="f16")


if __name__ == "__main__":
    main(load_in_4bit=True, full_finetuning=False, export_gguf=False)
