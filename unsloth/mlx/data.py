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
SFT data pipeline for the MLX backend.

Handles the three formats Unsloth users throw at a trainer:

  * pre-formatted text  -> ``{"text": "..."}``
  * chat / conversation -> ``{"messages": [{"role": ..., "content": ...}]}``
  * instruction style   -> ``{"instruction": ..., "input": ..., "output": ...}``
  * a custom ``formatting_func(example) -> str``

It tokenizes once, optionally masks the prompt tokens so loss is only computed
on the completion ("train on responses only"), and yields padded MLX batches.
"""

import random
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["SFTDataset", "iterate_sft_batches"]

_CHAT_KEYS = ("messages", "conversations", "conversation")
_ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
_ALPACA_TEMPLATE_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def _normalize_messages(value) -> List[dict]:
    """Coerce a conversation field into a list of ``{"role","content"}`` dicts."""
    out = []
    for turn in value:
        if isinstance(turn, dict):
            role = turn.get("role") or turn.get("from")
            content = turn.get("content")
            if content is None:
                content = turn.get("value", "")
            role = {"human": "user", "gpt": "assistant", "system": "system"}.get(
                role, role
            )
            out.append({"role": role, "content": content})
    return out


class SFTDataset:
    """
    Tokenizes a dataset eagerly into ``(input_ids, loss_mask)`` pairs.

    Parameters
    ----------
    dataset:
        A ``datasets.Dataset``, list of dicts, or anything indexable yielding
        dict-like rows.
    tokenizer:
        An mlx-lm ``TokenizerWrapper`` (or HF tokenizer).
    max_seq_length:
        Sequences longer than this are truncated.
    dataset_text_field:
        Column holding pre-formatted text. Default ``"text"``.
    formatting_func:
        Optional ``example -> str`` (or ``-> list[str]``) override.
    train_on_responses_only:
        If True, prompt tokens get loss weight 0 (chat / alpaca formats only).
    add_eos_token:
        Append EOS to plain-text / alpaca examples that lack it.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        max_seq_length: int = 2048,
        dataset_text_field: str = "text",
        formatting_func: Optional[Callable] = None,
        train_on_responses_only: bool = False,
        add_eos_token: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.dataset_text_field = dataset_text_field
        self.formatting_func = formatting_func
        self.train_on_responses_only = train_on_responses_only
        self.add_eos_token = add_eos_token

        self._eos_id = self._get_eos_id()
        self._pad_id = self._get_pad_id()
        self._examples: List[Tuple[List[int], List[float]]] = []
        self._build(dataset)

    # ------------------------------------------------------------------ utils
    def _get_eos_id(self):
        eos = getattr(self.tokenizer, "eos_token_id", None)
        return eos

    def _get_pad_id(self):
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None:
            pad = self._get_eos_id()
        if pad is None:
            pad = 0
        return pad

    @property
    def pad_id(self):
        return self._pad_id

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _has_chat_template(self) -> bool:
        return getattr(self.tokenizer, "chat_template", None) is not None

    # ------------------------------------------------------------- tokenizing
    def _tokenize_text(self, text: str) -> Tuple[List[int], List[float]]:
        ids = self.tokenizer.encode(text)
        if self.add_eos_token and self._eos_id is not None and (
            len(ids) == 0 or ids[-1] != self._eos_id
        ):
            ids = ids + [self._eos_id]
        ids = ids[: self.max_seq_length]
        return ids, [1.0] * len(ids)

    def _tokenize_chat(self, messages: List[dict]) -> Tuple[List[int], List[float]]:
        full = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        full = list(full)[: self.max_seq_length]
        mask = [1.0] * len(full)
        if self.train_on_responses_only and len(messages) >= 1:
            # Mask everything up to (and including) the final assistant prompt
            # header, so loss only lands on the last assistant turn.
            prompt_msgs = messages[:-1] if messages[-1].get("role") == "assistant" else messages
            prompt_ids = self.tokenizer.apply_chat_template(
                prompt_msgs, tokenize=True, add_generation_prompt=True
            )
            cut = min(len(prompt_ids), len(full))
            for i in range(cut):
                mask[i] = 0.0
        return full, mask

    def _tokenize_prompt_completion(
        self, prompt: str, completion: str
    ) -> Tuple[List[int], List[float]]:
        prompt_ids = self._encode(prompt)
        completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)
        if self.add_eos_token and self._eos_id is not None:
            completion_ids = completion_ids + [self._eos_id]
        ids = (prompt_ids + completion_ids)[: self.max_seq_length]
        mask = [1.0] * len(ids)
        if self.train_on_responses_only:
            cut = min(len(prompt_ids), len(ids))
            for i in range(cut):
                mask[i] = 0.0
        return ids, mask

    def _row_to_tokens(self, row) -> Optional[Tuple[List[int], List[float]]]:
        # 1) explicit formatting function
        if self.formatting_func is not None:
            text = self.formatting_func(row)
            if isinstance(text, (list, tuple)):
                text = text[0]
            return self._tokenize_text(text)

        # 2) chat / conversation format
        for key in _CHAT_KEYS:
            if key in row and row[key]:
                messages = _normalize_messages(row[key])
                if messages:
                    return self._tokenize_chat(messages)

        # 3) pre-formatted text column
        if self.dataset_text_field in row and row[self.dataset_text_field]:
            return self._tokenize_text(row[self.dataset_text_field])
        if "text" in row and row["text"]:
            return self._tokenize_text(row["text"])

        # 4) prompt/completion or alpaca instruction style
        if "prompt" in row and ("completion" in row or "response" in row):
            return self._tokenize_prompt_completion(
                row["prompt"], row.get("completion") or row.get("response")
            )
        if "instruction" in row:
            inp = row.get("input", "") or ""
            template = _ALPACA_TEMPLATE if inp else _ALPACA_TEMPLATE_NO_INPUT
            prompt = template.format(instruction=row["instruction"], input=inp)
            completion = row.get("output", "") or row.get("response", "") or ""
            return self._tokenize_prompt_completion(prompt, completion)

        return None

    def _build(self, dataset):
        n = len(dataset)
        skipped = 0
        for i in range(n):
            row = dataset[i]
            try:
                result = self._row_to_tokens(row)
            except Exception as e:  # pragma: no cover - defensive
                skipped += 1
                if skipped <= 3:
                    print(f"Unsloth-MLX: skipped malformed row {i}: {e}")
                continue
            if result is None or len(result[0]) == 0:
                skipped += 1
                continue
            ids, mask = result
            # An all-masked example contributes no gradient; drop it.
            if self.train_on_responses_only and not any(m > 0 for m in mask[1:]):
                skipped += 1
                continue
            self._examples.append((ids, mask))
        if not self._examples:
            raise ValueError(
                "Unsloth-MLX: no usable training examples were produced. Check "
                "`dataset_text_field` / `formatting_func` / dataset columns."
            )
        if skipped:
            print(f"Unsloth-MLX: tokenized {len(self._examples)} examples ({skipped} skipped).")
        else:
            print(f"Unsloth-MLX: tokenized {len(self._examples)} examples.")

    def __len__(self):
        return len(self._examples)

    def __getitem__(self, idx):
        return self._examples[idx]

    def stats(self):
        lengths = [len(ids) for ids, _ in self._examples]
        return {
            "num_examples": len(lengths),
            "min_len": min(lengths) if lengths else 0,
            "max_len": max(lengths) if lengths else 0,
            "mean_len": (sum(lengths) / len(lengths)) if lengths else 0.0,
        }


def iterate_sft_batches(
    dataset: SFTDataset,
    batch_size: int,
    max_seq_length: int,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
):
    """
    Yield padded MLX batches as dicts with keys:
        ``inputs``     (B, T)  int32 token ids
        ``loss_mask``  (B, T)  float32 per-token loss weight (0 = padding/prompt)

    Pads each batch to the longest sequence in that batch (bucketed by length to
    minimise padding waste, mlx-lm style).
    """
    import mlx.core as mx

    pad_id = dataset.pad_id
    indices = list(range(len(dataset)))
    rng = random.Random(seed)

    n_batches = len(indices) // batch_size
    if not drop_last and len(indices) % batch_size != 0:
        n_batches += 1

    while True:
        if shuffle:
            rng.shuffle(indices)
        # Bucket by length: sort, then chunk, then shuffle chunk order.
        order = sorted(indices, key=lambda i: len(dataset[i][0]))
        chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        if drop_last and chunks and len(chunks[-1]) < batch_size:
            chunks = chunks[:-1]
        if shuffle:
            rng.shuffle(chunks)

        for chunk in chunks:
            batch = [dataset[i] for i in chunk]
            max_len = min(max(len(ids) for ids, _ in batch), max_seq_length)
            B = len(batch)
            inputs = np.full((B, max_len), pad_id, dtype=np.int32)
            mask = np.zeros((B, max_len), dtype=np.float32)
            for j, (ids, lm) in enumerate(batch):
                ids = ids[:max_len]
                lm = lm[:max_len]
                inputs[j, : len(ids)] = np.asarray(ids, dtype=np.int32)
                mask[j, : len(lm)] = np.asarray(lm, dtype=np.float32)
            yield {
                "inputs": mx.array(inputs),
                "loss_mask": mx.array(mask),
            }
