"""Tokenize OpenThoughts3-1.2M for SFT: parquet shards with ``input_ids`` and a 0/1 ``loss_mask``.

uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_sft_data.py

As in Thinking Machines' recipe, the dataset is shuffled and cut to 3,000 batches of 128 rows, and each row to 16,384
tokens. The prompt is the chat template's, which is also what the OPD student sees. The loss covers the answer:

    <think>\\n{reasoning}\\n</think>\\n\\n{final answer}<|im_end|>

Many answers in the dataset ran out of tokens before closing their thinking block. The recipe trains on them, so they
stay, without ``</think>`` and ``<|im_end|>``: the model is not taught to stop in the middle of a thought.
"""

import argparse
import os
from collections import Counter

from datasets import load_dataset
from transformers import AutoTokenizer

DATASET = "open-thoughts/OpenThoughts3-1.2M"
REVISION = "61bcf9d4eb38b30295efc2021227a63cc5bb34c8"
NUM_SHARDS = 120
ROWS_PER_FILE = 8192


def format_answer(text: str):
    """Return the answer in Qwen3's layout and whether it is finished, or ``(None, False)`` if it is empty."""
    reasoning, closed, final = text.partition("</think>")
    reasoning = reasoning.replace("<think>", "", 1).strip("\n ")
    final = final.strip("\n ")
    if not reasoning or (closed and not final):
        return None, False
    if not closed:
        return f"<think>\n{reasoning}", False
    return f"<think>\n{reasoning}\n</think>\n\n{final}<|im_end|>", True


def tokenize(row, tokenizer, max_length):
    question = next((turn["value"] for turn in row["conversations"] if turn["from"] == "human"), "")
    answer = next((turn["value"] for turn in row["conversations"] if turn["from"] == "gpt"), "")
    answer, finished = format_answer(answer)
    if not question or answer is None:
        return {"input_ids": [], "loss_mask": [], "status": "dropped"}

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, enable_thinking=True, tokenize=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) >= max_length:
        return {"input_ids": [], "loss_mask": [], "status": "dropped"}
    if len(prompt_ids) + len(answer_ids) > max_length:
        status = "cut"
    else:
        status = "finished" if finished else "unfinished"
    return {
        "input_ids": (prompt_ids + answer_ids)[:max_length],
        "loss_mask": ([0] * len(prompt_ids) + [1] * len(answer_ids))[:max_length],
        "status": status,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="~/data/opd_tml/sft")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    parser.add_argument("--num_rows", type=int, default=384_000)
    parser.add_argument("--max_length", type=int, default=16_384)
    parser.add_argument("--num_proc", type=int, default=min(32, os.cpu_count()))
    parser.add_argument("--num_shards", type=int, default=NUM_SHARDS, help="read only the first N shards, to test")
    args = parser.parse_args()
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        raise SystemExit(f"{output_dir} is not empty: the SFT trainer would also read the files already in it")

    files = [f"data/train-{i:05d}-of-{NUM_SHARDS:05d}.parquet" for i in range(args.num_shards)]
    dataset = load_dataset(DATASET, revision=REVISION, data_files=files, split="train", verification_mode="no_checks")
    dataset = dataset.shuffle(seed=0).select(range(min(args.num_rows, len(dataset)))).flatten_indices()
    dataset = dataset.map(
        tokenize,
        fn_kwargs={"tokenizer": AutoTokenizer.from_pretrained(args.tokenizer), "max_length": args.max_length},
        remove_columns=dataset.column_names,
        num_proc=args.num_proc,
    )
    print(f"Rows: {dict(Counter(dataset['status']))}")
    dataset = dataset.filter(lambda status: status != "dropped", input_columns="status", num_proc=args.num_proc)
    dataset = dataset.remove_columns("status")

    num_files = max(1, len(dataset) // ROWS_PER_FILE)
    for i in range(num_files):
        shard = dataset.shard(num_files, i, contiguous=True)
        shard.to_parquet(os.path.join(output_dir, f"part-{i:05d}.parquet"))
    print(f"Saved {len(dataset)} rows to {output_dir}")
