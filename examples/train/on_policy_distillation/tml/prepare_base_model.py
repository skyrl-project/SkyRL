"""Download Qwen3-8B-Base with Qwen3-8B's tokenizer, end tokens and context length. The weights are unchanged.

uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_base_model.py

A Qwen3 base model is packaged as a text completer: it stops at ``<|endoftext|>`` only and declares 32,768
positions. Chat answers end at ``<|im_end|>``, and the evaluation needs up to 39,937 tokens. SkyRL exports a model
with the settings files it started from, so the SFT and OPD checkpoints inherit these.
"""

import argparse
import json
import os

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen3-8B-Base", help="weights and architecture")
    parser.add_argument("--chat_model", default="Qwen/Qwen3-8B", help="tokenizer, end tokens and context length")
    parser.add_argument("--output_dir", default="~/models/qwen3_8b_base_chat")
    args = parser.parse_args()
    output_dir = os.path.expanduser(args.output_dir)

    snapshot_download(
        args.base_model,
        local_dir=output_dir,
        allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json"],
    )
    snapshot_download(
        args.chat_model,
        local_dir=output_dir,
        allow_patterns=["tokenizer*.json", "vocab.json", "merges.txt", "generation_config.json"],
    )

    with open(os.path.join(snapshot_download(args.chat_model, allow_patterns=["config.json"]), "config.json")) as f:
        chat_config = json.load(f)
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    for key in ("eos_token_id", "max_position_embeddings"):
        config[key] = chat_config[key]
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    assert AutoTokenizer.from_pretrained(output_dir).eos_token == "<|im_end|>"
    print(f"Saved {args.base_model} with the settings of {args.chat_model} to {output_dir}")
