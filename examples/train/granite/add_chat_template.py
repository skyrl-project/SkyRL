"""Make a local copy of a Hugging Face checkpoint whose tokenizer has a chat template.

Granite base checkpoints (e.g. ``ibm-granite/granite-4.1-3b-base``) ship without one, and both SkyRL and
vLLM render prompts through the tokenizer's template. The copy links to the downloaded weights and adds
``chat_template.jinja``.

    python examples/train/granite/add_chat_template.py \
        --model ibm-granite/granite-4.1-3b-base --output-dir ~/models/granite-4.1-3b-base-plain

The default template (``examples/train/granite/base_plain_text_template.jinja``) is plain text: the
prompt, a blank line, then the model's continuation up to ``<|end_of_text|>``. A base checkpoint was
never trained on Granite's chat role tokens: prompted in the instruct models' chat format,
granite-4.1-3b-base continues with unrelated text (0 of 480 AIME samples correct, against 13 of 512
DAPO-Math samples with the plain-text template).
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

DEFAULT_TEMPLATE = Path(__file__).parent / "base_plain_text_template.jinja"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local checkpoint directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chat-template", default=str(DEFAULT_TEMPLATE), help="Jinja chat template file")
    args = parser.parse_args()

    source = Path(args.model) if os.path.isdir(args.model) else Path(snapshot_download(args.model))
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        target = output_dir / path.name
        if path.name != "chat_template.jinja" and not target.exists():
            target.symlink_to(path.resolve())
    (output_dir / "chat_template.jinja").write_text(Path(args.chat_template).read_text())

    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    print(f"Wrote {output_dir}. A rendered prompt:")
    print(repr(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)))


if __name__ == "__main__":
    main()
