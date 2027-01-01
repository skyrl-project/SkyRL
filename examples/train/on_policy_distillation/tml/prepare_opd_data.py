"""Write the prompts for OPD (DeepMath-103K) and evaluation (AIME 2024) to parquet.

uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_opd_data.py

As in Thinking Machines' recipe, a training prompt is the DeepMath question alone.
"""

import argparse
import os

from datasets import load_dataset

AIME_INSTRUCTION = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: \\boxed{$Answer} (without quotes) where $Answer is the answer to the problem.\n\n"
)


def make_row(question: str, answer: str, data_source: str):
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": question}],
        "env_class": "opd_math",
        "reward_model": {"ground_truth": answer},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="~/data/opd_tml")
    args = parser.parse_args()
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    deepmath = load_dataset(
        "zwhe99/DeepMath-103K", revision="5cf055d1fe3d7a2eb19719ac020211469736ae44", split="train"
    ).select_columns(["question", "final_answer"])
    deepmath = deepmath.map(
        lambda x: make_row(x["question"], x["final_answer"], "deepmath-103k"), remove_columns=deepmath.column_names
    )
    deepmath.to_parquet(os.path.join(output_dir, "deepmath_train.parquet"))

    # `solution` is the answer as \boxed{...}.
    aime24 = load_dataset("math-ai/aime24", revision="83a7f387baaa524a8bda0022eac0541582297103", split="test")
    aime24 = aime24.map(
        lambda x: make_row(AIME_INSTRUCTION + x["problem"], x["solution"][len("\\boxed{") : -1], "aime-2024"),
        remove_columns=aime24.column_names,
    )
    aime24.to_parquet(os.path.join(output_dir, "aime24.parquet"))

    print(f"Saved {len(deepmath)} training and {len(aime24)} evaluation prompts to {output_dir}")
