"""Write the prompts for multi-teacher OPD and evaluation (AIME 2024 and 2025) to parquet.

uv run --isolated --extra fsdp examples/train/on_policy_distillation/mopd/prepare_data.py

The training prompts are the math, coding and instruction-following rows of NVIDIA's
Nemotron-3-Nano-RL-Training-Blend, the RL data of the M2RL paper (https://arxiv.org/abs/2602.12566). Each row names its
teacher in ``skyrl_mopd_domain``: ``math``, ``code`` or ``if``.
"""

import argparse
import json
import os
from collections import Counter

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download

DAPO = "nano_v3_sft_profiled_dapo17k"
SKYWORK = "nano_v3_sft_profiled_skywork_no_omni"
DOMAINS = {
    DAPO: "math",
    SKYWORK: "math",
    "nano_v3_sft_profiled_comp_coding_50tests": "code",
    "nano_v3_sft_profiled_instruction_following": "if",
}
ROWS_PER_DOMAIN = {"math": 22056, "code": 19169, "if": 16575}  # M2RL paper, appendix A

MATH_INSTRUCTION = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem."
)
AIME_INSTRUCTION = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: \\boxed{$Answer} (without quotes) where $Answer is the answer to the problem."
)
DAPO_SUFFIX = 'Remember to put your answer on its own line after "Answer:".'


def make_row(prompt, domain: str, answer: str, data_source: str):
    return {
        "data_source": data_source,
        "prompt": prompt,
        "env_class": "opd_math" if domain == "math" else "opd_no_reward",
        "reward_model": {"ground_truth": answer},
        "skyrl_mopd_domain": domain,
    }


def fill_math_question(name: str, template, source_prompt: str) -> str:
    """Fill one of the blend's math templates with the question from its source dataset."""
    if name == SKYWORK:
        return template["template"].replace("{question}", source_prompt)
    # DAPO's own prompt wraps the question in an instruction and a reminder.
    start = source_prompt.index(MATH_INSTRUCTION) + len(MATH_INSTRUCTION)
    question = source_prompt[start : source_prompt.rfind(DAPO_SUFFIX)]
    if template["prefix"]:
        return (template["prefix"] + question).removesuffix("\n\n")
    return question + template["suffix"]


def parse_answer(answer: str) -> str:
    """Return the answer, or the first of a JSON list of answers."""
    answer = answer.strip()
    if answer.startswith("[") and answer.endswith("]"):
        return str(json.loads(answer)[0])
    return answer


def training_rows():
    # The blend holds placeholders for its math rows: a row number in the source dataset and a prompt template.
    sources = {
        DAPO: load_dataset(
            "BytedTsinghua-SIA/DAPO-Math-17k", revision="65877096c24ffa7abc4e4fa5edb95cf3413a5674", split="train"
        ),
        SKYWORK: load_dataset(
            "Skywork/Skywork-OR1-RL-Data", revision="1cdedc52e0e2db85fdf252f9be682e63a5a38c33", split="math"
        ),
    }
    blend = hf_hub_download(
        "nvidia/Nemotron-3-Nano-RL-Training-Blend",
        "train.jsonl",
        repo_type="dataset",
        revision="74d1844434885be8237369edaaf534f84fd53d87",
    )
    rows = {"math": [], "code": [], "if": []}
    with open(blend) as f:
        for line in f:
            record = json.loads(line)
            name = record["dataset"]
            if name not in DOMAINS:
                continue
            domain = DOMAINS[name]
            if domain == "math":
                placeholder = record["_hf_placeholder"]
                source = sources[name][int(placeholder["row"])]
                question = fill_math_question(name, placeholder["question_template"], source["prompt"][0]["content"])
                prompt = [{"role": "user", "content": f"{MATH_INSTRUCTION}\n\n{question}"}]
                answer = parse_answer(source["reward_model"]["ground_truth"])
            else:
                messages = record["responses_create_params"]["input"]
                prompt = [{"role": m["role"], "content": m["content"]} for m in messages]
                answer = ""
            rows[domain].append(make_row(prompt, domain, answer, name))
    return rows["math"] + rows["code"] + rows["if"]


def aime_rows(year: int):
    if year == 2024:
        dataset = load_dataset("math-ai/aime24", revision="83a7f387baaa524a8bda0022eac0541582297103", split="test")
        answers = [solution[len("\\boxed{") : -1] for solution in dataset["solution"]]
    else:
        dataset = load_dataset("math-ai/aime25", revision="563bb8404243c5f09de6ec262f2db674fe5bce9b", split="test")
        answers = dataset["answer"]
    return [
        make_row([{"role": "user", "content": f"{AIME_INSTRUCTION}\n\n{problem}"}], "math", answer, f"aime-{year}")
        for problem, answer in zip(dataset["problem"], answers)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="~/data/opd_mopd")
    args = parser.parse_args()
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    train = training_rows()
    counts = dict(Counter(row["skyrl_mopd_domain"] for row in train))
    assert counts == ROWS_PER_DOMAIN, f"expected {ROWS_PER_DOMAIN} rows, got {counts}"

    Dataset.from_list(train).to_parquet(os.path.join(output_dir, "train.parquet"))
    Dataset.from_list(aime_rows(2024)).to_parquet(os.path.join(output_dir, "aime24.parquet"))
    Dataset.from_list(aime_rows(2025)).to_parquet(os.path.join(output_dir, "aime25.parquet"))
    print(f"Saved {len(train)} training prompts {counts} and 60 evaluation prompts to {output_dir}")
