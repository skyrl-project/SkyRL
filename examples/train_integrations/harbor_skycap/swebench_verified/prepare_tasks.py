"""SWE-bench Verified as Harbor tasks, filtered by the dataset's difficulty label.

Each instance becomes a Harbor task directory:

- ``instruction.md``: the issue text.
- ``task.toml``: the instance's prebuilt SWE-bench image (``swebench/sweb.eval.x86_64.*``), no build.
- ``tests/``: swebench's own eval script for the instance, and the sibling recipe's ``grade.py``, which
  scores its log. The reward is 1 when every FAIL_TO_PASS and PASS_TO_PASS test passes, else 0.
- ``solution/solve.sh``: the gold patch, for checking a task with Harbor's oracle agent.

SWE-bench Verified labels each instance with how long a human needs to fix it. The default keeps only
``<15 min fix``, the bucket a small model has a chance on.

    uv run --isolated --with "swebench==4.1.0" --with datasets \\
        examples/train_integrations/harbor_skycap/swebench_verified/prepare_tasks.py \\
        --output-dir ~/data/swebench_verified/tasks
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict

from datasets import load_dataset
from swebench.harness.test_spec.test_spec import make_test_spec

HERE = Path(__file__).resolve().parent
GRADE = HERE.parent / "swebench_multimodal" / "grade.py"
DATASET = "princeton-nlp/SWE-bench_Verified"
DIFFICULTIES = ("<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours")

INSTRUCTION = """\
<issue>
{problem_statement}
</issue>

The repository is checked out at /testbed. Edit its source files to resolve the issue.
Do not modify the existing tests.
"""

TASK_TOML = """\
schema_version = "1.0"

[task]
name = "swebench-verified/{instance_id}"
description = "SWE-bench Verified: {repo} ({difficulty})"
keywords = ["swe-bench", "verified"]

[agent]
network_mode = "public"
timeout_sec = {agent_timeout}

[verifier]
network_mode = "public"
timeout_sec = {verifier_timeout}

[environment]
docker_image = "docker.io/{image}"
cpus = {cpus}
memory_mb = {memory_mb}
storage_mb = {storage_mb}
gpus = 0
"""

TEST_SH = """\
#!/bin/bash
# swebench's eval script for this instance, then its log graded the swebench way (grade.py).
set -uo pipefail
mkdir -p /logs/verifier
bash /tests/eval.sh > /logs/verifier/test_output.log 2>&1
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh > /dev/null 2>&1
fi
export PATH="$HOME/.local/bin:$PATH"
if uv run --no-project --python 3.12 --with "swebench==4.1.0" python /tests/grade.py \\
    /tests/config.json /logs/verifier/test_output.log /logs/verifier/report.json; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""

SOLVE_SH = """\
#!/bin/bash
set -euo pipefail
cd /testbed
git apply - <<'__SOLUTION__'
{patch}__SOLUTION__
"""


def build(row: Dict, out_dir: Path, args: argparse.Namespace) -> Path:
    instance_id = row["instance_id"]
    spec = make_test_spec(row, namespace="swebench")
    task = out_dir / instance_id
    if task.exists():
        shutil.rmtree(task)
    (task / "tests").mkdir(parents=True)
    (task / "solution").mkdir()
    (task / "environment").mkdir()

    (task / "instruction.md").write_text(INSTRUCTION.format(problem_statement=row["problem_statement"].strip()))
    (task / "task.toml").write_text(
        TASK_TOML.format(
            instance_id=instance_id,
            repo=row["repo"],
            difficulty=row.get("difficulty"),
            image=spec.instance_image_key,
            agent_timeout=args.agent_timeout,
            verifier_timeout=args.verifier_timeout,
            cpus=args.cpus,
            memory_mb=args.memory_mb,
            storage_mb=args.storage_mb,
        )
    )
    (task / "tests" / "config.json").write_text(json.dumps(row, indent=2))
    (task / "tests" / "eval.sh").write_text(spec.eval_script)
    shutil.copy(GRADE, task / "tests" / "grade.py")
    (task / "tests" / "test.sh").write_text(TEST_SH)
    (task / "tests" / "test.sh").chmod(0o755)
    (task / "solution" / "solve.sh").write_text(SOLVE_SH.format(patch=row["patch"].rstrip("\n") + "\n"))
    (task / "solution" / "solve.sh").chmod(0o755)
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--difficulty",
        nargs="+",
        default=["<15 min fix"],
        help=f"Difficulty labels to keep, from {DIFFICULTIES}; 'all' keeps every instance",
    )
    parser.add_argument("--instance-ids", nargs="+", default=None, help="Only these instances")
    parser.add_argument("--repos", nargs="+", default=None, help="Only these repos, e.g. django/django")
    parser.add_argument("--limit", type=int, default=None, help="At most this many tasks, in dataset order")
    parser.add_argument("--agent-timeout", type=int, default=3000)
    parser.add_argument("--verifier-timeout", type=int, default=1800)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--memory-mb", type=int, default=4096)
    parser.add_argument("--storage-mb", type=int, default=10240)
    args = parser.parse_args()

    keep_all = args.difficulty == ["all"]
    unknown = [] if keep_all else [label for label in args.difficulty if label not in DIFFICULTIES]
    if unknown:
        raise SystemExit(f"unknown difficulty {unknown}; choose from {DIFFICULTIES} or 'all'")

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(DATASET, split=args.split)
    if not keep_all and "difficulty" not in rows.column_names:
        raise SystemExit(f"{DATASET} has no 'difficulty' column; pass --difficulty all")

    built: Counter = Counter()
    for row in rows:
        if args.limit is not None and sum(built.values()) >= args.limit:
            break
        if args.instance_ids and row["instance_id"] not in args.instance_ids:
            continue
        if args.repos and row["repo"] not in args.repos:
            continue
        if not keep_all and row["difficulty"] not in args.difficulty:
            continue
        build(row, out_dir, args)
        built[row["repo"]] += 1
    for repo, count in sorted(built.items()):
        print(f"  {repo}: {count}")
    print(f"{sum(built.values())} tasks in {out_dir}")
    # Fail rather than leave an empty task set for the run script to treat as prepared.
    if not built:
        raise SystemExit("no tasks prepared")


if __name__ == "__main__":
    main()
