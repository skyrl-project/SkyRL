"""Where a rollout's wall time went, from a run's skycap records.

skycap stamps every model call (``t_start``, ``t_end``, ``usage``) and the trajectory itself
(``created_at``, ``finished_at``), and the Harbor generator stores the task, the training step and the
reward with it. That is enough to split each rollout, with no extra instrumentation:

    created_at        first call                                   last reply      finished_at
        |---- setup ------|-- model --|- tool -|-- model --|- tool -| ... |---- tail ----|

- ``setup``: the sandbox starting and the agent installing, up to the agent's first model call.
- ``model``: inside skycap's model calls: rendering, the router, the engine's queue and its decoding.
- ``tool``: between a reply and the next call: the agent running its command in the sandbox, and the
  round trip between the sandbox and skycap.
- ``tail``: after the last reply: the verifier (the task's tests) and the sandbox teardown.

Calls that overlap (subagents) would count twice in ``model``; mini-swe-agent and Terminus-2 make one
call at a time.

    uv run --isolated --extra skycap python examples/train_integrations/harbor_skycap/rollout_timeline.py \\
        /tmp/harbor/runs/<experiment>/skycap --by task --csv rollouts.csv

On a multi-node run each skycap server writes to its own node; pass every record directory.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from skycap import record


@dataclass
class Rollout:
    """One trajectory's timeline. Times are seconds; None where the record lacks a timestamp."""

    id: str
    task: str
    step: Optional[int]
    attempt: Optional[int]
    status: str
    stop_reason: Optional[str]
    reward: Optional[float]
    calls: int
    #: The longest prompt of any call: how far the context grew.
    max_prompt_tokens: int
    #: Every call's prompt, summed: what the engine had to prefill without a prefix cache.
    prompt_tokens: int
    completion_tokens: int
    #: When the trajectory opened, in epoch seconds: ``created + setup`` is the first call's start.
    created: Optional[float]
    wall: Optional[float]
    setup: Optional[float]
    model: float
    tool: float
    tail: Optional[float]


def timeline(document: Dict[str, Any]) -> Rollout:
    """The timeline of one skycap record document (``skycap/docs/format.md``)."""
    calls = sorted(
        (call for node in document["nodes"] for call in node.get("calls") or ()),
        key=lambda call: call["t_start"],
    )
    created, finished = document.get("created_at"), document.get("finished_at")
    meta = document.get("meta") or {}
    annotations = document.get("annotations") or {}
    usages = [call.get("usage") or {} for call in calls]
    prompts = [int(usage.get("prompt_tokens") or 0) for usage in usages]
    return Rollout(
        id=document["id"],
        # The generator stores the task's directory; its name is the instance.
        task=Path(str(meta.get("task", ""))).name,
        step=meta.get("step"),
        attempt=meta.get("attempt"),
        status=document.get("status", ""),
        stop_reason=annotations.get("stop_reason"),
        reward=annotations.get("reward"),
        calls=len(calls),
        max_prompt_tokens=max(prompts, default=0),
        prompt_tokens=sum(prompts),
        completion_tokens=sum(int(usage.get("completion_tokens") or 0) for usage in usages),
        created=created,
        wall=finished - created if created is not None and finished is not None else None,
        setup=calls[0]["t_start"] - created if calls and created is not None else None,
        model=sum(call["t_end"] - call["t_start"] for call in calls),
        # A later call can start before an earlier one ends only when calls overlap: no gap then.
        tool=sum(max(0.0, after["t_start"] - before["t_end"]) for before, after in zip(calls, calls[1:])),
        tail=finished - calls[-1]["t_end"] if calls and finished is not None else None,
    )


def load(record_dirs: Iterable[Path]) -> List[Rollout]:
    rollouts = []
    for record_dir in record_dirs:
        for trajectory_id in record.list_ids(record_dir):
            rollouts.append(timeline(record.read_document(record_dir, trajectory_id)))
    return rollouts


def _stats(values: Iterable[Optional[float]]) -> str:
    """``mean / p90`` of the values that are there."""
    present = [value for value in values if value is not None]
    if not present:
        return "-"
    return f"{np.mean(present):.0f} / {np.percentile(present, 90):.0f}"


def summarize(rollouts: List[Rollout], by: str) -> List[Dict[str, Any]]:
    """One row per group (``task``, ``step`` or ``all``), and how its rollouts spent their time.

    The shares are of the group's total wall time, so a long rollout weighs as much as it cost.
    ``straggler`` is the longest rollout over the median one: a step waits for its longest.
    """
    groups: Dict[Any, List[Rollout]] = {}
    for rollout in rollouts:
        groups.setdefault("all" if by == "all" else getattr(rollout, by), []).append(rollout)
    rows = []
    for key in sorted(groups, key=str):
        group = groups[key]
        rewards = [r.reward for r in group if r.reward is not None]
        timed = [r for r in group if None not in (r.wall, r.setup, r.tail)]
        total = sum(r.wall for r in timed)
        walls = [r.wall for r in timed]

        def share(name: str) -> str:
            return f"{100 * sum(getattr(r, name) for r in timed) / total:.0f}%" if total else "-"

        decode = sum(r.model for r in group)
        rows.append(
            {
                by: key,
                "n": len(group),
                "reward": f"{np.mean(rewards):.2f}" if rewards else "-",
                "calls": _stats(r.calls for r in group),
                "max_prompt_tok": _stats(r.max_prompt_tokens for r in group),
                "wall_s": _stats(walls),
                "setup": share("setup"),
                "model": share("model"),
                "tool": share("tool"),
                "tail": share("tail"),
                "straggler": f"{max(walls) / np.median(walls):.1f}x" if walls else "-",
                "out_tok/s": f"{sum(r.completion_tokens for r in group) / decode:.0f}" if decode else "-",
            }
        )
    return rows


def render(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "no records"
    columns = list(rows[0])
    widths = [max(len(column), *(len(str(row[column])) for row in rows)) for column in columns]
    lines = ["  ".join(column.ljust(width) for column, width in zip(columns, widths))]
    for row in rows:
        lines.append("  ".join(str(row[column]).ljust(width) for column, width in zip(columns, widths)))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record_dirs", nargs="+", type=Path, help="skycap record directories of one run")
    parser.add_argument("--by", choices=("task", "step", "all"), default="task")
    parser.add_argument("--csv", type=Path, default=None, help="Also write one line per rollout here")
    args = parser.parse_args()

    rollouts = load(path.expanduser() for path in args.record_dirs)
    print("calls, max_prompt_tok and wall_s are mean / p90; setup, model, tool and tail are shares of wall time")
    print(render(summarize(rollouts, args.by)))
    if args.by != "all":
        print()
        print(render(summarize(rollouts, "all")))
    if args.csv is not None:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[field.name for field in fields(Rollout)])
            writer.writeheader()
            writer.writerows(asdict(rollout) for rollout in rollouts)
        print(f"\n{len(rollouts)} rollouts in {args.csv}")


if __name__ == "__main__":
    main()
