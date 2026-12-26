"""Where a training step's wall time went: one table from a run's own outputs.

It joins three things a Harbor + skycap run already writes:

- the trainer's ``timing/*`` values of each step, from ``run.log`` (``trainer.logger=console``) or
  from a JSON-lines export of the tracker's history (one object per step, with ``timing/*`` keys and
  ``trainer/global_step``);
- the skycap records: every model call's start and end (``rollout_timeline.py``);
- Harbor's ``result.json`` of each trial: its sandbox start, agent install, agent run and verifier.

The trainer rows are wall seconds. ``untimed`` is ``step`` minus the timers inside it: the engines'
sleep after generation, the metrics scrape and the code between timers.

A step's rollouts run side by side, so their phases cannot be read off the wall clock. The rollout
rows split the time trials held a slot (``slot_s``, summed over the step's trials); ``wall_s`` is
that share of the trainer's ``generate``. ``agent idle`` is the agent's run minus its model calls and
its tool gaps: its start before the first call and whatever it does after its last reply. It is
reported apart for trials that ran out of context. ``wait for last trial`` is the wall time between
the median trial's end and the last one's: what the step paid for its stragglers.

    uv run --isolated --extra skycap python examples/train_integrations/harbor_skycap/step_budget.py \\
        --metrics <run>/run.log --trials <run>/trials --concurrency 32 <run>/skycap

A trial is matched to its record by the record's id in the trial's ``agent.kwargs.api_base``. A
record with no matching trial keeps skycap's coarser split (``before first call``, ``after last reply``).
"""

import argparse
import ast
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from examples.train_integrations.harbor_skycap.rollout_timeline import Rollout, load

#: The trainer's timers directly inside its ``step`` timer (``RayPPOTrainer.train``), and their row.
STEP_PHASES = {
    "generate": "rollout (generate)",
    "fwd_logprobs_values_reward": "forward (logprobs)",
    "train_critic_and_policy": "train (forward + backward)",
    "sync_weights": "weight sync",
    "save_checkpoints": "checkpoint",
    "save_hf_model": "checkpoint",
    "postprocess_generator_output": "host-side data work",
    "convert_to_training_input": "host-side data work",
    "apply_reward_kl_penalty": "host-side data work",
    "compute_advantages_and_returns": "host-side data work",
    "update_ref_with_policy": "host-side data work",
}
#: Timers inside another row, shown indented under it and not summed.
NESTED = {"sync_weights_only_transfer": "weight sync", "policy_train": "train (forward + backward)"}
HARBOR_PHASES = ("environment_setup", "agent_setup", "agent_execution", "verifier")
_STEP_LINE = re.compile(r"Step (\d+): ?$")


@dataclass
class Trial:
    """One Harbor trial's phase durations in seconds; None where Harbor has no timestamps."""

    api_base: str
    environment_setup: Optional[float] = None
    agent_setup: Optional[float] = None
    agent_execution: Optional[float] = None
    verifier: Optional[float] = None


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_console_log(text: str) -> Dict[int, Dict[str, float]]:
    """Each step's metrics from the console tracker's ``Step N:`` dumps (a pretty-printed dict)."""
    steps: Dict[int, Dict[str, float]] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = _STEP_LINE.search(line)
        if not match or i + 1 >= len(lines) or not lines[i + 1].startswith("{"):
            continue
        block = []
        for body in lines[i + 1 :]:
            block.append(body)
            if body.rstrip().endswith("}"):
                try:
                    data = ast.literal_eval("\n".join(block))
                    break
                except (SyntaxError, ValueError):
                    continue
        else:
            continue
        numbers = {key: _number(value) for key, value in data.items()}
        steps.setdefault(int(match.group(1)), {}).update({k: v for k, v in numbers.items() if v is not None})
    return steps


def load_metrics(path: Path) -> Dict[int, Dict[str, float]]:
    """Each step's metrics, from a JSON-lines history export or from a console ``run.log``."""
    text = path.read_text(errors="replace")
    if path.suffix != ".jsonl":
        return parse_console_log(text)
    steps: Dict[int, Dict[str, float]] = {}
    for line in filter(str.strip, text.splitlines()):
        row = json.loads(line)
        step = next((row[key] for key in ("trainer/global_step", "step", "_step") if row.get(key) is not None), None)
        if step is None:
            continue
        numbers = {key: _number(value) for key, value in row.items()}
        steps.setdefault(int(step), {}).update({k: v for k, v in numbers.items() if v is not None})
    return steps


def _duration(timing: Optional[Dict[str, Any]]) -> Optional[float]:
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    started, finished = (datetime.fromisoformat(str(timing[key])) for key in ("started_at", "finished_at"))
    return (finished - started).total_seconds()


def load_trials(trials_dir: Path) -> List[Trial]:
    """Every trial under Harbor's ``trials_dir`` that wrote a ``result.json``."""
    trials = []
    for path in sorted(trials_dir.glob("*/result.json")):
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        agent = ((result.get("config") or {}).get("agent") or {}).get("kwargs") or {}
        trials.append(
            Trial(str(agent.get("api_base") or ""), *(_duration(result.get(phase)) for phase in HARBOR_PHASES))
        )
    return trials


def rollout_phases(rollout: Rollout, trial: Optional[Trial]) -> Dict[str, float]:
    """One rollout's slot time by phase. The values sum to its wall time."""
    wall = rollout.wall or 0.0
    phases = {"model call": rollout.model, "tool wait": rollout.tool}
    harbor = None if trial is None else [getattr(trial, phase) for phase in HARBOR_PHASES]
    if harbor is None or None in harbor[:3]:
        phases["before first call (no Harbor timing)"] = rollout.setup or 0.0
        phases["after last reply (no Harbor timing)"] = rollout.tail or 0.0
    else:
        environment_setup, agent_setup, agent_execution, verifier = harbor
        phases["sandbox start"] = environment_setup
        phases["agent install"] = agent_setup
        overflow = rollout.stop_reason == "context_length"
        idle = "agent idle, context-overflow trials" if overflow else "agent idle, other trials"
        phases[idle] = max(0.0, agent_execution - rollout.model - rollout.tool)
        phases["verifier"] = verifier or 0.0
    phases["other (teardown, skycap)"] = max(0.0, wall - sum(phases.values()))
    return phases


def match_trials(rollouts: Sequence[Rollout], trials: Sequence[Trial]) -> Dict[str, Trial]:
    """Each rollout's trial, by the record's id in the trial's ``api_base``."""
    matched = {}
    for rollout in rollouts:
        for trial in trials:
            if rollout.id and rollout.id in trial.api_base:
                matched[rollout.id] = trial
                break
    return matched


def step_budget(
    timings: Dict[str, float],
    rollouts: Sequence[Rollout],
    trials: Dict[str, Trial],
    concurrency: Optional[int] = None,
) -> Dict[str, Any]:
    """One step's budget: trainer rows (wall seconds), rollout rows (slot seconds) and a few facts."""
    timings = {key.removeprefix("timing/"): value for key, value in timings.items() if key.startswith("timing/")}
    trainer: Dict[str, float] = {}
    for key, row in STEP_PHASES.items():
        if key in timings:
            trainer[row] = trainer.get(row, 0.0) + timings[key]
    step = timings.get("step")
    if step is not None:
        trainer["untimed (engine sleep, scrape, glue)"] = max(0.0, step - sum(trainer.values()))
    nested = {key: timings[key] for key in NESTED if key in timings}
    outside = {key: timings[key] for key in ("eval",) if key in timings}

    timed = [r for r in rollouts if r.wall is not None]
    slots: Dict[str, float] = {}
    for rollout in timed:
        for phase, seconds in rollout_phases(rollout, trials.get(rollout.id)).items():
            slots[phase] = slots.get(phase, 0.0) + seconds
    facts: Dict[str, Any] = {"trials": len(rollouts), "trials with Harbor timing": len(trials)}
    rewards = [r.reward for r in rollouts if r.reward is not None]
    if rewards:
        facts["mean reward"] = float(np.mean(rewards))
    facts["context-overflow trials"] = sum(r.stop_reason == "context_length" for r in rollouts)
    ends = [r.created + r.wall for r in timed if r.created is not None]
    if ends:
        facts["wait for last trial (s)"] = float(max(ends) - np.median(ends))
    generate = timings.get("generate")
    if concurrency and generate:
        facts["slot occupancy"] = sum(slots.values()) / (generate * concurrency)
    return {
        "step": step,
        "generate": generate,
        "trainer": trainer,
        "nested": nested,
        "outside": outside,
        "slots": slots,
        "facts": facts,
    }


def _mean_dicts(dicts: Iterable[Dict[str, float]]) -> Dict[str, float]:
    """Key-wise mean; a key a step lacks counts as 0 for that step."""
    dicts = list(dicts)
    keys = list(dict.fromkeys(key for d in dicts for key in d))
    return {key: float(np.mean([d.get(key, 0.0) for d in dicts])) for key in keys}


def mean_budget(budgets: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The mean of several steps' budgets."""
    present = lambda name: [b[name] for b in budgets if b[name] is not None]  # noqa: E731
    numeric_facts = [{k: float(v) for k, v in b["facts"].items()} for b in budgets]
    return {
        "step": float(np.mean(present("step"))) if present("step") else None,
        "generate": float(np.mean(present("generate"))) if present("generate") else None,
        **{name: _mean_dicts(b[name] for b in budgets) for name in ("trainer", "nested", "outside", "slots")},
        "facts": _mean_dicts(numeric_facts),
    }


def render(budget: Dict[str, Any], title: str) -> str:
    """The budget as a Markdown table."""
    step, generate = budget["step"], budget["generate"]
    lines = [f"### {title}", "", "| phase | wall_s | of step | slot_s | of slot time |", "|---|---|---|---|---|"]

    def wall_row(name: str, seconds: float, slot: str = "", slot_share: str = "") -> str:
        share = f"{100 * seconds / step:.1f}%" if step else "-"
        return f"| {name} | {seconds:.1f} | {share} | {slot} | {slot_share} |"

    if step is not None:
        lines.append(wall_row("**step**", step))
    total_slots = sum(budget["slots"].values())
    for name, seconds in sorted(budget["trainer"].items(), key=lambda item: -item[1]):
        lines.append(wall_row(name, seconds))
        if name == STEP_PHASES["generate"] and total_slots:
            for phase, slot in sorted(budget["slots"].items(), key=lambda item: -item[1]):
                share = slot / total_slots
                lines.append(wall_row(f"&nbsp;&nbsp;{phase}", share * seconds, f"{slot:.0f}", f"{100 * share:.1f}%"))
        for key, row in NESTED.items():
            if row == name and key in budget["nested"]:
                lines.append(wall_row(f"&nbsp;&nbsp;of which {key}", budget["nested"][key]))
    for key, seconds in budget["outside"].items():
        lines.append(f"| {key} (outside step) | {seconds:.1f} | - | | |")
    if generate is None and total_slots:
        lines.append("")
        lines.append("No trainer timings for these steps: slot seconds only.")
        for phase, slot in sorted(budget["slots"].items(), key=lambda item: -item[1]):
            lines.append(f"| {phase} | - | - | {slot:.0f} | {100 * slot / total_slots:.1f}% |")
    lines.append("")
    for name, value in budget["facts"].items():
        lines.append(f"- {name}: {value:.2f}" if isinstance(value, float) else f"- {name}: {value}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record_dirs", nargs="+", type=Path, help="skycap record directories of one run")
    parser.add_argument("--metrics", type=Path, default=None, help="run.log (console tracker) or a .jsonl history")
    parser.add_argument("--trials", type=Path, default=None, help="Harbor's trials directory of the run")
    parser.add_argument("--concurrency", type=int, default=None, help="generator.rate_limit.max_concurrency")
    parser.add_argument("--skip", type=int, default=1, help="Leave the first N steps out of the mean (warm-up)")
    parser.add_argument("--each", action="store_true", help="Also print every step's own table")
    args = parser.parse_args()

    metrics = load_metrics(args.metrics) if args.metrics else {}
    rollouts = [r for r in load(path.expanduser() for path in args.record_dirs) if r.step is not None]
    matched = match_trials(rollouts, load_trials(args.trials)) if args.trials else {}
    by_step: Dict[int, List[Rollout]] = {}
    for rollout in rollouts:
        by_step.setdefault(int(rollout.step), []).append(rollout)

    budgets = {}
    for step in sorted(set(by_step) | set(metrics)):
        group = by_step.get(step, [])
        trials = {r.id: matched[r.id] for r in group if r.id in matched}
        budgets[step] = step_budget(metrics.get(step, {}), group, trials, args.concurrency)
    if not budgets:
        print("no steps found")
        return
    kept = sorted(budgets)[args.skip :] or sorted(budgets)
    print(render(mean_budget([budgets[s] for s in kept]), f"mean of steps {kept[0]}-{kept[-1]} ({len(kept)} steps)"))
    timed = [s for s in kept if budgets[s]["step"] is not None]
    if timed:
        slowest = max(timed, key=lambda s: budgets[s]["step"])
        print("\n" + render(budgets[slowest], f"slowest step: {slowest}"))
    if args.each:
        for step in sorted(budgets):
            print("\n" + render(budgets[step], f"step {step}"))
    print("\n| step | step_s | generate_s | mean reward | overflow trials |\n|---|---|---|---|---|")
    for step in sorted(budgets):
        b = budgets[step]
        cells = [f"{b[k]:.0f}" if b[k] is not None else "-" for k in ("step", "generate")]
        reward = b["facts"].get("mean reward")
        cells.append(f"{reward:.3f}" if reward is not None else "-")
        print(f"| {step} | {' | '.join(cells)} | {b['facts']['context-overflow trials']} |")


if __name__ == "__main__":
    main()
