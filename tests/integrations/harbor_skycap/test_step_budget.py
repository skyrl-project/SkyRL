"""step_budget.py: a step's wall time, from trainer timings, skycap records and Harbor results."""

import json

import pytest

pytest.importorskip("skycap")

from examples.train_integrations.harbor_skycap import (  # noqa: E402
    rollout_timeline,
    step_budget,
)


def _rollout(id="tr_1", stop_reason="complete", reward=1.0, model=30.0, tool=5.0):
    # created 100, first call 130, last reply 130 + model + tool, finished 200.
    calls = [
        {"t_start": 130.0, "t_end": 130.0 + model, "usage": {}},
        {"t_start": 130.0 + model + tool, "t_end": 130.0 + model + tool, "usage": {}},
    ]
    return rollout_timeline.timeline(
        {
            "id": id,
            "status": "finished",
            "meta": {"task": "/tasks/a", "step": 2, "attempt": 0},
            "annotations": {"reward": reward, "stop_reason": stop_reason},
            "created_at": 100.0,
            "finished_at": 200.0,
            "nodes": [{"id": i, "author": "model", "calls": [call]} for i, call in enumerate(calls)],
        }
    )


def test_parse_console_log_reads_each_step_dump():
    log = (
        "2026-12-16 | INFO | tracking:log:220 - Step 1: \n"
        "{'timing/generate': '500.0000',\n 'timing/step': '700.0000',\n 'trainer/epoch': 0}\n"
        "noise\n"
        "2026-12-16 | INFO | tracking:log:220 - Step 2: \n"
        "{'timing/step': '650.5000'}\n"
    )
    steps = step_budget.parse_console_log(log)
    assert steps[1] == {"timing/generate": 500.0, "timing/step": 700.0, "trainer/epoch": 0.0}
    assert steps[2] == {"timing/step": 650.5}


def test_load_metrics_reads_a_jsonl_history(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text(json.dumps({"trainer/global_step": 3, "timing/step": 10.0, "name": "x"}) + "\n")
    assert step_budget.load_metrics(path) == {3: {"trainer/global_step": 3.0, "timing/step": 10.0}}


def test_load_trials_and_match(tmp_path):
    result = {
        "config": {"agent": {"kwargs": {"api_base": "https://x.example/t/tr_1/v1"}}},
        "environment_setup": {"started_at": "2026-12-16T00:00:00+00:00", "finished_at": "2026-12-16T00:00:10+00:00"},
        "agent_setup": {"started_at": "2026-12-16T00:00:10", "finished_at": "2026-12-16T00:00:25"},
        "agent_execution": {"started_at": "2026-12-16T00:00:25", "finished_at": "2026-12-16T00:01:15"},
        "verifier": None,
    }
    (tmp_path / "trial_a").mkdir()
    (tmp_path / "trial_a" / "result.json").write_text(json.dumps(result))
    (tmp_path / "trial_b").mkdir()
    (tmp_path / "trial_b" / "result.json").write_text("not json")

    (trial,) = step_budget.load_trials(tmp_path)
    assert (trial.environment_setup, trial.agent_setup, trial.agent_execution, trial.verifier) == (10, 15, 50, None)
    assert step_budget.match_trials([_rollout("tr_1"), _rollout("tr_2")], [trial]) == {"tr_1": trial}


def test_rollout_phases_sum_to_the_wall_time():
    trial = step_budget.Trial("u/tr_1", environment_setup=10.0, agent_setup=15.0, agent_execution=50.0, verifier=20.0)
    phases = step_budget.rollout_phases(_rollout(), trial)
    assert phases["agent idle, other trials"] == 15.0  # 50 - 30 model - 5 tool
    assert phases["other (teardown, skycap)"] == 5.0
    assert sum(phases.values()) == 100.0

    overflow = step_budget.rollout_phases(_rollout(stop_reason="context_length"), trial)
    assert overflow["agent idle, context-overflow trials"] == 15.0

    coarse = step_budget.rollout_phases(_rollout(), None)
    assert coarse["before first call (no Harbor timing)"] == 30.0
    assert coarse["after last reply (no Harbor timing)"] == 35.0
    assert sum(coarse.values()) == 100.0


def test_step_budget_and_render():
    timings = {
        "timing/step": 300.0,
        "timing/generate": 200.0,
        "timing/train_critic_and_policy": 60.0,
        "timing/policy_train": 59.0,
        "timing/sync_weights": 20.0,
        "timing/sync_weights_only_transfer": 12.0,
        "timing/convert_to_training_input": 5.0,
        "timing/eval": 7.0,
    }
    rollouts = [_rollout("tr_1"), _rollout("tr_2", reward=0.0)]
    budget = step_budget.step_budget(timings, rollouts, {}, concurrency=2)

    assert budget["trainer"]["untimed (engine sleep, scrape, glue)"] == 15.0
    assert sum(budget["trainer"].values()) == 300.0
    assert budget["nested"] == {"sync_weights_only_transfer": 12.0, "policy_train": 59.0}
    assert budget["slots"]["model call"] == 60.0
    assert budget["facts"]["mean reward"] == 0.5
    assert budget["facts"]["slot occupancy"] == 0.5  # 200 slot seconds of 200 s x 2 slots

    text = step_budget.render(step_budget.mean_budget([budget, budget]), "mean")
    assert "| **step** | 300.0 | 100.0% |" in text
    # model calls are 30% of slot time, so 30% of generate's 200 s.
    assert "&nbsp;&nbsp;model call | 60.0 | 20.0% | 60 | 30.0% |" in text
    assert "of which sync_weights_only_transfer | 12.0" in text
    assert "eval (outside step) | 7.0" in text
