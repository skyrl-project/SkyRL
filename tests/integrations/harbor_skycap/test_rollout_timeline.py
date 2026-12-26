"""rollout_timeline.py: a skycap record's wall time split into setup, model, tool and tail."""

import pytest

pytest.importorskip("skycap")

from examples.train_integrations.harbor_skycap import rollout_timeline  # noqa: E402


def _call(t_start, t_end, prompt, completion):
    return {"t_start": t_start, "t_end": t_end, "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def _document(calls, reward=1.0, task="/data/tasks/django__django-1", step=3):
    nodes = [{"id": 0, "author": "client", "calls": None}]
    nodes += [{"id": i + 1, "author": "model", "calls": [call]} for i, call in enumerate(calls)]
    return {
        "id": "tr_1",
        "status": "finished",
        "meta": {"task": task, "step": step, "attempt": 0},
        "annotations": {"reward": reward, "stop_reason": "complete"},
        "created_at": 100.0,
        "finished_at": 200.0,
        "nodes": nodes,
    }


def test_timeline_splits_the_wall_time():
    rollout = rollout_timeline.timeline(_document([_call(130.0, 140.0, 1000, 50), _call(145.0, 165.0, 1200, 70)]))

    assert rollout.task == "django__django-1"
    assert (rollout.step, rollout.reward, rollout.calls) == (3, 1.0, 2)
    assert (rollout.setup, rollout.model, rollout.tool, rollout.tail) == (30.0, 30.0, 5.0, 35.0)
    # The four parts are the whole rollout.
    assert rollout.setup + rollout.model + rollout.tool + rollout.tail == rollout.wall == 100.0
    assert (rollout.max_prompt_tokens, rollout.prompt_tokens, rollout.completion_tokens) == (1200, 2200, 120)


def test_timeline_of_a_rollout_with_no_calls():
    rollout = rollout_timeline.timeline(_document([]))

    assert rollout.calls == 0
    assert (rollout.setup, rollout.tail, rollout.wall) == (None, None, 100.0)


def test_summarize_groups_by_task_and_reports_shares():
    rollouts = [
        rollout_timeline.timeline(_document([_call(130.0, 140.0, 1000, 50), _call(145.0, 165.0, 1200, 70)])),
        rollout_timeline.timeline(_document([_call(110.0, 190.0, 500, 400)], reward=0.0, task="/data/tasks/b")),
    ]

    by_task = {row["task"]: row for row in rollout_timeline.summarize(rollouts, "task")}
    assert by_task["django__django-1"]["model"] == "30%"
    assert by_task["django__django-1"]["tool"] == "5%"
    assert by_task["b"]["reward"] == "0.00"
    (overall,) = rollout_timeline.summarize(rollouts, "all")
    assert overall["n"] == 2
    assert overall["reward"] == "0.50"
    assert "task" in rollout_timeline.render(list(by_task.values()))
