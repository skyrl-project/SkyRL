"""
Tests for the score parsing in the LLM-as-a-judge example env, with a stubbed judge client.

uv run --isolated --extra skyrl-train --extra dev pytest tests/train/test_llm_judge_env.py
"""

from types import SimpleNamespace

import pytest

from examples.train.llm_as_a_judge.llm_judge_env import (
    GSM8kLLMJudgeEnv,
    GSM8kLLMJudgeEnvConfig,
)


class StubJudgeClient:
    """Stands in for the OpenAI client: returns a fixed reply, makes no network call."""

    def __init__(self, reply: str):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._reply = reply

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self._reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_env(monkeypatch, reply: str):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    env = GSM8kLLMJudgeEnv(GSM8kLLMJudgeEnvConfig(), extras={"reward_spec": {"ground_truth": "#### 42"}})
    env.llm_judge_client = StubJudgeClient(reply)
    return env


@pytest.mark.parametrize(
    "reply, expected",
    [
        # The judge quotes a predicted solution that carries its own marker, then gives its verdict.
        (
            "The predicted solution ends with:\n### Final Score: 1\nbut its answer is 41, not 42.\n\n"
            "### Final Score: 0",
            0.0,
        ),
        (
            "The predicted solution ends with:\n### Final Score: 0\nand its answer 42 matches the gold.\n\n"
            "### Final Score: 1",
            1.0,
        ),
    ],
    ids=["quoted-1-then-verdict-0", "quoted-0-then-verdict-1"],
)
def test_last_final_score_wins(monkeypatch, reply, expected):
    env = make_env(monkeypatch, reply)
    assert env.step("#### 41")["reward"] == expected
    assert len(env.llm_judge_client.calls) == 1


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("The answer matches the gold solution.\n\n### Final Score: 1", 1.0),
        ("The answer does not match.\n\n### Final Score: 0", 0.0),
        ("### Final Score: 1.0", 1.0),
    ],
)
def test_single_final_score(monkeypatch, reply, expected):
    env = make_env(monkeypatch, reply)
    assert env.step("#### 42")["reward"] == expected


@pytest.mark.parametrize("reply, expected", [("1", 1.0), ("0", 0.0), ("  1\n", 1.0)])
def test_bare_digit_fallback(monkeypatch, reply, expected):
    env = make_env(monkeypatch, reply)
    assert env.step("#### 42")["reward"] == expected


def test_unrecognized_reply_scores_zero(monkeypatch):
    env = make_env(monkeypatch, "I am not sure.")
    assert env.step("#### 42")["reward"] == 0.0
