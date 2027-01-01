import skyrl_gym
import pytest
from omegaconf import DictConfig


@pytest.mark.parametrize(
    "output, ground_truth, expected",
    [
        ("The answer is #### 42", "42", 1.0),
        ("The answer is #### 42", "43", 0.0),
        # answer is not in the expected format
        ("The answer is 42", "42", 0.0),
    ],
)
def test_compute_score(output, ground_truth, expected):
    env = skyrl_gym.make(
        "gsm8k",
        env_config=DictConfig({"env_class": "gsm8k"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": ground_truth}},
    )
    # Skip init() since it's not used in this test
    step_output = env.step(output)
    assert step_output["reward"] == expected


def _make_multi_turn_env(**extras):
    return skyrl_gym.make(
        "gsm8k_multi_turn",
        env_config=DictConfig({"env_class": "gsm8k_multi_turn"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": "42"}, **extras},
    )


@pytest.mark.parametrize(
    "extras, expected_max_turns",
    [
        # neither source given: falls back to the default
        ({}, 5),
        ({"extra_info": {"split": "train"}}, 5),
        # the dataset row carries the value
        ({"extra_info": {"max_turns": 3}}, 3),
        # the generator writes `max_turns` at the top level, which takes precedence
        ({"max_turns": 2, "extra_info": {"max_turns": 3}}, 2),
        ({"max_turns": 2}, 2),
    ],
)
def test_multi_turn_max_turns_resolution(extras, expected_max_turns):
    env = _make_multi_turn_env(**extras)
    assert env.max_turns == expected_max_turns


def test_multi_turn_episode_runs_until_max_turns():
    env = _make_multi_turn_env(max_turns=3)
    wrong_answer = "The answer is #### 41"

    first = env.step(wrong_answer)
    second = env.step(wrong_answer)
    third = env.step(wrong_answer)

    assert [first["done"], second["done"], third["done"]] == [False, False, True]
    assert first["reward"] == pytest.approx(0.2 / 3)
    assert len(first["observations"]) == 1
    assert third["observations"] == []


def test_multi_turn_episode_ends_on_correct_answer():
    env = _make_multi_turn_env(max_turns=3)

    step_output = env.step("The answer is #### 42")

    assert step_output["done"] is True
    assert step_output["reward"] == 1.0
