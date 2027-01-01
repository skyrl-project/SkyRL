from unittest.mock import patch

import skyrl_gym
import pytest
from omegaconf import DictConfig


@pytest.mark.parametrize(
    "action, expected_tool_name, expected_tool_input",
    [
        (
            "<tool><search>how to reverse a string in Python</search></tool>",
            "search",
            ["how to reverse a string in Python"],
        ),
        ("<tool><python>print('hello')</python></tool>", "python", ["print('hello')"]),
        ("<tool><search>binary search in Java</search></tool>", "search", ["binary search in Java"]),
    ],
)
def test_tool_parsing(action, expected_tool_name, expected_tool_input):
    # Test the parsing logic and reward logic with dummy input
    env = skyrl_gym.make(
        "searchcode",
        env_config=DictConfig({"env_class": "searchcode"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": "random"}, "max_turns": 2},
    )
    # Skip init() since it's not used in this test

    _, tool_name, tool_input = env._parse_action(action)

    assert tool_name == expected_tool_name
    assert tool_input == expected_tool_input


@pytest.mark.parametrize(
    "action, expected_output",
    [
        (
            "<tool><python>print('hello world')</python></tool>",
            "hello world",
        ),
        (
            "<tool><python>print(1 + 1)</python></tool>",
            "2",
        ),
        (
            "<tool><python>raise ValueError('fail')</python></tool>",
            'Error executing Python code: Traceback (most recent call last):\n  File "<string>", line 1, in <module>\nValueError: fail',
        ),
    ],
)
def test_python_code_execution(action, expected_output):
    env = skyrl_gym.make(
        "searchcode",
        env_config=DictConfig({"env_class": "searchcode"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": "random"}, "max_turns": 2},
    )
    env.init([])  # Initialize the environment

    output = env.step(action)
    observation_content = output["observations"][0]["content"]

    assert expected_output == observation_content


@pytest.mark.parametrize(
    "observation, final_action, expected_reward",
    [
        ("#### 42", "<solution>#### 0</solution>", 0.0),
        ("#### 0", "<solution>#### 42</solution>", 1.0),
        ("#### 42", "No answer", 0.0),
    ],
)
def test_searchcode_reward_ignores_tool_output(observation, final_action, expected_reward):
    env = skyrl_gym.make("searchcode", extras={"reward_spec": {"ground_truth": "42"}, "max_turns": 2})
    with patch.object(env, "_execute_tool", return_value=observation):
        first = env.step("<tool><python>print(result)</python></tool>")
    assert first["observations"][0]["content"] == observation
    assert first["reward"] == 0

    final = env.step(final_action)
    assert final["done"]
    assert env.chat_history[1] == first["observations"][0]
    assert final["reward"] == expected_reward
