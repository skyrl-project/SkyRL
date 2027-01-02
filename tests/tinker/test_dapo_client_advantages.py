"""Unit tests for GRPO advantage computation in examples/tinker/dapo/dapo_client.py."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_DAPO_CLIENT_MODULE = "dapo_client_example"
_DAPO_CLIENT_PATH = Path(__file__).resolve().parents[2] / "examples" / "tinker" / "dapo" / "dapo_client.py"
_PPO_UTILS_MODULE = "skyrl.backends.skyrl_train.utils.ppo_utils"


def _stub_optional_dapo_client_deps() -> None:
    """Let ``dapo_client.py`` import without the ``skyrl-train`` extra (CI tinker job).

      ``compute_advantages`` does not touch AIME env utils or loss-reduction helpers; stub them
    only when missing so the full training client still loads unchanged under ``skyrl-train``.
    """
    if importlib.util.find_spec("skyrl_gym") is None:
        for name in (
            "skyrl_gym",
            "skyrl_gym.envs",
            "skyrl_gym.envs.aime",
            "skyrl_gym.envs.aime.utils",
        ):
            sys.modules.setdefault(name, types.ModuleType(name))

    if importlib.util.find_spec("ray") is None and _PPO_UTILS_MODULE not in sys.modules:
        stub = types.ModuleType(_PPO_UTILS_MODULE)

        def _apply_loss_reduction_to_advantages_minibatch(*_args, **_kwargs):
            raise AssertionError("stub should not run in compute_advantages-only tests")

        stub.apply_loss_reduction_to_advantages_minibatch = _apply_loss_reduction_to_advantages_minibatch
        sys.modules[_PPO_UTILS_MODULE] = stub


def _load_dapo_client():
    _stub_optional_dapo_client_deps()
    spec = importlib.util.spec_from_file_location(_DAPO_CLIENT_MODULE, _DAPO_CLIENT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[_DAPO_CLIENT_MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def dapo_client():
    return _load_dapo_client()


@pytest.fixture(scope="module")
def Trajectory(dapo_client):
    return dapo_client.Trajectory


@pytest.fixture(scope="module")
def compute_advantages(dapo_client):
    return dapo_client.compute_advantages


def _trajectory(Trajectory, *, reward: float, prompt_group: int, num_tokens: int = 3):
    return Trajectory(
        prompt_tokens=[1, 2],
        response_tokens=list(range(num_tokens)),
        old_logprobs=[0.0] * num_tokens,
        rollout_logprobs=[0.0] * num_tokens,
        loss_mask=[1.0] * num_tokens,
        stop_reason="stop",
        advantages=[],
        reward=reward,
        question="q",
        ground_truth="a",
        response_text="r",
        prompt_group=prompt_group,
    )


def test_identical_rewards_zero_advantage_with_std_norm(Trajectory, compute_advantages):
    reward = 0.3
    trajectories = [_trajectory(Trajectory, reward=reward, prompt_group=0) for _ in range(16)]
    compute_advantages(trajectories, grpo_norm_by_std=True)
    for traj in trajectories:
        assert traj.advantages == [0.0] * len(traj.response_tokens)
        assert all(a == 0.0 for a in traj.advantages)


def test_identical_rewards_zero_advantage_without_std_norm(Trajectory, compute_advantages):
    reward = 0.3
    trajectories = [_trajectory(Trajectory, reward=reward, prompt_group=0) for _ in range(16)]
    compute_advantages(trajectories, grpo_norm_by_std=False)
    for traj in trajectories:
        assert traj.advantages == [0.0] * len(traj.response_tokens)


def test_distinct_rewards_match_native_grpo(Trajectory, compute_advantages):
    rewards = [0.0, 0.25, 0.5, 0.75]
    trajectories = [_trajectory(Trajectory, reward=r, prompt_group=0) for r in rewards]
    compute_advantages(trajectories, grpo_norm_by_std=True)

    scores_tensor = torch.tensor(rewards, dtype=torch.float64)
    mean = scores_tensor.mean().item()
    std = scores_tensor.std().item()
    epsilon = 1e-6
    expected = [(r - mean) / (std + epsilon) for r in rewards]

    for traj, exp in zip(trajectories, expected, strict=True):
        assert len(traj.advantages) == len(traj.response_tokens)
        assert all(abs(a - exp) < 1e-5 for a in traj.advantages)


def test_single_trajectory_group_unchanged(Trajectory, compute_advantages):
    reward = 0.42
    epsilon = 1e-6
    num_tokens = 3

    trajectories = [_trajectory(Trajectory, reward=reward, prompt_group=7, num_tokens=num_tokens)]
    compute_advantages(trajectories, grpo_norm_by_std=True)
    expected_norm = reward / (1.0 + epsilon)
    assert trajectories[0].advantages == [expected_norm] * num_tokens

    trajectories = [_trajectory(Trajectory, reward=reward, prompt_group=7, num_tokens=num_tokens)]
    compute_advantages(trajectories, grpo_norm_by_std=False)
    assert trajectories[0].advantages == [reward] * num_tokens


def test_identical_rewards_zero_advantage_when_float64_mean_is_inexact(Trajectory, compute_advantages):
    # [0.3] * 16 has an exact float64 mean, so it still passes if the equality guard is removed.
    # [0.7] * 3 does not: without the guard, std normalization yields about 1.11e-10 instead of 0.0.
    trajectories = [_trajectory(Trajectory, reward=0.7, prompt_group=0) for _ in range(3)]
    compute_advantages(trajectories, grpo_norm_by_std=True)
    for traj in trajectories:
        assert traj.advantages == [0.0] * len(traj.response_tokens)
        assert all(a == 0.0 for a in traj.advantages)


def test_close_distinct_rewards_use_float64_statistics(Trajectory, compute_advantages):
    # Overlong-penalty rewards for correct responses 1200 and 1199 tokens into a 4000-token buffer.
    # float32 mean/std shifts the first advantage from about -0.70312928 to about -0.70289527,
    # which is outside the 1e-5 tolerance used by the distinct-reward check above.
    rewards = [0.7, 0.70025]
    trajectories = [_trajectory(Trajectory, reward=r, prompt_group=0) for r in rewards]
    compute_advantages(trajectories, grpo_norm_by_std=True)

    scores_tensor = torch.tensor(rewards, dtype=torch.float64)
    mean = scores_tensor.mean().item()
    std = scores_tensor.std().item()
    epsilon = 1e-6
    expected = [(r - mean) / (std + epsilon) for r in rewards]

    for traj, exp in zip(trajectories, expected, strict=True):
        assert len(traj.advantages) == len(traj.response_tokens)
        assert all(abs(a - exp) < 1e-5 for a in traj.advantages)
