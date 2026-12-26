"""Unit tests for GRPO advantage computation in examples/tinker/dapo/dapo_client.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


def _load_dapo_client():
    path = Path(__file__).resolve().parents[2] / "examples" / "tinker" / "dapo" / "dapo_client.py"
    module_name = "dapo_client_example"
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_dapo = _load_dapo_client()
Trajectory = _dapo.Trajectory
compute_advantages = _dapo.compute_advantages


def _trajectory(*, reward: float, prompt_group: int, num_tokens: int = 3) -> Trajectory:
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


def test_identical_rewards_zero_advantage_with_std_norm():
    reward = 0.3
    trajectories = [_trajectory(reward=reward, prompt_group=0) for _ in range(16)]
    compute_advantages(trajectories, grpo_norm_by_std=True)
    for traj in trajectories:
        assert traj.advantages == [0.0] * len(traj.response_tokens)
        assert all(a == 0.0 for a in traj.advantages)


def test_identical_rewards_zero_advantage_without_std_norm():
    reward = 0.3
    trajectories = [_trajectory(reward=reward, prompt_group=0) for _ in range(16)]
    compute_advantages(trajectories, grpo_norm_by_std=False)
    for traj in trajectories:
        assert traj.advantages == [0.0] * len(traj.response_tokens)


def test_distinct_rewards_match_native_grpo():
    rewards = [0.0, 0.25, 0.5, 0.75]
    trajectories = [_trajectory(reward=r, prompt_group=0) for r in rewards]
    compute_advantages(trajectories, grpo_norm_by_std=True)

    scores_tensor = torch.tensor(rewards, dtype=torch.float64)
    mean = scores_tensor.mean().item()
    std = scores_tensor.std().item()
    epsilon = 1e-6
    expected = [(r - mean) / (std + epsilon) for r in rewards]

    for traj, exp in zip(trajectories, expected, strict=True):
        assert len(traj.advantages) == len(traj.response_tokens)
        assert all(abs(a - exp) < 1e-5 for a in traj.advantages)


def test_single_trajectory_group_unchanged():
    reward = 0.42
    epsilon = 1e-6
    num_tokens = 3

    trajectories = [_trajectory(reward=reward, prompt_group=7, num_tokens=num_tokens)]
    compute_advantages(trajectories, grpo_norm_by_std=True)
    expected_norm = reward / (1.0 + epsilon)
    assert trajectories[0].advantages == [expected_norm] * num_tokens

    trajectories = [_trajectory(reward=reward, prompt_group=7, num_tokens=num_tokens)]
    compute_advantages(trajectories, grpo_norm_by_std=False)
    assert trajectories[0].advantages == [reward] * num_tokens