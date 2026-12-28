"""
Test for token-level rewards support in RayPPOTrainer.postprocess_generator_output method.

Run with:
uv run --isolated --extra dev pytest tests/train/test_generator_postprocess.py
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from skyrl.backends.skyrl_train.utils.loss_normalization import (
    MinibatchLossNormalization,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    apply_loss_reduction_to_advantages_minibatch,
    compute_grpo_outcome_advantage,
    reduce_loss,
)
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.generators.base import GeneratorOutput
from skyrl.train.trainer import RayPPOTrainer


class DummyDataset:
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return "dummy"

    def collate_fn(self, batch):
        return batch


def create_config(batch_size):
    cfg = SkyRLTrainConfig()
    cfg.trainer.train_batch_size = batch_size
    cfg.trainer.eval_batch_size = batch_size
    cfg.trainer.resume_mode = "none"
    cfg.trainer.seed = 42
    cfg.trainer.epochs = 1
    cfg.generator.n_samples_per_prompt = 1
    return cfg


def test_response_level_rewards():
    """Test postprocess_generator_output with response-level rewards (List[float])."""

    # Test length=1
    config = create_config(1)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2]],
        "response_ids": [[3, 4, 5]],
        "rewards": [1.0],  # Response-level reward
        "loss_masks": [[1, 1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1"])
    assert result_uids == ["uid1"]

    # Verify conversion to per-token rewards
    assert result["rewards"] == [[0.0, 0.0, 1.0]]

    # Test length=2
    config = create_config(2)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2], [3, 4]],
        "response_ids": [[5, 6], [7, 8, 9]],
        "rewards": [1.0, 0.5],  # Response-level rewards
        "loss_masks": [[1, 1], [1, 1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1", "uid2"])
    assert result_uids == ["uid1", "uid2"]

    # Verify conversion to per-token rewards
    assert result["rewards"] == [[0.0, 1.0], [0.0, 0.0, 0.5]]


def test_token_level_rewards():
    """Test postprocess_generator_output with token-level rewards (List[List[float]])."""

    # Test length=1
    config = create_config(1)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    per_token_rewards = [[0.1, 0.2, 0.3]]
    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2]],
        "response_ids": [[3, 4, 5]],
        "rewards": per_token_rewards,  # Token-level rewards
        "loss_masks": [[1, 1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1"])
    assert result_uids == ["uid1"]

    # Verify token-level rewards are unchanged
    assert result["rewards"] == per_token_rewards

    # Test length=2
    config = create_config(2)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    per_token_rewards = [[0.1, 0.3], [0.2, 0.1, 0.1]]
    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1, 2], [3, 4]],
        "response_ids": [[5, 6], [7, 8, 9]],
        "rewards": per_token_rewards,  # Token-level rewards
        "loss_masks": [[1, 1], [1, 1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }

    result, result_uids = trainer.postprocess_generator_output(generator_output, ["uid1", "uid2"])
    assert result_uids == ["uid1", "uid2"]

    # Verify token-level rewards are unchanged
    assert result["rewards"] == per_token_rewards


def test_postprocess_metrics_over_superset():
    """Reward metrics are computed over metrics_generator_output (a superset), while the per-token /
    conversion applies only to the training generator_output. This backs the fully-async
    sample_full_batch path including dropped groups in reward metrics for comparability."""
    config = create_config(1)
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )

    # Trained (kept) output: a single trajectory with reward 1.0.
    train_go: GeneratorOutput = {
        "prompt_token_ids": [[1]],
        "response_ids": [[3, 4]],
        "rewards": [1.0],
        "loss_masks": [[1, 1]],
        "stop_reasons": ["stop"],
        "rollout_metrics": None,
    }
    # Metrics (union) output: the kept trajectory (1.0) plus two dropped ones (0.0, 0.0).
    metrics_go: GeneratorOutput = {
        "prompt_token_ids": [[1], [1], [1]],
        "response_ids": [[3, 4], [5], [6]],
        "rewards": [1.0, 0.0, 0.0],
        "loss_masks": [[1, 1], [1], [1]],
        "stop_reasons": ["stop", "stop", "stop"],
        "rollout_metrics": None,
    }

    trainer.all_metrics = {}
    result, _ = trainer.postprocess_generator_output(
        train_go, ["u1"], metrics_generator_output=metrics_go, metrics_uids=["u1", "u2", "u3"]
    )

    # Conversion applies to the training output only (one trajectory -> per-token rewards).
    assert result["rewards"] == [[0.0, 1.0]]
    # Reward metrics are over the union of 3 trajectories / 3 uids.
    assert abs(trainer.all_metrics["reward/avg_raw_reward"] - (1.0 / 3)) < 1e-9
    assert abs(trainer.all_metrics["reward/avg_pass_at_1"] - (1.0 / 3)) < 1e-9

    # Sanity: without the superset, metrics reflect only the trained output.
    trainer.all_metrics = {}
    trainer.postprocess_generator_output(
        {
            "prompt_token_ids": [[1]],
            "response_ids": [[3, 4]],
            "rewards": [1.0],
            "loss_masks": [[1, 1]],
            "stop_reasons": ["stop"],
            "rollout_metrics": None,
        },
        ["u1"],
    )
    assert trainer.all_metrics["reward/avg_raw_reward"] == 1.0


@pytest.mark.parametrize(
    "rewards",
    [
        [float("nan"), 1.0, 0.0, 1.0],
        [[float("nan")], [1.0], [0.0], [1.0]],
    ],
    ids=["response_level", "token_level"],
)
def test_zero_variance_filter_scrubs_non_finite_rewards_before_loss_backward(rewards):
    """Rejected non-finite UIDs must not leave NaN in per_token_rewards or backward gradients."""
    config = create_config(2)
    config.generator.n_samples_per_prompt = 2
    config.trainer.algorithm.zero_variance_filter = True
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )
    trainer.all_metrics = {}

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1], [1], [2], [2]],
        "response_ids": [[3], [4], [5], [6]],
        "rewards": rewards,
        "loss_masks": [[1], [1], [1], [1]],
        "stop_reasons": ["stop", "stop", "stop", "stop"],
        "rollout_metrics": None,
    }
    uids = ["bad", "bad", "good", "good"]
    result, _ = trainer.postprocess_generator_output(generator_output, uids)

    assert result["loss_masks"] == [[0], [0], [1], [1]]
    assert result["rewards"] == [[0.0], [0.0], [0.0], [1.0]]
    assert trainer.all_metrics["reward/num_zero_variance_filtered"] == 1

    token_rewards = torch.tensor(result["rewards"], dtype=torch.float32)
    response_mask = torch.ones_like(token_rewards)
    loss_mask = torch.tensor(result["loss_masks"], dtype=torch.float32)
    advantages, _ = compute_grpo_outcome_advantage(
        token_level_rewards=token_rewards,
        response_mask=response_mask,
        index=np.array(uids),
        grpo_norm_by_std=False,
    )
    assert torch.isfinite(advantages).all()

    scaled_adv = apply_loss_reduction_to_advantages_minibatch(
        advantages=advantages,
        loss_mask=loss_mask,
        loss_reduction="prompt_mean",
        micro_batch_size=4,
        max_seq_len=1,
        prompt_boundaries=[(0, 2), (2, 4)],
    )
    log_probs = torch.full((4, 1), -1.0, requires_grad=True)
    loss = reduce_loss(-log_probs * scaled_adv, loss_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(log_probs.grad).all()
    torch.testing.assert_close(log_probs.grad.squeeze(-1), torch.tensor([0.0, 0.0, 0.25, -0.25]))


def test_zero_variance_filter_preserves_finite_token_level_gae_and_finite_zero_var_rewards():
    """Finite equal-sum token-level rewards stay untouched and finite zero-var scalar rewards are not scrubbed."""
    config = create_config(1)
    config.generator.n_samples_per_prompt = 2
    config.trainer.algorithm.zero_variance_filter = True
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=None,
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )
    trainer.all_metrics = {}

    # 1. Equal-sum finite token-level rewards [[1, 0], [0, 1]] must keep masks and non-zero GAE gradients.
    tok_out: GeneratorOutput = {
        "prompt_token_ids": [[1], [1]],
        "response_ids": [[3, 4], [5, 6]],
        "rewards": [[1.0, 0.0], [0.0, 1.0]],
        "loss_masks": [[1, 1], [1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }
    res_tok, _ = trainer.postprocess_generator_output(tok_out, ["u1", "u1"])
    assert res_tok["loss_masks"] == [[1, 1], [1, 1]]
    assert res_tok["rewards"] == [[1.0, 0.0], [0.0, 1.0]]
    assert trainer.all_metrics["reward/num_zero_variance_filtered"] == 0

    # 2. Finite zero-variance response-level group zeroes loss_masks but keeps raw per_token_rewards intact.
    trainer.all_metrics = {}
    scalar_out: GeneratorOutput = {
        "prompt_token_ids": [[1], [1]],
        "response_ids": [[3, 4], [5, 6]],
        "rewards": [1.0, 1.0],
        "loss_masks": [[1, 1], [1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }
    res_scalar, _ = trainer.postprocess_generator_output(scalar_out, ["u1", "u1"])
    assert res_scalar["loss_masks"] == [[0, 0], [0, 0]]
    assert res_scalar["rewards"] == [[0.0, 1.0], [0.0, 1.0]]
    assert trainer.all_metrics["reward/num_zero_variance_filtered"] == 1


@pytest.mark.parametrize("advantage_batch_normalize", [False, True])
@pytest.mark.parametrize("dp_size", [1, 3], ids=["unpadded", "dp_padded"])
def test_zero_variance_filter_non_finite_gae_and_batch_norm_do_not_shift_valid_gradients(
    advantage_batch_normalize, dp_size
):
    """Rejected non-finite rows must not shift GAE whitening, batch advantage norm, or valid policy gradients."""

    def _run_pipeline(generator_output: GeneratorOutput, uids: list[str], values: torch.Tensor, dp_size_val: int):
        num_prompts = len(set(uids))
        config = create_config(num_prompts)
        config.generator.n_samples_per_prompt = 2
        config.trainer.policy_mini_batch_size = num_prompts
        config.trainer.algorithm.zero_variance_filter = True
        config.trainer.algorithm.advantage_estimator = "gae"
        config.trainer.algorithm.advantage_batch_normalize = advantage_batch_normalize
        config.trainer.algorithm.gamma = 1.0
        config.trainer.algorithm.lambd = 1.0
        trainer = RayPPOTrainer(
            cfg=config,
            tracker=None,
            tokenizer=SimpleNamespace(pad_token_id=0),
            train_dataset=DummyDataset(),
            eval_dataset=None,
            inference_engine_client=None,
            generator=MagicMock(),
        )
        trainer.dispatch = MagicMock()
        trainer.dispatch.get_lcm_dp_size.return_value = dp_size_val
        trainer.all_metrics = {}

        processed, out_uids = trainer.postprocess_generator_output(generator_output, uids)
        batch = trainer.convert_to_training_input(processed, out_uids)
        pad_size = batch.metadata.get("pad_size", 0)
        if pad_size > 0:
            values = torch.cat([values, values[:1].repeat(pad_size, 1)], dim=0)
        batch["values"] = values
        batch = trainer.compute_advantages_and_returns(batch)
        raw_advantages = batch["advantages"].clone()
        raw_returns = batch["returns"].clone()

        boundaries = batch.metadata["policy_mini_batch_boundaries"]
        prompt_boundaries = batch.metadata["policy_prompt_boundaries"]
        normalizations = [MinibatchLossNormalization.from_batch(batch[s:e]) for s, e in boundaries]
        batch = trainer._normalize_advantages(batch, boundaries, normalizations, prompt_boundaries)

        log_probs = torch.full_like(batch["advantages"], -1.0, requires_grad=True)
        loss = reduce_loss(-log_probs * batch["advantages"], batch["loss_mask"])
        assert torch.isfinite(loss)
        loss.backward()
        return batch, raw_advantages, raw_returns, log_probs.grad

    good_values = torch.tensor([[0.2, 0.4], [0.6, 0.1]], dtype=torch.float32)
    bad_values = torch.tensor([[2.5, -1.5], [1.0, 3.0]], dtype=torch.float32)

    mixed_output: GeneratorOutput = {
        "prompt_token_ids": [[1], [1], [2], [2]],
        "response_ids": [[3, 4], [5, 6], [7, 8], [9, 10]],
        "rewards": [[float("nan"), 1.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]],
        "loss_masks": [[1, 1], [1, 1], [1, 1], [1, 1]],
        "stop_reasons": ["stop", "stop", "stop", "stop"],
        "rollout_metrics": None,
    }
    clean_output: GeneratorOutput = {
        "prompt_token_ids": [[2], [2]],
        "response_ids": [[7, 8], [9, 10]],
        "rewards": [[1.0, 0.0], [0.0, 1.0]],
        "loss_masks": [[1, 1], [1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }

    mixed_batch, mixed_adv, mixed_ret, mixed_grad = _run_pipeline(
        mixed_output, ["bad", "bad", "good", "good"], torch.cat([bad_values, good_values], dim=0), dp_size
    )
    clean_batch, clean_adv, clean_ret, clean_grad = _run_pipeline(clean_output, ["good", "good"], good_values, 1)

    # Structural response_mask stays intact for downstream response-length consumers.
    assert torch.equal(mixed_batch["response_mask"], torch.ones_like(mixed_batch["response_mask"]))
    # Rejected rows (and any DP-padded duplicates of row 0) have zeroed advantages, returns, and gradients.
    torch.testing.assert_close(mixed_adv[:2], torch.zeros_like(mixed_adv[:2]))
    torch.testing.assert_close(mixed_ret[:2], torch.zeros_like(mixed_ret[:2]))
    torch.testing.assert_close(mixed_grad[:2], torch.zeros_like(mixed_grad[:2]))
    if dp_size > 1:
        torch.testing.assert_close(mixed_adv[4:], torch.zeros_like(mixed_adv[4:]))
        torch.testing.assert_close(mixed_grad[4:], torch.zeros_like(mixed_grad[4:]))
    # Valid rows match the clean batch without rejected rows.
    torch.testing.assert_close(mixed_adv[2:4], clean_adv)
    torch.testing.assert_close(mixed_ret[2:4], clean_ret)
    torch.testing.assert_close(mixed_batch["advantages"][2:4], clean_batch["advantages"])
    torch.testing.assert_close(mixed_grad[2:4], clean_grad)


def test_zero_variance_filter_all_non_finite_batch_stays_finite_under_gae_and_batch_norm():
    """An all-non-finite batch must not raise in masked_whiten or produce NaN in batch advantage normalization."""
    config = create_config(1)
    config.generator.n_samples_per_prompt = 2
    config.trainer.policy_mini_batch_size = 1
    config.trainer.algorithm.zero_variance_filter = True
    config.trainer.algorithm.advantage_estimator = "gae"
    config.trainer.algorithm.advantage_batch_normalize = True
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=SimpleNamespace(pad_token_id=0),
        train_dataset=DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )
    trainer.dispatch = MagicMock()
    trainer.dispatch.get_lcm_dp_size.return_value = 1
    trainer.all_metrics = {}

    generator_output: GeneratorOutput = {
        "prompt_token_ids": [[1], [1]],
        "response_ids": [[3, 4], [5, 6]],
        "rewards": [[float("nan"), 1.0], [0.5, 0.5]],
        "loss_masks": [[1, 1], [1, 1]],
        "stop_reasons": ["stop", "stop"],
        "rollout_metrics": None,
    }
    processed, out_uids = trainer.postprocess_generator_output(generator_output, ["bad", "bad"])
    batch = trainer.convert_to_training_input(processed, out_uids)
    batch["values"] = torch.tensor([[2.5, -1.5], [1.0, 3.0]], dtype=torch.float32)
    batch = trainer.compute_advantages_and_returns(batch)

    assert torch.isfinite(batch["advantages"]).all()
    assert torch.isfinite(batch["returns"]).all()
    torch.testing.assert_close(batch["advantages"], torch.zeros_like(batch["advantages"]))
    assert batch.metadata["metrics"]["avg_advantages"] == 0.0
    assert batch.metadata["metrics"]["avg_advantages_abs"] == 0.0

    boundaries = batch.metadata["policy_mini_batch_boundaries"]
    prompt_boundaries = batch.metadata["policy_prompt_boundaries"]
    normalizations = [MinibatchLossNormalization.from_batch(batch[s:e]) for s, e in boundaries]
    batch = trainer._normalize_advantages(batch, boundaries, normalizations, prompt_boundaries)
    assert torch.isfinite(batch["advantages"]).all()
    torch.testing.assert_close(batch["advantages"], torch.zeros_like(batch["advantages"]))


def test_zero_variance_filter_non_finite_response_level_batch_norm_does_not_shift_valid_gradients():
    """Response-level non-finite UIDs must not dilute advantage_batch_normalize stats for valid GRPO groups."""

    def _run_grpo(generator_output: GeneratorOutput, uids: list[str]):
        num_prompts = len(set(uids))
        config = create_config(num_prompts)
        config.generator.n_samples_per_prompt = 2
        config.trainer.policy_mini_batch_size = num_prompts
        config.trainer.algorithm.zero_variance_filter = True
        config.trainer.algorithm.advantage_estimator = "grpo"
        config.trainer.algorithm.grpo_norm_by_std = False
        config.trainer.algorithm.advantage_batch_normalize = True
        trainer = RayPPOTrainer(
            cfg=config,
            tracker=None,
            tokenizer=SimpleNamespace(pad_token_id=0),
            train_dataset=DummyDataset(),
            eval_dataset=None,
            inference_engine_client=None,
            generator=MagicMock(),
        )
        trainer.dispatch = MagicMock()
        trainer.dispatch.get_lcm_dp_size.return_value = 1
        trainer.all_metrics = {}

        processed, out_uids = trainer.postprocess_generator_output(generator_output, uids)
        batch = trainer.convert_to_training_input(processed, out_uids)
        batch["values"] = None
        batch = trainer.compute_advantages_and_returns(batch)
        boundaries = batch.metadata["policy_mini_batch_boundaries"]
        prompt_boundaries = batch.metadata["policy_prompt_boundaries"]
        normalizations = [MinibatchLossNormalization.from_batch(batch[s:e]) for s, e in boundaries]
        batch = trainer._normalize_advantages(batch, boundaries, normalizations, prompt_boundaries)
        return batch

    mixed_batch = _run_grpo(
        {
            "prompt_token_ids": [[1], [1], [2], [2]],
            "response_ids": [[3, 4], [5, 6], [7, 8], [9, 10]],
            "rewards": [float("nan"), 1.0, 0.0, 1.0],
            "loss_masks": [[1, 1], [1, 1], [1, 1], [1, 1]],
            "stop_reasons": ["stop", "stop", "stop", "stop"],
            "rollout_metrics": None,
        },
        ["bad", "bad", "good", "good"],
    )
    clean_batch = _run_grpo(
        {
            "prompt_token_ids": [[2], [2]],
            "response_ids": [[7, 8], [9, 10]],
            "rewards": [0.0, 1.0],
            "loss_masks": [[1, 1], [1, 1]],
            "stop_reasons": ["stop", "stop"],
            "rollout_metrics": None,
        },
        ["good", "good"],
    )
    torch.testing.assert_close(mixed_batch["advantages"][:2], torch.zeros_like(mixed_batch["advantages"][:2]))
    torch.testing.assert_close(mixed_batch["advantages"][2:], clean_batch["advantages"])
