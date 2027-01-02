"""
Tests for skipping the policy forward pass when the loss optimizes against rollout logprobs,
and for the worker-side per-mini-batch train/rollout logprob diff metric.

uv run --isolated --extra dev pytest tests/train/algorithms/test_skip_fwd_logprobs.py
"""

import pytest
import torch

from skyrl.backends.skyrl_train.utils.off_policy_correction_utils import (
    off_policy_correction_enabled,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    LOSSES_WITH_OLD_LOGPROBS,
    LOSSES_WITHOUT_OLD_LOGPROBS,
    compute_policy_loss_cispo,
    dppo_policy_loss,
    fipo_policy_loss,
    rollout_is_policy_loss,
)
from skyrl.backends.skyrl_train.utils.torch_utils import masked_mean
from skyrl.backends.skyrl_train.workers.worker_utils import (
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_MAX_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_MIN_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_STD_KEY,
    compute_minibatch_rollout_logprob_diff_metrics,
    reduce_metrics,
)
from skyrl.train.config import AlgorithmConfig, OffPolicyCorrectionConfig
from skyrl.train.utils.trainer_utils import finalize_minibatch_rollout_logprob_diff_std


def test_losses_without_old_logprobs():
    """rollout_is and dppo optimize against rollout logprobs and do not need old logprobs."""
    assert "rollout_is" in LOSSES_WITHOUT_OLD_LOGPROBS
    assert "dppo" in LOSSES_WITHOUT_OLD_LOGPROBS
    assert "regular" not in LOSSES_WITHOUT_OLD_LOGPROBS
    assert "gspo" not in LOSSES_WITHOUT_OLD_LOGPROBS


@pytest.mark.parametrize(
    "loss_name, loss_fn",
    [("rollout_is", rollout_is_policy_loss), ("dppo", dppo_policy_loss)],
)
def test_skip_path_losses_run_with_old_log_probs_none(loss_name, loss_fn):
    """Skip-path invariant: these losses must produce a finite loss with ``old_log_probs=None``
    when off-policy correction is disabled (rollout logprobs stand in for the old logprobs)."""
    assert loss_name in LOSSES_WITHOUT_OLD_LOGPROBS
    config = AlgorithmConfig(policy_loss_type=loss_name, off_policy_correction=OffPolicyCorrectionConfig())
    assert not off_policy_correction_enabled(config.off_policy_correction)

    log_probs = torch.tensor([[-1.0, -1.5, -0.8], [-0.7, -1.2, -2.0]])
    rollout_logprobs = torch.tensor([[-1.2, -1.0, -0.9], [-0.6, -1.5, -1.7]])
    advantages = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])

    loss, _ = loss_fn(
        log_probs,
        None,  # old_log_probs: skipped forward pass
        advantages,
        config=config,
        loss_mask=loss_mask,
        rollout_logprobs=rollout_logprobs,
    )
    assert torch.isfinite(loss)


def test_fipo_requires_old_logprobs_even_with_rollouts():
    from skyrl.train.trainer import RayPPOTrainer

    assert "fipo" in LOSSES_WITH_OLD_LOGPROBS
    assert "fipo" not in LOSSES_WITHOUT_OLD_LOGPROBS
    trainer, batch = _forward_trainer(check_logprobs_mismatch=None)
    config = AlgorithmConfig(policy_loss_type="fipo")
    trainer.cfg.trainer.algorithm = config
    assert not RayPPOTrainer._skip_policy_forward(trainer, batch)
    rollout = batch["rollout_logprobs"]
    with pytest.raises(ValueError, match="old_log_probs"):
        fipo_policy_loss(rollout, None, torch.ones_like(rollout), config, rollout_logprobs=rollout)


def test_cispo_rollout_anchor_runs_with_old_log_probs_none():
    """Skip-path invariant for cispo with cispo_anchor='rollout': it anchors on rollout logprobs
    and never reads old logprobs, so it must produce a finite loss with ``old_log_probs=None``.
    This is what makes it safe for ``_skip_policy_forward`` to skip the old-logprobs forward."""
    from skyrl.train.config import CISPOConfig

    config = AlgorithmConfig(
        policy_loss_type="cispo",
        cispo=CISPOConfig(cispo_anchor="rollout"),
        off_policy_correction=OffPolicyCorrectionConfig(),
    )
    assert not off_policy_correction_enabled(config.off_policy_correction)

    log_probs = torch.tensor([[-1.0, -1.5, -0.8], [-0.7, -1.2, -2.0]])
    rollout_logprobs = torch.tensor([[-1.2, -1.0, -0.9], [-0.6, -1.5, -1.7]])
    advantages = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])

    loss, _ = compute_policy_loss_cispo(
        log_probs,
        None,  # old_log_probs: skipped forward pass
        advantages,
        config=config,
        loss_mask=loss_mask,
        rollout_logprobs=rollout_logprobs,
    )
    assert torch.isfinite(loss)


def test_off_policy_correction_enabled():
    """The helper detects every path in compute_off_policy_correction that reads old logprobs."""
    assert not off_policy_correction_enabled(OffPolicyCorrectionConfig())
    assert off_policy_correction_enabled(OffPolicyCorrectionConfig(tis_ratio_type="token"))
    assert off_policy_correction_enabled(OffPolicyCorrectionConfig(sequence_mask_metric="product"))
    assert off_policy_correction_enabled(OffPolicyCorrectionConfig(outlier_token_is_threshold_low=1e-4))
    assert off_policy_correction_enabled(OffPolicyCorrectionConfig(outlier_token_is_threshold_high=100.0))
    # token mask requires both bounds to be set
    assert not off_policy_correction_enabled(OffPolicyCorrectionConfig(token_mask_is_threshold_low=1e-4))
    assert off_policy_correction_enabled(
        OffPolicyCorrectionConfig(token_mask_is_threshold_low=1e-4, token_mask_is_threshold_high=100.0)
    )


def test_minibatch_metric_values_match_manual():
    """The worker metric reports the masked abs diff moments/extremes via the same masked_mean /
    `* loss_mask` pattern as the off-policy `is_ratio_*` metrics."""
    action_log_probs = torch.tensor([[-1.0, -2.0, -3.0], [-0.5, -1.5, -2.5]])
    rollout_logprobs = torch.tensor([[-1.5, -1.0, -3.0], [-0.5, -2.0, -1.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    metrics = compute_minibatch_rollout_logprob_diff_metrics(action_log_probs, rollout_logprobs, loss_mask)

    abs_diff = (action_log_probs - rollout_logprobs).abs()
    masked = abs_diff * loss_mask
    assert metrics[MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY] == masked_mean(abs_diff, loss_mask).item()
    assert metrics[MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY] == masked_mean(abs_diff.square(), loss_mask).item()
    assert metrics[MINIBATCH_ROLLOUT_LOGPROB_DIFF_MAX_KEY] == masked.max().item()
    assert metrics[MINIBATCH_ROLLOUT_LOGPROB_DIFF_MIN_KEY] == masked.min().item()


def test_minibatch_metric_emitted_unconditionally_when_rollout_present():
    """Metric is omitted only when rollout logprobs are absent (a DP-uniform condition). With
    rollout logprobs present but every token masked, it still emits the keys as 0.0 so the key set
    stays consistent across DP ranks."""
    alp = torch.tensor([[-1.0, -2.0]])
    rlp = torch.tensor([[-1.5, -1.0]])
    assert compute_minibatch_rollout_logprob_diff_metrics(alp, None, None) == {}

    fully_masked = torch.zeros_like(alp)
    masked_metrics = compute_minibatch_rollout_logprob_diff_metrics(alp, rlp, fully_masked)
    assert set(masked_metrics) == {
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY,
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY,
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_MAX_KEY,
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_MIN_KEY,
    }
    assert all(v == 0.0 for v in masked_metrics.values())


def test_finalize_std_noop_without_moments():
    """The std derivation is a no-op when the moment keys are absent (e.g. critic training)."""
    metrics = {"foo": 1.0}
    finalize_minibatch_rollout_logprob_diff_std(metrics)
    assert metrics == {"foo": 1.0}


def test_std_aggregates_correctly_across_microbatches_and_minibatches():
    """Reduce per-micro-batch moments over micro-batches then mini-batches, derive the std, and
    check it equals the exact pooled population std (exact because all sizes are equal)."""
    # Four equal-size micro-batches grouped into two mini-batches of two micro-batches each.
    diffs = [
        torch.tensor([0.1, 0.3, 0.5, 0.2]),
        torch.tensor([1.0, 0.8, 0.6, 0.4]),
        torch.tensor([0.2, 0.2, 0.9, 0.7]),
        torch.tensor([0.3, 0.5, 0.1, 0.6]),
    ]

    def moments(d):
        return {
            MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY: d.mean().item(),
            MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY: d.square().mean().item(),
        }

    keys = list(moments(diffs[0]).keys())
    # Worker-level reduction over micro-batches within each mini-batch.
    mb1 = reduce_metrics({k: [moments(diffs[0])[k], moments(diffs[1])[k]] for k in keys})
    mb2 = reduce_metrics({k: [moments(diffs[2])[k], moments(diffs[3])[k]] for k in keys})

    # Trainer-level reduction across mini-batches.
    all_metrics = {k: [mb1[k], mb2[k]] for k in keys}
    reduced = reduce_metrics(all_metrics)
    finalize_minibatch_rollout_logprob_diff_std(reduced)

    # All micro-batches are equal size, so the pooled mean/std are exact.
    pooled = torch.cat(diffs)
    assert MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY not in reduced
    assert abs(reduced[MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY] - pooled.mean().item()) < 1e-6
    expected_std = pooled.std(unbiased=False).item()
    assert abs(reduced[MINIBATCH_ROLLOUT_LOGPROB_DIFF_STD_KEY] - expected_std) < 1e-6


class _Batch(dict):
    """The parts of TrainingInputBatch that ``fwd_logprobs_values_reward`` uses."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metadata = {"response_length": 3}

    def select(self, keys, metadata_keys):
        return {k: self[k] for k in keys}


def _forward_trainer(check_logprobs_mismatch, interval=1, global_step=1):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from skyrl.train.trainer import RayPPOTrainer

    algorithm = AlgorithmConfig(
        policy_loss_type="dual_clip",
        off_policy_correction=OffPolicyCorrectionConfig(tis_ratio_type="token"),
        check_logprobs_mismatch=check_logprobs_mismatch,
        check_logprobs_mismatch_interval=interval,
    )
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(trainer=SimpleNamespace(algorithm=algorithm, fused_lm_head_logprob_backend="torch")),
        has_critic=False,
        ref_model=None,
        dispatch=MagicMock(),
        all_metrics={},
        global_step=global_step,
        _skip_policy_forward=lambda batch: False,
        _execute_forward_pass=MagicMock(return_value=torch.full((2, 3), -0.25)),
    )
    trainer._check_logprobs_mismatch_now = lambda: RayPPOTrainer._check_logprobs_mismatch_now(trainer)
    batch = _Batch(
        sequences=torch.ones(2, 5, dtype=torch.long),
        attention_mask=torch.ones(2, 5, dtype=torch.long),
        rollout_logprobs=torch.tensor([[-1.0, -2.0, -3.0], [-0.5, -1.5, -2.5]]),
        loss_mask=torch.ones(2, 3),
    )
    return trainer, batch


def test_no_mismatch_check_uses_the_rollout_logprobs_and_skips_the_policy_forward():
    from skyrl.train.trainer import RayPPOTrainer

    trainer, batch = _forward_trainer(check_logprobs_mismatch=False)
    out = RayPPOTrainer.fwd_logprobs_values_reward(trainer, batch)
    trainer._execute_forward_pass.assert_not_called()
    assert torch.equal(out["action_log_probs"], batch["rollout_logprobs"])
    assert out["action_log_probs"].data_ptr() != batch["rollout_logprobs"].data_ptr()
    # The rollout-vs-forward metrics would compare the rollout with itself, so they are not logged.
    assert not any(k.startswith("policy/rollout_train_logprobs") for k in trainer.all_metrics)


@pytest.mark.parametrize("check", [None, True])
def test_the_policy_forward_runs_unless_the_check_is_off(check):
    from skyrl.train.trainer import RayPPOTrainer

    trainer, batch = _forward_trainer(check_logprobs_mismatch=check)
    out = RayPPOTrainer.fwd_logprobs_values_reward(trainer, batch)
    trainer._execute_forward_pass.assert_called_once()
    assert torch.equal(out["action_log_probs"], torch.full((2, 3), -0.25))
    assert trainer.all_metrics["policy/rollout_train_logprobs_bit_mismatches"] == 6


@pytest.mark.parametrize("check, skipped", [(None, True), (False, True), (True, False)])
def test_an_explicit_mismatch_check_keeps_the_policy_forward_of_rollout_is(check, skipped):
    from types import SimpleNamespace

    from skyrl.train.trainer import RayPPOTrainer

    algorithm = AlgorithmConfig(policy_loss_type="rollout_is", check_logprobs_mismatch=check)
    trainer = SimpleNamespace(cfg=SimpleNamespace(trainer=SimpleNamespace(algorithm=algorithm)), global_step=1)
    trainer._check_logprobs_mismatch_now = lambda: RayPPOTrainer._check_logprobs_mismatch_now(trainer)
    batch = _Batch(rollout_logprobs=torch.zeros(1, 3))
    assert RayPPOTrainer._skip_policy_forward(trainer, batch) is skipped
    # Between two checks, an explicit check does not need the forward either.
    algorithm.check_logprobs_mismatch_interval = 3
    trainer.global_step = 2
    assert RayPPOTrainer._skip_policy_forward(trainer, batch) is True


def test_the_interval_checks_step_1_and_every_nth_step_after_it():
    from skyrl.train.trainer import RayPPOTrainer

    checked = []
    for step in range(1, 8):
        trainer, batch = _forward_trainer(check_logprobs_mismatch=True, interval=3, global_step=step)
        out = RayPPOTrainer.fwd_logprobs_values_reward(trainer, batch)
        if trainer._execute_forward_pass.called:
            checked.append(step)
        else:
            assert torch.equal(out["action_log_probs"], batch["rollout_logprobs"])
        logged = "policy/rollout_train_logprobs_bit_mismatches" in trainer.all_metrics
        assert logged is trainer._execute_forward_pass.called
    assert checked == [1, 4, 7]
