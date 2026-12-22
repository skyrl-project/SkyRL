"""Backward passes on finished groups (`trainer.fully_async.early_backward_min_groups`) give the full batch's gradient."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from skyrl.train.early_backward import (
    merge_backward_metrics,
    merge_logprob_check_metrics,
    validate_early_backward_cfg,
)
from skyrl.train.fully_async_trainer import (
    FullyAsyncRayPPOTrainer,
    GeneratedOutputGroup,
)
from skyrl.train.utils.async_utils import BackgroundFailure
from tests.train.test_rl_callbacks import DummyDataset, _build_test_cfg

NUM_GROUPS = 4
SAMPLES = 2


class ToyDispatch:
    """A policy with one logit per token id. Accumulates gradients as the workers do; no weights change."""

    def __init__(self):
        self.logits = torch.linspace(-1, 1, 32, dtype=torch.float64).requires_grad_()
        self.passes, self.applied_grad = [], None
        self.save_weights_for_sampler = AsyncMock()

    def get_lcm_dp_size(self):
        return 3  # Not a divisor of the row counts, so batches carry padding rows.

    def stage_data(self, model, data, boundaries):
        return [data[start:end] for start, end in boundaries]

    def _logprobs(self, data):
        response_len = data["loss_mask"].shape[1]
        return torch.log_softmax(self.logits, -1)[data["sequences"][:, -response_len:]]

    def forward_from_staged(self, model, data, **_kwargs):
        logprobs = self._logprobs(data).detach().float()
        return SimpleNamespace(loss_fn_outputs=[{"logprobs": row} for row in logprobs])

    def forward_backward_from_staged(self, model, data, loss_normalization):
        assert self.applied_grad is None
        loss = -(data["advantages"] * self._logprobs(data) * data["loss_mask"]).sum()
        loss.backward()
        self.passes.append(len(data["sequences"]))
        return SimpleNamespace(metrics={"policy_loss": loss.item(), "num_microbatches": 1.0})

    def optim_step(self, model, grad_scale=None):
        self.applied_grad = self.logits.grad * (1.0 if grad_scale is None else grad_scale)
        return self.applied_grad.norm().item()

    def empty_cache(self, *_args):
        pass

    def finalize_pending_saves(self, *_args, **_kwargs):
        pass


def _cfg(loss_reduction="token_mean", min_groups=None):
    cfg = _build_test_cfg()
    cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = NUM_GROUPS
    cfg.trainer.fully_async.enabled = True
    cfg.trainer.fully_async.max_staleness_steps = 0
    cfg.trainer.fully_async.num_parallel_generation_workers = NUM_GROUPS
    cfg.trainer.fully_async.early_backward_min_groups = min_groups
    cfg.trainer.algorithm.policy_loss_type = "rollout_is"
    cfg.trainer.algorithm.advantage_estimator = "grpo"
    cfg.trainer.algorithm.advantage_batch_normalize = False
    cfg.trainer.algorithm.loss_reduction = loss_reduction
    cfg.trainer.algorithm.max_seq_len = 64
    cfg.trainer.algorithm.zero_variance_filter = True
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.algorithm.check_logprobs_mismatch = False
    cfg.trainer.critic.model.path = None
    cfg.generator.batched = False
    cfg.generator.n_samples_per_prompt = SAMPLES
    return cfg


def _trainer(cfg, trainer_cls=FullyAsyncRayPPOTrainer):
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2
    tokenizer.decode.return_value = ""
    trainer = trainer_cls(
        cfg=cfg,
        tracker=MagicMock(),
        tokenizer=tokenizer,
        train_dataset=DummyDataset(size=NUM_GROUPS),
        eval_dataset=DummyDataset(size=2),
        inference_engine_client=None,
        generator=MagicMock(),
    )
    trainer.dispatch = ToyDispatch()
    trainer.global_step = 1
    trainer.trajectory_logger = None
    return trainer


def _groups():
    """Responses of different lengths, so every denominator differs from the provisional one. Both samples of group 2
    have the same reward, so the zero-variance filter masks that group."""
    groups = []
    for i, rewards in enumerate([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0]]):
        responses = [[3 + i + j + k for k in range(2 + 3 * i + j)] for j in range(SAMPLES)]
        output = {
            "prompt_token_ids": [[5, 6 + i]] * SAMPLES,
            "response_ids": responses,
            "rewards": rewards,
            "loss_masks": [[1] * len(response) for response in responses],
            "stop_reasons": ["stop"] * SAMPLES,
            "rollout_logprobs": [[-1.0] * len(response) for response in responses],
            "rollout_metrics": {},
        }
        groups.append(GeneratedOutputGroup(generator_output=output, uid=f"uid-{i}", global_step_when_scheduled=1))
    return groups


async def _run_step(trainer, waves):
    """One training step. ``waves`` lists how many groups finish before each backward."""
    buffer, failure = asyncio.Queue(), BackgroundFailure()
    groups = iter(_groups())
    waves = [[next(groups) for _ in range(count)] for count in waves]
    if trainer.early_backward_min_groups is None:
        batch = [group for wave in waves for group in wave]
        training_input = trainer.convert_generation_group_mini_batch_to_training_input(batch)
        return await trainer._run_training(training_input)

    def finish_wave():
        for group in waves.pop(0) if waves else []:
            buffer.put_nowait(group)

    backward = trainer._backward_on_groups

    def backward_then_finish_next_wave(new_groups):
        result = backward(new_groups)
        finish_wave()
        return result

    trainer._backward_on_groups = backward_then_finish_next_wave
    finish_wave()
    batch, round_metrics = await trainer._collect_mini_batch_with_early_backward(buffer, failure)
    assert trainer.dispatch.applied_grad is None
    training_input = trainer.convert_generation_group_mini_batch_to_training_input(batch)
    return await trainer._step_after_early_backward(training_input, round_metrics)


@pytest.mark.parametrize("loss_reduction", ["token_mean", "sequence_mean", "seq_mean_token_sum_norm", "prompt_mean"])
@pytest.mark.parametrize("waves", [[1, 1, 1, 1], [1, 3], [2, 1, 1], [4]])
def test_accumulated_gradient_equals_the_full_batch_gradient(loss_reduction, waves):
    full, early = _trainer(_cfg(loss_reduction)), _trainer(_cfg(loss_reduction, min_groups=1))
    full_status = asyncio.run(_run_step(full, waves))
    early_status = asyncio.run(_run_step(early, waves))

    assert len(full.dispatch.passes) == 1 and len(early.dispatch.passes) == len(waves)
    # The advantages are float32, and the gradient of a token that no response has cancels to about 0.
    largest = full.dispatch.applied_grad.abs().max().item()
    assert largest > 0
    torch.testing.assert_close(early.dispatch.applied_grad, full.dispatch.applied_grad, rtol=0, atol=1e-6 * largest)
    for key in ("policy_loss", "grad_norm"):
        assert early_status[key] == pytest.approx(full_status[key], rel=1e-5)

    # The step's metrics describe the full mini-batch, not the last round.
    assert early.all_metrics["async/early_backward_rounds"] == len(waves)
    assert early.all_metrics["async/early_backward_groups_in_last_round"] == waves[-1]
    for key, value in full.all_metrics.items():
        assert key in early.all_metrics, key
        if not key.startswith(("timing", "async/gen_buffer")) and key != "policy/num_microbatches":
            assert early.all_metrics[key] == pytest.approx(value, rel=1e-5, nan_ok=True), key


def test_a_round_waits_for_min_groups_but_not_beyond_the_mini_batch():
    trainer = _trainer(_cfg(min_groups=3))
    asyncio.run(_run_step(trainer, [3, 1]))
    # 3 groups first, then the single remaining group. A group has 2 rows.
    assert trainer.dispatch.passes == [6, 2]


def test_training_loop_runs_backward_before_the_mini_batch_is_complete(monkeypatch):
    """`train()` calls the hooks once per step, and the last group of the step finishes after the first backward."""
    events = []

    class _Recorded(FullyAsyncRayPPOTrainer):
        async def _before_training_step(self):
            events.append("before")

        async def _sync_weights_after_training_step(self):
            events.append("sync")

    trainer = _trainer(_cfg(min_groups=1), _Recorded)
    trainer.dispatch = MagicMock(wraps=trainer.dispatch)
    trainer.dispatch.save_weights_for_sampler = AsyncMock()
    trainer.dispatch.get_timing_metrics = MagicMock(return_value={})
    monkeypatch.setattr(trainer, "init_weight_sync_state", lambda: None)
    monkeypatch.setattr(trainer, "eval", AsyncMock(return_value={}))
    monkeypatch.setattr(trainer, "save_checkpoints", MagicMock())
    monkeypatch.setattr(trainer._staleness_manager, "validate_state_at_epoch_end", AsyncMock(return_value=None))
    groups, first_backward = iter(_groups()), asyncio.Event()

    async def _generate(buffer, _failure):
        group = next(groups)
        if group.uid == f"uid-{NUM_GROUPS - 1}":
            await first_backward.wait()
        await buffer.put(group)

    backward, optim_step = trainer._backward_on_groups, trainer.dispatch.optim_step

    async def _run():
        loop = asyncio.get_running_loop()

        def _backward(new_groups):
            result = backward(new_groups)
            events.append("backward")
            loop.call_soon_threadsafe(first_backward.set)
            return result

        monkeypatch.setattr(trainer, "_backward_on_groups", _backward)
        monkeypatch.setattr(trainer, "_run_generate_for_a_group_loop", _generate)
        trainer.dispatch.optim_step = lambda *a, **k: (events.append("optim_step"), optim_step(*a, **k))[1]
        await asyncio.wait_for(trainer.train(), timeout=60)

    asyncio.run(_run())
    backwards = events.count("backward")
    assert backwards >= 2
    assert events == ["before"] + ["backward"] * backwards + ["optim_step", "sync"]
    payload = next(c.args[0] for c in trainer.tracker.log.call_args_list if "policy/policy_loss" in c.args[0])
    assert payload["async/early_backward_rounds"] == backwards
    assert "timing/early_backward" in payload


def test_failed_backward_restores_the_step_metrics():
    trainer = _trainer(_cfg(min_groups=1))
    trainer.all_metrics = {"kept": 1}
    trainer.dispatch.forward_backward_from_staged = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        trainer._backward_on_groups(_groups()[:1])
    assert trainer.all_metrics == {"kept": 1}


def test_logprob_check_metrics_equal_those_over_all_tokens():
    def metrics(diff):
        prefix = "policy/rollout_train_logprobs"
        return {
            f"{prefix}_abs_diff_max": diff.max().item(),
            f"{prefix}_abs_diff_min": diff.min().item(),
            f"{prefix}_abs_diff_mean": diff.mean().item(),
            f"{prefix}_abs_diff_std": diff.std().item(),
            f"{prefix}_bit_mismatches": int((diff > 0).sum()),
            f"{prefix}_num_tokens": diff.numel(),
        }

    diff = torch.tensor([0.0, 0.5, 0.25, 0.0, 1.0, 0.125, 2.0], dtype=torch.float64)
    merged = merge_logprob_check_metrics([metrics(diff[:4]), {}, metrics(diff[4:6]), metrics(diff[6:])])
    assert merged == pytest.approx(metrics(diff))
    assert merge_logprob_check_metrics([{}, {}]) == {}


def test_backward_metrics_are_reduced_by_kind():
    merged = merge_backward_metrics(
        [
            {
                "policy_loss": 1.0,
                "policy_entropy": 2.0,
                "a_max": 1.0,
                "a_min": 1.0,
                "clip": 0.0,
                "num_microbatches": 1.0,
            },
            {
                "policy_loss": 2.0,
                "policy_entropy": 1.0,
                "a_max": 3.0,
                "a_min": 0.0,
                "clip": 1.0,
                "num_microbatches": 3.0,
            },
        ],
        loss_scale=2.0,
        token_scale=10.0,
    )
    assert merged == {
        "policy_loss": 6.0,
        "policy_entropy": 30.0,
        "a_max": 3.0,
        "a_min": 0.0,
        "clip": 0.75,
        "num_microbatches": 4.0,
    }


@pytest.mark.parametrize(
    "path, value, match",
    [
        ("trainer.fully_async.early_backward_min_groups", 0, "between 1 and"),
        ("trainer.fully_async.early_backward_min_groups", NUM_GROUPS + 1, "between 1 and"),
        ("trainer.fully_async.sample_full_batch", True, "sample_full_batch"),
        ("trainer.placement.colocate_all", True, "colocate_all"),
        ("trainer.update_epochs_per_batch", 2, "update_epochs_per_batch"),
        ("trainer.algorithm.advantage_batch_normalize", True, "advantage_batch_normalize"),
        ("trainer.algorithm.advantage_estimator", "reinforce++", "advantage_estimator"),
        ("trainer.algorithm.loss_reduction", "token_mean_legacy", "loss_reduction"),
        ("trainer.algorithm.use_entropy_loss", True, "use_entropy_loss"),
        ("trainer.mtp.enabled", True, "mtp"),
    ],
)
def test_settings_that_need_the_full_mini_batch_are_rejected(path, value, match):
    cfg = _cfg(min_groups=1)
    cfg.trainer.placement.colocate_all = False
    validate_early_backward_cfg(cfg)
    *parents, leaf = path.split(".")
    node = cfg
    for name in parents:
        node = getattr(node, name)
    setattr(node, leaf, value)
    with pytest.raises(ValueError, match=match.replace("+", r"\+")):
        validate_early_backward_cfg(cfg)
