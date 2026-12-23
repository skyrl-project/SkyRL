"""Backward passes on finished prompts (`trainer.early_backward_min_microbatches`) give the full batch's gradient."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from skyrl.backends.skyrl_train.training_batch import pad_training_input_batch
from skyrl.train.early_backward import (
    filled_microbatches,
    merge_backward_metrics,
    merge_logprob_check_metrics,
    validate_early_backward_cfg,
)
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.generators.utils import concatenate_generator_outputs
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils.trainer_utils import trained_row_indices
from skyrl.train.utils.utils import _validate_skip_masked_responses
from tests.train.test_rl_callbacks import DummyDataset, _build_test_cfg

NUM_PROMPTS = 4
SAMPLES = 2
ANY_PROMPT = 0.01  # A value of `early_backward_min_microbatches` that any finished prompt reaches.


class ToyDispatch:
    """A policy with one logit per token id. Accumulates gradients as the workers do; no weights change."""

    def __init__(self):
        self.logits = torch.linspace(-1, 1, 32, dtype=torch.float64).requires_grad_()
        self.passes, self.applied_grad = [], None

    def dp_size(self, model):
        return self.get_lcm_dp_size()

    def get_lcm_dp_size(self):
        return 3  # Not a divisor of the row counts, so batches carry padding rows.

    def stage_data(self, model, data, boundaries):
        # As in the real dispatch, each mini-batch is padded to the data-parallel size.
        batches = [data[start:end] for start, end in boundaries]
        return [pad_training_input_batch(batch, -len(batch) % self.get_lcm_dp_size()) for batch in batches]

    def _logprobs(self, data):
        response_len = data.metadata["response_length"]
        return torch.log_softmax(self.logits, -1)[data["sequences"][:, -response_len:]]

    def forward_from_staged(self, model, data, **_kwargs):
        logprobs = self._logprobs(data).detach().float()
        return SimpleNamespace(loss_fn_outputs=[{"logprobs": row} for row in logprobs])

    def forward_backward_from_staged(self, model, data, loss_normalization):
        assert self.applied_grad is None
        loss = -(data["advantages"] * self._logprobs(data) * data["loss_mask"]).sum()
        loss.backward()
        self.passes.append(data)
        return SimpleNamespace(metrics={"policy_loss": loss.item(), "num_microbatches": 1.0})

    def optim_step(self, model, grad_scale=None):
        self.applied_grad = self.logits.grad * (1.0 if grad_scale is None else grad_scale)
        return self.applied_grad.norm().item()

    def empty_cache(self, *_args):
        pass

    def get_timing_metrics(self):
        return {}

    def finalize_pending_saves(self, *_args, **_kwargs):
        pass


def _cfg(loss_reduction="token_mean", min_microbatches=None, skip=False):
    cfg = _build_test_cfg()
    cfg.trainer.eval_interval = 0
    cfg.trainer.enable_ray_gpu_monitor = False
    cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = NUM_PROMPTS
    cfg.trainer.early_backward_min_microbatches = min_microbatches
    cfg.trainer.skip_masked_responses = skip
    cfg.trainer.micro_train_batch_size_per_gpu = 1
    cfg.trainer.algorithm.policy_loss_type = "rollout_is"
    cfg.trainer.algorithm.advantage_estimator = "grpo"
    cfg.trainer.algorithm.advantage_batch_normalize = False
    cfg.trainer.algorithm.loss_reduction = loss_reduction
    cfg.trainer.algorithm.max_seq_len = 64
    cfg.trainer.algorithm.zero_variance_filter = True
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.algorithm.check_logprobs_mismatch = True
    cfg.trainer.critic.model.path = None
    cfg.generator.n_samples_per_prompt = SAMPLES
    return cfg


def _output(i):
    """The rollouts of prompt ``i``. Responses have different lengths, so every denominator differs from the
    placeholder one. Both samples of prompt 2 have the same reward, so the zero-variance filter masks that prompt. The
    first response of prompt 1 is masked, as a truncated response is."""
    responses = [[3 + i + j + k for k in range(2 + 3 * i + j)] for j in range(SAMPLES)]
    return {
        "prompt_token_ids": [[5, 6 + i]] * SAMPLES,
        "response_ids": responses,
        "rewards": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0]][i],
        "loss_masks": [[int((i, j) != (1, 0))] * len(response) for j, response in enumerate(responses)],
        "stop_reasons": ["stop"] * SAMPLES,
        "rollout_logprobs": [[-1.0] * len(response) for response in responses],
        "rollout_metrics": {},
    }


class WaveGenerator:
    """Finishes the prompts of wave ``k`` only after ``k`` backward passes."""

    def __init__(self, waves):
        self.waves = waves
        self.calls, self.cancelled = [], 0
        self.backwards = 0

    async def generate(self, input_batch, disable_tqdm=False):
        prompts = list(dict.fromkeys(tid.instance_id for tid in input_batch["trajectory_ids"]))
        self.calls.append(len(prompts))
        if len(prompts) == NUM_PROMPTS:
            return concatenate_generator_outputs([_output(i) for i in range(NUM_PROMPTS)])
        [i] = [int(uid) for uid in prompts]
        wave = next(k for k, members in enumerate(self.waves) if i in members)
        try:
            while self.backwards < wave:
                await asyncio.sleep(0.001)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return _output(i)


class PromptDataset(DummyDataset):
    def __getitem__(self, idx):
        return {"prompt": [{"role": "user", "content": "q"}], "env_class": None, "env_extras": {}, "uid": str(idx)}


def _trainer(cfg, waves=(), trainer_cls=RayPPOTrainer):
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2
    tokenizer.decode.return_value = ""
    trainer = trainer_cls(
        cfg=cfg,
        tracker=MagicMock(),
        tokenizer=tokenizer,
        train_dataset=PromptDataset(size=NUM_PROMPTS),
        eval_dataset=DummyDataset(size=2),
        inference_engine_client=None,
        generator=WaveGenerator(waves),
    )
    trainer.dispatch = ToyDispatch()
    trainer.init_weight_sync_state = lambda: None
    trainer.save_checkpoints = MagicMock()
    trainer._remove_tail_data = lambda prompts: sorted(prompts, key=lambda prompt: prompt["uid"])

    trainer.events = events = []
    backward, optim_step = trainer._backward_on_prompts, trainer.dispatch.optim_step

    def _backward(outputs, uids):
        result = backward(outputs, uids)
        events.append([int(uid) for uid in uids])
        trainer.generator.backwards += 1
        return result

    def _optim_step(*args, **kwargs):
        events.append("optim_step")
        return optim_step(*args, **kwargs)

    async def _sync():
        events.append("sync")

    trainer._backward_on_prompts = _backward
    trainer.dispatch.optim_step = _optim_step
    trainer.dispatch.save_weights_for_sampler = _sync
    return trainer


def _train(trainer):
    """Runs the training loop, one step, and returns what it logged."""
    asyncio.run(asyncio.wait_for(trainer.train(), timeout=60))
    return next(c.args[0] for c in trainer.tracker.log.call_args_list if "policy/policy_loss" in c.args[0])


@pytest.mark.parametrize("loss_reduction", ["token_mean", "sequence_mean", "seq_mean_token_sum_norm", "prompt_mean"])
@pytest.mark.parametrize("waves", [[[0], [1], [2], [3]], [[3], [0, 1, 2]], [[1, 2], [3], [0]], [[0, 1, 2, 3]]])
@pytest.mark.parametrize("skip", [False, True])
def test_accumulated_gradient_equals_the_full_batch_gradient(loss_reduction, waves, skip):
    full = _trainer(_cfg(loss_reduction))
    early = _trainer(_cfg(loss_reduction, min_microbatches=ANY_PROMPT, skip=skip), waves)
    full_log, early_log = _train(full), _train(early)

    # One weight update per step, after every rollout. The first sync is the one before training.
    assert full.events == ["sync", "optim_step", "sync"]
    assert early.events == ["sync", *waves, "optim_step", "sync"]
    assert full.generator.calls == [NUM_PROMPTS] and early.generator.calls == [1] * NUM_PROMPTS

    # The advantages are float32, and the gradient of a token that no response has cancels to about 0.
    largest = full.dispatch.applied_grad.abs().max().item()
    assert largest > 0
    torch.testing.assert_close(early.dispatch.applied_grad, full.dispatch.applied_grad, rtol=0, atol=1e-6 * largest)

    # The step's metrics describe the full batch, not the last round.
    assert early_log["trainer/early_backward_rounds"] == len(waves)
    assert early_log["trainer/early_backward_prompts_in_last_round"] == len(waves[-1])
    assert "policy/rollout_train_logprobs_bit_mismatches" in full_log
    for key, value in full_log.items():
        assert key in early_log, key
        if not key.startswith("timing/") and key not in (
            "policy/num_microbatches",
            "trainer/tokens_per_second_per_gpu",
        ):
            assert early_log[key] == pytest.approx(value, rel=1e-5, nan_ok=True), key


@pytest.mark.parametrize("loss_reduction", ["token_mean", "sequence_mean", "seq_mean_token_sum_norm", "prompt_mean"])
def test_skipping_masked_responses_keeps_the_gradient_of_a_normal_step(loss_reduction):
    full, skip = _trainer(_cfg(loss_reduction)), _trainer(_cfg(loss_reduction, skip=True))
    full_log, skip_log = _train(full), _train(skip)

    largest = full.dispatch.applied_grad.abs().max().item()
    assert largest > 0
    torch.testing.assert_close(skip.dispatch.applied_grad, full.dispatch.applied_grad, rtol=0, atol=1e-6 * largest)

    # 5 of the 8 responses are trained. The 6th row pads the batch to the data-parallel size of 3.
    [full_pass], [skip_pass] = full.dispatch.passes, skip.dispatch.passes
    assert len(full_pass) == 9 and len(skip_pass) == 6
    assert skip_pass["real_sample_mask"].tolist() == [True] * 5 + [False]
    assert (skip_pass["loss_mask"][:5] > 0).any(dim=-1).all()
    # The logprobs of the forward pass are still next to their own tokens.
    logprobs = skip.dispatch._logprobs(skip_pass).detach().float()
    torch.testing.assert_close(skip_pass["action_log_probs"], logprobs)

    # Rows: prompts of 2 tokens, responses of 2, 3 | 5, 6 | 8, 9 | 11, 12. Masked: 5, 8 and 9.
    assert skip_log["trainer/masked_response_token_fraction"] == pytest.approx((7 + 10 + 11) / 72)
    for key, value in full_log.items():
        if not key.startswith("timing/") and key != "trainer/tokens_per_second_per_gpu":
            assert skip_log[key] == pytest.approx(value, rel=1e-5, nan_ok=True), key


def test_skipping_masked_responses_with_several_mini_batches():
    applied = []
    for skip in (False, True):
        cfg = _cfg(skip=skip)
        cfg.trainer.policy_mini_batch_size = NUM_PROMPTS // 2
        trainer = _trainer(cfg)

        def _optim_step(model, dispatch=trainer.dispatch):
            applied.append(dispatch.logits.grad.clone())
            dispatch.logits.grad = None
            return 1.0

        trainer.dispatch.optim_step = _optim_step
        log = _train(trainer)
        for data in trainer.dispatch.passes:
            torch.testing.assert_close(data["action_log_probs"], trainer.dispatch._logprobs(data).detach().float())
        assert log["policy/rollout_train_logprobs_num_tokens"] == 2 + 3 + 6 + 11 + 12
    for full, skipped in zip(applied[:2], applied[2:], strict=True):
        torch.testing.assert_close(skipped, full, rtol=0, atol=1e-6 * full.abs().max().item())


def test_a_mini_batch_without_trained_responses_keeps_its_shortest_row():
    loss_mask = torch.tensor([[1, 0], [0, 0], [0, 1], [0, 0], [0, 0]])
    lengths = torch.tensor([9, 9, 5, 9, 7])
    attention_mask = (torch.arange(9) < lengths[:, None]).long()
    rows, boundaries = trained_row_indices(loss_mask, attention_mask, [(0, 3), (3, 5)])
    assert rows.tolist() == [2, 0, 4]
    assert boundaries == [(0, 2), (2, 3)]


def test_a_round_waits_for_enough_microbatches_but_not_beyond_the_batch():
    # A prompt has 2 responses, which fill 2/3 of a micro-batch on each of the 3 ranks.
    trainer = _trainer(_cfg(min_microbatches=1.9), [[0, 1, 3], [2]])
    _train(trainer)
    assert trainer.events == ["sync", [0, 1, 3], [2], "optim_step", "sync"]


def test_filled_microbatches():
    cfg = _cfg().trainer
    output = _output(1)  # A masked response of 7 tokens with its prompt, and a trained one of 8.
    assert filled_microbatches(output, cfg, dp_size=2) == 1.0
    cfg.max_tokens_per_microbatch = 10
    assert filled_microbatches(output, cfg, dp_size=2) == pytest.approx(15 / 10 / 2)
    cfg.skip_masked_responses = True
    assert filled_microbatches(output, cfg, dp_size=2) == pytest.approx(8 / 10 / 2)
    cfg.max_tokens_per_microbatch = 4  # The response is longer than a micro-batch, and still fills only one.
    assert filled_microbatches(output, cfg, dp_size=2) == 0.5


@pytest.mark.parametrize(
    "path, value, match",
    [
        ("trainer.mtp.enabled", True, "mtp"),
        ("trainer.recompute_old_logprobs_per_minibatch", False, "recompute_old_logprobs_per_minibatch"),
    ],
)
def test_settings_that_read_masked_responses_reject_the_skip(path, value, match):
    cfg = _cfg(skip=True)
    _validate_skip_masked_responses(cfg)
    *parents, leaf = path.split(".")
    node = cfg
    for name in parents:
        node = getattr(node, name)
    setattr(node, leaf, value)
    with pytest.raises(ValueError, match=match):
        _validate_skip_masked_responses(cfg)


def test_generate_time_ends_with_the_last_rollout_not_with_the_backward():
    trainer = _trainer(_cfg(min_microbatches=ANY_PROMPT), [[0, 1, 2, 3]])
    generate, backward = trainer.generator.generate, trainer._backward_on_prompts

    async def _generate(input_batch, disable_tqdm=False):
        if input_batch["trajectory_ids"][0].instance_id != "0":
            await asyncio.sleep(0.1)
        return await generate(input_batch)

    def _slow_backward(outputs, uids):
        time.sleep(1.0)
        return backward(outputs, uids)

    trainer.generator.generate, trainer._backward_on_prompts = _generate, _slow_backward
    log = _train(trainer)
    assert log["trainer/early_backward_rounds"] >= 2
    assert 0.1 <= log["timing/generate"] < 0.9


def test_failed_rollout_ends_the_step_and_cancels_the_others():
    trainer = _trainer(_cfg(min_microbatches=1), [[0], [1, 2, 3]])
    generate = trainer.generator.generate

    async def _generate(input_batch, disable_tqdm=False):
        if input_batch["trajectory_ids"][0].instance_id == "0":
            await asyncio.sleep(0.01)
            raise RuntimeError("boom")
        return await generate(input_batch)

    trainer.generator.generate = _generate
    with pytest.raises(RuntimeError, match="boom"):
        _train(trainer)
    assert trainer.generator.cancelled == NUM_PROMPTS - 1
    assert "optim_step" not in trainer.events


def test_failed_backward_restores_the_step_metrics():
    trainer = _trainer(_cfg(min_microbatches=ANY_PROMPT))
    trainer.all_metrics = {"kept": 1}
    trainer.dispatch.forward_backward_from_staged = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        trainer._backward_on_prompts([_output(0)], ["0"])
    assert trainer.all_metrics == {"kept": 1}


def test_trainers_with_their_own_loop_are_rejected():
    class _OwnLoop(RayPPOTrainer):
        async def train(self):
            pass

    with pytest.raises(ValueError, match="_OwnLoop: it has its own `train`"):
        _trainer(_cfg(min_microbatches=ANY_PROMPT), trainer_cls=_OwnLoop)

    cfg = _cfg(min_microbatches=ANY_PROMPT)
    cfg.trainer.fully_async.enabled = True
    with pytest.raises(ValueError, match="option of the synchronous trainer"):
        _trainer(cfg, trainer_cls=FullyAsyncRayPPOTrainer)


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
        ("trainer.early_backward_min_microbatches", 0, "above 0"),
        ("trainer.fully_async.enabled", True, "fully_async"),
        ("trainer.policy_mini_batch_size", NUM_PROMPTS // 2, "policy_mini_batch_size"),
        ("trainer.algorithm.dynamic_sampling.type", "replace", "dynamic_sampling"),
        ("trainer.placement.colocate_all", True, "colocate_all"),
        ("trainer.update_epochs_per_batch", 2, "update_epochs_per_batch"),
        ("trainer.algorithm.advantage_batch_normalize", True, "advantage_batch_normalize"),
        ("trainer.algorithm.advantage_estimator", "reinforce++", "advantage_estimator"),
        ("trainer.algorithm.loss_reduction", "token_mean_legacy", "loss_reduction"),
        ("trainer.algorithm.use_entropy_loss", True, "use_entropy_loss"),
        ("trainer.mtp.enabled", True, "mtp"),
    ],
)
def test_settings_that_need_the_full_batch_are_rejected(path, value, match):
    cfg = _cfg(min_microbatches=ANY_PROMPT)
    cfg.trainer.placement.colocate_all = False
    validate_early_backward_cfg(cfg)
    *parents, leaf = path.split(".")
    node = cfg
    for name in parents:
        node = getattr(node, name)
    setattr(node, leaf, value)
    with pytest.raises(ValueError, match=match.replace("+", r"\+")):
        validate_early_backward_cfg(cfg)
