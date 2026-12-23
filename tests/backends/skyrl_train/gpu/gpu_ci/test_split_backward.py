"""
One optimizer step from several ``forward_backward`` calls, with the loss denominator corrected by ``grad_scale``.

Run with:
uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/test_split_backward.py -m "not megatron"
uv run --isolated --extra dev --extra megatron pytest tests/backends/skyrl_train/gpu/gpu_ci/test_split_backward.py -m megatron
"""

import pytest
import ray
import torch

from skyrl.train.config import SkyRLTrainConfig
from tests.backends.skyrl_train.gpu.utils import (
    init_worker_with_type,
    make_dummy_training_batch,
)

PLACEHOLDER_OVER_ACTUAL = 4.0


@pytest.mark.parametrize("strategy", ["fsdp", pytest.param("megatron", marks=pytest.mark.megatron)])
def test_split_backward_has_the_full_batch_gradient_norm(ray_init_fixture, strategy):
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = strategy
    cfg.trainer.logger = "console"
    cfg.trainer.policy.model.path = "Qwen/Qwen3-0.6B"
    cfg.trainer.policy.optimizer_config.lr = 0.0  # Both steps start from the same weights.
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.micro_train_batch_size_per_gpu = 1
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.placement.policy_num_gpus_per_node = 2
    cfg.trainer.policy.megatron_config.tensor_model_parallel_size = 1
    group = init_worker_with_type("policy", shared_pg=None, colocate_all=False, num_gpus_per_node=2, cfg=cfg)
    half = 2 * group.actor_infos[0].rank.dp_size

    def forward_backward(data):
        ray.get(group.async_run_ray_method("mesh", "forward_backward", data=data))

    def optim_step(**kwargs):
        return ray.get(group.async_run_ray_method("pass_through", "optim_step", **kwargs))[0]

    batch = make_dummy_training_batch(batch_size=2 * half)
    forward_backward(batch)
    full = optim_step()
    assert full > 0

    batch["advantages"] = batch["advantages"] / PLACEHOLDER_OVER_ACTUAL
    forward_backward(batch[:half])
    # A forward pass between two backward passes, as with `check_logprobs_mismatch=true`, keeps the gradient.
    ray.get(group.async_run_ray_method("mesh", "forward", data=batch[half:]))
    forward_backward(batch[half:])
    assert optim_step(grad_scale=PLACEHOLDER_OVER_ACTUAL) == pytest.approx(full, rel=0.02)

    # The step cleared the gradient.
    batch["advantages"] = batch["advantages"] * PLACEHOLDER_OVER_ACTUAL
    forward_backward(batch)
    assert optim_step() == pytest.approx(full, rel=0.02)

    # Rows without a loss token add nothing, so a step without them has the same gradient (`skip_masked_responses`).
    masked = batch.select_rows(torch.arange(len(batch)))
    masked["loss_mask"][1::2] = 0
    forward_backward(masked)
    with_masked_rows = optim_step()
    assert 0 < with_masked_rows != full
    forward_backward(masked.select_rows(torch.arange(0, len(batch), 2)))
    assert optim_step() == pytest.approx(with_masked_rows, rel=0.02)
