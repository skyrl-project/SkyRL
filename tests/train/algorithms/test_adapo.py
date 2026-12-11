"""
Tests for the ADAPO adaptive clipping controller and its trainer integration.

uv run --isolated --extra dev -- pytest tests/train/algorithms/test_adapo.py
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    ADAPOController,
    PolicyLossRegistry,
    ppo_policy_loss,
)
from skyrl.train.config import ADAPOConfig
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils.utils import validate_cfg
from tests.train.util import example_dummy_config


def test_adapo_first_update_sets_target_entropy():
    controller = ADAPOController(ADAPOConfig(enabled=True))
    controller.update(1.5)
    assert controller.target_entropy == 1.5
    assert controller.eps_clip_high == pytest.approx(0.28)


def test_adapo_increases_when_entropy_below_target():
    controller = ADAPOController(ADAPOConfig(enabled=True, target_entropy=1.0))
    controller.update(0.5)
    assert controller.eps_clip_high == pytest.approx(0.28 * 1.05)
    for _ in range(20):
        controller.update(0.5)
    assert controller.eps_clip_high == pytest.approx(0.32)


def test_adapo_decreases_when_entropy_above_target():
    controller = ADAPOController(ADAPOConfig(enabled=True, target_entropy=1.0))
    controller.update(2.0)
    assert controller.eps_clip_high == pytest.approx(0.28 * 0.95)
    for _ in range(20):
        controller.update(2.0)
    assert controller.eps_clip_high == pytest.approx(0.2)


def test_adapo_unchanged_at_target():
    controller = ADAPOController(ADAPOConfig(enabled=True, target_entropy=1.0))
    controller.update(1.0)
    assert controller.eps_clip_high == pytest.approx(0.28)


def test_adapo_update_stores_tensor_entropy_as_float():
    controller = ADAPOController(ADAPOConfig(enabled=True))
    controller.update(torch.tensor(1.5))
    assert type(controller.target_entropy) is float
    assert controller.target_entropy == 1.5


@pytest.mark.parametrize("bad_entropy", [float("nan"), float("inf")])
def test_adapo_skips_non_finite_entropy(bad_entropy):
    controller = ADAPOController(ADAPOConfig(enabled=True))
    controller.update(bad_entropy)
    assert controller.target_entropy is None

    controller.update(1.0)
    controller.update(bad_entropy)
    assert controller.target_entropy == 1.0
    assert controller.eps_clip_high == pytest.approx(0.28)


def test_adapo_state_dict_round_trip():
    controller = ADAPOController(ADAPOConfig(enabled=True))
    controller.update(1.0)
    controller.update(0.5)

    restored = ADAPOController(ADAPOConfig(enabled=True))
    restored.load_state_dict(controller.state_dict())
    assert restored.eps_clip_high == controller.eps_clip_high
    assert restored.target_entropy == controller.target_entropy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eps_clip_high_min": 0.0},
        {"eps_clip_high_init": 0.1},
        {"eps_clip_high_init": 0.4},
        {"eps_clip_high_min": 0.3, "eps_clip_high_max": 0.25},
        {"increase_factor": 1.0},
        {"decrease_factor": 1.0},
        {"decrease_factor": 0.0},
    ],
)
def test_adapo_config_validation(kwargs):
    with pytest.raises(ValueError):
        ADAPOConfig(enabled=True, **kwargs)


def _validatable_config():
    """`example_dummy_config` leaves batch sizes and the model path unset for full validation."""
    cfg = example_dummy_config()
    cfg.trainer.policy_mini_batch_size = cfg.trainer.train_batch_size
    cfg.trainer.micro_forward_batch_size_per_gpu = cfg.trainer.micro_train_batch_size_per_gpu
    cfg.trainer.policy.model.path = "Qwen/Qwen2.5-0.5B-Instruct"
    return cfg


def test_adapo_rejects_losses_without_eps_clip_high():
    cfg = _validatable_config()
    cfg.trainer.algorithm.adapo.enabled = True
    cfg.trainer.algorithm.policy_loss_type = "cispo"
    with pytest.raises(ValueError, match="adapo"):
        validate_cfg(cfg)


def test_adapo_accepts_losses_with_eps_clip_high():
    cfg = _validatable_config()
    cfg.trainer.algorithm.adapo.enabled = True
    cfg.trainer.algorithm.policy_loss_type = "dual_clip"
    validate_cfg(cfg)


def test_adapo_allows_custom_policy_losses():
    PolicyLossRegistry.register("adapo_test_custom_loss", ppo_policy_loss)
    try:
        cfg = _validatable_config()
        cfg.trainer.algorithm.adapo.enabled = True
        cfg.trainer.algorithm.policy_loss_type = "adapo_test_custom_loss"
        validate_cfg(cfg)
    finally:
        PolicyLossRegistry.unregister("adapo_test_custom_loss")


def _make_trainer(cfg) -> RayPPOTrainer:
    return RayPPOTrainer(
        cfg=cfg,
        tracker=None,
        tokenizer=None,
        train_dataset=None,
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
    )


def _adapo_trainer(ckpt_path: str = None, resume_mode: str = "none") -> RayPPOTrainer:
    cfg = example_dummy_config()
    if ckpt_path is not None:
        cfg.trainer.ckpt_path = ckpt_path
    cfg.trainer.resume_mode = resume_mode
    cfg.trainer.algorithm.adapo.enabled = True
    cfg.trainer.algorithm.adapo.target_entropy = 1.0
    cfg.trainer.update_epochs_per_batch = 1
    return _make_trainer(cfg)


def _training_batch() -> TrainingInputBatch:
    data = TrainingInputBatch(
        {
            "sequences": torch.ones(4, 5, dtype=torch.long),
            "attention_mask": torch.ones(4, 5),
            "advantages": torch.randn(4, 3),
            "loss_mask": torch.ones(4, 3),
            "response_mask": torch.ones(4, 3),
        }
    )
    data.metadata = {"policy_mini_batch_boundaries": [(0, 4)], "global_step": 0}
    return data


def test_trainer_sends_adapo_eps_clip_high_and_updates_it():
    trainer = _adapo_trainer()
    trainer.dispatch = MagicMock()
    trainer.dispatch.stage_data.return_value = [["chunk_ref"]]
    trainer.dispatch.forward_backward_from_staged.return_value = SimpleNamespace(
        metrics={"policy_loss": 0.1, "policy_entropy": 0.5}
    )
    trainer.dispatch.optim_step.return_value = None

    with patch.object(trainer, "_normalize_advantages", side_effect=lambda data, *args: data):
        trainer.train_critic_and_policy(_training_batch())

    _, kwargs = trainer.dispatch.forward_backward_from_staged.call_args
    assert kwargs["loss_fn_config"] == {"eps_clip_high": pytest.approx(0.28)}
    assert trainer.all_metrics["policy/adapo_eps_clip_high"] == pytest.approx(0.28)
    # Entropy 0.5 is below the target of 1.0, so the next step uses a larger clip bound.
    assert trainer.adapo_controller.eps_clip_high == pytest.approx(0.28 * 1.05)


def test_trainer_skips_adapo_update_without_entropy_metric():
    trainer = _adapo_trainer()
    trainer.dispatch = MagicMock()
    trainer.dispatch.stage_data.return_value = [["chunk_ref"]]
    trainer.dispatch.forward_backward_from_staged.return_value = SimpleNamespace(metrics={"policy_loss": 0.1})
    trainer.dispatch.optim_step.return_value = None

    with patch.object(trainer, "_normalize_advantages", side_effect=lambda data, *args: data):
        trainer.train_critic_and_policy(_training_batch())

    assert trainer.adapo_controller.eps_clip_high == pytest.approx(0.28)
    assert trainer.all_metrics["policy/adapo_target_entropy"] == 1.0


def test_trainer_checkpoint_round_trips_adapo_state(tmp_path):
    trainer = _adapo_trainer(ckpt_path=str(tmp_path))
    trainer.dispatch = MagicMock()
    trainer.train_dataloader = MagicMock()
    trainer.train_dataloader.state_dict.return_value = {}
    trainer.global_step = 5
    trainer.adapo_controller.load_state_dict({"eps_clip_high": 0.31, "target_entropy": 0.7})

    with patch.object(trainer, "_cleanup_old_checkpoints"):
        trainer.save_checkpoints()

    resumed = _adapo_trainer(ckpt_path=str(tmp_path), resume_mode="latest")
    resumed.dispatch = MagicMock()
    resumed.train_dataloader = MagicMock()
    with patch("skyrl.train.trainer.validate_consistency_for_latest_checkpoint"):
        resumed.load_checkpoints()

    assert resumed.adapo_controller.state_dict() == {"eps_clip_high": 0.31, "target_entropy": 0.7}
