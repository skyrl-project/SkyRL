"""CPU tests for the Megatron backend's LR schedulers (``optimizer_config.scheduler``).

``get_megatron_optimizer_param_scheduler`` maps the transformers-style scheduler names (``constant_with_warmup``,
``cosine``) to Megatron-Core's ``OptimizerParamScheduler`` decay styles; the schedules should match ``transformers``'.
"""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("megatron.core")

from skyrl.backends.skyrl_train.distributed.megatron.optimizer import (  # noqa: E402
    get_megatron_optimizer_param_scheduler,
)
from skyrl.train.config import OptimizerConfig  # noqa: E402

pytestmark = pytest.mark.megatron

LR = 1e-5
WARMUP = 10
TOTAL = 110


def _lrs(scheduler: str, num_warmup_steps: int = WARMUP, num_training_steps=TOTAL, steps: int = TOTAL):
    optimizer = SimpleNamespace(param_groups=[{"params": []}])
    config = OptimizerConfig(lr=LR, num_warmup_steps=num_warmup_steps, scheduler=scheduler)
    sched = get_megatron_optimizer_param_scheduler(optimizer, config, num_training_steps=num_training_steps)
    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(steps):
        sched.step(1)
        lrs.append(optimizer.param_groups[0]["lr"])
    return lrs


@pytest.mark.parametrize("scheduler", ["constant", "linear", "inverse_sqrt", "polynomial"])
def test_unsupported_scheduler_is_rejected(scheduler):
    with pytest.raises(ValueError, match="not supported by the Megatron backend"):
        _lrs(scheduler)


def test_constant_with_warmup():
    lrs = _lrs("constant_with_warmup")
    assert lrs[0] == 0.0
    assert lrs[WARMUP // 2] == pytest.approx(LR / 2)
    assert all(lr == pytest.approx(LR) for lr in lrs[WARMUP:])


def test_cosine_matches_transformers_half_cycle():
    lrs = _lrs("cosine")
    for step in range(WARMUP, TOTAL + 1):
        progress = (step - WARMUP) / (TOTAL - WARMUP)
        assert lrs[step] == pytest.approx(LR * 0.5 * (1 + math.cos(math.pi * progress)), abs=1e-12)


def test_warmup_must_be_shorter_than_training():
    with pytest.raises(ValueError, match="must be less than"):
        _lrs("cosine", num_warmup_steps=TOTAL)


def test_unknown_training_steps():
    # The constant schedule does not need the run's length; cosine does.
    assert _lrs("constant_with_warmup", num_training_steps=None, steps=WARMUP)[-1] == pytest.approx(LR)
    with pytest.raises(ValueError, match="number of training steps is unknown"):
        _lrs("cosine", num_training_steps=None)
