"""CPU tests: a Megatron checkpoint load without optimizer state refreshes the optimizer's main
params from the loaded weights.

Run with:
uv run --isolated --extra dev --extra megatron -- pytest tests/backends/skyrl_train/workers/megatron/test_weights_only_load.py
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("megatron.core", reason="requires the megatron extra")

from skyrl.backends.skyrl_train.distributed.megatron.megatron_strategy import (  # noqa: E402
    MegatronStrategy,
)
from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import (  # noqa: E402
    MegatronPolicyWorkerBase,
)

pytestmark = pytest.mark.megatron


def _policy_worker() -> MegatronPolicyWorkerBase:
    worker = MegatronPolicyWorkerBase.__new__(MegatronPolicyWorkerBase)
    worker.cfg = SimpleNamespace(policy=SimpleNamespace(megatron_config=SimpleNamespace(expert_nvfp4=False)))
    worker.model = MagicMock()
    worker.optimizer = MagicMock()
    worker.scheduler = MagicMock()
    worker.strategy = MagicMock()
    worker.strategy.load_checkpoint.return_value = ("/checkpoint", {})
    return worker


@pytest.mark.parametrize("load_optimizer_states", [False, True])
def test_load_refreshes_main_params_only_when_optimizer_state_is_skipped(load_optimizer_states):
    worker = _policy_worker()

    worker.load_checkpoint(
        "/checkpoint",
        load_optimizer_states=load_optimizer_states,
        load_lr_scheduler_states=load_optimizer_states,
    )

    if load_optimizer_states:
        worker.strategy.reload_main_params_from_model.assert_not_called()
    else:
        worker.strategy.reload_main_params_from_model.assert_called_once_with(worker.optimizer)


def test_weights_only_load_without_optimizer_is_a_no_op():
    """A worker built with ``inference_only_init=True`` has no optimizer to refresh."""
    worker = _policy_worker()
    worker.optimizer = None

    worker.load_checkpoint("/checkpoint", load_optimizer_states=False, load_lr_scheduler_states=False)

    worker.strategy.reload_main_params_from_model.assert_not_called()


def test_reload_main_params_skips_stub_sub_optimizers():
    """Stub sub-optimizers own no params, and megatron-core cannot reload them."""
    real = SimpleNamespace(is_stub_optimizer=False)
    stub = SimpleNamespace(is_stub_optimizer=True)
    seen = []
    chained = SimpleNamespace(
        chained_optimizers=[real, stub],
        reload_model_params=lambda: seen.append(list(chained.chained_optimizers)),
    )

    MegatronStrategy.reload_main_params_from_model(MagicMock(), chained)

    assert seen == [[real]]
    assert chained.chained_optimizers == [real, stub]
