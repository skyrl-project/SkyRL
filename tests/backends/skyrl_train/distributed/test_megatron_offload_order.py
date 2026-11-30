"""CPU tests for ``MegatronStrategy.offload_to_cpu`` ordering."""

from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.megatron
pytest.importorskip("megatron.core")

from skyrl.backends.skyrl_train.distributed.megatron import (  # noqa: E402
    megatron_strategy as strategy,
)


def test_offload_to_cpu_frees_grads_and_optimizer_before_model(monkeypatch):
    events = []

    monkeypatch.setattr(strategy, "offload_megatron_grads_to_cpu", lambda model: events.append("grads"))
    monkeypatch.setattr(strategy, "offload_megatron_optimizer", lambda opt: events.append("optimizer"))
    monkeypatch.setattr(
        strategy,
        "offload_megatron_model_to_cpu",
        lambda model, is_lora=False: events.append(("model", is_lora)),
    )
    monkeypatch.setattr(strategy.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(strategy.torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(strategy.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    owner = strategy.MegatronStrategy.__new__(strategy.MegatronStrategy)
    owner.is_lora = False

    owner.offload_to_cpu(model=object(), optimizer=object(), offload_optimizer=True, offload_model=True)

    assert events == [
        "grads",
        "optimizer",
        "gc",
        "sync",
        "empty_cache",
        ("model", False),
        "gc",
        "sync",
        "empty_cache",
    ]


def test_offload_to_cpu_skips_intermediate_flush_when_model_not_offloaded(monkeypatch):
    events = []
    offload_model = Mock()

    monkeypatch.setattr(strategy, "offload_megatron_grads_to_cpu", lambda model: events.append("grads"))
    monkeypatch.setattr(strategy, "offload_megatron_optimizer", lambda opt: events.append("optimizer"))
    monkeypatch.setattr(strategy, "offload_megatron_model_to_cpu", offload_model)
    monkeypatch.setattr(strategy.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(strategy.torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(strategy.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    owner = strategy.MegatronStrategy.__new__(strategy.MegatronStrategy)
    owner.is_lora = False

    owner.offload_to_cpu(model=object(), optimizer=None, offload_optimizer=True, offload_model=False)

    assert events == ["grads", "gc", "sync", "empty_cache"]
    offload_model.assert_not_called()
