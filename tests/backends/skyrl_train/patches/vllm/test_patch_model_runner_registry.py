"""CPU tests for the process-local ``GPUModelRunner`` registry.

The registry wraps Model Runner V2 (``vllm.v1.worker.gpu.model_runner``), vLLM's only GPU
runner. Without it ``current_model_runner()`` stays None, which silently skips the post-sync
FP8 KV scale normalization (NaN generations under ``kv_cache_dtype=fp8_*``). A fake runner
module stands in for vLLM so no install or GPU is needed.
"""

import sys
import types

import pytest

from skyrl.backends.skyrl_train.patches.vllm import (
    patch_model_runner_registry as registry,
)


class _FakeRunner:
    def load_model(self, *args, **kwargs):
        return "loaded"


@pytest.fixture
def fake_runner(monkeypatch):
    """Install a fake V2 runner module and reset the registry's state."""
    runner_cls = type("GPUModelRunner", (_FakeRunner,), {})
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.model_runner", types.SimpleNamespace(GPUModelRunner=runner_cls)
    )
    monkeypatch.setattr(registry, "_PATCHED", False)
    monkeypatch.setattr(registry, "_CURRENT_MODEL_RUNNER", None)
    return runner_cls


def test_records_runner_after_load(fake_runner):
    registry.apply_model_runner_registry_patch()
    runner = fake_runner()
    assert registry.current_model_runner() is None
    assert runner.load_model() == "loaded"
    assert registry.current_model_runner() is runner


def test_apply_is_idempotent(fake_runner):
    registry.apply_model_runner_registry_patch()
    wrapped = fake_runner.load_model
    registry.apply_model_runner_registry_patch()
    assert fake_runner.load_model is wrapped


@pytest.mark.vllm
def test_installed_vllm_runner_has_load_model():
    # Pins the wrapped target to the installed vLLM: an upstream rename must
    # fail here rather than silently leave current_model_runner() at None.
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    assert callable(GPUModelRunner.load_model)
