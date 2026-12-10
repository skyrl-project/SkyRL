import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

skyrl_train_backend = pytest.importorskip("skyrl.backends.skyrl_train_backend")

from skyrl.backends.skyrl_train_backend import (  # noqa: E402
    MegatronBackendOverrides,
    SkyRLTrainBackend,
    _build_skyrl_train_config,
)
from skyrl.tinker import types  # noqa: E402
from skyrl.utils.storage import download_and_unpack  # noqa: E402


def test_trainer_runtime_rejects_sampling():
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="trainer")
    backend._inference_engines_initialized = False

    with pytest.raises(RuntimeError, match="trainer-only"):
        backend._ensure_inference_engines()


@pytest.mark.parametrize("runtime_role", ["trainer", "inference"])
def test_single_role_does_not_create_colocated_gpu_pool(runtime_role):
    config = _build_skyrl_train_config("Qwen/Qwen3-0.6B", MegatronBackendOverrides(runtime_role=runtime_role))

    assert config.trainer.placement.colocate_all is False


def test_build_config_rejects_mtp():
    overrides = MegatronBackendOverrides(**{"trainer.mtp.enabled": True})
    with pytest.raises(ValueError, match="trainer.mtp.enabled=true is not supported on the Tinker backend yet"):
        _build_skyrl_train_config("Qwen/Qwen3-0.6B", overrides)


def test_inference_runtime_starts_without_trainer_dispatch():
    backend = object.__new__(SkyRLTrainBackend)
    backend.base_model = "Qwen/Qwen3-0.6B"
    backend.config = MegatronBackendOverrides(runtime_role="inference")
    backend._cfg = None
    backend._inference_engines_initialized = False
    backend._dispatch = None
    backend._create_new_inference_client = Mock()
    backend.init_weight_sync_state = Mock()
    backend._renderer = None
    backend._render_server = None

    cfg = Mock()
    with (
        patch("skyrl.backends.skyrl_train_backend._build_skyrl_train_config", return_value=cfg),
        patch("skyrl.backends.skyrl_train_backend.ray.is_initialized", return_value=True),
    ):
        backend._ensure_inference_engines()

    assert backend._inference_engines_initialized
    assert backend._cfg is cfg
    backend.init_weight_sync_state.assert_not_called()


def test_inference_runtime_rejects_training():
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="inference")

    with pytest.raises(RuntimeError, match="inference-only"):
        backend.forward(SimpleNamespace(all_model_inputs=[]))


def test_combined_runtime_requires_a_model_before_sampling():
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="combined")
    backend._inference_engines_initialized = False
    backend._cfg = None

    with pytest.raises(RuntimeError, match="Create a model"):
        backend._ensure_inference_engines()


def test_inference_runtime_rejects_training_models():
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="inference")
    backend._model_ids_to_role = {}

    with pytest.raises(ValueError, match="Training models"):
        backend.create_model("adapter-a", types.LoraConfig(rank=8, alpha=16, seed=0))

    with pytest.raises(ValueError, match="Training models"):
        backend.create_model("critic-a", types.LoraConfig(rank=0, alpha=16, seed=0), model_role="critic")


def test_inference_runtime_unload_preserves_other_model_aliases():
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="inference")
    backend._model_ids_to_role = {"model-a": "policy", "model-b": "policy"}
    backend._model_metadata = {"model-a": Mock(), "model-b": Mock()}
    backend._adam_params_checked = set()
    inference_client = object()
    backend._inference_engine_client = inference_client

    with patch("skyrl.backends.skyrl_train_backend.ray.shutdown") as shutdown:
        backend.delete_model("model-a")

    shutdown.assert_not_called()
    assert backend._model_ids_to_role == {"model-b": "policy"}
    assert set(backend._model_metadata) == {"model-b"}
    assert backend._inference_engine_client is inference_client


@pytest.mark.parametrize("operation", ["save_checkpoint", "load_checkpoint", "save_sampler_checkpoint"])
def test_inference_runtime_rejects_weight_operations(operation):
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="inference")
    backend._model_ids_to_role = {"model-a": "policy"}

    with pytest.raises(RuntimeError, match="weight synchronization"):
        if operation == "save_checkpoint":
            backend.save_checkpoint("/checkpoints/model.tar", "model-a")
        elif operation == "load_checkpoint":
            backend.load_checkpoint("/checkpoints/model.tar", "model-a", load_optimizer=False)
        else:
            backend.save_sampler_checkpoint("/checkpoints/model.tar", "model-a", persist=False)


ADAPTER_CONFIG = '{"peft_type": "LORA"}'


def _trainer_backend(strategy="megatron", lora_rank=8):
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = MegatronBackendOverrides(runtime_role="trainer")
    backend._model_ids_to_role = {"model-a": "policy"}
    backend._base_lora_signature = None
    backend._cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            strategy=strategy, policy=SimpleNamespace(model=SimpleNamespace(lora=SimpleNamespace(rank=lora_rank)))
        )
    )
    backend._ensure_inference_engines = Mock()

    def export(model, export_dir):
        os.makedirs(export_dir)
        with open(os.path.join(export_dir, "adapter_config.json"), "w") as f:
            f.write(ADAPTER_CONFIG)

    backend._dispatch = Mock()
    backend._dispatch.save_hf_adapter.side_effect = export
    return backend


@pytest.mark.parametrize("persist", [True, False])
@pytest.mark.parametrize("storage", ["local", "s3"])
def test_trainer_runtime_exports_the_lora_adapter_for_external_inference(tmp_path, monkeypatch, persist, storage):
    """Without local engines, save_sampler_checkpoint writes the PEFT adapter as the gzip tar the
    external inference client unpacks, also to an s3:// checkpoint base."""
    if storage == "s3":
        import cloudpathlib
        from cloudpathlib.local import LocalS3Client, LocalS3Path

        LocalS3Client(local_storage_dir=tmp_path / "s3").set_as_default_client()
        output_path = LocalS3Path("s3://bucket/ckpts/model-a/sampler_weights/ckpt.tar.gz")
        # AnyPath would rebuild a real S3Path from the string; keep the local S3 double.
        monkeypatch.setattr(cloudpathlib, "AnyPath", lambda path: path)
        monkeypatch.chdir(tmp_path)  # The staging directory is created relative to an s3:// path.
    else:
        output_path = tmp_path / "model-a" / "sampler_weights" / "ckpt.tar.gz"
    backend = _trainer_backend()

    backend.save_sampler_checkpoint(output_path, "model-a", persist=persist)

    backend._ensure_inference_engines.assert_not_called()
    backend._dispatch.ensure_active_adapter.assert_called_once_with("policy", None)
    with output_path.open("rb") as f:
        assert f.read(2) == b"\x1f\x8b"
    with download_and_unpack(output_path) as extracted:
        assert (extracted / "adapter_config.json").read_text() == ADAPTER_CONFIG


@pytest.mark.parametrize("strategy, lora_rank", [("fsdp2", 8), ("megatron", 0)])
def test_trainer_runtime_export_requires_a_megatron_lora_policy(tmp_path, strategy, lora_rank):
    backend = _trainer_backend(strategy, lora_rank)
    with pytest.raises(ValueError, match="Megatron LoRA"):
        backend.save_sampler_checkpoint(tmp_path / "ckpt.tar.gz", "model-a")
    backend._dispatch.save_hf_adapter.assert_not_called()
