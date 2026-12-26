"""Regression tests for cloud checkpoint staging in FSDPStrategy._save_lora_adapters."""

import json
import os
import shutil
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, TaskType
from safetensors.torch import load_file

from skyrl.backends.skyrl_train.distributed import fsdp_strategy, fsdp_utils
from skyrl.backends.skyrl_train.utils.io import io as skyrl_io


def _make_strategy(is_rank_0: bool = True):
    strat = fsdp_strategy.FSDPStrategy.__new__(fsdp_strategy.FSDPStrategy)
    strat.is_rank_0 = lambda: is_rank_0
    strat.print = lambda *args, **kwargs: None
    return strat


def _make_model():
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, target_modules=["q_proj", "v_proj"]
    )
    return SimpleNamespace(peft_config={"default": config})


@pytest.mark.parametrize(
    "ckpt_dir",
    [
        "s3://my-bucket/run/global_step_10/policy",
        "gs://my-bucket/run/global_step_10/policy",
        "gcs://my-bucket/run/global_step_10/policy",
    ],
)
def test_save_lora_adapters_cloud_local_work_dir(monkeypatch, tmp_path, ckpt_dir):
    """Cloud ckpt_dir must stage safetensors locally before uploading."""
    expected_tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    monkeypatch.setattr(
        fsdp_utils,
        "layered_summon_lora_params",
        lambda _model: {"base_model.model.q_proj.lora_A.weight": expected_tensor},
    )
    monkeypatch.setattr(fsdp_strategy.dist, "barrier", lambda: None)

    uploaded = []
    mirror_dir = tmp_path / "uploaded"

    def fake_upload(local_path: str, cloud_path: str) -> None:
        uploaded.append((local_path, cloud_path))
        shutil.copytree(local_path, mirror_dir)

    monkeypatch.setattr(skyrl_io, "upload_directory", fake_upload)

    strat = _make_strategy(is_rank_0=True)
    strat._save_lora_adapters(_make_model(), ckpt_dir)

    assert len(uploaded) == 1
    assert uploaded[0][1] == os.path.join(ckpt_dir, "lora_adapter")

    key = "base_model.model.q_proj.lora_A.weight"
    loaded = load_file(str(mirror_dir / "adapter_model.safetensors"))
    torch.testing.assert_close(loaded[key], expected_tensor)
    config = json.loads((mirror_dir / "adapter_config.json").read_text("utf-8"))
    assert config["peft_type"] == "LORA"
    assert config["task_type"] == "CAUSAL_LM"
    assert sorted(config["target_modules"]) == ["q_proj", "v_proj"]


def test_save_lora_adapters_writes_directly_for_local_path(monkeypatch, tmp_path):
    """Local ckpt_dir writes adapter files directly without cloud upload."""
    expected_tensor = torch.tensor([[5.0, 6.0]], dtype=torch.float32)
    monkeypatch.setattr(
        fsdp_utils,
        "layered_summon_lora_params",
        lambda _model: {"base_model.model.v_proj.lora_B.weight": expected_tensor},
    )
    monkeypatch.setattr(fsdp_strategy.dist, "barrier", lambda: None)

    upload_called = []

    def fail_upload(*args):
        upload_called.append(args)

    monkeypatch.setattr(skyrl_io, "upload_directory", fail_upload)

    strat = _make_strategy(is_rank_0=True)
    ckpt_dir = str(tmp_path / "policy")
    strat._save_lora_adapters(_make_model(), ckpt_dir)

    assert not upload_called
    lora_dir = tmp_path / "policy" / "lora_adapter"
    key = "base_model.model.v_proj.lora_B.weight"
    loaded = load_file(str(lora_dir / "adapter_model.safetensors"))
    torch.testing.assert_close(loaded[key], expected_tensor)
    assert (lora_dir / "adapter_config.json").is_file()
