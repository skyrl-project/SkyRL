"""
Compare the FSDP distributed HF export (``fsdp_config.hf_export_config.distributed_save``) with the
rank-0 ``save_pretrained`` export.

Run with:
uv run --isolated --extra dev --extra fsdp -- pytest tests/backends/skyrl_train/gpu/gpu_ci/test_fsdp_hf_export.py
"""

import json
import os
import shutil
import tempfile

import pytest
import ray
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.utils.utils import validate_cfg
from tests.backends.skyrl_train.gpu.utils import (
    init_worker_with_type,
    make_dummy_training_batch,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
NUM_GPUS = 4


def get_test_actor_config(model_path: str, export_path: str, hf_export_dtype) -> SkyRLTrainConfig:
    cfg = SkyRLTrainConfig()
    cfg.trainer.policy.model.path = model_path
    cfg.trainer.placement.policy_num_gpus_per_node = NUM_GPUS
    cfg.generator.inference_engine.tensor_parallel_size = NUM_GPUS
    cfg.trainer.strategy = "fsdp"
    cfg.trainer.ckpt_path = export_path
    cfg.trainer.export_path = export_path
    cfg.trainer.logger = "console"
    cfg.trainer.hf_export_dtype = hf_export_dtype
    validate_cfg(cfg)
    return cfg


def make_untied_model(output_dir: str) -> str:
    """Save a copy of ``MODEL_NAME`` with ``tie_word_embeddings=False`` and a separate ``lm_head``."""
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.tie_word_embeddings = False
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, config=config, dtype=torch.bfloat16)
    model.save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(output_dir)
    return output_dir


def set_distributed_save(actor_group, enabled: bool) -> None:
    def _set(worker):
        worker.strategy.fsdp_config.hf_export_config.distributed_save = enabled

    ray.get([actor.__ray_call__.remote(_set) for actor in actor_group._actor_handlers])


def export(actor_group, export_dir: str, tokenizer) -> None:
    ray.get(
        actor_group.async_run_ray_method("pass_through", "save_hf_model", export_dir=export_dir, tokenizer=tokenizer)
    )


def load_safetensors_dir(export_dir: str) -> dict:
    tensors = {}
    for filename in sorted(os.listdir(export_dir)):
        if filename.endswith(".safetensors"):
            with safe_open(os.path.join(export_dir, filename), framework="pt") as f:
                for key in f.keys():
                    assert key not in tensors, f"{key} is written to more than one file"
                    tensors[key] = f.get_tensor(key)
    return tensors


def weight_files(export_dir: str) -> set:
    return {f for f in os.listdir(export_dir) if f.startswith("model") and ("safetensors" in f)}


@pytest.mark.parametrize(
    ("tied_config", "hf_export_dtype"),
    [(True, None), (False, None), (False, "bfloat16")],
    ids=["qwen3_0.6b", "untied_lm_head", "untied_lm_head_bf16"],
)
def test_fsdp_distributed_hf_export_matches_save_pretrained(ray_init_fixture, tied_config, hf_export_dtype):
    """
    Exports the same trained FSDP policy with the rank-0 ``save_pretrained`` path and with
    ``distributed_save``, and checks that both write the same tensors (keys, dtypes, values) and the
    same non-weight files, and that the distributed export reloads with ``from_pretrained``. The
    distributed export writes one shard per rank plus ``model.safetensors.index.json``; it runs twice
    into the same directory to cover reusing the pinned staging buffer and replacing an export.

    Qwen3-0.6B sets ``tie_word_embeddings=True``, but the FSDP policy worker holds ``lm_head`` and
    ``embed_tokens`` as separate parameters, so both paths write both keys. ``untied_lm_head`` is a
    copy with ``tie_word_embeddings=False``, which also reloads ``lm_head`` from the export. With
    ``hf_export_dtype`` both paths cast the fp32 weights on the GPU and record the dtype in ``config.json``.
    """
    # Workers may run on another node than the driver, so keep everything on a shared filesystem.
    work_root = tempfile.mkdtemp(prefix="fsdp_hf_export_test_")
    try:
        model_path = MODEL_NAME if tied_config else make_untied_model(os.path.join(work_root, "untied_model"))
        cfg = get_test_actor_config(model_path, work_root, hf_export_dtype)
        actor_group = init_worker_with_type(
            "policy",
            shared_pg=None,
            colocate_all=False,
            num_gpus_per_node=NUM_GPUS,
            cfg=cfg,
        )
        dp_size = actor_group.actor_infos[0].rank.dp_size
        ray.get(
            actor_group.async_run_ray_method(
                "mesh", "forward_backward", data=make_dummy_training_batch(batch_size=dp_size)
            )
        )
        ray.get(actor_group.async_run_ray_method("pass_through", "optim_step"))

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        rank0_dir = os.path.join(work_root, "rank0")
        distributed_dir = os.path.join(work_root, "distributed")
        set_distributed_save(actor_group, False)
        export(actor_group, rank0_dir, tokenizer)
        set_distributed_save(actor_group, True)
        export(actor_group, distributed_dir, tokenizer)
        export(actor_group, distributed_dir, tokenizer)

        assert weight_files(rank0_dir) == {"model.safetensors"}
        shards = {f"model-{r + 1:05d}-of-{NUM_GPUS:05d}.safetensors" for r in range(NUM_GPUS)}
        assert weight_files(distributed_dir) == shards | {"model.safetensors.index.json"}
        with open(os.path.join(distributed_dir, "model.safetensors.index.json")) as f:
            index = json.load(f)
        assert set(index["weight_map"].values()) == shards

        # Same non-weight files, with identical JSON contents.
        other_files = set(os.listdir(rank0_dir)) - weight_files(rank0_dir)
        assert set(os.listdir(distributed_dir)) - weight_files(distributed_dir) == other_files
        for filename in other_files:
            if filename.endswith(".json"):
                with open(os.path.join(rank0_dir, filename)) as f0, open(os.path.join(distributed_dir, filename)) as f1:
                    assert json.load(f0) == json.load(f1), filename

        expected = load_safetensors_dir(rank0_dir)
        actual = load_safetensors_dir(distributed_dir)
        assert actual.keys() == expected.keys()
        assert "lm_head.weight" in actual
        export_dtype = getattr(torch, hf_export_dtype) if hf_export_dtype else torch.float32
        for key, tensor in expected.items():
            assert actual[key].dtype == tensor.dtype == export_dtype, key
            assert torch.equal(actual[key], tensor), key

        reloaded = AutoModelForCausalLM.from_pretrained(distributed_dir, dtype=export_dtype).state_dict()
        for key, tensor in expected.items():
            if tied_config and key == "lm_head.weight":
                # from_pretrained ties lm_head to embed_tokens, as it does for the rank-0 export.
                continue
            assert torch.equal(reloaded[key], tensor), key
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
