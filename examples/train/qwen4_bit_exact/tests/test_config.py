"""Config checks (``config.py``) and the module that the policy workers import."""

import pytest

import examples.train.qwen4_bit_exact.logprobs  # noqa: F401  (registers the LM-head backend)
from examples.train.qwen4_bit_exact.config import apply_bit_exact_cfg
from skyrl.train.config import SkyRLTrainConfig


def _bit_exact_cfg(kv_cache_dtype="nvfp4", indexer_kv_dtype="fp8"):
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.fused_lm_head_logprob = True
    cfg.trainer.fused_lm_head_logprob_backend = "vllm_bit_exact"
    cfg.trainer.policy.megatron_config.transformer_config_kwargs = {}
    cfg.generator.sampling_params.additional_kwargs = {"min_tokens": 0}
    cfg.generator.inference_engine.engine_init_kwargs = {
        "kv_cache_dtype": kv_cache_dtype,
        "attention_config": {"indexer_kv_dtype": indexer_kv_dtype},
        "max_model_len": 16384,
    }
    return cfg


def test_config_check_requires_the_nvfp4_kv_cache_and_the_bit_exact_lm_head(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    apply_bit_exact_cfg(_bit_exact_cfg())

    with pytest.raises(ValueError, match="kv_cache_dtype=nvfp4"):
        apply_bit_exact_cfg(_bit_exact_cfg(kv_cache_dtype="auto"))
    with pytest.raises(ValueError, match="indexer_kv_dtype=fp8"):
        apply_bit_exact_cfg(_bit_exact_cfg(indexer_kv_dtype="bfloat16"))

    cfg = _bit_exact_cfg()
    cfg.trainer.fused_lm_head_logprob_backend = "torch"
    with pytest.raises(ValueError, match="vllm_bit_exact"):
        apply_bit_exact_cfg(cfg)

    cfg = _bit_exact_cfg()
    cfg.generator.sampling_params.additional_kwargs = None
    with pytest.raises(ValueError, match="min_tokens=0"):
        apply_bit_exact_cfg(cfg)

    cfg = _bit_exact_cfg()
    cfg.trainer.policy.model.lora.rank = 16
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = False
    apply_bit_exact_cfg(cfg)
    kwargs = cfg.trainer.policy.megatron_config.transformer_config_kwargs
    assert kwargs["qwen4_bit_exact_merge_lora"] is False and kwargs["qwen4_bit_exact_max_lora_rank"] == 16

    # Engines spread over GPUs by data and expert parallel; the trainer learns the engine EP size.
    cfg = _bit_exact_cfg()
    cfg.generator.inference_engine.data_parallel_size = 8
    cfg.generator.inference_engine.expert_parallel_size = 8
    apply_bit_exact_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.transformer_config_kwargs["qwen4_bit_exact_engine_ep_size"] == 8
    assert cfg.trainer.policy.megatron_config.transformer_config_kwargs["qwen4_bit_exact_engine_merges_shared"]
    single = _bit_exact_cfg()
    apply_bit_exact_cfg(single)
    assert not single.trainer.policy.megatron_config.transformer_config_kwargs["qwen4_bit_exact_engine_merges_shared"]
    cfg = _bit_exact_cfg()
    cfg.generator.inference_engine.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        apply_bit_exact_cfg(cfg)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT=1"):
        apply_bit_exact_cfg(_bit_exact_cfg())


@pytest.mark.parametrize(
    "user, staleness, expected",
    [
        (None, None, False),
        (None, 0, False),
        (None, 1, True),
        (False, 1, False),
        (True, None, True),
    ],
)
def test_the_check_is_off_by_default_when_the_rollouts_use_the_current_weights(monkeypatch, user, staleness, expected):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = _bit_exact_cfg()
    cfg.generator.sampling_params.logprobs = 1
    cfg.trainer.algorithm.check_logprobs_mismatch = user
    if staleness is not None:
        cfg.trainer.fully_async.enabled = True
        cfg.trainer.fully_async.max_staleness_steps = staleness
    apply_bit_exact_cfg(cfg)
    assert cfg.trainer.algorithm.check_logprobs_mismatch is expected


def test_only_the_policy_workers_import_the_bit_exact_model(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = _bit_exact_cfg()
    apply_bit_exact_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.import_modules == ["examples.train.qwen4_bit_exact.model"]
    assert cfg.trainer.ref.megatron_config.import_modules == []


def test_config_check_limits_the_length_of_local_engines(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    for max_model_len in (32768, None):  # None: vLLM would use the model's 262144
        cfg = _bit_exact_cfg()
        cfg.generator.inference_engine.engine_init_kwargs["max_model_len"] = max_model_len
        with pytest.raises(ValueError, match="at most 16384"):
            apply_bit_exact_cfg(cfg)
        cfg.generator.inference_engine.run_engines_locally = False
        apply_bit_exact_cfg(cfg)


@pytest.mark.parametrize(
    "max_model_len, max_tokens, is_valid",
    [(65024, 65024, True), (67584, 65024, False), (32768, 65536, False), (16384, 131072, True)],
)
def test_config_check_limits_micro_batches_with_long_rows(monkeypatch, max_model_len, max_tokens, is_valid):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = _bit_exact_cfg()
    cfg.generator.inference_engine.run_engines_locally = False
    cfg.generator.inference_engine.engine_init_kwargs["max_model_len"] = max_model_len
    cfg.trainer.max_tokens_per_microbatch = max_tokens
    if is_valid:
        apply_bit_exact_cfg(cfg)
    else:
        with pytest.raises(ValueError, match="at most 65535"):
            apply_bit_exact_cfg(cfg)
