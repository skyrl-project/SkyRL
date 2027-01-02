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
    with pytest.raises(ValueError, match="share_expert_adapters=false"):
        apply_bit_exact_cfg(cfg)
    cfg.trainer.policy.model.lora.share_expert_adapters = False
    apply_bit_exact_cfg(cfg)
    kwargs = cfg.trainer.policy.megatron_config.transformer_config_kwargs
    assert kwargs["qwen4_bit_exact_merge_lora"] is False and kwargs["qwen4_bit_exact_max_lora_rank"] == 16

    # LoRA slots on the routed experts move all requests to another MoE kernel: the trainer learns the slot rank.
    engine = cfg.generator.inference_engine
    assert kwargs["qwen4_bit_exact_max_expert_lora_rank"] == 16  # no target list: vLLM adapts every module
    for targets, rank in ((["q_proj"], 0), (["q_proj", "experts"], 16)):
        engine.engine_init_kwargs["lora_target_modules"] = targets
        apply_bit_exact_cfg(cfg)
        assert kwargs["qwen4_bit_exact_max_expert_lora_rank"] == rank
    engine.engine_init_kwargs["max_expert_lora_rank"] = 4
    apply_bit_exact_cfg(cfg)
    assert kwargs["qwen4_bit_exact_max_expert_lora_rank"] == 4
    cfg.trainer.policy.megatron_config.expert_model_parallel_size = 4  # the trainer may split the experts
    apply_bit_exact_cfg(cfg)
    engine.data_parallel_size = engine.expert_parallel_size = 2
    with pytest.raises(ValueError, match="expert parallel"):
        apply_bit_exact_cfg(cfg)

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
        cfg.trainer.fully_async.num_parallel_generation_workers = cfg.trainer.policy_mini_batch_size
    apply_bit_exact_cfg(cfg)
    assert cfg.trainer.algorithm.check_logprobs_mismatch is expected


def test_colocated_rollouts_that_span_a_weight_sync_keep_the_check(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = _bit_exact_cfg()
    cfg.generator.sampling_params.logprobs = 1
    cfg.trainer.fully_async.enabled = True
    cfg.trainer.fully_async.max_staleness_steps = 0
    cfg.trainer.fully_async.num_parallel_generation_workers = cfg.trainer.policy_mini_batch_size + 1
    apply_bit_exact_cfg(cfg)
    assert cfg.trainer.algorithm.check_logprobs_mismatch is True


def test_only_the_policy_workers_import_the_bit_exact_model(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = _bit_exact_cfg()
    apply_bit_exact_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.import_modules == ["examples.train.qwen4_bit_exact.model"]
    assert cfg.trainer.ref.megatron_config.import_modules == []


def test_the_trainer_learns_the_engine_length_that_selects_the_attention_path(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = _bit_exact_cfg()
    engine_kwargs = cfg.generator.inference_engine.engine_init_kwargs
    engine_kwargs["max_model_len"] = 32768
    apply_bit_exact_cfg(cfg)
    kwargs = cfg.trainer.policy.megatron_config.transformer_config_kwargs
    assert kwargs["qwen4_bit_exact_engine_max_model_len"] == 32768

    # The attention kernel splits larger batches into several launches.
    cfg.generator.inference_engine.max_num_batched_tokens = 80000
    cfg.trainer.max_tokens_per_microbatch = 80000
    apply_bit_exact_cfg(cfg)

    engine_kwargs["max_model_len"] = 67585
    with pytest.raises(ValueError, match="max_model_len up to 67584"):
        apply_bit_exact_cfg(cfg)

    del engine_kwargs["max_model_len"]
    with pytest.raises(ValueError, match="needs .*max_model_len"):
        apply_bit_exact_cfg(cfg)
    cfg.generator.inference_engine.run_engines_locally = False
    cfg.trainer.algorithm.max_seq_len = 65024
    cfg.trainer.max_tokens_per_microbatch = 65024
    apply_bit_exact_cfg(cfg)
    kwargs = cfg.trainer.policy.megatron_config.transformer_config_kwargs
    assert kwargs["qwen4_bit_exact_engine_max_model_len"] == 65024
