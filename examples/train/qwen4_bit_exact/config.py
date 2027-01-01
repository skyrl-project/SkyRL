"""Config checks and environment of the Qwen4 bit-exact entrypoints. They run in the driver, before Ray starts."""

import os
from typing import Optional

from loguru import logger

from skyrl.train.config import SkyRLTrainConfig

# The policy workers import it to build the bit-exact model.
MODEL_MODULE = "examples.train.qwen4_bit_exact.model"

# GPU runs compared the engines and the trainer on sequences up to 67058 tokens, and trained on sequences up to this.
MAX_TESTED_MODEL_LEN = 67584


def apply_bit_exact_cfg(cfg: SkyRLTrainConfig) -> None:
    """Check ``cfg``, fill in the values that follow from it, and set the environment that the workers inherit."""
    _validate_and_fill(cfg)
    _default_check_logprobs_mismatch(cfg)
    plugins = vllm_plugins_without_invariant_kernel()
    if plugins is not None and not os.environ.get("VLLM_PLUGINS"):
        logger.info(f"Invariant-kernel is installed: loading only these vLLM plugins in the engines: {plugins}")
        os.environ["VLLM_PLUGINS"] = plugins


def _default_check_logprobs_mismatch(cfg: SkyRLTrainConfig) -> None:
    """Trust the rollout logprobs unless the user chose: no recompute before training, no mismatch metrics.

    Rollouts on older weights cannot match the trainer, so a fully async run with such rollouts keeps the recompute.
    With colocated engines, more generation workers than one mini-batch also give such rollouts, at any staleness limit.
    """
    algorithm, fully_async = cfg.trainer.algorithm, cfg.trainer.fully_async
    if algorithm.check_logprobs_mismatch is None:
        on_current_weights = not fully_async.enabled or (
            fully_async.max_staleness_steps == 0
            and fully_async.num_parallel_generation_workers <= cfg.trainer.policy_mini_batch_size
        )
        has_rollout_logprobs = cfg.generator.sampling_params.logprobs is not None
        algorithm.check_logprobs_mismatch = not (on_current_weights and has_rollout_logprobs)


def _validate_and_fill(cfg: SkyRLTrainConfig) -> None:
    """Check the settings that the trainer needs to match the engines bit for bit, and copy the engine layout to it.

    The trainer's sparse-attention op attends over an NVFP4 KV cache and an FP8 indexer cache, so the engines must
    use the same formats. With a BF16 KV cache, vLLM's sparse attention runs different kernels for decode and
    prefill, and no trainer can match both.
    """
    mc = cfg.trainer.policy.megatron_config
    if mc.transformer_config_kwargs is None:
        mc.transformer_config_kwargs = {}
    name = "Qwen4 bit-exact training"
    if MODEL_MODULE not in mc.import_modules:
        mc.import_modules.append(MODEL_MODULE)
    if cfg.trainer.strategy != "megatron":
        raise ValueError(f"{name} needs trainer.strategy=megatron")
    if not cfg.trainer.remove_microbatch_padding:
        raise ValueError(f"{name} needs trainer.remove_microbatch_padding=true (packed sequences)")
    if not cfg.trainer.fused_lm_head_logprob or cfg.trainer.fused_lm_head_logprob_backend != "vllm_bit_exact":
        raise ValueError(
            f"{name} needs trainer.fused_lm_head_logprob=true and trainer.fused_lm_head_logprob_backend=vllm_bit_exact"
        )
    engine_kwargs = cfg.generator.inference_engine.engine_init_kwargs or {}
    kv_dtype = engine_kwargs.get("kv_cache_dtype", "auto")
    indexer_dtype = (engine_kwargs.get("attention_config") or {}).get("indexer_kv_dtype")
    if kv_dtype != "nvfp4" or indexer_dtype != "fp8":
        raise ValueError(
            f"{name} needs generator.inference_engine.engine_init_kwargs.kv_cache_dtype=nvfp4 and "
            f"engine_init_kwargs.attention_config.indexer_kv_dtype=fp8, got {kv_dtype!r} and {indexer_dtype!r}"
        )
    max_model_len = int(engine_kwargs.get("max_model_len") or 0)
    if cfg.generator.inference_engine.run_engines_locally and not max_model_len:
        raise ValueError(
            f"{name} needs generator.inference_engine.engine_init_kwargs.max_model_len: it selects the attention "
            "kernel of the engines and of the trainer"
        )
    # An inference service does not tell its max_model_len: without the setting, take the longest training row.
    max_model_len = max_model_len or int(cfg.trainer.algorithm.max_seq_len or 0)
    if max_model_len > MAX_TESTED_MODEL_LEN:
        raise ValueError(
            f"{name} is tested with max_model_len up to {MAX_TESTED_MODEL_LEN}, got {max_model_len}: longer sequences "
            "need a check of the logprobs against the engines first"
        )
    mc.transformer_config_kwargs["qwen4_bit_exact_engine_max_model_len"] = max_model_len
    # The engines' attention must run unsplit, and the trainer must know their expert parallel size: an engine at
    # EP n sums its MoE output from n per-rank partials.
    engine = cfg.generator.inference_engine
    if engine.tensor_parallel_size != 1 or engine.pipeline_parallel_size != 1:
        raise ValueError(
            f"{name} needs generator.inference_engine.tensor_parallel_size=1 and pipeline_parallel_size=1 "
            "(use data_parallel_size and expert_parallel_size to spread an engine over GPUs)"
        )
    mc.transformer_config_kwargs["qwen4_bit_exact_engine_ep_size"] = int(engine.expert_parallel_size)
    mc.transformer_config_kwargs["qwen4_bit_exact_engine_merges_shared"] = (
        engine.data_parallel_size > 1 or engine.expert_parallel_size > 1
    )
    # The bit-exact layers follow the sync mode: merged weights for a merged sync, vLLM's per-request LoRA path
    # (with the engines' max_lora_rank) for an adapter-only sync.
    lora_cfg = cfg.trainer.policy.model.lora
    if lora_cfg.rank > 0:
        mc.transformer_config_kwargs["qwen4_bit_exact_merge_lora"] = bool(mc.lora_config.merge_lora)
        mc.transformer_config_kwargs["qwen4_bit_exact_max_lora_rank"] = int(lora_cfg.max_lora_rank or lora_cfg.rank)
        if not mc.lora_config.merge_lora:
            expert_rank = _engine_expert_lora_rank(cfg, engine_kwargs)
            if expert_rank and (engine.expert_parallel_size > 1 or mc.expert_model_parallel_size > 1):
                raise ValueError(
                    f"{name} does not support LoRA slots on the routed experts with expert parallel > 1. Leave "
                    "'experts' out of engine_init_kwargs.lora_target_modules, or set expert_parallel_size=1 and "
                    "expert_model_parallel_size=1"
                )
            if expert_rank and lora_cfg.share_expert_adapters and _targets_routed_experts(lora_cfg.target_modules):
                raise ValueError(
                    f"{name} with per-request LoRA needs one adapter per routed expert: set "
                    "trainer.policy.model.lora.share_expert_adapters=false"
                )
            mc.transformer_config_kwargs["qwen4_bit_exact_max_expert_lora_rank"] = expert_rank
    # SkyRL sends min_tokens=1 by default. vLLM then masks the stop tokens for the first generated token, and the
    # logprob it reports for that token is over the masked distribution, which the trainer does not reproduce.
    min_tokens = (cfg.generator.sampling_params.additional_kwargs or {}).get("min_tokens")
    if min_tokens != 0:
        raise ValueError(f"{name} needs generator.sampling_params.additional_kwargs.min_tokens=0, got {min_tokens!r}")
    if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise ValueError(f"{name} needs VLLM_BATCH_INVARIANT=1 in the launching environment")
    # The patched engine keeps one GDN chunk buffer per request slot, outside the KV cache budget that vLLM profiles.
    max_num_seqs = cfg.generator.inference_engine.max_num_seqs
    if max_num_seqs > 512:
        logger.warning(
            f"{name}: generator.inference_engine.max_num_seqs={max_num_seqs} reserves one GDN chunk buffer per "
            "request slot (about 96 MiB each on Qwen4-35B-A3B), and the engine can run out of GPU memory at "
            "startup. Set max_num_seqs to the number of concurrent requests per engine."
        )


def _targets_routed_experts(target_modules) -> bool:
    """True if the trainer's LoRA targets match the MLP layers of the routed experts."""
    targets = [target_modules] if isinstance(target_modules, str) else list(target_modules or [])
    return any(t in ("all-linear", "linear_fc1", "linear_fc2") or ".experts." in t for t in targets)


def _engine_expert_lora_rank(cfg: SkyRLTrainConfig, engine_kwargs: dict) -> int:
    """The rank of the engines' LoRA slots on the routed experts, 0 if the engines have none.

    vLLM gives the experts slots when ``lora_target_modules`` has ``experts`` or is not set.
    """
    targets = engine_kwargs.get("lora_target_modules")
    if targets is not None and "experts" not in targets:
        return 0
    from skyrl.backends.skyrl_train.inference_servers.utils import (
        _resolve_max_expert_lora_rank,
    )

    lora_cfg = cfg.trainer.policy.model.lora
    return int(
        engine_kwargs.get("max_expert_lora_rank")
        or _resolve_max_expert_lora_rank(cfg)
        or lora_cfg.max_lora_rank
        or lora_cfg.rank
    )


def vllm_plugins_without_invariant_kernel() -> Optional[str]:
    """The names of the installed vLLM general plugins except Invariant-kernel's, comma-separated (the format of
    ``VLLM_PLUGINS``). None if Invariant-kernel registers no plugin.

    Invariant-kernel (the Qwen4 bit-exact native backward, ``kernels/native_backward.py``) registers vLLM
    plugins that stop an engine on a vLLM release other than the one it pins. SkyRL uses only its training kernels.
    """
    from importlib.metadata import entry_points

    plugins = entry_points(group="vllm.general_plugins")
    if not any(p.value.startswith("invariant_kernel") for p in plugins):
        return None
    return ",".join(sorted(p.name for p in plugins if not p.value.startswith("invariant_kernel")))
