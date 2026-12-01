#!/usr/bin/env bash
# Ergo 64-layer full model DAPO + shared-outer LoRA on 16x GB200 nodes (64 GPUs).
# 200 steps, checkpoint and AIME-2024 eval every 10 steps, eval before training on
# AIME-2024 (30 prompts x 8 samples), with an atomic STOP sentinel that exits cleanly after
# the step-STOP_AFTER_STEP checkpoint, eval, and the chunked checkpoint mirror complete.
#
# Colocated time-shared topology (16 nodes = 64 GPUs):
#   - vLLM: 4 engines x [DP=4 x TP=4 / EP=16], Rust frontend (vllm-rs), DSpark k=7,
#           online MXFP8 MoE quantization, DeepGemmExperts MXFP8 + LoRAExpertsMixin,
#           FP8 global/draft KV, NO CPU KV offload, Sleep Level 1 exact mmap backup,
#           gpu_memory_utilization=0.68
#   - Megatron-Bridge: TP=4 x EP=64 x DP=16, PP=1, CP=1, shared-outer LoRA (r=32, alpha=64),
#                      static SM100 MXFP8 expert DQ, pinned-bounce + DONTNEED NVMe offload,
#                      R3 replay, token-level TIS cap=2.0, pre-optimizer-step health monitor,
#                      cross-container NCCLWeightTransferEngine (never pickled CUDA IPC)
set -euo pipefail

# Requires a Megatron-Bridge build with Ergo support (megatron.bridge.models.ergo) on PYTHONPATH.

# --- Environment ---
export WANDB_MODE=disabled
export NCCL_NVLS_ENABLE=0
export NCCL_CUMEM_ENABLE=1
export NCCL_MNNVL_ENABLE=1
export VLLM_USE_RUST_FRONTEND=1
export SKYRL_DISABLE_COLOCATED_CUDA_IPC=1

# Use the default-route interface unless NCCL_SOCKET_IFNAME is set.
_detect_socket_ifname() {
  if [[ -n "${NCCL_SOCKET_IFNAME:-}" ]]; then
    echo "${NCCL_SOCKET_IFNAME}"
    return
  fi
  if command -v ip >/dev/null 2>&1; then
    ip -o -4 route show to default 2>/dev/null | awk '{print $5}' | head -n1 || true
  fi
}
NCCL_SOCKET_IFNAME="$(_detect_socket_ifname)"
if [[ -n "${NCCL_SOCKET_IFNAME}" ]]; then
  export NCCL_SOCKET_IFNAME
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}"
fi

# --- Per-job node-local scratch (frozen-weight offload, caches) + EXIT cleanup ---
JOB_TAG="${SLURM_JOB_ID:-local_$$}"
LOCAL_SCRATCH_ROOT="${LOCAL_SCRATCH_ROOT:-/tmp/skyrl_ergo/${JOB_TAG}}"
mkdir -p "${LOCAL_SCRATCH_ROOT}"
chmod 0700 "${LOCAL_SCRATCH_ROOT}" || true

_cleanup_nvme() {
  if [[ "${SKYRL_KEEP_NVME_SCRATCH:-0}" != "1" ]] && [[ -n "${LOCAL_SCRATCH_ROOT:-}" ]]; then
    rm -rf "${LOCAL_SCRATCH_ROOT}/megatron_frozen_offload" "${LOCAL_SCRATCH_ROOT}/tmp" || true
  fi
}
trap _cleanup_nvme EXIT

DATA_DIR="${DATA_DIR:?set DATA_DIR to the directory holding the DAPO / AIME parquet files}"
# Shared storage that checkpoints and telemetry are mirrored to.
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR to a shared directory for checkpoint and telemetry mirrors}"
MODEL_PATH="${MODEL_PATH:-Amazon-FMR/Ergo}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-Amazon-FMR/Ergo-dspark}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
RUN_NAME="${RUN_NAME:-ergo_64L_dapo_lora}"
RUN_ROOT="${RUN_ROOT:-${LOCAL_SCRATCH_ROOT}/runs/${RUN_NAME}}"
MIRROR_RUN_ROOT="${MIRROR_RUN_ROOT:-${OUTPUT_DIR}/runs/${RUN_NAME}}"
STOP_AFTER_STEP="${STOP_AFTER_STEP:-50}"
TOTAL_STEPS="${TOTAL_STEPS:-200}"
NUM_NODES="${NUM_NODES:-16}"

# Optional emulation toggles (default off).
ERGO_EMULATE_MXFP8_EXPERT_ACT="${ERGO_EMULATE_MXFP8_EXPERT_ACT:-false}"
ERGO_EMULATE_FP8_GLOBAL_KV="${ERGO_EMULATE_FP8_GLOBAL_KV:-false}"

export TMPDIR="${LOCAL_SCRATCH_ROOT}/tmp"
export TRITON_CACHE_DIR="${LOCAL_SCRATCH_ROOT}/tmp/triton"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_SCRATCH_ROOT}/tmp/inductor"
export RAY_TMPDIR="${LOCAL_SCRATCH_ROOT}/tmp/ray"
export SKYRL_FROZEN_OFFLOAD_DIR="${LOCAL_SCRATCH_ROOT}/megatron_frozen_offload"
export SKYRL_FROZEN_OFFLOAD_MODE="pinned_bounce"
export SKYRL_TOKENIZER_PATH="${TOKENIZER_PATH}"
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S="${SKYRL_WORKER_NCCL_TIMEOUT_IN_S:-21600}"

mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${RAY_TMPDIR}" \
  "${SKYRL_FROZEN_OFFLOAD_DIR}" "${RUN_ROOT}/checkpoints" "${RUN_ROOT}/telemetry" \
  "${RUN_ROOT}/diagnostics" "${RUN_ROOT}/eval_dumps" \
  "${MIRROR_RUN_ROOT}/checkpoints" "${MIRROR_RUN_ROOT}/telemetry"

# Pre-seed the atomic STOP sentinel: stop cleanly after the STOP_AFTER_STEP checkpoint, eval and mirror.
STOP_FILE="${RUN_ROOT}/STOP"
if [[ "${STOP_AFTER_STEP}" -gt 0 ]]; then
  printf '{"stop_after_step": %d, "reason": "stop after step %d"}\n' \
    "${STOP_AFTER_STEP}" "${STOP_AFTER_STEP}" > "${STOP_FILE}.tmp.$$"
  mv -f "${STOP_FILE}.tmp.$$" "${STOP_FILE}"
fi

ENGINE_INIT_KWARGS=$(cat <<EOF
{
  "tokenizer": "${TOKENIZER_PATH}",
  "max_model_len": 16384,
  "quantization": "online",
  "quantization_config": {
    "moe": "mxfp8"
  },
  "kv_cache_dtype": "fp8",
  "kv_cache_dtype_skip_layers": ["sliding_window"],
  "all2all_backend": "allgather_reducescatter",
  "enable_moe_shared_loras": true,
  "sleep_mode_retain_cpu_backup": true,
  "attention_config": {
    "disable_flashinfer_q_quantization": true,
    "use_trtllm_attention": true,
    "flashinfer_balanced_decode": true,
    "flash_attn_balanced_decode": true
  },
  "kernel_config": {
    "moe_backend": "deep_gemm"
  },
  "speculative_config": {
    "method": "dspark",
    "model": "${DRAFT_MODEL_PATH}",
    "num_speculative_tokens": 7,
    "attention_backend": "FLASH_ATTN",
    "draft_sample_method": "probabilistic",
    "rejection_sample_method": "block"
  },
  "compilation_config": {
    "cudagraph_mode": "FULL_AND_PIECEWISE",
    "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256],
    "draft_cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]
  }
}
EOF
)

TRANSFORMER_CONFIG_KWARGS="{\"ergo_static_mxfp8_expert_dq\":true,\"ergo_emulate_mxfp8_expert_act\":${ERGO_EMULATE_MXFP8_EXPERT_ACT},\"ergo_emulate_fp8_global_kv\":${ERGO_EMULATE_FP8_GLOBAL_KV},\"gated_linear_unit\":false,\"overlap_moe_expert_parallel_comm\":false,\"moe_shared_expert_overlap\":false,\"inference_fuse_tp_communication\":false,\"calculate_per_token_loss\":true,\"gradient_accumulation_fusion\":false,\"sequence_parallel\":true,\"recompute_granularity\":\"full\",\"recompute_method\":\"uniform\",\"recompute_num_layers\":1,\"recompute_modules\":[]}"

python3 -m examples.train.algorithms.dapo.main_dapo \
  data.train_data="['${DATA_DIR}/dapo-math-17k-cleaned.parquet']" \
  data.val_data="['${DATA_DIR}/aime-2024-cleaned.parquet']" \
  environment.env_class=aime \
  trainer.strategy=megatron \
  trainer.logger=console \
  trainer.project_name="ergo_64L_dapo_lora" \
  trainer.run_name="${RUN_NAME}" \
  trainer.ckpt_path="${RUN_ROOT}/checkpoints" \
  trainer.checkpoint_mirror_dir="${MIRROR_RUN_ROOT}/checkpoints" \
  trainer.export_path="${RUN_ROOT}/exports" \
  trainer.dump_eval_results=true \
  trainer.max_training_steps="${TOTAL_STEPS}" \
  trainer.ckpt_interval=10 \
  trainer.eval_interval=10 \
  trainer.eval_before_train=true \
  trainer.train_batch_size=32 \
  trainer.policy_mini_batch_size=32 \
  trainer.update_epochs_per_batch=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.remove_microbatch_padding=false \
  trainer.fused_lm_head_logprob=true \
  trainer.fused_lm_head_logprob_backend=triton \
  trainer.enable_online_health_monitor=true \
  trainer.health_monitor_target_logprob_mae=0.02 \
  trainer.health_monitor_hard_stop_logprob_mae=0.04 \
  trainer.health_monitor_clip_outlier_fraction_max=0.05 \
  trainer.health_monitor_tail_kl_rise_limit=0.30 \
  trainer.health_monitor_tail_kl_window_size=10 \
  trainer.health_monitor_tail_kl_consecutive_windows=2 \
  trainer.health_monitor_diagnostic_dir="${RUN_ROOT}/diagnostics" \
  trainer.memory_telemetry_path="${RUN_ROOT}/telemetry/memory_events.jsonl" \
  trainer.memory_telemetry_mirror_dir="${MIRROR_RUN_ROOT}/telemetry" \
  trainer.stop_file_path="${STOP_FILE}" \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes="${NUM_NODES}" \
  trainer.placement.policy_num_gpus_per_node=4 \
  trainer.policy.model.path="${MODEL_PATH}" \
  trainer.policy.optimizer_config.lr=1e-5 \
  trainer.policy.optimizer_config.adam_betas='[0.9,0.98]' \
  trainer.policy.optimizer_config.weight_decay=0.1 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.policy.megatron_config.tensor_model_parallel_size=4 \
  trainer.policy.megatron_config.expert_model_parallel_size=64 \
  trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.moe_token_dispatcher_type=alltoall \
  trainer.policy.megatron_config.moe_router_load_balancing_type=none \
  trainer.policy.megatron_config.moe_router_score_function=sigmoid \
  trainer.policy.megatron_config.moe_grouped_gemm=true \
  trainer.policy.megatron_config.moe_enable_routing_replay=true \
  trainer.policy.megatron_config.frozen_param_offload_dir="${SKYRL_FROZEN_OFFLOAD_DIR}" \
  trainer.policy.megatron_config.frozen_param_offload_bounce_mb=64 \
  trainer.policy.megatron_config.adapter_ckpt_max_bytes_per_node=2147483648 \
  trainer.policy.megatron_config.ddp_config.average_in_collective=false \
  trainer.policy.megatron_config.transformer_config_kwargs="${TRANSFORMER_CONFIG_KWARGS}" \
  trainer.policy.megatron_config.lora_config.merge_lora=false \
  trainer.policy.megatron_config.lora_config.experts_shared_outer_loras=true \
  trainer.policy.model.lora.rank=32 \
  trainer.policy.model.lora.alpha=64 \
  trainer.policy.model.lora.dropout=0.0 \
  trainer.policy.model.lora.max_loras=1 \
  trainer.policy.model.lora.lora_int_id=1 \
  trainer.policy.model.lora.lora_name="ergo_rl_lora" \
  trainer.policy.model.lora.is_3d_lora_weight=true \
  trainer.policy.model.lora.verify_lora_checksums=true \
  trainer.policy.model.lora.sync_mode=http_weight_transfer \
  trainer.policy.model.lora.http_lora_transport=weight_transfer_engine \
  trainer.policy.model.lora.target_modules=all-linear \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.policy_loss_type=dual_clip \
  trainer.algorithm.eps_clip_low=0.2 \
  trainer.algorithm.eps_clip_high=0.28 \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.old_logprobs_from_update_forward=true \
  trainer.algorithm.off_policy_correction.tis_ratio_type=token \
  trainer.algorithm.off_policy_correction.tis_imp_ratio_cap=2.0 \
  trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0 \
  generator.n_samples_per_prompt=8 \
  generator.eval_n_samples_per_prompt=8 \
  generator.max_input_length=2048 \
  generator.apply_overlong_filtering=true \
  generator.sampling_params.max_generate_length=4096 \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.additional_kwargs='{"stop_token_ids":[1,248]}' \
  generator.eval_sampling_params.max_generate_length=4096 \
  generator.eval_sampling_params.temperature=1.0 \
  generator.eval_sampling_params.top_p=1.0 \
  generator.eval_sampling_params.additional_kwargs='{"stop_token_ids":[1,248]}' \
  generator.inference_engine.num_engines=4 \
  generator.inference_engine.data_parallel_size=4 \
  generator.inference_engine.tensor_parallel_size=4 \
  generator.inference_engine.expert_parallel_size=16 \
  generator.inference_engine.model_dtype=bfloat16 \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.enable_return_routed_experts=true \
  generator.inference_engine.enable_prefix_caching=true \
  generator.inference_engine.enable_chunked_prefill=true \
  generator.inference_engine.enforce_eager=false \
  generator.inference_engine.gpu_memory_utilization=0.68 \
  generator.inference_engine.max_num_seqs=32 \
  generator.inference_engine.max_num_batched_tokens=8192 \
  generator.inference_engine.engine_init_kwargs="${ENGINE_INIT_KWARGS}" \
  "$@"
