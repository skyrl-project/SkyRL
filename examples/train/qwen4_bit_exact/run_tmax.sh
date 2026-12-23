#!/usr/bin/env bash
# The Tmax recipe (multi-turn terminal tasks in Daytona sandboxes) on Qwen4-35B-A3B with the bit-exact trainer and
# per-request LoRA. The recipe itself is examples/train_integrations/harbor_skycap/tmax/run_tmax.sh.
#
# Local rollouts, on vLLM engines that share the trainer's GPUs. Expect 0 logprob mismatches:
#   SANDBOX_OWNER=<you> MODEL_PATH=/path/to/Qwen4-35B-A3B bash examples/train/qwen4_bit_exact/run_tmax.sh
#
# Remote rollouts, on an inference service that loads the adapter per request. The mismatch count is 0 only if the
# service runs this folder's vLLM build and engine settings:
#   ROLLOUT=remote SERVICE_URL=<url without /v1> PUBLISH_URI=<cloud directory that the service can read> \
#     INFERENCE_API_KEY=<key> SANDBOX_OWNER=<you> MODEL_PATH=... bash examples/train/qwen4_bit_exact/run_tmax.sh
#
# The defaults are a 2-step smoke run. The recipe's own scale: NUM_PROMPTS=8 GROUP_SIZE=32 STEPS=500
# MAX_MODEL_LEN=67584 TURN_TOKENS=16384 AGENT_STEPS=64 MAX_CONCURRENCY=64 ZERO_VARIANCE_FILTER=true.
#
# EARLY_BACKWARD=N starts the backward passes when all samples of N prompts are finished, while the other trials still run
# (trainer.early_backward_min_prompts). With local rollouts, the engines then get their own NUM_ENGINES GPUs next to the
# trainer's NUM_GPUS (default: the same number, so twice as many GPUs in all).
#
# Needs DAYTONA_API_KEY. The policy metric policy/rollout_train_logprobs_bit_mismatches is the mismatch count.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

: "${SANDBOX_OWNER:?set SANDBOX_OWNER, the owner label of every sandbox}"
: "${DAYTONA_API_KEY:?set DAYTONA_API_KEY}"
export DAYTONA_API_KEY
ROLLOUT="${ROLLOUT:-local}"
MODEL_ID=Qwen/Qwen4-35B-A3B
MODEL_PATH="${MODEL_PATH:-$MODEL_ID}"
NUM_GPUS="${NUM_GPUS:-1}"
NUM_PROMPTS="${NUM_PROMPTS:-2}"
GROUP_SIZE="${GROUP_SIZE:-4}"
STEPS="${STEPS:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
TURN_TOKENS="${TURN_TOKENS:-4096}"
AGENT_STEPS="${AGENT_STEPS:-16}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
# A filtered group has no policy metrics, so a smoke run whose groups all score the same would report no mismatch count.
ZERO_VARIANCE_FILTER="${ZERO_VARIANCE_FILTER:-false}"
LR="${LR:-1e-4}"
DATA_ROOT="${DATA_ROOT:-$HOME/data/tmax}"
RUN_NAME="${RUN_NAME:-qwen4-tmax-$ROLLOUT-$(date +%m%d-%H%M%S)}"
RUN_DIR="${OUTPUT_ROOT:-/tmp/tmax/runs}/$RUN_NAME"
mkdir -p "$RUN_DIR"

export VLLM_BATCH_INVARIANT=1
export FLA_TILELANG="${FLA_TILELANG:-0}"  # the TileLang backward aborts on Blackwell
export DPPO_RATIO_CAP="${DPPO_RATIO_CAP:-10}"

ENGINE=generator.inference_engine
case "$ROLLOUT" in
  local)
    if [[ -n "${EARLY_BACKWARD:-}" ]]; then
      # Generation and training run at the same time, so they need separate GPUs.
      COLOCATE=false MEMORY_UTILIZATION=0.85
    else
      COLOCATE=true MEMORY_UTILIZATION=0.5
      [[ "${NUM_ENGINES:-$NUM_GPUS}" == "$NUM_GPUS" ]] || { echo "NUM_ENGINES needs EARLY_BACKWARD" >&2; exit 1; }
    fi
    ROLLOUT_ARGS=(
      trainer.placement.colocate_all=$COLOCATE
      trainer.policy.model.lora.sync_mode=memory
      $ENGINE.run_engines_locally=true
      $ENGINE.num_engines="${NUM_ENGINES:-$NUM_GPUS}"
      $ENGINE.weight_sync_backend=nccl
      $ENGINE.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-$MEMORY_UTILIZATION}"
      $ENGINE.max_num_seqs="${MAX_NUM_SEQS:-64}"
      $ENGINE.served_model_name="$(basename "$MODEL_ID")"
    ) ;;
  remote)
    : "${SERVICE_URL:?set SERVICE_URL to the base URL of the inference service, without /v1}"
    : "${PUBLISH_URI:?set PUBLISH_URI to a cloud directory that the service can read}"
    API_KEY_ENV="${API_KEY_ENV:-INFERENCE_API_KEY}"
    : "${!API_KEY_ENV:?set the variable that API_KEY_ENV names to the key of the inference service}"
    export "${API_KEY_ENV?}"
    EXTRA_BODY="${EXTRA_BODY:-"{\"provider\": {\"only\": [\"anyscale\"]}}"}"
    ROLLOUT_ARGS=(
      trainer.placement.colocate_all=false
      trainer.policy.model.lora.sync_mode=uri
      trainer.policy.model.lora.publish_uri="$PUBLISH_URI"
      $ENGINE.run_engines_locally=false
      $ENGINE.external_proxy_url="$SERVICE_URL"
      $ENGINE.external_generate_api=completions
      $ENGINE.external_api_key_env="$API_KEY_ENV"
      $ENGINE.external_extra_body="$EXTRA_BODY"
      $ENGINE.served_model_name="${SERVED_MODEL_NAME:-$MODEL_ID}"
    )
    ;;
  *) echo "ROLLOUT must be local or remote, got $ROLLOUT" >&2; exit 1 ;;
esac

if [[ -n "${EARLY_BACKWARD:-}" ]]; then
  ROLLOUT_ARGS+=(trainer.early_backward_min_prompts="$EARLY_BACKWARD")
fi

# The engines wrap only the adapted modules: with the routed experts wrapped, vLLM leaves the bit-exact MoE kernel.
ENGINE_INIT_KWARGS='{"max_model_len": '"$MAX_MODEL_LEN"', "kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}, "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj"]}'
TMAX=examples/train_integrations/harbor_skycap/tmax
MEGATRON=trainer.policy.megatron_config

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  uv run --isolated --no-project --with huggingface_hub --with pyyaml "$TMAX/prepare_tmax.py" --output-dir "$DATA_ROOT"
  RUN=(uv run --frozen --project examples/train/qwen4_bit_exact --extra tmax -m examples.train.qwen4_bit_exact.main_tmax)
else
  RUN=(printf '%s\n')  # print the overrides, one per line
fi

"${RUN[@]}" \
  data.train_data="['$DATA_ROOT/tmax']" \
  trainer.strategy=megatron \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true \
  $ENGINE.language_model_only=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node="$NUM_GPUS" \
  $MEGATRON.tensor_model_parallel_size=1 \
  $MEGATRON.pipeline_model_parallel_size=1 \
  $MEGATRON.context_parallel_size=1 \
  $MEGATRON.expert_model_parallel_size="$NUM_GPUS" \
  $MEGATRON.expert_tensor_parallel_size=1 \
  $MEGATRON.mtp_num_layers=0 \
  $MEGATRON.empty_cuda_cache=true \
  $MEGATRON.moe_token_dispatcher_type=alltoall \
  $MEGATRON.ddp_config.grad_reduce_in_fp32=false \
  $MEGATRON.transformer_config_kwargs.recompute_granularity=full \
  $MEGATRON.transformer_config_kwargs.recompute_method=uniform \
  $MEGATRON.transformer_config_kwargs.recompute_num_layers=1 \
  $MEGATRON.lora_config.merge_lora=false \
  trainer.policy.model.lora.rank="${LORA_RANK:-16}" \
  trainer.policy.model.lora.alpha="${LORA_ALPHA:-32}" \
  "trainer.policy.model.lora.target_modules=[linear_qkv,linear_proj,in_proj,out_proj,'*.shared_experts.linear_fc1','*.shared_experts.linear_fc2']" \
  trainer.policy.optimizer_config.lr="$LR" \
  trainer.policy.optimizer_config.weight_decay=0.0 \
  trainer.remove_microbatch_padding=true \
  trainer.fused_lm_head_logprob=true \
  trainer.fused_lm_head_logprob_backend=vllm_bit_exact \
  trainer.max_tokens_per_microbatch="${MAX_TOKENS_PER_MICROBATCH:-$MAX_MODEL_LEN}" \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size="$NUM_PROMPTS" \
  trainer.policy_mini_batch_size="$NUM_PROMPTS" \
  trainer.update_epochs_per_batch=1 \
  trainer.epochs=1 \
  trainer.max_training_steps="$STEPS" \
  trainer.eval_before_train=false \
  trainer.eval_interval=-1 \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.resume_mode=null \
  trainer.export_path="$RUN_DIR/exports" \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.logger="${LOGGER:-console}" \
  trainer.project_name=qwen4_bit_exact_tmax \
  trainer.run_name="$RUN_NAME" \
  trainer.algorithm.check_logprobs_mismatch=true \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.policy_loss_type=dppo_capped \
  trainer.algorithm.dppo.delta_low="${DPPO_DELTA:-0.1}" \
  trainer.algorithm.dppo.delta_high="${DPPO_DELTA:-0.1}" \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.zero_variance_filter="$ZERO_VARIANCE_FILTER" \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.max_seq_len="$MAX_MODEL_LEN" \
  $ENGINE.backend=vllm \
  $ENGINE.tensor_parallel_size=1 \
  $ENGINE.enable_prefix_caching=false \
  $ENGINE.engine_init_kwargs="$ENGINE_INIT_KWARGS" \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=false \
  generator.apply_overlong_filtering=false \
  generator.batched=false \
  generator.rate_limit.enabled=true \
  generator.rate_limit.max_concurrency="$MAX_CONCURRENCY" \
  generator.n_samples_per_prompt="$GROUP_SIZE" \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.top_k=-1 \
  generator.sampling_params.additional_kwargs.min_tokens=0 \
  skycap.tokenizer="$MODEL_ID" \
  skycap.record_dir="$RUN_DIR/skycap" \
  skycap.use_raw_content=false \
  skycap.train_paths=all \
  harbor_trial_config.trials_dir="$RUN_DIR/trials" \
  harbor_trial_config.agent.name=null \
  harbor_trial_config.agent.import_path=examples.train_integrations.harbor_skycap.tmax.tmax_agent:TmaxTrainingAgent \
  harbor_trial_config.agent.override_timeout_sec="${AGENT_TIMEOUT_SEC:-null}" \
  harbor_trial_config.agent.kwargs.max_steps="$AGENT_STEPS" \
  harbor_trial_config.agent.kwargs.max_tokens="$TURN_TOKENS" \
  harbor_trial_config.environment.override_cpus="${SANDBOX_CPUS:-2}" \
  harbor_trial_config.environment.override_memory_mb="${SANDBOX_MEMORY_MB:-4096}" \
  harbor_trial_config.environment.override_storage_mb=null \
  harbor_trial_config.environment.kwargs.labels.owner="$SANDBOX_OWNER" \
  harbor_trial_config.environment.kwargs.labels.project=skyrl-tmax \
  harbor_trial_config.environment.kwargs.labels.run="$RUN_NAME" \
  harbor_trial_config.environment.kwargs.auto_stop_interval_mins=30 \
  harbor_trial_config.environment.kwargs.auto_delete_interval_mins=0 \
  harbor_trial_config.verifier.override_timeout_sec=600 \
  "${ROLLOUT_ARGS[@]}" \
  "$@"
