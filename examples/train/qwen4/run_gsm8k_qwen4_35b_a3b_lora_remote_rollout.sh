set -x

# GRPO for Qwen4-35B-A3B on GSM8K with Megatron + LoRA. The trainer runs on this node (one B200 by default);
# the rollouts run on an external OpenAI-compatible inference service that SkyRL does not start or control.
#
# Every weight sync uploads the adapter (PEFT files) to a new directory under PUBLISH_URI, and every
# generation request names the latest directory in its body (field EXTERNAL_LORA_URI_FIELD). The service
# loads the adapter from there per request. SkyRL sends the service no weights and no pause, reset or load
# calls. Before the first sync, requests name no adapter and sample the base model; a new LoRA adapter is a
# zero update, so this is the same policy.
#
# The service must:
#   - serve /v1/completions with token-id prompts and `return_token_ids` (vLLM does);
#   - load a LoRA adapter per request from the field EXTERNAL_LORA_URI_FIELD (an Anyscale LLM service with
#     `dynamic_lora_loading_path` reads `provider.options.anyscale.lora`), with max_lora_rank >= the rank here;
#   - read PUBLISH_URI. This node must be able to write it.
#
# The service is not bit-exact with the trainer, so rollout and trainer logprobs differ; the token-level
# importance-sampling correction below caps the ratio at 2.
#
#   uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
#   export INFERENCE_API_KEY=<service bearer token>
#   SERVICE_URL=https://<service host> PUBLISH_URI=s3://<bucket>/<adapters dir> \
#     bash examples/train/qwen4/run_gsm8k_qwen4_35b_a3b_lora_remote_rollout.sh
#
# Through OpenRouter (requests go to $SERVICE_URL/v1/completions):
#   export OPENROUTER_API_KEY=<key>
#   SERVICE_URL=https://openrouter.ai/api SERVED_MODEL_NAME=qwen/qwen4-35b-a3b API_KEY_ENV=OPENROUTER_API_KEY \
#     PUBLISH_URI=<a location the provider can read> bash examples/train/qwen4/run_gsm8k_qwen4_35b_a3b_lora_remote_rollout.sh

: "${SERVICE_URL:?set SERVICE_URL to the inference service base URL (without /v1)}"
: "${PUBLISH_URI:?set PUBLISH_URI to a cloud directory that the service can read}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen4-35B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen4-35B-A3B}"
API_KEY_ENV="${API_KEY_ENV:-INFERENCE_API_KEY}"
EXTERNAL_LORA_URI_FIELD="${EXTERNAL_LORA_URI_FIELD:-provider.options.anyscale.lora}"
EXTERNAL_EXTRA_BODY="${EXTERNAL_EXTRA_BODY:-{\"provider\": {\"only\": [\"anyscale\"]}}}"
DATA_DIR="${DATA_DIR:-$HOME/data/gsm8k}"
LOGGER="${LOGGER:-wandb}"

NUM_NODES=1
# The service holds the inference copy, so the trainer needs only the frozen base model (~70 GB in bf16),
# the adapter and activations: one B200 (180 GB) fits. More GPUs add expert parallelism and speed.
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-1}"
MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024
MAX_TRAINING_STEPS="${MAX_TRAINING_STEPS:-30}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-32}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
MAX_TOKENS_PER_MICROBATCH=8192
MEGATRON_EP="${MEGATRON_EP:-$NUM_GPUS_PER_NODE}"
RUN_NAME="${RUN_NAME:-qwen4_35b_a3b_gsm8k_lora_remote_rollout}"
# LoRA on attention, GatedDeltaNet and the shared expert, not on the 256 routed experts. The service
# downloads the adapter on each new URI: with routed experts, a rank-16 adapter is 2.6 GB (62k tensors)
# instead of 42 MB (620 tensors), and the test service failed to load it.
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-[linear_qkv,linear_proj,in_proj,out_proj,'*.shared_experts.linear_fc1','*.shared_experts.linear_fc2']}"

# fla's TileLang GDN backward aborts on Blackwell; default to Triton.
export FLA_TILELANG="${FLA_TILELANG:-0}"

uv run --isolated --extra megatron -m skyrl.train.entrypoints.main_base \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.strategy=megatron \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.loss_reduction="sequence_mean" \
  trainer.algorithm.off_policy_correction.tis_ratio_type=token \
  trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0 \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  trainer.placement.colocate_all=false \
  trainer.placement.policy_num_nodes=$NUM_NODES \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS_PER_NODE \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=$MEGATRON_EP \
  trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.mtp_num_layers=0 \
  trainer.policy.megatron_config.moe_token_dispatcher_type="alltoall" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity="full" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_method="uniform" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=1 \
  trainer.policy.megatron_config.lora_config.merge_lora=false \
  trainer.policy.model.lora.rank=16 \
  trainer.policy.model.lora.alpha=16 \
  "trainer.policy.model.lora.target_modules=$LORA_TARGET_MODULES" \
  trainer.policy.model.lora.sync_mode=uri \
  trainer.policy.model.lora.publish_uri="$PUBLISH_URI" \
  trainer.policy.optimizer_config.lr=1e-5 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.remove_microbatch_padding=true \
  trainer.fused_lm_head_logprob=true \
  trainer.max_tokens_per_microbatch=$MAX_TOKENS_PER_MICROBATCH \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$MINI_BATCH_SIZE \
  trainer.epochs=1 \
  trainer.max_training_steps=$MAX_TRAINING_STEPS \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.ckpt_interval=-1 \
  trainer.resume_mode=null \
  trainer.ckpt_path="$HOME/ckpts/$RUN_NAME" \
  generator.inference_engine.run_engines_locally=false \
  generator.inference_engine.external_proxy_url="$SERVICE_URL" \
  generator.inference_engine.external_generate_api=completions \
  generator.inference_engine.external_api_key_env="$API_KEY_ENV" \
  generator.inference_engine.external_lora_uri_field="$EXTERNAL_LORA_URI_FIELD" \
  generator.inference_engine.external_extra_body="$EXTERNAL_EXTRA_BODY" \
  generator.inference_engine.served_model_name="$SERVED_MODEL_NAME" \
  generator.inference_engine.enable_prefix_caching=false \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.sampling_params.logprobs=0 \
  generator.batched=true \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  environment.env_class=gsm8k \
  trainer.logger="$LOGGER" \
  trainer.project_name="qwen4_35b_a3b_gsm8k" \
  trainer.run_name="$RUN_NAME" \
  "$@"
