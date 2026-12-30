set -ex

# Reproduces Tmax v1.1's 4B result (Ivison et al., https://arxiv.org/abs/2606.23321): Qwen3.5-4B, full fine-tuning
# with fully async DPPO on Tmax's 13,565 terminal tasks, with Tmax's own agent harness in Daytona sandboxes.
# Uses 4 nodes with 8 B200s each: 1 for training and 3 for inference. Megatron only.
#
# Put DAYTONA_API_KEY and WANDB_API_KEY in an env file that every node can read at the same path (see README.md).
#   uv run --isolated --no-project --with huggingface_hub --with pyyaml \
#     examples/train_integrations/harbor_skycap/tmax/prepare_tmax.py --output-dir /mnt/cluster_storage/tmax/data
#   ENV_FILE=/path/to/tmax.env bash examples/train_integrations/harbor_skycap/tmax/run_tmax.sh
#
# Extra arguments are config overrides. Run it again with the same RUN_NAME to resume from the latest checkpoint.

#-----------------------
# Paths: shared storage, readable from every node
#-----------------------
: "${ENV_FILE:?set ENV_FILE to an env file with DAYTONA_API_KEY and WANDB_API_KEY}"
STORAGE_ROOT="${STORAGE_ROOT:-/mnt/cluster_storage/tmax}"
DATA_DIR="${DATA_DIR:-$STORAGE_ROOT/data}"
RUN_NAME="${RUN_NAME:-tmax-qwen3.5-4b}"
RUN_DIR="$STORAGE_ROOT/runs/$RUN_NAME"
LOGGER="${LOGGER:-wandb}"  # change to "console" to print to stdout

#-----------------------
# Placement
#-----------------------
NUM_TRAIN_NODES="${NUM_TRAIN_NODES:-1}"
NUM_GPUS_PER_TRAIN_NODE="${NUM_GPUS_PER_TRAIN_NODE:-8}"
NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-24}"  # 1 GPU each
MEGATRON_TP=2  # 1 runs out of memory on 80 GB GPUs at this context length

#-----------------------
# Sandboxes
#-----------------------
# Trials in flight. This sets the pace of the run: a step needs 500-800 trials of 5-10 minutes.
MAX_CONCURRENCY="${MAX_CONCURRENCY:-768}"
NUM_SKYCAP_SERVERS=$(( (MAX_CONCURRENCY + 127) / 128 ))
SANDBOX_CPUS=2           # Tmax sets no CPU limit
SANDBOX_MEMORY_MB=4096
VERIFIER_TIMEOUT_SEC=600 # the agent gets each task's own limit, 600 s for Tmax's tasks

#-----------------------
# Tmax's training setup
#-----------------------
MODEL_NAME="Qwen/Qwen3.5-4B"
STEPS="${STEPS:-500}"    # 128,000 episodes at 256 per step
NUM_TASKS_PER_STEP=8
N_SAMPLES_PER_TASK=32
MAX_MODEL_LEN=67584      # Tmax's 2,048-token prompt limit plus its 65,536-token response budget
MAX_TOKENS_PER_TURN=16384
MAX_TURNS=64
LR=1e-6
WEIGHT_DECAY=0.0
DPPO_DELTA=0.1
DPPO_RATIO_CAP=10.0

# Fully async: samples are at most 4 steps old, and groups whose samples all scored the same are replaced.
MAX_STALENESS_STEPS=4
NUM_GENERATION_WORKERS=$(( NUM_TASKS_PER_STEP * (MAX_STALENESS_STEPS + 1) ))  # groups in flight, the maximum

# head_dtype: fp32 logits, matching the trainer's Triton LM head. gdn_prefill_backend: the kernels the trainer uses.
ENGINE_INIT_KWARGS='{"max_model_len": '"$MAX_MODEL_LEN"', "hf_overrides": {"head_dtype": "float32"}, "additional_config": {"gdn_prefill_backend": "triton"}}'

# Tmax's harness, with Harbor held at SkyRL's version. No spaces in these requirements: Ray splits them.
TMAX_COMMIT=2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3
HARNESS=(--with "git+https://github.com/hamishivi/tmax@$TMAX_COMMIT" --with "harbor[daytona,modal]==0.14.0")

uv run --isolated --extra megatron --extra harbor --extra skycap "${HARNESS[@]}" --env-file "$ENV_FILE" \
  -m skyrl.train.entrypoints.main_harbor_skycap \
  data.train_data="['$DATA_DIR/tmax']" \
  trainer.strategy=megatron \
  trainer.policy.model.path="$MODEL_NAME" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.served_model_name="$(basename $MODEL_NAME)" \
  trainer.placement.colocate_all=false \
  trainer.placement.policy_num_nodes=$NUM_TRAIN_NODES \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS_PER_TRAIN_NODE \
  trainer.placement.ref_num_nodes=$NUM_TRAIN_NODES \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS_PER_TRAIN_NODE \
  trainer.policy.megatron_config.tensor_model_parallel_size=$MEGATRON_TP \
  trainer.policy.megatron_config.empty_cuda_cache=true \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity=full \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_method=uniform \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=1 \
  trainer.fused_lm_head_logprob=true \
  trainer.fused_lm_head_logprob_backend=triton \
  trainer.fully_async.enabled=true \
  trainer.fully_async.max_staleness_steps=$MAX_STALENESS_STEPS \
  trainer.fully_async.num_parallel_generation_workers=$NUM_GENERATION_WORKERS \
  trainer.fully_async.sample_full_batch=true \
  trainer.algorithm.policy_loss_type=dppo \
  trainer.algorithm.dppo.delta_low=$DPPO_DELTA \
  trainer.algorithm.dppo.delta_high=$DPPO_DELTA \
  trainer.algorithm.dppo.ratio_cap=$DPPO_RATIO_CAP \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.zero_variance_filter=true \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.max_seq_len=$MAX_MODEL_LEN \
  trainer.policy.optimizer_config.lr=$LR \
  trainer.policy.optimizer_config.weight_decay=$WEIGHT_DECAY \
  trainer.train_batch_size=$NUM_TASKS_PER_STEP \
  trainer.policy_mini_batch_size=$NUM_TASKS_PER_STEP \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.update_epochs_per_batch=1 \
  trainer.epochs=20 \
  trainer.max_training_steps=$STEPS \
  trainer.seed=42 \
  trainer.eval_before_train=false \
  trainer.eval_interval=-1 \
  trainer.ckpt_interval=5 \
  trainer.max_ckpts_to_keep=2 \
  trainer.hf_save_interval=50 \
  trainer.resume_mode=latest \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.export_path="$RUN_DIR/exports" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.logger="$LOGGER" \
  trainer.project_name=skycap-tmax \
  trainer.run_name="$RUN_NAME" \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_TASK \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.top_k=-1 \
  generator.train_timeouts=true \
  generator.require_submission=true \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=false \
  generator.apply_overlong_filtering=false \
  generator.batched=false \
  generator.rate_limit.enabled=true \
  generator.rate_limit.max_concurrency=$MAX_CONCURRENCY \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.gpu_memory_utilization=0.85 \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.engine_init_kwargs="$ENGINE_INIT_KWARGS" \
  skycap.record_dir="$RUN_DIR/skycap" \
  skycap.num_servers=$NUM_SKYCAP_SERVERS \
  skycap.use_raw_content=false \
  harbor_trial_config.trials_dir="$RUN_DIR/trials" \
  harbor_trial_config.agent.name=null \
  harbor_trial_config.agent.import_path=examples.train_integrations.harbor_skycap.tmax.tmax_agent:TmaxTrainingAgent \
  harbor_trial_config.agent.kwargs.max_steps=$MAX_TURNS \
  harbor_trial_config.agent.kwargs.max_tokens=$MAX_TOKENS_PER_TURN \
  harbor_trial_config.verifier.override_timeout_sec=$VERIFIER_TIMEOUT_SEC \
  harbor_trial_config.environment.type=daytona \
  harbor_trial_config.environment.override_cpus=$SANDBOX_CPUS \
  harbor_trial_config.environment.override_memory_mb=$SANDBOX_MEMORY_MB \
  harbor_trial_config.environment.kwargs.labels.run="$RUN_NAME" \
  harbor_trial_config.environment.kwargs.auto_stop_interval_mins=30 \
  harbor_trial_config.environment.kwargs.auto_delete_interval_mins=0 \
  "$@"
