#!/usr/bin/env bash
# Colocated GRPO training+generation for Granite 4.2-3b on GSM8K with Megatron, full fine-tuning.
# Megatron TP=1 (pure data parallel) and one vLLM engine per GPU.
#
#   uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
#   export WANDB_API_KEY=<your_key_here>   # or LOGGER=console
#   bash examples/train/granite/run_gsm8k_granite4p2_3b.sh
#
# On AMD GPUs, run inside the SkyRL ROCm image with its own Python (`uv run --isolated` would resolve
# CUDA wheels):
#
#   SKYRL_PYTHON=python bash examples/train/granite/run_gsm8k_granite4p2_3b.sh
#
# Arguments after the script name are SkyRL overrides and win over the script's own.
set -x

: "${MODEL_NAME:=ibm-granite/granite-4.2-3b}"
: "${DATA_DIR:=$HOME/data/gsm8k}"
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"  # change to "console" to print to stdout
: "${RUN_NAME:=gsm8k_granite4p2_3b_megatron}"
: "${RUN_DIR:=$HOME/runs/gsm8k/$RUN_NAME}"
: "${SKYRL_PYTHON:=uv run --isolated --extra megatron}"

# Each policy update has MINI_BATCH_SIZE * N_SAMPLES_PER_PROMPT sequences, which must divide evenly
# over the NUM_GPUS data-parallel ranks.
: "${TRAIN_BATCH_SIZE:=1024}"
: "${MINI_BATCH_SIZE:=256}"
N_SAMPLES_PER_PROMPT=5

# Granite 4.2 thinks before it answers (the chat template opens a <think> block), so responses need
# more room than GSM8K's usual 1024 tokens.
MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=2048

$SKYRL_PYTHON -m skyrl.train.entrypoints.main_base \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.policy.model.path="$MODEL_NAME" \
  trainer.strategy=megatron \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS \
  generator.inference_engine.num_engines=$NUM_GPUS \
  generator.inference_engine.tensor_parallel_size=1 \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.ref.megatron_config.tensor_model_parallel_size=1 \
  trainer.ref.megatron_config.pipeline_model_parallel_size=1 \
  trainer.ref.megatron_config.context_parallel_size=1 \
  trainer.epochs=20 \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=true \
  trainer.eval_interval=5 \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$MINI_BATCH_SIZE \
  trainer.micro_forward_batch_size_per_gpu=16 \
  trainer.micro_train_batch_size_per_gpu=16 \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.eval_sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.algorithm.use_kl_loss=true \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.gpu_memory_utilization=0.5 \
  generator.batched=true \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  environment.env_class=gsm8k \
  trainer.logger="$LOGGER" \
  trainer.project_name="gsm8k" \
  trainer.run_name="$RUN_NAME" \
  trainer.resume_mode=null \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.export_path="$RUN_DIR/exports" \
  "$@"
