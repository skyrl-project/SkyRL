#!/usr/bin/env bash
# SFT for Granite 4.2-3b with the Megatron backend: full fine-tuning, pure data parallelism.
#
# Default: Alpaca-Cleaned (instruction/input/output), 300 steps, eval loss every 50 steps on a
# held-out slice.
#
#   export WANDB_API_KEY=<your_key_here>   # or LOGGER=console
#   bash examples/train/granite/run_sft_granite4p2_3b_megatron.sh
#
# Packed long-context variant on Tulu 3 (chat `messages`, loss on every assistant turn):
#
#   DATASET=tulu3 bash examples/train/granite/run_sft_granite4p2_3b_megatron.sh
#
# On AMD GPUs, run inside the SkyRL ROCm image with its own Python:
#
#   SKYRL_PYTHON=python bash examples/train/granite/run_sft_granite4p2_3b_megatron.sh
#
# Arguments after the script name are SkyRL overrides and win over the script's own.
set -x

: "${MODEL_NAME:=ibm-granite/granite-4.2-3b}"
: "${DATASET:=alpaca}"  # alpaca or tulu3
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"  # change to "console" to print to stdout
: "${RUN_NAME:=sft_granite4p2_3b_${DATASET}_megatron}"
: "${RUN_DIR:=$HOME/runs/sft/$RUN_NAME}"
: "${SKYRL_PYTHON:=uv run --isolated --extra megatron}"

case "$DATASET" in
  alpaca)
    DATA_ARGS=(
      "train_datasets=['yahma/alpaca-cleaned']"
      "train_dataset_splits=['train[:50000]']"
      "eval_datasets=['yahma/alpaca-cleaned']"
      "eval_dataset_splits=['train[-500:]']"
      max_length=1024
      batch_size=64
      micro_train_batch_size_per_gpu=16
    )
    ;;
  tulu3)
    # Sequences are bin-packed across the batch into micro-batches of up to 16384 tokens.
    DATA_ARGS=(
      "train_datasets=['allenai/tulu-3-sft-mixture']"
      "train_dataset_splits=['train[:50000]']"
      "eval_datasets=['allenai/tulu-3-sft-mixture']"
      "eval_dataset_splits=['train[-500:]']"
      messages_key=messages
      train_on_what=all_assistant_messages
      max_length=4096
      batch_size=64
      micro_train_batch_size_per_gpu=4
      use_sequence_packing=true
      max_tokens_per_microbatch=16384
    )
    ;;
  *)
    echo "DATASET must be alpaca or tulu3, got '$DATASET'" >&2
    exit 1
    ;;
esac

$SKYRL_PYTHON -m skyrl.train.main_sft \
  strategy=megatron \
  model.path="$MODEL_NAME" \
  "${DATA_ARGS[@]}" \
  num_steps=300 \
  eval_interval=50 \
  eval_before_train=true \
  remove_microbatch_padding=true \
  seed=42 \
  optimizer_config.lr=5e-6 \
  optimizer_config.weight_decay=1e-2 \
  optimizer_config.max_grad_norm=1.0 \
  optimizer_config.num_warmup_steps=10 \
  optimizer_config.scheduler=constant_with_warmup \
  placement.num_nodes=1 \
  placement.num_gpus_per_node=$NUM_GPUS \
  megatron_config.tensor_model_parallel_size=1 \
  megatron_config.pipeline_model_parallel_size=1 \
  megatron_config.context_parallel_size=1 \
  logger="$LOGGER" \
  project_name=skyrl_sft \
  run_name="$RUN_NAME" \
  ckpt_path="$RUN_DIR/ckpts" \
  ckpt_interval=0 \
  resume_from="" \
  hf_save_interval=300 \
  export_path="$RUN_DIR/exports" \
  "$@"
