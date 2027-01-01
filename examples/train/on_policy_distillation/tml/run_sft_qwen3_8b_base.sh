set -x

# SFT of Qwen3-8B-Base on 384,000 OpenThoughts3 rows: the starting point of Thinking Machines' on-policy distillation
# (https://thinkingmachines.ai/blog/on-policy-distillation/). Runs 3,000 steps on one 8-GPU node.
#
# uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_base_model.py
# uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_sft_data.py
# bash examples/train/on_policy_distillation/tml/run_sft_qwen3_8b_base.sh
#
# The result is in $EXPORT_PATH/global_step_3000/policy.

BASE_MODEL="${BASE_MODEL:-$HOME/models/qwen3_8b_base_chat}"
TRAIN_DATA="${TRAIN_DATA:-$HOME/data/opd_tml/sft}"
CKPT_PATH="${CKPT_PATH:-$HOME/ckpts/tml_sft_qwen3_8b_base}"
EXPORT_PATH="${EXPORT_PATH:-$HOME/exports/tml_sft_qwen3_8b_base}"
NUM_GPUS="${NUM_GPUS:-8}"
LOGGER=wandb

# Hyperparameters of Thinking Machines' recipe:
# https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/recipes/distillation/off_policy_reasoning.py
NUM_STEPS=3000          # one pass over the data
BATCH_SIZE=128
MAX_LENGTH=16384
LR=1e-4
SCHEDULER=linear        # decays to 0 at the last step
ADAM_BETAS="[0.9,0.95]"
WEIGHT_DECAY=0
MAX_GRAD_NORM=1.0       # not specified by the recipe

uv run --isolated --extra fsdp -m skyrl.train.main_sft \
  strategy=fsdp \
  model.path="$BASE_MODEL" \
  pretokenized_dataset_paths="['$TRAIN_DATA']" \
  max_length=$MAX_LENGTH \
  num_steps=$NUM_STEPS \
  batch_size=$BATCH_SIZE \
  micro_train_batch_size_per_gpu=2 \
  remove_microbatch_padding=true \
  sampler=random \
  seed=42 \
  optimizer_config.lr=$LR \
  optimizer_config.scheduler=$SCHEDULER \
  optimizer_config.num_warmup_steps=0 \
  optimizer_config.adam_betas="$ADAM_BETAS" \
  optimizer_config.weight_decay=$WEIGHT_DECAY \
  optimizer_config.max_grad_norm=$MAX_GRAD_NORM \
  placement.num_nodes=1 \
  placement.num_gpus_per_node=$NUM_GPUS \
  fsdp_config.cpu_offload=false \
  logger="$LOGGER" \
  project_name="opd_tml" \
  run_name="sft_qwen3_8b_base" \
  resume_from=latest \
  ckpt_path="$CKPT_PATH" \
  ckpt_interval=250 \
  max_ckpts_to_keep=1 \
  export_path="$EXPORT_PATH" \
  hf_save_interval=1000 \
  "$@"
