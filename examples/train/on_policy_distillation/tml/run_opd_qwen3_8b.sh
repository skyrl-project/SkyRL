set -x

# On-policy distillation following Thinking Machines (https://thinkingmachines.ai/blog/on-policy-distillation/), eval
# on AIME 2024. Student: Qwen3-8B-Base after run_sft_qwen3_8b_base.sh. Teacher: Qwen3-8B.
#
# The student takes NUM_STUDENT_GPUS GPUs of one node (colocated engines + FSDP), and the job launches the teacher on
# NUM_TEACHER_GPUS others in the Ray cluster. For a single 8-GPU node, set NUM_STUDENT_GPUS=4.
#
# uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_opd_data.py
# bash examples/train/on_policy_distillation/tml/run_opd_qwen3_8b.sh

DATA_DIR="${DATA_DIR:-$HOME/data/opd_tml}"
STUDENT_MODEL="${STUDENT_MODEL:-$HOME/exports/tml_sft_qwen3_8b_base/global_step_3000/policy}"
TEACHER_MODEL="Qwen/Qwen3-8B"
CKPT_PATH="${CKPT_PATH:-$HOME/ckpts/tml_opd_qwen3_8b}"
EXPORT_PATH="${EXPORT_PATH:-$HOME/exports/tml_opd_qwen3_8b}"
NUM_STUDENT_GPUS="${NUM_STUDENT_GPUS:-8}"
NUM_TEACHER_GPUS="${NUM_TEACHER_GPUS:-4}"
LOGGER=wandb

# Hyperparameters of Thinking Machines' recipe:
# https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/recipes/distillation/on_policy_distillation.py
NUM_STEPS=150
TRAIN_BATCH_SIZE=512    # prompts per step
N_SAMPLES_PER_PROMPT=4
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=4096
TEMPERATURE=1.0
KL_COEF=1.0
LR=5e-5
ADAM_BETAS="[0.9,0.95]"
WEIGHT_DECAY=0
MAX_GRAD_NORM=1.0       # not specified by the recipe

# Eval params. The sampling is the rollouts', at a length that fits Qwen3-8B's 40,960-token context.
EVAL_INTERVAL="${EVAL_INTERVAL:-25}"
EVAL_N_SAMPLES_PER_PROMPT="${EVAL_N_SAMPLES_PER_PROMPT:-32}"
EVAL_MAX_RESPONSE_LENGTH=38912

uv run --isolated --extra fsdp -m examples.train.on_policy_distillation.main_opd_recipes \
  data.train_data="['$DATA_DIR/deepmath_train.parquet']" \
  data.val_data="['$DATA_DIR/aime24.parquet']" \
  environment.env_class=opd_math \
  trainer.policy.model.path="$STUDENT_MODEL" \
  trainer.teacher.backend=skyrl \
  trainer.teacher.model="$TEACHER_MODEL" \
  trainer.teacher.inference_engine.num_engines=$NUM_TEACHER_GPUS \
  trainer.teacher.inference_engine.tensor_parallel_size=1 \
  trainer.teacher.inference_engine.engine_init_kwargs.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1)) \
  trainer.teacher.max_concurrency=$((16 * NUM_TEACHER_GPUS)) \
  trainer.algorithm.opd.kl_coef=$KL_COEF \
  trainer.algorithm.opd.use_task_reward=false \
  trainer.algorithm.opd.topk_metrics.num_rows=64 \
  trainer.algorithm.opd.topk_metrics.top_k=16 \
  trainer.algorithm.policy_loss_type=importance_sampling \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.max_seq_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
  trainer.strategy=fsdp \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NUM_STUDENT_GPUS \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.num_engines=$NUM_STUDENT_GPUS \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.gpu_memory_utilization=0.8 \
  generator.inference_engine.engine_init_kwargs.max_model_len=$((MAX_PROMPT_LENGTH + EVAL_MAX_RESPONSE_LENGTH + 1)) \
  generator.batched=false \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  generator.sampling_params.temperature=$TEMPERATURE \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.top_k=-1 \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.eval_n_samples_per_prompt=$EVAL_N_SAMPLES_PER_PROMPT \
  generator.eval_sampling_params.temperature=$TEMPERATURE \
  generator.eval_sampling_params.top_p=1.0 \
  generator.eval_sampling_params.top_k=-1 \
  generator.eval_sampling_params.max_generate_length=$EVAL_MAX_RESPONSE_LENGTH \
  trainer.epochs=1 \
  trainer.max_training_steps=$NUM_STEPS \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$TRAIN_BATCH_SIZE \
  trainer.update_epochs_per_batch=1 \
  trainer.micro_train_batch_size_per_gpu=2 \
  trainer.micro_forward_batch_size_per_gpu=4 \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  trainer.policy.optimizer_config.lr=$LR \
  trainer.policy.optimizer_config.scheduler=constant_with_warmup \
  trainer.policy.optimizer_config.num_warmup_steps=0 \
  trainer.policy.optimizer_config.adam_betas="$ADAM_BETAS" \
  trainer.policy.optimizer_config.weight_decay=$WEIGHT_DECAY \
  trainer.policy.optimizer_config.max_grad_norm=$MAX_GRAD_NORM \
  trainer.eval_before_train=true \
  trainer.eval_interval=$EVAL_INTERVAL \
  trainer.eval_batch_size=1024 \
  trainer.logger="$LOGGER" \
  trainer.project_name="opd_tml" \
  trainer.run_name="opd_qwen3_8b" \
  trainer.resume_mode=latest \
  trainer.ckpt_path="$CKPT_PATH" \
  trainer.ckpt_interval=10 \
  trainer.max_ckpts_to_keep=2 \
  trainer.export_path="$EXPORT_PATH" \
  trainer.hf_save_interval=50 \
  "$@"
