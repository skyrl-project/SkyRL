set -x

# Multi-teacher on-policy distillation (MOPD) following M2RL (https://arxiv.org/abs/2602.12566), eval on AIME 2024 and
# 2025. Student: M2RL-SFT. Teachers: the RL experts trained from it for math, coding and instruction following. Each
# prompt is graded by the teacher named in its skyrl_mopd_domain column.
#
# The student takes NUM_STUDENT_GPUS GPUs of one node (colocated engines + FSDP), and the job launches the teachers on
# other GPUs in the Ray cluster: 16 GPUs in all. For a single 8-GPU node, set
# NUM_STUDENT_GPUS=4 NUM_MATH_GPUS=2 NUM_CODE_GPUS=1 NUM_IF_GPUS=1.
#
# uv run --isolated --extra fsdp examples/train/on_policy_distillation/mopd/prepare_data.py
# bash examples/train/on_policy_distillation/mopd/run_mopd_m2rl.sh

DATA_DIR="${DATA_DIR:-$HOME/data/opd_mopd}"
STUDENT_MODEL="Jackwang111/M2RL-SFT"
MATH_TEACHER="Jackwang111/M2RL-RL_Math"
CODE_TEACHER="Jackwang111/M2RL-RL_Coding"
IF_TEACHER="Jackwang111/M2RL-RL_IF"
CKPT_PATH="${CKPT_PATH:-$HOME/ckpts/mopd_m2rl}"
EXPORT_PATH="${EXPORT_PATH:-$HOME/exports/mopd_m2rl}"
NUM_STUDENT_GPUS="${NUM_STUDENT_GPUS:-8}"
NUM_MATH_GPUS="${NUM_MATH_GPUS:-4}"
NUM_CODE_GPUS="${NUM_CODE_GPUS:-2}"
NUM_IF_GPUS="${NUM_IF_GPUS:-2}"
LOGGER=wandb

# Hyperparameters of M2RL's multi-teacher OPD: appendix A of the paper, and
# https://github.com/Mosi-AI/M2RL/blob/c94ce97ce7f2e0f2800e6dd8c20667f00ca223d4/M2RL/slime/scripts/multi_teacher_opd.sh
NUM_STEPS=300
TRAIN_BATCH_SIZE=256    # prompts per step
N_SAMPLES_PER_PROMPT=4
MAX_PROMPT_LENGTH=2048
MAX_RESPONSE_LENGTH=16384
TEMPERATURE=1.0
KL_COEF=1.0
LR=1e-6
ADAM_BETAS="[0.9,0.98]"
WEIGHT_DECAY=0.1
MAX_GRAD_NORM=1.0

# Eval params
EVAL_INTERVAL="${EVAL_INTERVAL:-5}"
EVAL_N_SAMPLES_PER_PROMPT="${EVAL_N_SAMPLES_PER_PROMPT:-8}"
EVAL_MAX_RESPONSE_LENGTH=32768
EVAL_TEMPERATURE=0.6
EVAL_TOP_P=0.95

# A teacher scores prompt + response and generates one token it discards.
TEACHER_MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))

uv run --isolated --extra fsdp -m examples.train.on_policy_distillation.main_opd_recipes \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/aime24.parquet','$DATA_DIR/aime25.parquet']" \
  environment.env_class=opd_math \
  trainer.policy.model.path="$STUDENT_MODEL" \
  trainer.algorithm.opd.route_key=skyrl_mopd_domain \
  trainer.teachers.math.backend=skyrl \
  trainer.teachers.math.model="$MATH_TEACHER" \
  trainer.teachers.math.inference_engine.num_engines=$NUM_MATH_GPUS \
  trainer.teachers.math.inference_engine.tensor_parallel_size=1 \
  trainer.teachers.math.inference_engine.engine_init_kwargs.max_model_len=$TEACHER_MAX_MODEL_LEN \
  trainer.teachers.math.max_concurrency=$((16 * NUM_MATH_GPUS)) \
  trainer.teachers.code.backend=skyrl \
  trainer.teachers.code.model="$CODE_TEACHER" \
  trainer.teachers.code.inference_engine.num_engines=$NUM_CODE_GPUS \
  trainer.teachers.code.inference_engine.tensor_parallel_size=1 \
  trainer.teachers.code.inference_engine.engine_init_kwargs.max_model_len=$TEACHER_MAX_MODEL_LEN \
  trainer.teachers.code.max_concurrency=$((16 * NUM_CODE_GPUS)) \
  trainer.teachers.if.backend=skyrl \
  trainer.teachers.if.model="$IF_TEACHER" \
  trainer.teachers.if.inference_engine.num_engines=$NUM_IF_GPUS \
  trainer.teachers.if.inference_engine.tensor_parallel_size=1 \
  trainer.teachers.if.inference_engine.engine_init_kwargs.max_model_len=$TEACHER_MAX_MODEL_LEN \
  trainer.teachers.if.max_concurrency=$((16 * NUM_IF_GPUS)) \
  trainer.algorithm.opd.kl_coef=$KL_COEF \
  trainer.algorithm.opd.use_task_reward=false \
  trainer.algorithm.opd.topk_metrics.num_rows=64 \
  trainer.algorithm.opd.topk_metrics.top_k=16 \
  trainer.algorithm.policy_loss_type=importance_sampling \
  trainer.algorithm.loss_reduction=sequence_mean \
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
  generator.eval_sampling_params.temperature=$EVAL_TEMPERATURE \
  generator.eval_sampling_params.top_p=$EVAL_TOP_P \
  generator.eval_sampling_params.top_k=-1 \
  generator.eval_sampling_params.max_generate_length=$EVAL_MAX_RESPONSE_LENGTH \
  trainer.epochs=2 \
  trainer.max_training_steps=$NUM_STEPS \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$TRAIN_BATCH_SIZE \
  trainer.update_epochs_per_batch=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.micro_forward_batch_size_per_gpu=2 \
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
  trainer.project_name="opd_mopd" \
  trainer.run_name="mopd_m2rl" \
  trainer.resume_mode=latest \
  trainer.ckpt_path="$CKPT_PATH" \
  trainer.ckpt_interval=10 \
  trainer.max_ckpts_to_keep=2 \
  trainer.export_path="$EXPORT_PATH" \
  trainer.hf_save_interval=50 \
  "$@"
