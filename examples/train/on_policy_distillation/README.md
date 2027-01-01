# On-Policy Distillation

This example trains models via On-Policy Distillation (following the
[Thinking Machines on-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) blog post).
In on-policy distillation (OPD), a student trains on its own rollouts while a frozen teacher grades every
token: the advantage is the per-token reverse KL, `log π_teacher − log π_student`.

## Quickstart

```bash
# Qwen3-4B-Base student, DAPO-17k prompts, AIME24 eval. The job launches the teacher
# (Qwen3-32B, TP=4) on 4 GPUs of an 8-GPU node, next to the student's 4.
bash examples/train/algorithms/dapo/prepare_dapo_data.sh
bash examples/train/on_policy_distillation/run_on_policy_distill_math_qwen3_4b.sh
```

## Reproducing Thinking Machines' result (`tml/`)

SFT Qwen3-8B-Base on OpenThoughts3, then distill it from Qwen3-8B on DeepMath prompts, with the hyperparameters of
Thinking Machines' recipe.

```bash
# 1. Qwen3-8B-Base, packaged with Qwen3-8B's tokenizer, end tokens and context length
uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_base_model.py

# 2. SFT: 3,000 steps on 8 GPUs
uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_sft_data.py
bash examples/train/on_policy_distillation/tml/run_sft_qwen3_8b_base.sh

# 3. OPD: 150 steps on 12 GPUs, 8 for the student and 4 for the teacher
uv run --isolated --extra fsdp examples/train/on_policy_distillation/tml/prepare_opd_data.py
bash examples/train/on_policy_distillation/tml/run_opd_qwen3_8b.sh
```

To skip the SFT, start from [our SFT checkpoint](https://huggingface.co/kyuds/opd-blog-v2/tree/main/sft_1a_qwen3_8b_base_ot3):

```bash
uv run --isolated --extra fsdp hf download kyuds/opd-blog-v2 --include "sft_1a_qwen3_8b_base_ot3/*" --local-dir $HOME/models
STUDENT_MODEL=$HOME/models/sft_1a_qwen3_8b_base_ot3 bash examples/train/on_policy_distillation/tml/run_opd_qwen3_8b.sh
```

AIME 2024 accuracy during OPD at the script's evaluation settings (temperature 1.0, 32 samples per problem):

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 |
|---|---|---|---|---|---|---|---|
| Accuracy (%) | 60.5 | 70.3 | 68.8 | 70.8 | 68.8 | 68.5 | 69.6 |

On B200s, an SFT step takes about 40 seconds, an OPD step about 5 minutes and an evaluation up to 40. `EVAL_INTERVAL` and
`EVAL_N_SAMPLES_PER_PROMPT` change how often and how precisely the run evaluates.

## Multi-teacher distillation (`mopd/`)

Distill three RL experts of the [M2RL paper](https://arxiv.org/abs/2602.12566) (math, coding, instruction following)
into the SFT model they were trained from. Each prompt's `skyrl_mopd_domain` column names the teacher that grades it.

```bash
# 300 steps on 16 GPUs: 8 for the student, 4 for the math teacher, 2 each for the coding and instruction teachers
uv run --isolated --extra fsdp examples/train/on_policy_distillation/mopd/prepare_data.py
bash examples/train/on_policy_distillation/mopd/run_mopd_m2rl.sh
```

The script evaluates on AIME only. On all six benchmarks, scored after training, the student ends close to or above the
expert of each domain:

| | Student at start | Expert | Student after MOPD |
|---|---|---|---|
| AIME 2024 / 2025 | 56.5 / 43.5 | 82.3 / 75.8 | 82.6 / 75.2 |
| LiveCodeBench v5 / v6 | 57.5 / 48.9 | 61.7 / 55.0 | 63.3 / 56.5 |
| IFEval / IFBench | 78.0 / 45.0 | 91.5 / 68.3 | 91.4 / 67.7 |

On H100s, a training step takes about 20 minutes and an evaluation about 17. On a single 8-GPU node, a step takes about
35 minutes.

## Running the recipes

- The jobs connect to a running Ray cluster, or start one on the local machine. Models, data and checkpoints default to
  `$HOME`; on a multi-node cluster, point the path variables at the top of each script to storage every node can read.
- Each script documents the variables that fit it on a single 8-GPU node.
- Extra arguments are config overrides. For a quick check of the setup that saves no checkpoint:

```bash
bash examples/train/on_policy_distillation/tml/run_opd_qwen3_8b.sh \
  trainer.max_training_steps=2 trainer.train_batch_size=8 trainer.policy_mini_batch_size=8 \
  generator.eval_n_samples_per_prompt=1 generator.eval_sampling_params.max_generate_length=512 \
  trainer.ckpt_interval=-1 trainer.hf_save_interval=-1 trainer.logger=console
```

## Teacher backends

`trainer.teacher.backend` picks where the teacher runs. Each backend reads only its own fields.

**`skyrl` (default).** The job launches the teacher's vLLM deployment on its own GPUs, on top of the
student's, and drives it like the student's engines. Set `max_model_len` to cover prompt + response + 1;
unset, vLLM uses the model's native context.

```bash
uv run --isolated --extra fsdp -m skyrl.train.entrypoints.main_opd \
  trainer.teacher.model=Qwen/Qwen3-32B \
  trainer.teacher.inference_engine.num_engines=1 \
  trainer.teacher.inference_engine.tensor_parallel_size=4 \
  trainer.teacher.inference_engine.engine_init_kwargs.max_model_len=10241 \
  ...
```

**`vllm`.** One vLLM endpoint you run per teacher model: a single server, or a router in front of several.
It is scored through `/v1/completions` with `prompt_logprobs`, and its `max_model_len` must cover
prompt + response + 1.

```bash
uv run --isolated --extra fsdp -m skyrl.train.entrypoints.main_opd \
  trainer.teacher.backend=vllm \
  trainer.teacher.model=Qwen/Qwen3-32B \
  trainer.teacher.server_url=http://teacher-host:8000 \
  ...
```

## Configuration

Every OPD field is documented in `skyrl/train/opd/config.py`.

## Metrics

`<name>` is the teacher's name in `trainer.teachers`, or `_` for a single `trainer.teacher`.

- `opd/teacher/<name>/reverse_kl`: approaches 0 as the student matches the teacher.
- `opd/teacher/<name>/reverse_kl_abs_max`: the largest per-token reverse KL in the batch.
- `opd/teacher/<name>/adv_rl_abs_mean`, `opd/teacher/<name>/adv_opd_abs_mean`: the scale of the reward term and
  the teacher term, for tuning `kl_coef` when `trainer.algorithm.opd.use_task_reward=true`.
- `opd/teacher_time_exposed`: seconds the step waited on the teacher after the last rollout came back.
- `opd/teacher/<name>/time_per_row_mean`: mean time to score one prompt's group.

## Caveats

- The student and the teacher must share a tokenizer: the teacher scores the student's token ids verbatim.
- With `use_task_reward=true`, a z-scored GRPO advantage (order 1 per token) is added to a log-probability
  difference (0.01–1 nats per token). `kl_coef` trades them off.
- A failed teacher request fails the batch after the client's retries.
- Step-wise trajectories and top-k distillation losses are not supported yet.
