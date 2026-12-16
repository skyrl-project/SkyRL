#!/usr/bin/env bash
# SWE-bench Verified through skycap: mini-swe-agent in Daytona sandboxes, a small text policy, and every
# rollout's exact tokens captured by skycap for training. A long-horizon recipe: tens of turns per rollout.
#
#   SANDBOX_OWNER=<you> bash examples/train_integrations/harbor_skycap/swebench_verified/run_swebench_verified.sh
#
# Defaults: Qwen3-8B on 4 GPUs (Megatron, 4 vLLM engines colocated), 8 tasks x 8 samples per step, 32k context.
# Prepares the tasks once (prepare_tasks.py: the "<15 min fix" instances), then trains EPOCHS passes over
# the chosen tasks: the same tasks every step, so the reward curve shows whether the loop learns.
#
#   MODE=train|screen         train (default), or screen: one pass over the tasks with LR=0, to measure each
#                             task's pass rate and rollout length before choosing TASKS. Summarise either with
#                             rollout_timeline.py on the run's skycap records
#   TASKS=a,b                 task (instance) names; else the first NUM_PROMPTS by name, or with TASK_SEED=<n>
#                             a seeded random NUM_PROMPTS, which spreads a screen over the repositories
#   NUM_PROMPTS, GROUP_SIZE   tasks per step and samples per task (default 8 x 8); their product must be
#                             at least NUM_GPUS
#   EPOCHS, LR                passes over the tasks, learning rate (default 40, 1e-6)
#   DIFFICULTY                the SWE-bench Verified difficulty label to prepare (default "<15 min fix")
#   MAX_CONCURRENCY           trials (so sandboxes) in flight at once (default 64). The Daytona org is
#                             shared: keep it well under what others leave free
#   SANDBOX=daytona|ray       where each trial's sandbox runs (default daytona). ray runs it as a gVisor sandbox on
#                             this run's Ray cluster (skyrl.integration.ray_sandbox): no Daytona key, owner label,
#                             snapshots or snapshot quota. Every node needs Ray's sandbox tools and the Ray commit
#                             of RAY_WHEEL (default: Ray master 78e4b1f713); each sandbox reserves RAY_SANDBOX_CPUS
#                             CPUs (default 0.25) and SANDBOX_MEMORY_MB of the node's memory
#   SANDBOX_OWNER             required for daytona: the `owner` label on every sandbox; `run` is the experiment name
#   SANDBOX_IDLE_MINUTES      Daytona stops a sandbox idle this long and then deletes it (default 30)
#   SANDBOX_CPUS, SANDBOX_MEMORY_MB, SANDBOX_STORAGE_MB   per sandbox (default 1, 4096, 10240)
#   SNAPSHOTS=1|0             start sandboxes from build_snapshots.py's Daytona snapshots (default 1). Without
#                             them every sandbox pulls its image from Docker Hub, which rate-limits a wide run
#   STEP_LIMIT                mini-swe-agent's model calls per trajectory (default 50)
#   MAX_MODEL_LEN             context length, prompt and completions (default 32768)
#   AGENT_TIMEOUT_SEC         wall time per trajectory (default 2400)
#   STRATEGY=megatron|fsdp    the training backend (default megatron); megatron takes MEGATRON_TP, MEGATRON_PP,
#                             MEGATRON_CP and OPTIMIZER_OFFLOAD=1|0 (default 1: optimizer state on the CPU)
#   PACKING=1|0               trainer.remove_microbatch_padding (default 1), with MAX_TOKENS_PER_MICROBATCH
#                             (default -1: one sample per microbatch)
#   SKYCAP_SERVERS, SKYCAP_CPUS   skycap servers and CPUs reserved for each (default 1, 2). CPU only: on a
#                             cluster with a CPU node they need no GPU node
#   RAY_LOCAL=0|1             0 (default) joins the Ray cluster already running, so GPUs on other nodes are
#                             used; 1 starts a private one on this node (which must then have the GPUs)
#   RUN_ROOT, DATA_ROOT       where runs and tasks go. On a multi-node cluster the repo must be at the same
#                             path on every node; RUN_ROOT needs to be on the driver's node only
#   WANDB_ENTITY              the W&B entity to log under, when the key's default one can't create the project
#
# Needs: the GPUs, `DAYTONA_API_KEY=...` in DAYTONA_KEY_FILE, optionally WANDB_API_KEY (or WANDB_KEY_FILE).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO"
HERE=examples/train_integrations/harbor_skycap/swebench_verified
SIBLING=examples/train_integrations/harbor_skycap/swebench_multimodal

#-----------------------
# Knobs
#-----------------------
SANDBOX="${SANDBOX:-daytona}"
case "$SANDBOX" in
  daytona) : "${SANDBOX_OWNER:?set SANDBOX_OWNER, the owner label every sandbox of this run carries}" ;;
  ray) ;;
  *) echo "SANDBOX must be daytona or ray, got $SANDBOX" >&2; exit 1 ;;
esac
RAY_SANDBOX_CPUS="${RAY_SANDBOX_CPUS:-0.25}"
# SANDBOX=ray: by default the job layers on the Ray master wheel with the sandbox fixes (until Ray 2.61).
if [[ "$SANDBOX" == ray ]]; then
  source "$REPO/examples/train_integrations/harbor/ray_sandbox_wheel.sh"
fi
MODE="${MODE:-train}"
DAYTONA_KEY_FILE="${DAYTONA_KEY_FILE:-$HOME/.config/skyrl/daytona.env}"
WANDB_KEY_FILE="${WANDB_KEY_FILE:-$HOME/default/wandb_key.key}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "$MODEL")}"
NUM_PROMPTS="${NUM_PROMPTS:-8}"
GROUP_SIZE="${GROUP_SIZE:-8}"
TASKS="${TASKS:-}"
TASK_SEED="${TASK_SEED:-}"
EPOCHS="${EPOCHS:-40}"
LR="${LR:-1.0e-6}"
DIFFICULTY="${DIFFICULTY:-<15 min fix}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-64}"
SANDBOX_IDLE_MINUTES="${SANDBOX_IDLE_MINUTES:-30}"
SANDBOX_CPUS="${SANDBOX_CPUS:-1}"
SANDBOX_MEMORY_MB="${SANDBOX_MEMORY_MB:-4096}"
SANDBOX_STORAGE_MB="${SANDBOX_STORAGE_MB:-10240}"
SNAPSHOTS="${SNAPSHOTS:-1}"
MINI_SWE_AGENT_VERSION="${MINI_SWE_AGENT_VERSION:-2.4.6}"
AGENT_TIMEOUT_SEC="${AGENT_TIMEOUT_SEC:-2400}"
STEP_LIMIT="${STEP_LIMIT:-50}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
NUM_GPUS="${NUM_GPUS:-4}"
NUM_ENGINES="${NUM_ENGINES:-4}"
TP_SIZE="${TP_SIZE:-1}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.7}"
SKYCAP_SERVERS="${SKYCAP_SERVERS:-1}"
SKYCAP_CPUS="${SKYCAP_CPUS:-2}"
STRATEGY="${STRATEGY:-megatron}"
MEGATRON_TP="${MEGATRON_TP:-1}"
MEGATRON_PP="${MEGATRON_PP:-1}"
MEGATRON_CP="${MEGATRON_CP:-1}"
OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-1}"
PACKING="${PACKING:-1}"
MAX_TOKENS_PER_MICROBATCH="${MAX_TOKENS_PER_MICROBATCH:--1}"
RAY_LOCAL="${RAY_LOCAL:-0}"
DATA_ROOT="${DATA_ROOT:-$HOME/data/swebench_verified}"
TASKS_DIR="$DATA_ROOT/tasks"

case "$MODE" in
  train) ;;
  screen)
    # One pass, no learning: every task's pass rate and rollout length at the starting weights.
    EPOCHS=1
    LR=0
    ;;
  *)
    echo "MODE must be train or screen, got $MODE" >&2
    exit 1
    ;;
esac

EXPERIMENT="swebv-$MODE-$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
RUN_DIR="${RUN_ROOT:-/tmp/harbor/runs}/$EXPERIMENT"
SUBSET_DIR="$RUN_DIR/tasks"

#-----------------------
# Credentials
#-----------------------
if [[ "$SANDBOX" == daytona ]]; then
  [[ -f "$DAYTONA_KEY_FILE" ]] || { echo "no Daytona credentials at $DAYTONA_KEY_FILE" >&2; exit 1; }
  set -a
  # shellcheck disable=SC1090
  source "$DAYTONA_KEY_FILE"
  set +a
  : "${DAYTONA_API_KEY:?$DAYTONA_KEY_FILE must set DAYTONA_API_KEY}"
fi
if [[ -z "${WANDB_API_KEY:-}" && -f "$WANDB_KEY_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$WANDB_KEY_FILE"
  set +a
fi
LOGGER="${LOGGER:-$([[ -n "${WANDB_API_KEY:-}" ]] && echo wandb || echo console)}"
[[ -z "${WANDB_ENTITY:-}" ]] || export WANDB_ENTITY
[[ "$LOGGER" != wandb ]] || export WANDB_API_KEY

#-----------------------
# Data: the tasks once, then this run's subset
#-----------------------
# A finished prepare records the difficulty it kept; a partial one, or one for another difficulty, is rebuilt.
if [[ "$(cat "$TASKS_DIR/.difficulty" 2>/dev/null)" == "$DIFFICULTY" ]]; then
  echo "==> tasks already at $TASKS_DIR"
else
  rm -rf "$TASKS_DIR.partial"
  uv run --isolated --no-project --with "swebench==4.1.0" --with datasets "$HERE/prepare_tasks.py" \
    --output-dir "$TASKS_DIR.partial" --difficulty "$DIFFICULTY" \
    --cpus "$SANDBOX_CPUS" --memory-mb "$SANDBOX_MEMORY_MB" --storage-mb "$SANDBOX_STORAGE_MB"
  echo "$DIFFICULTY" > "$TASKS_DIR.partial/.difficulty"
  rm -rf "$TASKS_DIR"
  mv "$TASKS_DIR.partial" "$TASKS_DIR"
fi
mkdir -p "$SUBSET_DIR"
if [[ -n "$TASKS" ]]; then
  IFS=, read -r -a tasks <<< "$TASKS"
  tasks=("${tasks[@]/#/$TASKS_DIR/}")
else
  mapfile -t tasks < <(find "$TASKS_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
  if [[ -n "$TASK_SEED" ]]; then
    mapfile -t tasks < <(printf '%s\n' "${tasks[@]}" | python3 -c '
import random, sys
lines = sys.stdin.read().split()
random.Random(int(sys.argv[1])).shuffle(lines)
print("\n".join(lines))' "$TASK_SEED")
  fi
  tasks=("${tasks[@]:0:$NUM_PROMPTS}")
fi
for task in "${tasks[@]}"; do
  [[ -d "$task" ]] || { echo "no task at $task" >&2; exit 1; }
  ln -s "$task" "$SUBSET_DIR/$(basename "$task")"
done
NUM_PROMPTS="${#tasks[@]}"
if (( NUM_PROMPTS * GROUP_SIZE < NUM_GPUS )); then
  echo "NUM_PROMPTS x GROUP_SIZE ($NUM_PROMPTS x $GROUP_SIZE) must be at least NUM_GPUS ($NUM_GPUS): every GPU trains a row" >&2
  exit 1
fi
# mini-swe-agent's config with this run's step limit. The sibling recipe's config: text-based actions, the
# command counted only after </think>. Its image pattern matches nothing in these text-only tasks.
AGENT_CONFIG="$RUN_DIR/mini_swe_agent.yaml"
sed "s/^  step_limit: [0-9]*$/  step_limit: $STEP_LIMIT/" "$SIBLING/mini_swe_agent_textbased.yaml" > "$AGENT_CONFIG"
grep -q "^  step_limit: $STEP_LIMIT$" "$AGENT_CONFIG" || { echo "could not set step_limit in $AGENT_CONFIG" >&2; exit 1; }
echo "==> $MODE: $NUM_PROMPTS tasks x $GROUP_SIZE samples, $EPOCHS passes, LR $LR, at most $MAX_CONCURRENCY sandboxes at once"
if [[ "$SANDBOX" == ray ]]; then
  echo "==> Ray sandboxes on this run's Ray cluster, each reserving $RAY_SANDBOX_CPUS CPU and $SANDBOX_MEMORY_MB MB"
  SANDBOX_ARGS=(
    harbor_trial_config.environment.import_path=skyrl.integration.ray_sandbox.harbor_env:RaySandboxEnvironment
    harbor_trial_config.environment.kwargs.reserve_cpus="$RAY_SANDBOX_CPUS"
  )
elif [[ "$SNAPSHOTS" == 1 ]]; then
  echo "==> sandboxes labelled owner=$SANDBOX_OWNER run=$EXPERIMENT, deleted after ${SANDBOX_IDLE_MINUTES}m idle"
  # build_snapshots.py --name swebv names each snapshot after the sandbox size and the task; Harbor fills in {name}.
  SNAPSHOT_PREFIX="swebv-c${SANDBOX_CPUS}m$((SANDBOX_MEMORY_MB / 1024))d$((SANDBOX_STORAGE_MB / 1024))-"
  echo "==> sandboxes start from snapshots ${SNAPSHOT_PREFIX}<task> (build them with $SIBLING/build_snapshots.py --name swebv)"
  SANDBOX_ARGS=(harbor_trial_config.environment.kwargs.snapshot_template_name="${SNAPSHOT_PREFIX}{name}")
else
  echo "==> sandboxes labelled owner=$SANDBOX_OWNER run=$EXPERIMENT, deleted after ${SANDBOX_IDLE_MINUTES}m idle"
  SANDBOX_ARGS=()
fi
if [[ "$SANDBOX" == daytona ]]; then
  SANDBOX_ARGS+=(
    harbor_trial_config.environment.kwargs.labels.owner="$SANDBOX_OWNER"
    harbor_trial_config.environment.kwargs.labels.project=skyrl-swebv
    harbor_trial_config.environment.kwargs.labels.run="$EXPERIMENT"
    harbor_trial_config.environment.kwargs.auto_stop_interval_mins="$SANDBOX_IDLE_MINUTES"
    harbor_trial_config.environment.kwargs.auto_delete_interval_mins=0
  )
fi
case "$PACKING" in
  0) REMOVE_MICROBATCH_PADDING=false ;;
  1) REMOVE_MICROBATCH_PADDING=true ;;
  *) echo "PACKING must be 0 or 1, got $PACKING" >&2; exit 1 ;;
esac
case "$STRATEGY" in
  fsdp) STRATEGY_ARGS=() ;;
  megatron)
    if [[ "$MEGATRON_CP" != 1 && "$PACKING" != 1 ]]; then
      echo "MEGATRON_CP=$MEGATRON_CP needs PACKING=1" >&2
      exit 1
    fi
    STRATEGY_ARGS=(
      trainer.policy.megatron_config.tensor_model_parallel_size="$MEGATRON_TP"
      trainer.policy.megatron_config.pipeline_model_parallel_size="$MEGATRON_PP"
      trainer.policy.megatron_config.context_parallel_size="$MEGATRON_CP"
      trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity=full
      trainer.policy.megatron_config.transformer_config_kwargs.recompute_method=uniform
      trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=1
      # The logprob pass on a long row OOMs materializing the full [B, S, vocab/TP] logits.
      trainer.fused_lm_head_logprob=true
    )
    if [[ "$OPTIMIZER_OFFLOAD" == 1 ]]; then
      STRATEGY_ARGS+=(
        trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=true
        trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=1.0
        trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer=true
        trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d=true
      )
    fi
    ;;
  *)
    echo "STRATEGY must be megatron or fsdp, got $STRATEGY" >&2
    exit 1
    ;;
esac

#-----------------------
# Ray
#-----------------------
if [[ "$RAY_LOCAL" == 1 ]]; then
  # A fresh local Ray cluster. Workspaces (Anyscale) export Ray event settings a local cluster can't serve:
  # it segfaults in the event aggregator about a second after ray.init.
  export RAY_ADDRESS=local
  export RAY_enable_ray_event=0
  export RAY_enable_core_worker_ray_event_to_aggregator=0
else
  echo "==> joining the running Ray cluster (RAY_LOCAL=1 starts a private one instead)"
fi
echo "==> experiment $EXPERIMENT in $RUN_DIR"

#-----------------------
# Run
#-----------------------
UV_WITH=()
if [[ "$SANDBOX" == ray ]]; then
  # The Ray sandbox environment reads the task Dockerfile's WORKDIR with Harbor's parse_dockerfile_workdir,
  # which imports dockerfile_parse; the harbor extra does not install it on this branch.
  UV_WITH+=(--with "dockerfile-parse>=2.0.1")
fi
if [[ -n "${RAY_WHEEL:-}" ]]; then
  # No spaces: Ray's uv hook rejoins the uv run arguments without quoting (ray-project/ray#68156).
  UV_WITH+=(--with "ray[default]@$RAY_WHEEL")
fi
uv run --isolated --extra "$STRATEGY" --extra harbor --extra skycap "${UV_WITH[@]}" \
  -m examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap \
  data.train_data="['$SUBSET_DIR']" \
  trainer.policy.model.path="$MODEL" \
  generator.inference_engine.served_model_name="$SERVED_MODEL_NAME" \
  trainer.project_name=skycap-swebench-verified \
  trainer.run_name="$EXPERIMENT" \
  trainer.logger="$LOGGER" \
  trainer.export_path="$RUN_DIR/exports" \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.resume_mode=none \
  harbor_trial_config.trials_dir="$RUN_DIR/trials" \
  harbor_trial_config.agent.name=mini-swe-agent \
  harbor_trial_config.agent.override_timeout_sec="$AGENT_TIMEOUT_SEC" \
  harbor_trial_config.agent.kwargs.config_file="$AGENT_CONFIG" \
  harbor_trial_config.agent.kwargs.version="$MINI_SWE_AGENT_VERSION" \
  harbor_trial_config.environment.override_cpus="$SANDBOX_CPUS" \
  harbor_trial_config.environment.override_memory_mb="$SANDBOX_MEMORY_MB" \
  harbor_trial_config.environment.override_storage_mb="$SANDBOX_STORAGE_MB" \
  skycap.record_dir="$RUN_DIR/skycap" \
  skycap.num_servers="$SKYCAP_SERVERS" \
  skycap.num_cpus_per_server="$SKYCAP_CPUS" \
  skycap.exposure.type=cloudflare \
  skycap.train_paths=final \
  generator.merge_stepwise_output=false \
  generator.step_wise_trajectories=true \
  generator.apply_overlong_filtering=true \
  generator.batched=false \
  generator.rate_limit.enabled=true \
  generator.rate_limit.max_concurrency="$MAX_CONCURRENCY" \
  generator.n_samples_per_prompt="$GROUP_SIZE" \
  generator.sampling_params.temperature=1.0 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.num_engines="$NUM_ENGINES" \
  generator.inference_engine.tensor_parallel_size="$TP_SIZE" \
  generator.inference_engine.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.engine_init_kwargs.max_model_len="$MAX_MODEL_LEN" \
  generator.inference_engine.engine_init_kwargs.max_num_seqs="$MAX_NUM_SEQS" \
  trainer.epochs="$EPOCHS" \
  trainer.train_batch_size="$NUM_PROMPTS" \
  trainer.policy_mini_batch_size="$NUM_PROMPTS" \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.remove_microbatch_padding="$REMOVE_MICROBATCH_PADDING" \
  trainer.max_tokens_per_microbatch="$MAX_TOKENS_PER_MICROBATCH" \
  trainer.eval_before_train=false \
  trainer.eval_interval=-1 \
  trainer.update_epochs_per_batch=1 \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.max_seq_len="$MAX_MODEL_LEN" \
  trainer.policy.optimizer_config.lr="$LR" \
  trainer.strategy="$STRATEGY" \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node="$NUM_GPUS" \
  trainer.placement.ref_num_gpus_per_node="$NUM_GPUS" \
  "${STRATEGY_ARGS[@]}" \
  "${SANDBOX_ARGS[@]}" \
  "$@" 2>&1 | tee "$RUN_DIR/run.log"

echo
echo "==> done: $EXPERIMENT"
echo "    skycap records: $RUN_DIR/skycap"
echo "    Harbor trials:  $RUN_DIR/trials"
echo "    timeline:       uv run --isolated --extra skycap python examples/train_integrations/harbor_skycap/rollout_timeline.py $RUN_DIR/skycap"
[[ "$SANDBOX" != daytona ]] || echo "    leftover sandboxes: labelled owner=$SANDBOX_OWNER run=$EXPERIMENT, deleted after ${SANDBOX_IDLE_MINUTES}m idle"
