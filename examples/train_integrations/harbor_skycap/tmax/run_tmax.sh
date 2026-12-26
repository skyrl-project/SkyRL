#!/usr/bin/env bash
# Tmax through skycap: Tmax's own harness (Vanillux2) drives Daytona sandboxes, trains on Tmax's 13,565
# terminal tasks and evaluates on TB-Lite, as Tmax does (Ivison et al., arXiv 2606.23321). Megatron only.
#
#   SANDBOX_OWNER=<you> bash examples/train_integrations/harbor_skycap/tmax/run_tmax.sh [extra overrides...]
#
# Defaults: Tmax's 4B run: Qwen3.5-4B, full fine-tuning at LR 1e-6, an FP32 LM head, DPPO at 0.1, token-level loss,
# no top-k, 8 tasks x 32 samples per step, 500 steps, a 67,584-token context; TB-Lite x 1 before the first step and
# after the last. It runs on 2 GPUs colocated unless NUM_NODES and NUM_GPUS say otherwise. A smoke run on a small
# machine: MODEL=Qwen/Qwen3.5-2B GROUP_SIZE=8 STEPS=16 MAX_MODEL_LEN=65536. Prepares the tasks once (prepare_tmax.py)
# under DATA_ROOT.
#
#   MODEL                      the policy (default Qwen/Qwen3.5-4B, Tmax's 4B base: hamishivi/Qwen3.5-4B has the same
#                              weights); skycap needs a renderer for its exact name
#   LORA_RANK, LORA_ALPHA      LoRA rank and alpha (default 0: full fine-tuning, as Tmax; alpha 32)
#   LR                         learning rate (default 1e-6 for full fine-tuning, as Tmax; 1e-4 with LoRA)
#   NUM_PROMPTS, GROUP_SIZE    tasks per step and samples per task (default 8 x 32, as Tmax)
#   STEPS                      training steps (default 500: Tmax's 128,000 episodes at 256 per step); tasks are drawn
#                              from all of Tmax, shuffled with SEED
#   SEED                       the trainer's seed, which also fixes the task order (default 42)
#   MAX_MODEL_LEN              context length, prompt and completions (default 67584: Tmax's 2,048-token prompt limit
#                              plus its 65,536-token response budget)
#   TURN_TOKENS, AGENT_STEPS   Vanillux2's max tokens per reply and model calls per trial (default 16384, 64)
#   AGENT_TIMEOUT_SEC          wall time per trial (default: the task's own, 600 s for Tmax)
#   VERIFIER_TIMEOUT_SEC       the verifier's time limit (default 600, Tmax's test_timeout; the tasks' own is 300)
#   SANDBOX_CPUS, SANDBOX_MEMORY_MB   sandbox size (default 2 CPUs and 4096 MB, as Tmax's Docker sandboxes for
#                              memory). Tmax sets no CPU limit; the tasks' own is 1 CPU. 2 doubles that while keeping
#                              the shared Daytona org's total in reach; raise it if the org has room
#   AGENT_IMPORT_PATH          the Harbor agent (default the recipe's TmaxTrainingAgent, tmax_agent.py: Tmax's Vanillux2
#                              with Tmax's training-time command wrapper: each command in its own session with stdin
#                              /dev/null, output to hidden files so a backgrounded server can't stall the exec, a
#                              2 GiB ulimit -v, a 120 s deadline that kills the whole process group and ends the
#                              run, and a `submitted` report). Vanillux2Agent.agent:Vanillux2Agent is the plain agent
#   LIMIT_REWARDS=0|1          1: score limit hits as Tmax's training does, reward 0 and trained on: an agent timeout
#                              (generator.train_timeouts) and a run that never submitted, which includes a command
#                              timeout (generator.require_submission, needs TmaxTrainingAgent). Needs SkyRL PR #2853
#                              (default 0 until it is merged)
#   WEIGHT_DECAY               AdamW weight decay (default 0.0, Tmax's; SkyRL's default is 0.01)
#   TOP_K                      sampling top-k (default -1, none, as Tmax; 64 with CENTER=1, since score centering
#                              needs it > 1). Temperature and top-p are 1.0. skycap imposes these on every call,
#                              eval included
#   FP32_HEAD=0|1              the LM head's logits in fp32 in both the trainer and vLLM, as Tmax does to narrow the
#                              trainer-sampler logprob gap (default 1). Both multiply bf16 operands into fp32 logits:
#                              the trainer's Triton fused LM head (fused_lm_head_logprob_backend=triton) and vLLM's
#                              hf_overrides.head_dtype=float32. 0 rounds the logits to bf16 on both sides
#   FP8=0|1                    FP8 rollouts: each weight sync quantises the merged weights in 128x128 blocks
#                              (fp8_weight_sync_mode=blockwise) and vLLM samples with FP8 GEMMs (default 0)
#   CENTER=0|1                 sample-support replay + score centering (default 0)
#   ZERO_VARIANCE_FILTER       mask groups whose samples all scored the same (default true, as Tmax does). A masked
#                              row also drops out of the policy metrics, so set false to measure the trainer-sampler
#                              gap on a model that solves almost nothing
#   DPPO_DELTA                 DPPO's binary total-variation threshold, both sides (default 0.1, Tmax's; SkyRL's
#                              ApexAgents recipe uses 0.15)
#   DPPO_RATIO_CAP             cap on each token's gradient weight, the importance ratio current / sampling
#                              probability (default 10, Tmax's). The recipe's own loss, dppo_capped (dppo_capped.py,
#                              through main_tmax.py); 0 uses SkyRL's uncapped dppo. A cap excludes CENTER=1
#   LOSS_REDUCTION             token_mean (default, Tmax's token-level loss) or prompt_mean (SkyRL's default)
#   EVAL_TRIALS               TB-Lite trials per task (default 1; Tmax uses 3); 0 turns eval off
#   EVAL_INTERVAL              steps between TB-Lite evals (default STEPS: before the first step and after the last)
#   EVAL_SET=tblite|tb2        TB-Lite (100 tasks, Tmax's checkpoint selection) or Terminal-Bench 2.0 (89 tasks, the
#                              paper's benchmark; tasks allow up to 3600 s) (default tblite)
#   EVAL_DATA                  the eval tasks' directory (default DATA_ROOT/EVAL_SET), e.g. a few of them for a smoke run
#   EXPORT_INTERVAL            steps between merged Hugging Face exports under RUN_DIR/exports, for evaluating a
#                              checkpoint outside the run (default STEPS: once, after the last step); -1 exports none
#   CKPT_INTERVAL, MAX_CKPTS   steps between checkpoints and how many to keep (default 8, 2); -1 saves none
#   RUN_NAME                   the run's name and directory (default tmax-<random>); the same name again resumes it
#   OUTPUT_ROOT                where run directories go (default /mnt/cluster_storage/tmax/runs when it exists,
#                              else /tmp/tmax/runs)
#   NUM_NODES                  nodes the trainer and the vLLM engines span (default 1)
#   NUM_GPUS, NUM_ENGINES, TP_SIZE   GPUs per node, vLLM engines in all and their tensor parallelism (default 2,
#                              NUM_NODES x NUM_GPUS / TP_SIZE, 1)
#   RAY_CLUSTER=local|existing local (default): a fresh Ray cluster on this node. existing: the running cluster at
#                              RAY_ADDRESS (default auto), e.g. a multi-node workspace whose head has no GPU
#   GDN_PREFILL                vLLM's GatedDeltaNet prefill kernel (default triton, as Tmax: the fla-derived Triton
#                              kernels, the family the trainer runs; auto lets vLLM pick FlashInfer's on Hopper and
#                              Blackwell)
#   FLA_TILELANG               fla's GatedDeltaNet backward on TileLang (SkyRL's default 1, for Hopper). Set 0 on
#                              Blackwell (B200), where the TileLang backward aborts; SkyRL forwards it to the workers
#   MEGATRON_TP, MEGATRON_PP   Megatron parallelism (default 1, 1; tensor parallelism 2 for full fine-tuning on 2 or
#                              more GPUs: Qwen3.5-4B at 64k runs out of memory on 2 H100s at 1, once Adam's state
#                              is resident from the second step on)
#   GPU_MEMORY_UTILIZATION     vLLM's share of each GPU next to the trainer (default 0.6)
#   MAX_CONCURRENCY            trials (so sandboxes) in flight, eval included (default 64; Tmax ran 512). It sets the
#                              pace: a step takes (trials it uses) x (minutes per trial) / MAX_CONCURRENCY, and a
#                              step uses far more trials than it trains when many groups score all the same (README,
#                              "Speed"). The Daytona org is shared: keep it under what others leave free
#   SKYCAP_SERVERS             skycap servers the agents' model calls are spread over (default 1 per 128 trials in
#                              flight, at least 1)
#   SANDBOX_OWNER              required: the `owner` label on every sandbox; `run` is RUN_NAME
#   SANDBOX_IDLE_MINUTES       Daytona stops a sandbox idle this long and then deletes it (default 30)
#   AUTO_SNAPSHOT=0|1          1: Harbor builds one Daytona snapshot per task environment and starts all of that
#                              task's sandboxes from it, so the task image is pulled from Docker Hub once, not
#                              once per sandbox; snapshots are reused across runs. Needs a Daytona key allowed to
#                              create snapshots (else every trial fails "Failed to create snapshot: Access
#                              denied"). 0 (default): every sandbox builds its task's Dockerfile
#   CUDA_HOME                  the CUDA toolkit TileLang compiles Qwen3.5's GatedDeltaNet kernels with (default
#                              /usr/local/cuda): the pip wheels' nvcc and headers don't match
#   ENGINE_INIT_KWARGS         extra vLLM engine kwargs as a JSON object
#   DATA_ROOT                  where prepare_tmax.py writes tmax/ and tblite/ (default ~/data/tmax)
#   ASYNC=0|1                  1: fully asynchronous training, as Tmax: samples up to ASYNC_STALENESS steps old (default
#                              4, Tmax's async_steps), weights synced to the engines while rollouts run, and groups
#                              whose samples all scored the same replaced by new ones (sample_full_batch). Training
#                              and inference then use separate GPUs: TRAIN_NODES nodes train (default 1) and the
#                              rest of NUM_NODES serve. ASYNC_WORKERS groups are generated at once (default: enough
#                              groups to fill MAX_CONCURRENCY twice over, kept between NUM_PROMPTS and NUM_PROMPTS x
#                              (ASYNC_STALENESS + 1), the trainer's bounds), so finished trials are replaced at once;
#                              MAX_CONCURRENCY still caps the sandboxes. Default 0: synchronous and colocated
#
# Needs: the GPUs, `DAYTONA_API_KEY=...` in DAYTONA_KEY_FILE, optionally WANDB_API_KEY (or WANDB_KEY_FILE), and
# git (uv installs Tmax's harness from GitHub).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO"
HERE=examples/train_integrations/harbor_skycap/tmax

#-----------------------
# Knobs
#-----------------------
: "${SANDBOX_OWNER:?set SANDBOX_OWNER, the owner label every sandbox of this run carries}"
DAYTONA_KEY_FILE="${DAYTONA_KEY_FILE:-$HOME/.config/skyrl/daytona.env}"
WANDB_KEY_FILE="${WANDB_KEY_FILE:-$HOME/default/wandb_key.key}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "$MODEL")}"
LORA_RANK="${LORA_RANK:-0}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LR="${LR:-$([[ "$LORA_RANK" == 0 ]] && echo 1.0e-6 || echo 1.0e-4)}"
NUM_PROMPTS="${NUM_PROMPTS:-8}"
GROUP_SIZE="${GROUP_SIZE:-32}"
STEPS="${STEPS:-500}"
SEED="${SEED:-42}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-67584}"
TURN_TOKENS="${TURN_TOKENS:-16384}"
AGENT_STEPS="${AGENT_STEPS:-64}"
AGENT_TIMEOUT_SEC="${AGENT_TIMEOUT_SEC:-null}"
VERIFIER_TIMEOUT_SEC="${VERIFIER_TIMEOUT_SEC:-600}"
SANDBOX_CPUS="${SANDBOX_CPUS:-2}"
AGENT_IMPORT_PATH="${AGENT_IMPORT_PATH:-examples.train_integrations.harbor_skycap.tmax.tmax_agent:TmaxTrainingAgent}"
LIMIT_REWARDS="${LIMIT_REWARDS:-0}"
ASYNC="${ASYNC:-0}"
ASYNC_STALENESS="${ASYNC_STALENESS:-4}"
TRAIN_NODES="${TRAIN_NODES:-1}"
SANDBOX_MEMORY_MB="${SANDBOX_MEMORY_MB:-4096}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
FP8="${FP8:-0}"
CENTER="${CENTER:-0}"
TOP_K="${TOP_K:-$([[ "$CENTER" == 1 ]] && echo 64 || echo -1)}"
FP32_HEAD="${FP32_HEAD:-1}"
ZERO_VARIANCE_FILTER="${ZERO_VARIANCE_FILTER:-true}"
DPPO_DELTA="${DPPO_DELTA:-0.1}"
DPPO_RATIO_CAP="${DPPO_RATIO_CAP:-10}"
LOSS_REDUCTION="${LOSS_REDUCTION:-token_mean}"
EVAL_TRIALS="${EVAL_TRIALS:-1}"
EVAL_INTERVAL="${EVAL_INTERVAL:-$STEPS}"
CKPT_INTERVAL="${CKPT_INTERVAL:-8}"
MAX_CKPTS="${MAX_CKPTS:-2}"
NUM_NODES="${NUM_NODES:-1}"
NUM_GPUS="${NUM_GPUS:-2}"
TP_SIZE="${TP_SIZE:-1}"
INFER_NODES=$(( ASYNC == 1 ? NUM_NODES - TRAIN_NODES : NUM_NODES ))
NUM_ENGINES="${NUM_ENGINES:-$((INFER_NODES * NUM_GPUS / TP_SIZE))}"
RAY_CLUSTER="${RAY_CLUSTER:-local}"
GDN_PREFILL="${GDN_PREFILL:-triton}"
MEGATRON_TP="${MEGATRON_TP:-$([[ "$LORA_RANK" == 0 && "$NUM_GPUS" -ge 2 ]] && echo 2 || echo 1)}"
MEGATRON_PP="${MEGATRON_PP:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-$([[ "$ASYNC" == 1 ]] && echo 0.85 || echo 0.6)}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-64}"
# Groups in flight: twice the groups MAX_CONCURRENCY can run at once, within the fully-async trainer's bounds.
_workers=$(( 2 * ((MAX_CONCURRENCY + GROUP_SIZE - 1) / GROUP_SIZE) ))
(( _workers < NUM_PROMPTS )) && _workers=$NUM_PROMPTS
(( _workers > NUM_PROMPTS * (ASYNC_STALENESS + 1) )) && _workers=$(( NUM_PROMPTS * (ASYNC_STALENESS + 1) ))
ASYNC_WORKERS="${ASYNC_WORKERS:-$_workers}"
SANDBOX_IDLE_MINUTES="${SANDBOX_IDLE_MINUTES:-30}"
AUTO_SNAPSHOT="${AUTO_SNAPSHOT:-0}"
ENGINE_INIT_KWARGS="${ENGINE_INIT_KWARGS:-}"
SKYCAP_SERVERS="${SKYCAP_SERVERS:-$(( (MAX_CONCURRENCY + 127) / 128 ))}"
DATA_ROOT="${DATA_ROOT:-$HOME/data/tmax}"
EVAL_SET="${EVAL_SET:-tblite}"
EVAL_DATA="${EVAL_DATA:-$DATA_ROOT/$EVAL_SET}"
EXPORT_INTERVAL="${EXPORT_INTERVAL:-$STEPS}"
# Tmax's harness, at the commit this recipe was validated with. Harbor is pinned to SkyRL's lock in the same
# overlay: tmax asks for an unpinned `harbor`, which would otherwise shadow SkyRL's. LiteLLM is newer than SkyRL's
# lock (1.102.1), whose hosted_vllm provider drops `reasoning_content` from every assistant turn it sends back: a
# thinking model's history would then differ from what it sampled at every turn, and each turn would fork skycap's
# graph into a row of its own. 1.110.0 keeps it. No spaces in these
# requirements: Ray rebuilds each worker's `uv run` command from this one by splitting on spaces, so
# "tmax @ git+..." would reach the workers as `--with tmax` followed by a command named `@`.
TMAX_REF="${TMAX_REF:-2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3}"
TMAX_WITH=(
  --with "git+https://github.com/hamishivi/tmax@$TMAX_REF"
  --with "harbor[daytona,modal]==0.14.0"
  --with "litellm==1.110.0"
)

if [[ -d /mnt/cluster_storage ]]; then
  OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/cluster_storage/tmax/runs}"
else
  OUTPUT_ROOT="${OUTPUT_ROOT:-/tmp/tmax/runs}"
fi
RUN_NAME="${RUN_NAME:-tmax-$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')}"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
mkdir -p "$RUN_DIR"

#-----------------------
# Credentials
#-----------------------
[[ -f "$DAYTONA_KEY_FILE" ]] || { echo "no Daytona credentials at $DAYTONA_KEY_FILE" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "$DAYTONA_KEY_FILE"
set +a
: "${DAYTONA_API_KEY:?$DAYTONA_KEY_FILE must set DAYTONA_API_KEY}"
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
# Data
#-----------------------
uv run --isolated --no-project --with huggingface_hub --with pyyaml "$HERE/prepare_tmax.py" --output-dir "$DATA_ROOT"

#-----------------------
# Switches
#-----------------------
SWITCH_ARGS=()
case "$FP8" in
  0) ;;
  # FP8 rollouts need full-weight syncs: an adapter-only sync (merge_lora=false) would leave vLLM's FP8 base
  # weights at the dummy values it starts with.
  1) SWITCH_ARGS+=(
       generator.inference_engine.fp8_weight_sync_mode=blockwise
       trainer.policy.megatron_config.lora_config.merge_lora=true
     ) ;;
  *) echo "FP8 must be 0 or 1, got $FP8" >&2; exit 1 ;;
esac
case "$CENTER" in
  0) SWITCH_ARGS+=(trainer.algorithm.enable_score_centering=false) ;;
  1) SWITCH_ARGS+=(
       generator.inference_engine.enable_return_sample_support_set=true
       trainer.algorithm.enable_sample_support_replay=true
       trainer.algorithm.enable_score_centering=true
     ) ;;
  *) echo "CENTER must be 0 or 1, got $CENTER" >&2; exit 1 ;;
esac
# Tmax's ratio cap needs the recipe's own loss, registered by main_tmax.py before SkyRL starts.
if [[ "$DPPO_RATIO_CAP" == 0 ]]; then
  POLICY_LOSS=dppo
else
  [[ "$CENTER" == 1 ]] && { echo "CENTER=1 needs DPPO_RATIO_CAP=0: score centering supports only SkyRL's built-in dppo" >&2; exit 1; }
  POLICY_LOSS=dppo_capped
fi
export DPPO_RATIO_CAP
case "$ASYNC" in
  0) PLACEMENT_ARGS=(
       trainer.placement.colocate_all=true
       trainer.placement.policy_num_nodes="$NUM_NODES"
       trainer.placement.policy_num_gpus_per_node="$NUM_GPUS"
       trainer.placement.ref_num_nodes="$NUM_NODES"
       trainer.placement.ref_num_gpus_per_node="$NUM_GPUS"
     ) ;;
  # The trainer and the engines on separate GPUs (fully-async training can't colocate). zero_variance_filter
  # stays on: sample_full_batch is its async form, replacing filtered groups with new ones.
  1) (( INFER_NODES >= 1 )) || { echo "ASYNC=1 needs NUM_NODES > TRAIN_NODES, got $NUM_NODES and $TRAIN_NODES" >&2; exit 1; }
     [[ "$ZERO_VARIANCE_FILTER" == true ]] || { echo "ASYNC=1 needs ZERO_VARIANCE_FILTER=true (sample_full_batch)" >&2; exit 1; }
     PLACEMENT_ARGS=(
       trainer.placement.colocate_all=false
       trainer.placement.policy_num_nodes="$TRAIN_NODES"
       trainer.placement.policy_num_gpus_per_node="$NUM_GPUS"
       trainer.placement.ref_num_nodes="$TRAIN_NODES"
       trainer.placement.ref_num_gpus_per_node="$NUM_GPUS"
       trainer.fully_async.enabled=true
       trainer.fully_async.max_staleness_steps="$ASYNC_STALENESS"
       trainer.fully_async.sample_full_batch=true
       trainer.fully_async.num_parallel_generation_workers="$ASYNC_WORKERS"
     ) ;;
  *) echo "ASYNC must be 0 or 1, got $ASYNC" >&2; exit 1 ;;
esac
case "$LIMIT_REWARDS" in
  0) ;;
  1) [[ "$AGENT_IMPORT_PATH" == *TmaxTrainingAgent ]] ||
       { echo "LIMIT_REWARDS=1 needs TmaxTrainingAgent: require_submission reads its submitted report" >&2; exit 1; }
     SWITCH_ARGS+=(generator.train_timeouts=true generator.require_submission=true) ;;
  *) echo "LIMIT_REWARDS must be 0 or 1, got $LIMIT_REWARDS" >&2; exit 1 ;;
esac
case "$FP32_HEAD" in
  0) ;;
  1) SWITCH_ARGS+=(
       trainer.fused_lm_head_logprob_backend=triton
       generator.inference_engine.engine_init_kwargs.hf_overrides.head_dtype=float32
     ) ;;
  *) echo "FP32_HEAD must be 0 or 1, got $FP32_HEAD" >&2; exit 1 ;;
esac
# vLLM reads the GatedDeltaNet prefill kernel from additional_config; SkyRL merges its own keys into it.
[[ "$GDN_PREFILL" == auto ]] ||
  SWITCH_ARGS+=(generator.inference_engine.engine_init_kwargs.additional_config.gdn_prefill_backend="$GDN_PREFILL")
if [[ "$EVAL_TRIALS" == 0 ]]; then
  EVAL_ARGS=(trainer.eval_interval=-1 trainer.eval_before_train=false)
else
  EVAL_ARGS=(
    data.val_data="['$EVAL_DATA']"
    trainer.eval_interval="$EVAL_INTERVAL"
    trainer.eval_before_train=true
    generator.eval_n_samples_per_prompt="$EVAL_TRIALS"
  )
fi
if [[ "$AUTO_SNAPSHOT" == 1 ]]; then
  SANDBOX_ARGS=(harbor_trial_config.environment.kwargs.auto_snapshot=true)
else
  SANDBOX_ARGS=()
fi
if [[ -n "$ENGINE_INIT_KWARGS" ]]; then
  while IFS= read -r arg; do SWITCH_ARGS+=("$arg"); done < <(uv run --isolated --no-project python -c '
import json, sys
for key, value in json.loads(sys.argv[1]).items():
    print(f"generator.inference_engine.engine_init_kwargs.{key}={value if isinstance(value, str) else json.dumps(value)}")
' "$ENGINE_INIT_KWARGS")
fi

# TileLang JITs Qwen3.5's GatedDeltaNet kernels with nvcc from CUDA_HOME, which otherwise defaults to the pip wheels,
# whose nvcc and runtime versions differ ("CUDA compiler and CUDA toolkit headers are incompatible"). SkyRL forwards
# CUDA_HOME to the trainer and engine actors.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "no nvcc at $CUDA_HOME/bin/nvcc: set CUDA_HOME to a CUDA toolkit" >&2; exit 1; }

case "$RAY_CLUSTER" in
  # A fresh local Ray cluster. Workspaces (Anyscale) export Ray event settings a local cluster can't serve:
  # it segfaults in the event aggregator about a second after ray.init.
  local)
    export RAY_ADDRESS=local
    export RAY_enable_ray_event=0
    export RAY_enable_core_worker_ray_event_to_aggregator=0 ;;
  # The running cluster, whose own Ray processes start the workers: they don't inherit this shell's environment,
  # but SkyRL forwards what they need (DAYTONA_API_KEY, WANDB_API_KEY, CUDA_HOME, FLA_TILELANG).
  existing) export RAY_ADDRESS="${RAY_ADDRESS:-auto}" ;;
  *) echo "RAY_CLUSTER must be local or existing, got $RAY_CLUSTER" >&2; exit 1 ;;
esac
echo "==> $RUN_NAME in $RUN_DIR: $MODEL ($([[ "$LORA_RANK" == 0 ]] && echo "full fine-tuning" || echo "LoRA r$LORA_RANK"), LR $LR), $NUM_PROMPTS tasks x $GROUP_SIZE samples, $STEPS steps, FP8=$FP8 CENTER=$CENTER FP32_HEAD=$FP32_HEAD GDN_PREFILL=$GDN_PREFILL"
echo "==> $NUM_NODES node(s) x $NUM_GPUS GPUs, $NUM_ENGINES vLLM engines (TP $TP_SIZE), Megatron TP $MEGATRON_TP, Ray cluster: $RAY_CLUSTER, ASYNC=$ASYNC (train nodes: $([[ "$ASYNC" == 1 ]] && echo "$TRAIN_NODES" || echo all, colocated)), loss $POLICY_LOSS, LIMIT_REWARDS=$LIMIT_REWARDS, agent ${AGENT_IMPORT_PATH##*:}"
echo "==> sandboxes labelled owner=$SANDBOX_OWNER run=$RUN_NAME, at most $MAX_CONCURRENCY at once, deleted after ${SANDBOX_IDLE_MINUTES}m idle; $SKYCAP_SERVERS skycap server(s)$([[ "$ASYNC" == 1 ]] && echo ", $ASYNC_WORKERS groups in flight")"

uv run --isolated --extra megatron --extra harbor --extra skycap "${TMAX_WITH[@]}" \
  -m examples.train_integrations.harbor_skycap.tmax.main_tmax \
  data.train_data="['$DATA_ROOT/tmax']" \
  trainer.policy.model.path="$MODEL" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.served_model_name="$SERVED_MODEL_NAME" \
  trainer.project_name=skycap-tmax \
  trainer.run_name="$RUN_NAME" \
  trainer.logger="$LOGGER" \
  trainer.seed="$SEED" \
  trainer.export_path="$RUN_DIR/exports" \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.ckpt_interval="$CKPT_INTERVAL" \
  trainer.max_ckpts_to_keep="$MAX_CKPTS" \
  trainer.hf_save_interval="$EXPORT_INTERVAL" \
  trainer.resume_mode=latest \
  harbor_trial_config.trials_dir="$RUN_DIR/trials" \
  harbor_trial_config.agent.name=null \
  harbor_trial_config.agent.import_path="$AGENT_IMPORT_PATH" \
  harbor_trial_config.agent.override_timeout_sec="$AGENT_TIMEOUT_SEC" \
  harbor_trial_config.agent.kwargs.max_steps="$AGENT_STEPS" \
  harbor_trial_config.agent.kwargs.max_tokens="$TURN_TOKENS" \
  harbor_trial_config.environment.override_cpus="$SANDBOX_CPUS" \
  harbor_trial_config.environment.override_memory_mb="$SANDBOX_MEMORY_MB" \
  harbor_trial_config.environment.override_storage_mb=null \
  harbor_trial_config.verifier.override_timeout_sec="$VERIFIER_TIMEOUT_SEC" \
  harbor_trial_config.environment.kwargs.labels.owner="$SANDBOX_OWNER" \
  harbor_trial_config.environment.kwargs.labels.project=skyrl-tmax \
  harbor_trial_config.environment.kwargs.labels.run="$RUN_NAME" \
  harbor_trial_config.environment.kwargs.auto_stop_interval_mins="$SANDBOX_IDLE_MINUTES" \
  harbor_trial_config.environment.kwargs.auto_delete_interval_mins=0 \
  skycap.record_dir="$RUN_DIR/skycap" \
  skycap.num_servers="$SKYCAP_SERVERS" \
  skycap.use_raw_content=false \
  skycap.train_paths=all \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=false \
  generator.apply_overlong_filtering=false \
  generator.batched=false \
  generator.rate_limit.enabled=true \
  generator.rate_limit.max_concurrency="$MAX_CONCURRENCY" \
  generator.n_samples_per_prompt="$GROUP_SIZE" \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.top_k="$TOP_K" \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.num_engines="$NUM_ENGINES" \
  generator.inference_engine.tensor_parallel_size="$TP_SIZE" \
  generator.inference_engine.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.engine_init_kwargs.max_model_len="$MAX_MODEL_LEN" \
  trainer.epochs=1 \
  trainer.max_training_steps="$STEPS" \
  trainer.train_batch_size="$NUM_PROMPTS" \
  trainer.policy_mini_batch_size="$NUM_PROMPTS" \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.update_epochs_per_batch=1 \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.policy_loss_type="$POLICY_LOSS" \
  trainer.algorithm.dppo.delta_low="$DPPO_DELTA" \
  trainer.algorithm.dppo.delta_high="$DPPO_DELTA" \
  trainer.algorithm.loss_reduction="$LOSS_REDUCTION" \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.zero_variance_filter="$ZERO_VARIANCE_FILTER" \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.max_seq_len="$MAX_MODEL_LEN" \
  trainer.policy.model.lora.rank="$LORA_RANK" \
  trainer.policy.model.lora.alpha="$LORA_ALPHA" \
  trainer.policy.optimizer_config.lr="$LR" \
  trainer.policy.optimizer_config.weight_decay="$WEIGHT_DECAY" \
  trainer.strategy=megatron \
  trainer.policy.megatron_config.tensor_model_parallel_size="$MEGATRON_TP" \
  trainer.policy.megatron_config.pipeline_model_parallel_size="$MEGATRON_PP" \
  trainer.policy.megatron_config.empty_cuda_cache=true \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity=full \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_method=uniform \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=1 \
  trainer.fused_lm_head_logprob=true \
  "${PLACEMENT_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  "${SWITCH_ARGS[@]}" \
  ${SANDBOX_ARGS[@]+"${SANDBOX_ARGS[@]}"} \
  "$@" 2>&1 | tee -a "$RUN_DIR/run.log"

echo
echo "==> done: $RUN_NAME"
echo "    skycap records: $RUN_DIR/skycap"
echo "    Harbor trials:  $RUN_DIR/trials"
echo "    leftover sandboxes: labelled owner=$SANDBOX_OWNER run=$RUN_NAME, deleted after ${SANDBOX_IDLE_MINUTES}m idle"
