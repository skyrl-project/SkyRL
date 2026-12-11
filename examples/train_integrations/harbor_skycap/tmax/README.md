# Tmax through skycap

[Tmax](https://arxiv.org/abs/2606.23321) (Ivison et al.) is an open RL recipe for terminal agents: 13,565
generated terminal tasks, each a Docker image with a programmatic verifier, and a small bash-tool harness,
Vanillux2. This recipe trains on those tasks through [skycap](../README.md), with Tmax's own harness, and
evaluates on TB-Lite as Tmax does.

```bash
SANDBOX_OWNER=<you> DAYTONA_KEY_FILE=<file with DAYTONA_API_KEY=...> \
  bash examples/train_integrations/harbor_skycap/tmax/run_tmax.sh
```

Defaults: Tmax's 4B run with its algorithm (below): Qwen3.5-4B, full fine-tuning, 8 tasks × 32 samples per step, 500
steps, a 67,584-token context, TB-Lite × 1 before the first step and after the last, on 2 GPUs colocated unless
`NUM_NODES` and `NUM_GPUS` say otherwise. For a smoke run on a small machine, set
`MODEL=Qwen/Qwen3.5-2B GROUP_SIZE=8 STEPS=16 MAX_MODEL_LEN=65536`. `run_tmax.sh` lists every knob. It is Megatron-only: Qwen3.5's 248k-token vocabulary needs `trainer.fused_lm_head_logprob=true`, and
FP8 rollouts need serialized FP8 weight sync, both of which only the Megatron backend has.

## The tasks

`prepare_tmax.py` (run by the script, once) writes two roots under `DATA_ROOT` (default `~/data/tmax`):

- `tmax/`: Tmax v1.1's Harbor export (`TMaxxx/tmax-13k-v1.1-harbor`, pinned revision, checked against its sha256).
  Training draws from all of it, as Tmax does.
- `tblite/`: [OpenThoughts-TBLite](https://github.com/open-thoughts/OpenThoughts-TBLite)'s 100 tasks
  (`openthoughts-tblite@2.0` in Harbor's registry), the set Tmax picks checkpoints on.
- `tb2/`: Terminal-Bench 2.0's 89 tasks (`terminal-bench@2.0`), the benchmark the Tmax paper reports. `EVAL_SET=tb2`
  evaluates on it; its tasks allow up to 3600 s each, so a pass takes hours of sandbox time.

By default the run also writes a merged Hugging Face export after its last step (`EXPORT_INTERVAL`), so a checkpoint
can be evaluated outside the run, e.g. with Tmax's protocol (3 trials per task).

Every Tmax task ships an `environment/docker-compose.yaml` that only pins the platform, which its Dockerfile
already does. Harbor's Daytona environment runs any task with a compose file in compose mode, a Docker-in-Docker
sandbox that runs `docker compose build` on every trial, so `prepare_tmax.py` deletes compose files that do
nothing else. Each sandbox then builds its task's Dockerfile. With `AUTO_SNAPSHOT=1`, Harbor instead builds one
Daytona snapshot per task environment and starts every sandbox of that task from it, so each task image is pulled
from Docker Hub once; that needs a Daytona key allowed to create snapshots.

The script clears the 1 CPU / 1 GB / 1200 s overrides of the shared Harbor defaults and sets Tmax's own training
values where the task files differ: each task's 600 s for the agent, 600 s for the verifier (`VERIFIER_TIMEOUT_SEC`;
the task files say 300) and 4 GB of memory (`SANDBOX_MEMORY_MB`; the task files say 2 GB). Tmax's Docker sandboxes
have no CPU limit; here a sandbox gets 2 CPUs (`SANDBOX_CPUS`; the task files say 1), limited by what the shared
Daytona org can hold. Tmax also caps each command's address space at 2 GiB (`ulimit -v`); the recipe's agent does
the same (below).

## The harness

`Vanillux2Agent` (from [hamishivi/tmax](https://github.com/hamishivi/tmax), pinned with `TMAX_REF`) is a
driver-side Harbor agent, like Terminus-2: it calls the model from the generator's process with native OpenAI
tool calls and runs each command in the sandbox with `environment.exec`. So it needs no `skycap.exposure` and
installs nothing into the task's system. It reads parsed `tool_calls`, so the recipe sets
`skycap.use_raw_content=false`: skycap parses each reply with the model's renderer instead of answering with raw
text. Vanillux2 sends each parsed reply back as it got it, reasoning included, so a thinking model's history stays
the conversation it sampled; that needs LiteLLM 1.110 or newer (the script installs it), since older versions drop
`reasoning_content` from what they send. When a prompt fills the context, skycap answers `context_length_exceeded`, which LiteLLM raises as a
`BadRequestError`: Vanillux2 retries it five times (about 30 s), then stops, and the trial trains with reward 0.

The recipe runs it as `TmaxTrainingAgent` (`tmax_agent.py`, `AGENT_IMPORT_PATH`): Vanillux2 with the command wrapper
of Tmax's training environment. Each command runs in its own session with stdin from /dev/null and its output in
hidden files, so a command that starts a server in the background returns at once; through Harbor's plain exec on
Daytona it would hold the exec open until the trial's time limit (Tmax's published 4B model hit 38 such timeouts in
267 Terminal-Bench 2.0 trials, 4 with the wrapper). It also applies Tmax's 2 GiB `ulimit -v`, kills a command's
whole process group at its 120 s deadline and ends the run there, as Tmax's training does, and reports whether the
agent submitted.

`LIMIT_REWARDS=1` scores limit hits as Tmax's training does: a trial that hits the agent time limit
(`generator.train_timeouts`) or never submits, a command timeout included (`generator.require_submission`), trains
with reward 0 instead of being masked or graded. It needs SkyRL PR #2853.

`ASYNC=1` trains fully asynchronously, as Tmax does: samples up to 4 steps old, weights synced while rollouts run,
and groups whose samples all scored the same replaced by new ones. The trainer and the vLLM engines then use separate
GPUs (`TRAIN_NODES`), and the generator's prefix-cache salt reaches every engine call through skycap.

## Algorithm

| Setting | Value | From |
| --- | --- | --- |
| Fine-tuning | full, LR 1e-6, Megatron tensor parallelism 2 on 2+ GPUs (`LORA_RANK=32` for LoRA, LR 1e-4) | Tmax |
| Optimizer | AdamW, weight decay 0 (`WEIGHT_DECAY`; SkyRL's default is 0.01), gradient clipping at 1.0 | Tmax |
| Loss | DPPO, binary TV, δ 0.1 / 0.1, each token's importance weight capped at 10 (`DPPO_RATIO_CAP`) | Tmax |
| Advantage, aggregation | GRPO without std normalization (mean-centered), `token_mean` | Tmax |
| Zero-variance groups | masked (`zero_variance_filter=true`) | Tmax |
| LM head | logits in fp32 in the trainer and in vLLM (`FP32_HEAD=1`) | Tmax |
| GatedDeltaNet prefill in vLLM | the fla-derived Triton kernels (`GDN_PREFILL=triton`), the family the trainer runs | Tmax |
| Sampling | temperature 1.0, top-p 1.0, no top-k (64 with `CENTER=1`) | Tmax |
| Context | 64k total, 16k per reply, 64 model calls per trial | Tmax |

Tmax reports that its FP32 LM head removed the largest logprob spikes between the trainer and the sampler on
Qwen3.5: with a bf16 head, both round every logit to bf16. Here both sides multiply the same bf16 weights and hidden
states into fp32 logits: the trainer with the Triton fused LM head (`trainer.fused_lm_head_logprob_backend=triton`,
which keeps the logits in fp32 accumulators), vLLM with `engine_init_kwargs.hf_overrides.head_dtype=float32`
(`torch.mm` with an fp32 output). Tmax instead keeps the head's weights in fp32 on both sides. Either way the
trainer and the sampler compute the same fp32 logits, up to summation order.

The cap is the recipe's own loss, `dppo_capped` (`dppo_capped.py`, registered by the recipe's entrypoint
`main_tmax.py`): SkyRL's `dppo` weights each kept token's gradient by the uncapped ratio, while Tmax and DPPO's
reference implementation use `min(ratio, 10)`. `DPPO_RATIO_CAP=0` falls back to SkyRL's `dppo`; score centering
(`CENTER=1`) needs that fallback. With `dppo_capped`, synchronous training also runs the old-logprobs forward pass
that SkyRL skips for its built-in `dppo`; the loss doesn't read it.

Still different from Tmax without `ASYNC=1`: Tmax trains fully asynchronously (up to 4 steps stale) with active
sampling, which refills the batch after dropping zero-variance groups; synchronous training only drops them.

`FP8=1` sends FP8 rollout weights (`fp8_weight_sync_mode=blockwise`; LoRA stays merged so every sync carries
full weights). `CENTER=1` turns on sample-support replay and score centering. The two are independent switches,
so the four combinations can be compared on the same tasks (same `SEED`); see the
[off-policy correction guide](../../../../docs/content/docs/algorithms/off_policy_correction.mdx) for the metrics.

## Several nodes, and Blackwell

By default the script starts its own Ray cluster on the node it runs on. On a multi-node cluster, such as an Anyscale
workspace with a CPU head and GPU workers, run it on the head with `RAY_CLUSTER=existing NUM_NODES=<n>
NUM_GPUS=<GPUs per node>`: it attaches to the running cluster, and the trainer and the vLLM engines span the nodes.
SkyRL forwards the Daytona and W&B keys, `CUDA_HOME` and `FLA_TILELANG` to the workers, which don't inherit the
head's environment.

On Blackwell (B200), set `FLA_TILELANG=0`: fla's TileLang GatedDeltaNet backward aborts there, and the Triton
kernels take over.

## Speed

A step's wall time is set by the sandboxes, not the GPUs: a step takes about (trials it uses) x (minutes per trial) /
`MAX_CONCURRENCY`. With `ASYNC=1` a step trains 8 groups whose 32 samples didn't all score the same, as Tmax does,
and replaces the others; for base Qwen3.5-4B on Tmax about half the groups score all 0 or all 1, so a step uses
16-25 groups, 500-800 trials. A trial takes 5-10 minutes (sandbox setup, up to 600 s of agent time, the verifier).
At 192 trials in flight that was 30-40 minutes per step on 3 x 8 B200 (2026-12-04), about 10-14 days for 500 steps.

What speeds it up without changing what is trained:

- `MAX_CONCURRENCY` (Tmax: 512): step time falls about in proportion. The shared Daytona org's sandbox and CPU
  limits cap it; sandbox-creation errors (`DaytonaTimeoutError`, `SandboxBuildFailedError`) rising in the step
  metrics mean the org is full. `ASYNC_WORKERS` and `SKYCAP_SERVERS` follow it by default.
- `SANDBOX_CPUS` (Tmax: no limit): builds and tests finish sooner, so fewer trials hit the 600 s limit. It spends
  the same Daytona CPU quota.
- `AUTO_SNAPSHOT=1`: one Daytona snapshot per task image instead of a Dockerfile build per sandbox, which takes from
  about 15 s to several minutes. Needs a Daytona key allowed to create snapshots.

What speeds it up by changing the training, so it is not used for the reproduction: fewer samples per task, fewer
replacement groups, or shorter time limits.

## Models

skycap picks its renderer by exact model name, from the `renderers` package. Qwen3.5-0.8B through 9B have one;
`Qwen/Qwen3.6-27B`, Tmax's largest model, does not yet.
