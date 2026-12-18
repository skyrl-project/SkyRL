# SWE-bench Verified through skycap

A long-horizon recipe on a small model: mini-swe-agent fixes real GitHub issues in Daytona sandboxes,
skycap captures every model call's exact tokens, and SkyRL trains on them with Megatron.

| | |
| --- | --- |
| Tasks | SWE-bench Verified, the `<15 min fix` instances (`DIFFICULTY`) |
| Harness | mini-swe-agent, one bash command per turn, 50 model calls at most |
| Model | `Qwen/Qwen3-8B`, 32k context, full fine-tuning |
| Reward | 1 when every FAIL_TO_PASS and PASS_TO_PASS test passes, else 0 |
| Step | 8 tasks x 8 rollouts, GRPO, the same tasks every step |

The same tasks train every step, so a rising reward shows that the loop learns. It does not show that
the policy generalizes.

## Steps

```bash
RECIPE=examples/train_integrations/harbor_skycap

# 1. Tasks (the run script also does this on its first run).
uv run --isolated --no-project --with "swebench==4.1.0" --with datasets \
  $RECIPE/swebench_verified/prepare_tasks.py --output-dir ~/data/swebench_verified/tasks

# 2. One Daytona snapshot per task image, so sandboxes don't pull from Docker Hub.
uv run --isolated --extra harbor python $RECIPE/swebench_multimodal/build_snapshots.py \
  --name swebv --tasks-dir ~/data/swebench_verified/tasks --memory-gb 4

# 3. Screen: one pass with LR=0 over a random 32 tasks, then each task's pass rate and length.
SANDBOX_OWNER=<you> MODE=screen NUM_PROMPTS=32 TASK_SEED=0 bash $RECIPE/swebench_verified/run_swebench_verified.sh
uv run --isolated --extra skycap python $RECIPE/rollout_timeline.py /tmp/harbor/runs/<experiment>/skycap

# 4. Train on tasks the policy solves sometimes, but not always.
SANDBOX_OWNER=<you> TASKS=<a>,<b>,... bash $RECIPE/swebench_verified/run_swebench_verified.sh
```

`rollout_timeline.py` reads the skycap records and splits each rollout's wall time into sandbox setup,
model calls, tool execution and the verifier, by task or by step (`--by step`).
