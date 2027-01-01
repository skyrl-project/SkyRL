# Bit-exact rollout and trainer logprobs for Qwen4

This example trains Qwen4-35B-A3B with SkyRL's Megatron backend. The trainer gives the same token logprobs as the vLLM
rollout engine, bit for bit. It supports full fine-tuning, merged LoRA and per-request LoRA, in sync and fully async
training.

The example has its own environment, because it needs a patched vLLM. The root `pyproject.toml` keeps its own vLLM pin.

## Run

You need x86_64 Linux, SM100 GPUs (B200 or B300) and `nvcc`. Run from the repository root:

```bash
uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
MODEL_PATH=/path/to/Qwen4-35B-A3B-4layer bash examples/train/qwen4_bit_exact/run_gsm8k_qwen4_bit_exact_1gpu.sh
```

`LORA=1` selects per-request LoRA. To write your own command, start from that script and keep these parts:

- the environment: `uv run --frozen --project examples/train/qwen4_bit_exact`;
- the entrypoint: `-m examples.train.qwen4_bit_exact.main`, or `main_dapo` for the DAPO trainer. Both run fully async
  training with `trainer.fully_async.enabled=true`;
- the settings that `config.py` checks: `VLLM_BATCH_INVARIANT=1`, `kv_cache_dtype=nvfp4`, `indexer_kv_dtype=fp8`,
  `min_tokens=0`, packed sequences, and `trainer.fused_lm_head_logprob_backend=vllm_bit_exact`;
- `generator.inference_engine.max_num_seqs`: the number of concurrent requests per engine. The engine keeps a buffer of
  about 96 MiB per request slot, so SkyRL's default of 1024 runs out of GPU memory.

## Check the result

By default the trainer trusts the rollout logprobs and does not compute its own before training. Set
`trainer.algorithm.check_logprobs_mismatch=true` to compare them. `policy/rollout_train_logprobs_bit_mismatches` then
counts the tokens whose FP32 logprobs differ, and it must be 0. `RESULTS.md` has the measured results.

The check adds a policy forward pass. Set `trainer.algorithm.check_logprobs_mismatch_interval=n` to run it only on
steps 1, n+1, 2n+1 and so on.

In fully async training with `trainer.fully_async.max_staleness_steps` above 0, the count is not 0: rollouts use older
weights than the trainer, so their logprobs differ. To check fully async training, set `max_staleness_steps=0` and
`trainer.fully_async.num_parallel_generation_workers` to `trainer.policy_mini_batch_size`.

In sync training the trainer waits for the slowest rollout of each step. Set `trainer.early_backward_min_prompts=N` to
run forward and backward on the finished rollouts meanwhile. The weights change only at the end of the step, so the count
stays 0.

## Tmax: multi-turn terminal tasks

`run_tmax.sh` trains with the Tmax recipe (`examples/train_integrations/harbor_skycap/tmax`): agents solve terminal tasks
in Daytona sandboxes, and skycap captures the tokens of each model call. The loss is the recipe's DPPO with a ratio cap. The
script uses per-request LoRA, and its defaults are a 2-step smoke run.

- `ROLLOUT=local` samples on vLLM engines of this environment. The mismatch count must be 0.
- `ROLLOUT=remote` samples on an inference service through `/v1/completions`. The trainer uploads the adapter after each
  step, and each request names the adapter. The count is 0 only if the service runs this folder's vLLM build and engine
  settings. Otherwise the loss corrects the difference with the ratio of the trainer and rollout probabilities.
- `EARLY_BACKWARD=N` sets `trainer.early_backward_min_prompts`: the trainer runs the backward passes on finished prompts
  while the slower trials still run. It needs `ROLLOUT=remote`: local engines share the trainer's GPUs.

The environment needs the `tmax` extra: `uv run --frozen --project examples/train/qwen4_bit_exact --extra tmax`.

## How it works

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock` | The environment. vLLM is a pinned fork commit. |
| `kernels/` | One op per Qwen4 layer part. The value comes from the vLLM kernel, the gradient from a PyTorch reference (`vjp.py`). |
| `layers.py`, `model.py` | The Megatron layer forward on those ops, and the provider and bridge subclasses that use it. |
| `logprobs.py` | The `vllm_bit_exact` LM-head backend. |
| `config.py` | The config checks, and the engine settings that the trainer copies. |
| `main.py`, `main_dapo.py`, `main_tmax.py` | Apply `config.py`, then run the stock SkyRL entrypoints. |

The trainer calls the kernels of the installed vLLM. So one vLLM pin gives the engine and the trainer the same kernels.

SkyRL's core has two hooks for this example: `megatron_config.import_modules`, which makes
the policy workers import `model.py`, and `register_fused_lm_head_backend`.

## LoRA

The layers follow `lora_config.merge_lora`:

- `true` (merged): each adapter is merged into its base weight with the arithmetic of megatron-bridge's weight export.
- `false` (per request): each adapted projection runs vLLM's base GEMM and then vLLM's LoRA add. Set
  `engine_init_kwargs.lora_target_modules` to the adapted modules only. The routed experts cannot carry an adapter, so
  list the targets with `*.shared_experts.linear_fc1` and `*.shared_experts.linear_fc2`, as the script does.

Router adapters and `experts_shared_outer_loras` are not supported.

## Limits

- Tensor and pipeline parallel must be 1, in the trainer and in the engine. The trainer supports data, expert and
  context parallel; the engine supports data and expert parallel.
- Set `engine_init_kwargs.max_model_len`. vLLM's sparse attention runs one kernel up to 16384 tokens and another one
  above, and the two do not give the same bits. The trainer selects its kernel from the same setting.
- `max_model_len` can be at most 67584: longer sequences are not tested. A micro-batch can hold more tokens than that.
- Check the trainer's memory before you raise `max_tokens_per_microbatch`. On B200, LoRA training of the 40-layer model
  uses about 87 GB per GPU for 32768 tokens and 180 GB for 65024 tokens. With engines on the same GPUs, 65024 tokens run
  out of memory. `context_parallel_size=2` or `4` splits each micro-batch over GPUs, so that longer ones fit: with 4,
  67584 tokens use 61 GB per GPU.
- There is no MoE load-balancing loss, and the QSA indexer gets no gradient.
- `transformer_config_kwargs.qwen4_bit_exact_native_backward=true` needs ByteDance's
  [Invariant-kernel](https://github.com/bytedance/Invariant-kernel), installed with `--no-deps`.

## Tests

```bash
uv run --frozen --project examples/train/qwen4_bit_exact --extra dev --extra tmax pytest examples/train/qwen4_bit_exact/tests --ignore=examples/train/qwen4_bit_exact/tests/gpu
```

Run each file in `tests/gpu` in its own process with `VLLM_BATCH_INVARIANT=1`.

## Update the environment

After a dependency change in the root `pyproject.toml`, copy it to this folder's `pyproject.toml`. Then lock from the
root's versions, so that vLLM stays the only shared package that differs:

```bash
cp uv.lock examples/train/qwen4_bit_exact/uv.lock
uv lock --project examples/train/qwen4_bit_exact
```
