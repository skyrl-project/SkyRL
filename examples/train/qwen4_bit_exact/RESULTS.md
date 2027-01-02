# Engine kernels and GPU results

The kernels are in the vLLM fork branch `qwen4-bit-exact-expert-lora-v0.36.0` of https://github.com/xinyuangui2/vllm. The
root `pyproject.toml` pins its commit. In the text below, "the patch" is the difference between that branch and
vLLM `v0.36.0`. It makes vLLM's Qwen4-35B-A3B path batch invariant under `VLLM_BATCH_INVARIANT=1`: a token's logprob
does not depend on the batch, on prefill vs decode, or on chunking.

An engine may spread over GPUs with data and expert parallel (`data_parallel_size`, `expert_parallel_size`), not
with tensor or pipeline parallel. Under `VLLM_BATCH_INVARIANT=1` the patch makes the expert-parallel combine (the
`allgather_reducescatter` backend) add each token's per-rank partial MoE outputs in ascending rank order in FP32. The
engine's bits then depend on its expert parallel size, and the trainer reproduces them for that size
(`qwen4_bit_exact_engine_ep_size`, copied from `generator.inference_engine.expert_parallel_size`).

Bit-exactness needs the NVFP4 KV cache and the FP8 indexer cache (`--kv-cache-dtype nvfp4
--attention-config.indexer_kv_dtype fp8`). With a BF16 KV cache, `qwen4_exp/nvidia/qsa.py` attends with a Triton kernel
for decode and FlashInfer for prefill, and the two differ. Stock v0.36.0 refuses `VLLM_BATCH_INVARIANT=1` for Qwen4
(`RuntimeError: VLLM batch_invariant mode is not supported for PLE_SHORT_CONV_ATTN`).

## Current kernels: GPU results (B200, 2026-12-22, full Qwen4-35B-A3B)

The kernels come from zero-mismatch-rl commit `5a5dbb975d`. The sections after this one were measured with the
kernels of the older commit `6ec3346961`, except where they say otherwise.

| check | bit mismatches |
|---|---|
| Engine: decode vs prefill, prefill at concurrency 1 vs 32 (239 responses, mean 5,450 tokens) | 0 / 1,305,242 |
| Trainer vs engine: DAPO-Math per-request LoRA training, 60 steps, trainer DP4, 4 one-GPU engines | 0 / 24,665,346 |

Output tokens per second of one engine on one B200, per-request LoRA, 512 prompt tokens, fixed output length:

| output tokens | concurrent requests | older kernels | current kernels | `VLLM_BATCH_INVARIANT=0` |
|---|---|---|---|---|
| 2,048 | 32 | 2,367 | 2,538 | 3,092 |
| 2,048 | 64 | 3,721 | 4,128 | 4,961 |
| 2,048 | 128 | 5,384 | 6,221 | 7,474 |
| 8,192 | 32 | 2,310 | 2,410 | 3,021 |
| 8,192 | 64 | 3,684 | 3,997 | 4,889 |
| 8,192 | 128 | 5,374 | 6,022 | 7,436 |

In the DAPO-Math run, generation took about 2% less time per token than with the older kernels, and training took
the same time.

The current kernels give different bits than the older ones, mostly from context position 2,048 on. The trainer
and every engine, also a remote one, must use the same version. Quality is equal: on text sampled with
`VLLM_BATCH_INVARIANT=0`, the mean logprobs of the two versions differ by less than 1 standard error, and on
AIME-2024 and AIME-2025 (base model, 32 samples per problem) the accuracy is 69.5% against 68.2% for the older
kernels (paired standard error 0.7 points).

## GPU results (8x B200, 2026-12-18, 4-layer Qwen4-35B-A3B slice, TP1, `VLLM_BATCH_INVARIANT=1`)

64 sampled sequences, about 500 prompt and 1024 response tokens each. A token counts as a mismatch when its FP32
logprob differs in any bit.

| KV cache | decode vs prefill | prefill, concurrency 1 vs 32 |
|---|---|---|
| BF16 | 64,599 / 64,672 (first differing module: layer 3 attention core) | 0 / 64,672 |
| NVFP4 + FP8 indexer | 0 / 65,008 | 0 / 65,008 |
| BF16, patch applied, `VLLM_BATCH_INVARIANT=0` | 64,669 / 64,672 | 62,958 / 64,672 |

Trainer against engine, same slice and date: SkyRL's bit-exact Megatron trainer (TP = EP = 1), one
TP1 engine, NVFP4 KV cache, `min_tokens=0`, 32 sequences of 512 response tokens per step.

| step | bit mismatches | note |
|---|---|---|
| 1 | 0 / 16,384 | weight sync before the first rollout |
| 2 | 0 / 16,370 | the gradient was 0 (the slice earns no reward), so the weights did not change |

With SkyRL's default `min_tokens=1` the first response token of each sequence differs by 1 to 2 ulp (28 / 16,381).

With an entropy bonus (`entropy_loss_coef=0.01`, lr 1e-4) the weights change between steps (grad norm 0.049,
0.0033, 0.0024), and three steps give 0 / 16,384 each.

Full Qwen4-35B-A3B, engine only, one B200, TP1, NVFP4 KV cache, 64 sequences. Decode vs prefill and prefill at
concurrency 1 vs 32 give the same count in every row.

| arm | bit mismatches | tok/s |
|---|---|---|
| prefix caching off | 0 / 57,737 | 3,849 |
| prefix caching on | 0 / 57,737 | 3,846 |
| MTP-3 (`index_share_for_mtp_iteration`) | 0 / 61,306 | 5,198 |
| prefix caching off, `VLLM_BATCH_INVARIANT=0` | 56,564 / 57,967 | 5,158 |

Full Qwen4-35B-A3B, trainer against engine, forward only (`trainer.policy.inference_only_init=true`, one B200 for
the trainer and one for the engine, weight sync before the rollout): 0 / 8,430. Peak memory was 157 GB on the trainer
GPU and 145 GB on the engine GPU.

Full fine-tuning of the 40-layer model does not fit one B200 at TP = EP = 1: Megatron's parameter and gradient
buffers alone need more than 180 GB.

### LoRA (4-layer slice, rank 16, 4 training steps, entropy bonus so that the adapter moves)

| mode | trainer vs engine, bit mismatches per step |
|---|---|
| merged (`merge_lora=true`, all-linear targets incl. routed experts) | 0 / 16,384, 0 / 16,370, 0 / 16,384, 0 / 16,130 |
| per request (`merge_lora=false`, in-memory adapter sync) | 0 / 16,384, 0 / 16,384, 0 / 16,384, 0 / 16,124 |

Full Qwen4-35B-A3B, per-request LoRA training (one B200 for the trainer, one for the engine, 3 GSM8K steps):
0 / 8,481, 0 / 8,289 and 0 / 5,719. The trainer GPU peaks at 85 GB, and a step takes 25 to 35 s (sync 0.31 s).

Full-model rollout throughput with LoRA, one B200, no MTP: 3,849 tok/s with LoRA off, 3,806 tok/s for base
requests on a LoRA engine, 3,315 tok/s for adapter requests. All three give 0 mismatches.

Per-request mode needs the engine's wrappers limited to the adapted modules
(`engine_init_kwargs.lora_target_modules`: `q_proj k_proj v_proj o_proj in_proj_qkv in_proj_z in_proj_b in_proj_a
out_proj gate_proj up_proj down_proj`) and no adapter on the routed experts (trainer targets: `linear_qkv linear_proj
in_proj out_proj *.shared_experts.linear_fc1 *.shared_experts.linear_fc2`). With that list the MoE stays on
`TrtLlmBf16ExpertsMonolithic`, and on the engine alone (random rank-16 adapters, 64 sequences):

- adapter requests, base requests and a mixed batch each give 0 mismatches (decode vs prefill, concurrency 1 vs 32);
- requests in a mixed batch have the bits they have in a batch of their own kind;
- base requests have the bits of an engine started without LoRA.

### LoRA on the routed experts

With `experts` in `lora_target_modules`, the engine runs `TrtLlmBf16LoRAExperts` for all requests, with and without an
adapter. The patch makes this path batch invariant. The trainer calls the same class
(`VLLMLoRAKernel.routed_experts`). Its bits differ from `TrtLlmBf16ExpertsMonolithic`, also for base requests.

One adapter per routed expert, expert rank 4, B200:

| check | result |
|---|---|
| Trainer vs engine: full model, per-request LoRA training, 10 steps, one trainer GPU and one engine GPU | 0 / 185,768 mismatches |
| Trainer vs engine: 4-layer slice, per-request LoRA training, 5 steps | 0 / 81,896 mismatches |
| Engine, full model: decode vs prefill at concurrency 32 and 1, base requests and adapters | 0 / 24,576 mismatches in each check |
| Fork test `tests/lora/test_trtllm_bf16_lora_batch_invariant.py`, expert ranks 4, 8, 16 and 32 | passes |

On the full model, 21,888 of the 30,720 expert `lora_B` tensors that the engine loads are nonzero after step 1. The
engine results are from the same two fork commits on v0.36.0rc0. The engines need expert parallel 1.

With expert parallel (EP) in the trainer, the same adapters, and vLLM engines at EP 1, on B200 GPUs:

| Check | Mismatches |
|---|---|
| Kernel tests: EP 2, 4 and 8 against one GPU, with and without adapters | 0 |
| 3 training steps, 8 GPUs (context parallel 4, EP 4, 2 data parallel groups), sequences up to 67,412 tokens | 0 / 63,161 |
| 3 training steps of the same size, EP 8, sequences up to 67,102 tokens | 0 / 60,651 |
| 3 training steps, 4 GPUs (context parallel 4, EP 1), sequences up to 67,066 tokens | 0 / 59,646 |
| 3 steps of multi-turn terminal tasks (Tmax), 8 GPUs as above, 8 prompts with 32 samples, sequences up to 62,840 tokens | 0 / 5,463,348 |

The EP 8 run above took 14.2 s and 14.1 s per micro-batch of about 64k tokens in steps 2 and 3, and 164 s and 135 s per
training step. Its peak GPU memory was 113 GB.

One MoE layer with expert LoRA, 16,384 tokens per GPU, all GPUs on one node. The outputs have the same bits at every EP
size:

| | EP 1 | EP 4 | EP 8 |
|---|---|---|---|
| Forward | 4.5 ms | 12.3 ms | 12.7 ms |
| Backward | 18.0 ms | 35.1 ms | 36.3 ms |
| Peak memory | 5.5 GiB | 6.2 GiB | 6.6 GiB |

vLLM's batch-invariant mode limits NCCL to one channel. The trainer removes this limit, because its forward uses NCCL only
to move data. With the limit, a micro-batch of the EP 8 run took 24.5 s and 23.5 s.

Training step, full model, GSM8K, 16 prompts with 4 samples, rank 32 for the other modules, median seconds of steps 2
to 10:

| | with expert LoRA | without expert LoRA |
|---|---|---|
| step | 23.02 | 20.45 |
| generate | 8.91 | 9.98 |
| policy train | 10.40 | 7.96 |
| weight sync | 1.28 | 0.31 |

The two runs sample different responses, so the generate and train times are not a direct comparison. Expert LoRA has
61,440 more adapter tensors. The sync sends them stacked, one tensor per projection: 0.99 s to export, 0.21 s to
transfer, 0.08 s to load. Without stacking the sync takes 6.17 s.

Engine, full model, every request uses one random adapter, 96 concurrent requests, tok/s:

| adapter covers | bit-exact mode | decode | prefill |
|---|---|---|---|
| attention, GDN, shared expert | on | 4,651 | 59.1k |
| attention, GDN, shared expert | off | 5,779 | 70.0k |
| the same and the routed experts | on | 3,902 | 41.5k |
| the same and the routed experts | off | 4,713 | 48.9k |

Bit-exact mode costs 17% to 20% of decode and about 15% of prefill, with and without expert LoRA. Expert LoRA costs 16%
to 18% of decode and 30% of prefill, with bit-exact mode on and off.

Trainer, one MoE layer at full-model shapes, frozen base weights, forward and backward:

| tokens | without expert LoRA | with expert LoRA | peak extra memory |
|---|---|---|---|
| 4,096 | 4.3 ms | 8.4 ms | 1.0 GB, 1.5 GB |
| 16,384 | 10.9 ms | 22.4 ms | 4.1 GB, 5.7 GB |
| 32,768 | 20.5 ms | 42.4 ms | 8.2 GB, 11.4 GB |

## Source

- https://github.com/vllm-project/zero-mismatch-rl, branch `vllm/qwen4-35b-a3b`, commit `5a5dbb975d`
  (Apache-2.0). Commit `6ec3346961` of that branch reports `0 / 682,536` rollout/trainer logprob bit mismatches on 8x GB200.
- The branch's base is not a public vLLM revision, so the changes are ported to the pinned
  `v0.36.0` (`770a0d5eab`).
- Changes on top of the port:
  - The GDN chunk buffer pool has one buffer per request slot (`max_num_seqs`); see "Concurrency".
  - Speculative decode rows and ordinary decode rows have separate decode plan buffers. This is a precaution:
    v0.36.0 never puts both kinds in one step.
  - The FlashInfer CP prefill route of the GDN stays off in batch-invariant mode: whether it runs depends on
    the other sequences of the step.
  - The GDN state page keeps two tensors. The source adds optional chunk-tail tensors through `mamba_utils`
    changes that its branch does not contain.
  - `determinism/_bi_ext_loader.py` builds and loads the CUDA extensions. The source imports this module, but
    its branch does not contain it.
- The source also has the QSA indexer change described in "QSA indexer decode logits".

## QSA indexer decode logits

`qwen4_exp/nvidia/ops/qsa_indexer.py` computes the indexer logits with two Triton kernels:
`_qsa_mqa_paged_uniform_kernel` for decode rows and `_qsa_mqa_paged_prefill_kernel` for prefill rows. The two
kernels tile the q.k dot products differently. Their FP32 logits differ by 1 to 2 ulp on about 0.3% of entries.
The top-k (`bi_qsa_topk`) is the same for both. When a differing entry sits on an exact tie at the top-512
boundary, decode selects a different block than prefill for the same token, and the difference carries to every
later token of the sequence. The trainer computes the prefill bits.

Measured on the full model before the change, 8x B200, DAPO-Math LoRA training (2026-12-21):

- 8 of 15,616 rollout sequences in 61 steps had bit mismatches. Every such sequence had a response of more
  than 3,000 tokens, and the first mismatch was 2,870 to 6,694 tokens into the sequence.
- In 3 sequences replayed with fixed weights, a decode replay with forced tokens reproduced the rollout at batch
  size 1 and 64, and a prefill of the same tokens matched the trainer.
- In each, the first differing module was a QSA indexer (layers 15, 31, 19), at a position where the prefill
  logits had an exact tie at the top-k boundary.

Under `VLLM_BATCH_INVARIANT=1`, `qsa_select_paged_decode` now computes its logits with the prefill kernel, one
query row per request. A token then gets the same logits and the same selection whether it is decoded or
prefilled.

Measured after the change (8x B200, 2026-12-21 and 2026-12-22):

- Forced-token decode replays of the 3 sequences above, with CUDA graphs on: 0 mismatches against the trainer.
- The same DAPO-Math recipe and seed: 0 / 20,638,767 mismatched tokens in 50 steps. The run without the change had
  6 mismatching sequences (9,691 tokens) in its first 50 steps.

## Concurrency

The chunk-form GDN decode keeps one buffer per request in a pool, and its allocator never releases a
buffer. The source sizes the pool at 128 at most. An engine that has used more than 128 request slots then
takes the buffer of a live request, and that request's decode output is wrong (garbage tokens,
non-finite logprobs). Measured on the full model, one engine, 256 concurrent requests: about
106,000 to 120,000 mismatching tokens per run with the pool of 128, and 0 with a pool of 512.

This patch sizes the pool from `max_num_seqs`. `VLLM_BI_GDN_CHUNK_POOL_SIZE` can raise the pool
size, not lower it. Engine warmup uses every request slot, so with the pool of 128 an engine with
`max_num_seqs` above 128 gives wrong decode output from its first requests on.

Measured with this patch on the full model, one engine per row, 0 mismatches and 0 non-finite
logprobs in every phase:

| engine | phases (concurrent requests) |
|---|---|
| `max_num_seqs=512` | 16, 256, 64, 256, 512, 16, then 6 rounds of 128 with staggered arrival |
| `max_num_seqs=128` | 16, 256 at once (the scheduler queues the excess), 6 rounds of 128, 16 |
| `max_num_seqs=256`, per-request LoRA | 16, 256, 64, 256 |

A buffer costs about 96 MiB over the 30 GDN layers. vLLM's memory profiling does not count the pool,
so the pool takes memory that the KV cache would use. Set `max_num_seqs` to the number of
concurrent requests that the engine must serve.

| `max_num_seqs` | KV cache at `gpu_memory_utilization=0.85` on one B200 |
|---|---|
| 128 | 1,316,864 tokens (69.2 GiB) |
| 256 (LoRA engine) | 1,062,684 tokens (55.9 GiB) |
| 512 | 615,082 tokens (32.3 GiB) |
| 1024 (SkyRL's default) | The engine runs out of GPU memory during warmup. |

## Contents

- 8 new files: `_bi_ext_loader.py` (extension build and cache), `cublaslt_bi_cuda.py` (fixed-tree GEMM), `bi_hc_down_silu_cuda.py` + `.cu` (gated
  residual), `bi_qsa_topk_cuda.py` (deterministic top-k), `gdn_bi_cuda.py`, `gdn_bi_chunk_cuda.py` and
  `gdn_bi_cute_decode.py` (chunk-form GDN prefill and decode, SM100 only).
- 19 modified files. These needed manual resolution:

| file | resolution |
|---|---|
| `qwen_gdn_linear_attn.py` (7 regions) | Keeps the v0.36.0 structure and adds the chunk-form GDN paths. Speculative decoding under `VLLM_BATCH_INVARIANT=1` is allowed only with the SM100 chunk-form kernels; upstream rejects it everywhere. |
| `trtllm_bf16_moe.py` | Keeps both static methods. |
| `qsa.py` | Keeps v0.36.0: it has no CAKE small-batch decode branch for the source's guard. |
| `layernorm_guard.py` | Keeps the source's 8 rows per block under batch-invariant mode (upstream: 1). |

## First start

The new CUDA sources compile at first use and need `nvcc`. The first engine start then takes about 540 s; later
starts take about 120 s. The builds go to `VLLM_CACHE_ROOT` (default `/tmp/vllm_cache`).
