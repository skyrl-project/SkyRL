"""The LM-head logprob backend ``trainer.fused_lm_head_logprob_backend=vllm_bit_exact``.

Importing this module registers the backend. The driver and the policy workers both import it.
"""

from typing import Optional

import torch
import torch.distributed as dist

from examples.train.qwen4_bit_exact.kernels import qwen4_ops as ops
from skyrl.train.fused_lm_head import register_fused_lm_head_backend

BACKEND = "vllm_bit_exact"


def vllm_bit_exact_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int,
    chunk_size: int,
    tp_group: torch.distributed.ProcessGroup,
    active_mask: Optional[torch.Tensor],
    compute_entropy: bool,
    entropy_requires_grad: bool,
    softcap: Optional[float],
    temperature: float,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``fused_lm_head_logprob_backend="vllm_bit_exact"``: the rollout engine's LM-head GEMM and logprob kernel.

    ``hidden`` is ``[B, S, H]`` and ``target`` ``[B, S]``. Entropy, when requested, comes from the PyTorch math
    on the same logits; only the logprobs are bit-exact.
    """
    if dist.is_initialized() and dist.get_world_size(tp_group) != 1:
        raise NotImplementedError("fused_lm_head_logprob_backend='vllm_bit_exact' needs tensor_model_parallel_size=1.")
    if softcap is not None:
        raise NotImplementedError("fused_lm_head_logprob_backend='vllm_bit_exact' does not support a logit softcap.")
    if vocab_start_index != 0 or vocab_end_index != weight.shape[0]:
        raise ValueError(f"Expected the whole vocabulary, got rows [{vocab_start_index}, {vocab_end_index})")
    batch, seq, hidden_size = hidden.shape
    # Megatron's Float16Module returns the last stage's output in FP32. The cast back to the weight dtype is
    # exact for values that came from BF16, and gives the kernel the engine's bits.
    flat_hidden = hidden.reshape(-1, hidden_size).to(weight.dtype)
    flat_target = target.reshape(-1).long()
    logprobs = ops.token_logprobs_op(
        flat_hidden, weight, flat_target, temperature=temperature, chunk_size=chunk_size
    ).view(batch, seq)
    if active_mask is not None:
        logprobs = logprobs.masked_fill(~active_mask.to(torch.bool), 0.0)
    if not compute_entropy:
        return logprobs

    chunks = []
    with torch.set_grad_enabled(entropy_requires_grad and torch.is_grad_enabled()):
        for start in range(0, flat_hidden.shape[0], chunk_size):
            logits = torch.nn.functional.linear(flat_hidden[start : start + chunk_size], weight).float() / temperature
            log_p = torch.log_softmax(logits, dim=-1)
            chunks.append(-(log_p.exp() * log_p).sum(dim=-1))
    entropy = torch.cat(chunks).view(batch, seq)
    if active_mask is not None:
        entropy = entropy.masked_fill(~active_mask.to(torch.bool), 0.0)
    return logprobs, entropy


register_fused_lm_head_backend(BACKEND, vllm_bit_exact_logprobs)
