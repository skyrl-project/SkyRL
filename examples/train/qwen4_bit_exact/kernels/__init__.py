"""Trainer ops whose forward bits equal the rollout engine's (vLLM with ``VLLM_BATCH_INVARIANT=1``)."""

from examples.train.qwen4_bit_exact.kernels.linear import (
    bit_exact_linear,
    bit_exact_lora_linear,
    fold_lora_b,
    stack_lora_factors,
)
from examples.train.qwen4_bit_exact.kernels.vjp import (
    kernel_forward_reference_backward,
)

__all__ = [
    "bit_exact_linear",
    "bit_exact_lora_linear",
    "fold_lora_b",
    "kernel_forward_reference_backward",
    "stack_lora_factors",
]
