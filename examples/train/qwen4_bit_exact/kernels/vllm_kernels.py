"""vLLM's batch-invariant kernels, called from the trainer process.

Importing this module does not import vLLM. ``init_vllm_batch_invariance`` must run before the first
kernel call. It has process-wide effects: vLLM replaces the CUDA ``softmax``, ``log_softmax``, ``bmm``
and ``mean`` kernels, turns TF32 off, and pins NCCL to one channel with a fixed algorithm.
"""

import os
import sys
from typing import Optional, Tuple

import torch
from torch import Tensor

_ENV = "VLLM_BATCH_INVARIANT"
_initialized = False


def init_vllm_batch_invariance() -> None:
    """Turns on vLLM's batch-invariant mode in this process.

    Raises:
        RuntimeError: ``VLLM_BATCH_INVARIANT`` is not ``1``, or vLLM's LoRA kernels were imported while
            it was unset. vLLM reads the variable once when those modules load.
    """
    global _initialized
    if _initialized:
        return
    if os.environ.get(_ENV) != "1":
        raise RuntimeError(f"Bit-exact trainer ops need {_ENV}=1 in the trainer process environment.")
    lora_utils = sys.modules.get("vllm.lora.ops.triton_ops.utils")
    if lora_utils is not None and not lora_utils.is_batch_invariant:
        raise RuntimeError(f"vLLM's LoRA kernels were imported before {_ENV}=1 was set.")
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    init_batch_invariance()
    _initialized = True


def vllm_linear(x: Tensor, weight: Tensor) -> Tensor:
    """vLLM's unquantized linear under batch-invariant mode: the persistent Triton GEMM, no split-K."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight, None)


class VLLMLoRAKernel:
    """vLLM's GPU LoRA path (punica shrink + expand) with every token on one adapter.

    Builds the same ``PunicaWrapperGPU`` a vLLM worker builds and maps all tokens to adapter slot 0.
    ``max_lora_rank`` must equal the engines' ``max_lora_rank``: the kernels' launch config depends on
    the stacked factor shapes.

    vLLM caches kernel arguments per factor address and never drops them. An engine's factors keep their
    addresses. The trainer's factors are new tensors in each forward, so each call drops its own entries.
    """

    def __init__(self, device: torch.device, max_lora_rank: int, max_tokens: int = 8192):
        self.device = device
        self.max_lora_rank = max_lora_rank
        self._wrapper = None
        self._capacity = 0
        self._mapped = None
        self._experts = {}
        self._grow(max_tokens)

    def _grow(self, max_tokens: int) -> None:
        from vllm.config.lora import LoRAConfig
        from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

        lora_config = LoRAConfig(max_lora_rank=self.max_lora_rank, max_loras=1, lora_dtype=torch.bfloat16)
        self._wrapper = PunicaWrapperGPU(max_tokens, max_tokens, self.device, lora_config=lora_config)
        self._capacity = max_tokens
        self._mapped = None

    def _map_tokens(self, num_tokens: int, adapter: int = 1) -> None:
        """Maps all tokens to ``adapter``: 1 is slot 0, 0 is the base model."""
        from vllm.lora.layers.utils import LoRAMapping

        if num_tokens > self._capacity:
            self._grow(max(num_tokens, 2 * self._capacity))
        if (num_tokens, adapter) != self._mapped:
            mapping = LoRAMapping(index_mapping=(adapter,) * num_tokens, prompt_mapping=(adapter,), is_prefill=True)
            self._wrapper.update_metadata(mapping, [1], 1, 1)
            self._mapped = (num_tokens, adapter)

    def __call__(
        self,
        y: Tensor,
        x: Tensor,
        lora_a_stacked: Tuple[Tensor, ...],
        lora_b_stacked: Tuple[Tensor, ...],
        output_slices: Tuple[int, ...],
    ) -> None:
        from vllm.lora.ops.triton_ops import utils as lora_utils

        self._map_tokens(x.shape[0])
        try:
            self._wrapper.add_lora_linear(y, x, lora_a_stacked, lora_b_stacked, 1.0, output_slices)
        finally:
            # The cache entries hold the factors (or their addresses), which do not outlive this call.
            lora_utils._LORA_A_PTR_DICT.pop(tuple(t.data_ptr() for t in lora_a_stacked), None)
            lora_utils._LORA_B_PTR_DICT.pop(tuple(t.data_ptr() for t in lora_b_stacked), None)

    def routed_experts(
        self,
        x: Tensor,
        router_logits: Tensor,
        block_layout: Tuple[Tensor, Tensor],
        top_k: int,
        lora_a_stacked: Optional[Tuple[Tensor, ...]] = None,
        lora_b_stacked: Optional[Tuple[Tensor, ...]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """vLLM's routed experts in an engine that has LoRA slots on the experts: ``(output, expert ids)``.

        Runs the engine's router and its ``TrtLlmBf16LoRAExperts``. The factors are ``[1, E, rank, in]`` and
        ``[1, E, out, rank]`` in the order gate, up, down, with the engine's expert slot rank. Without factors, all
        tokens take the path of a request without an adapter.
        """
        from vllm.lora.ops.triton_ops import fused_moe_lora_op
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.lora_context import (
            MoELoRAContext,
        )
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )

        w_gate_up, w_down = block_layout
        num_experts, hidden_size = w_down.shape[0], x.shape[-1]
        intermediate_size = w_down.shape[1] * w_down.shape[3]
        experts = self._expert_kernels(num_experts, top_k, hidden_size, intermediate_size)
        has_adapter = lora_a_stacked is not None
        self._map_tokens(x.shape[0], adapter=int(has_adapter))
        a, b = (lora_a_stacked, lora_b_stacked) if has_adapter else ((None,) * 3, (None,) * 3)
        experts.set_lora_context(
            MoELoRAContext(
                w13_lora_a_stacked=tuple(a[:2]),
                w13_lora_b_stacked=tuple(b[:2]),
                w2_lora_a_stacked=tuple(a[2:]),
                w2_lora_b_stacked=tuple(b[2:]),
                adapter_enabled=torch.ones(2, dtype=torch.int, device=self.device),
                max_loras=1,
                top_k=top_k,
                w13_num_slices=2,
                fully_sharded=False,
                tp_rank=0,
                tp_size=1,
                local_num_experts=num_experts,
                punica_wrapper=self._wrapper,
                use_tuned_config=False,
            )
        )
        topk_weights, topk_ids, _ = fused_topk(x, router_logits, top_k, renormalize=True)
        output = torch.empty_like(x)
        empty = x.new_empty(0)
        cached = set(fused_moe_lora_op._LORA_PTR_DICT)
        try:
            experts.apply(
                output=output,
                hidden_states=x,
                w1=w_gate_up,
                w2=w_down,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=empty,
                workspace2=empty,
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )
        finally:
            # As in ``__call__``. The context also holds the factors.
            for key in set(fused_moe_lora_op._LORA_PTR_DICT) - cached:
                del fused_moe_lora_op._LORA_PTR_DICT[key]
            experts.set_lora_context(None)
        return output, topk_ids

    def _expert_kernels(self, num_experts: int, top_k: int, hidden_size: int, intermediate_size: int):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FUSED_MOE_UNQUANTIZED_CONFIG,
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
        )
        from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
            TrtLlmBf16LoRAExperts,
        )

        key = (num_experts, top_k, hidden_size, intermediate_size)
        if key not in self._experts:
            if not TrtLlmBf16LoRAExperts._supports_batch_invariance():
                raise RuntimeError("Bit-exact LoRA on the routed experts needs the vLLM fork that this folder pins")
            config = FusedMoEConfig(
                num_experts=num_experts,
                experts_per_token=top_k,
                hidden_dim=hidden_size,
                intermediate_size=intermediate_size,
                num_local_experts=num_experts,
                num_logical_experts=num_experts,
                moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                activation=MoEActivation.SILU,
                in_dtype=torch.bfloat16,
                device=self.device,
                routing_method=RoutingMethodType.Renormalize,
            )
            self._experts[key] = TrtLlmBf16LoRAExperts(config, FUSED_MOE_UNQUANTIZED_CONFIG)
        return self._experts[key]
