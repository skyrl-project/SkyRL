"""vLLM's batch-invariant kernels, called from the trainer process.

Importing this module does not import vLLM. ``init_vllm_batch_invariance`` must run before the first
kernel call. It has process-wide effects: vLLM replaces the CUDA ``softmax``, ``log_softmax``, ``bmm``
and ``mean`` kernels, and turns TF32 off. vLLM also pins NCCL to one channel with a fixed algorithm, which
``init_vllm_batch_invariance`` undoes.
"""

import functools
import os
import sys
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor

_ENV = "VLLM_BATCH_INVARIANT"
# These do not slow down transfers, and NCCL must read them as vLLM set them.
_KEPT_NCCL_ENV = ("NCCL_LAUNCH_MODE", "NCCL_NO_CACHE")
_initialized = False


def init_vllm_batch_invariance() -> None:
    """Turns on vLLM's batch-invariant mode in this process.

    vLLM pins the channels, protocol and algorithm of NCCL to fix the order of its sums. The bit-exact forward uses
    NCCL only to move data and adds in its own kernels, so this function restores the NCCL variables. One channel
    limits the bandwidth of the context parallel and expert parallel exchanges. Call it before the first NCCL call.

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

    before = dict(os.environ)
    init_batch_invariance()
    for name in [n for n in os.environ if n.startswith("NCCL_") and n not in _KEPT_NCCL_ENV]:
        if name in before:
            os.environ[name] = before[name]
        else:
            del os.environ[name]
    _initialized = True


def vllm_linear(x: Tensor, weight: Tensor) -> Tensor:
    """vLLM's unquantized linear under batch-invariant mode: the persistent Triton GEMM, no split-K."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight, None)


class ExpertRows(NamedTuple):
    """The output rows of (token, expert) pairs, before the sum over the experts of a token."""

    base: Tensor  # [P, C]
    delta: Optional[Tensor]  # [P, C]: the LoRA output of ``down``, already multiplied by the routing weight


@functools.lru_cache(maxsize=None)
def _row_experts(cls):
    """``cls`` (vLLM's LoRA experts) that keeps its rows in ``rows`` and skips the sum over the experts of a token."""

    class RowExperts(cls):
        rows: Optional[ExpertRows] = None

        def _finalize_with_w2_lora(self, output, base, weights, slots, delta, num_tokens, top_k, scale=1.0):
            self.rows = ExpertRows(base.index_select(0, slots.flatten().long()), delta.flatten(0, 1))

    return RowExperts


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

    def route(self, x: Tensor, router_logits: Tensor, top_k: int) -> Tuple[Tensor, Tensor]:
        """The engine's router: ``(routing weights, expert ids)``, both ``[T, top_k]``."""
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )

        weights, ids, _ = fused_topk(x, router_logits, top_k, renormalize=True)
        return weights, ids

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
        weights, ids = self.route(x, router_logits, top_k)
        experts = self._expert_kernels(block_layout, top_k)
        self._map_tokens(x.shape[0], adapter=int(lora_a_stacked is not None))
        output = self._apply_experts(experts, x, block_layout, weights, ids, lora_a_stacked, lora_b_stacked)
        return output, ids

    def expert_rows(
        self,
        x: Tensor,
        ids: Tensor,
        weights: Tensor,
        block_layout: Tuple[Tensor, Tensor],
        lora_a_stacked: Optional[Tuple[Tensor, ...]] = None,
        lora_b_stacked: Optional[Tuple[Tensor, ...]] = None,
    ) -> ExpertRows:
        """The rows of ``routed_experts`` for single (token, expert) pairs, before the sum over a token's experts.

        Each pair goes through the kernel as a token with one expert. The weights and the factors can hold a part of
        the experts, as on an expert parallel rank.

        Args:
            x: ``[P, C]``, the token of each pair.
            ids: ``[P]``, the expert of each pair, as an index into ``block_layout``.
            weights: ``[P]``, the routing weight of each pair.
        """
        has_adapter = lora_a_stacked is not None
        if x.shape[0] == 0:
            return ExpertRows(x.new_empty(x.shape), x.new_empty(x.shape) if has_adapter else None)
        experts = self._expert_kernels(block_layout, top_k=1, rows=True)
        ids, weights = ids.to(torch.int32).view(-1, 1), weights.contiguous().view(-1, 1)
        if not has_adapter:
            base, _, slots, *_ = experts.invoke_routed_moe(
                hidden_states=x,
                w1=block_layout[0],
                w2=block_layout[1],
                topk_ids_and_weights=(ids, weights),
                gemm1_lora_delta=None,
                global_num_experts=block_layout[1].shape[0],
                a1q_scale=None,
                output=None,
            )
            return ExpertRows(base.index_select(0, slots.flatten().long()), None)
        if self._mapped is None:
            self._map_tokens(1)
        # The number of pairs changes with every layer. An explicit mapping (all pairs on slot 0) keeps the wrapper's
        # own mapping, which takes a host loop over the tokens to rebuild.
        slot_type = self._wrapper.token_mapping_meta.token_lora_mapping.dtype
        mapping = torch.zeros(x.shape[0], dtype=slot_type, device=self.device)
        self._apply_experts(experts, x, block_layout, weights, ids, lora_a_stacked, lora_b_stacked, mapping)
        rows, experts.rows = experts.rows, None
        return rows

    def _apply_experts(self, experts, x, block_layout, weights, ids, lora_a_stacked, lora_b_stacked, mapping=None):
        """Runs ``experts.apply`` with the adapter in slot 0. ``mapping``: the slot of each token, if it is not the
        wrapper's mapping."""
        from vllm.lora.ops.triton_ops import fused_moe_lora_op
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.lora_context import (
            MoELoRAContext,
        )

        num_experts, top_k = block_layout[1].shape[0], ids.shape[1]
        a, b = (lora_a_stacked, lora_b_stacked) if lora_a_stacked is not None else ((None,) * 3, (None,) * 3)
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
                local_token_lora_mapping=mapping,
            )
        )
        output = torch.empty_like(x)
        empty = x.new_empty(0)
        cached = set(fused_moe_lora_op._LORA_PTR_DICT)
        try:
            experts.apply(
                output=output,
                hidden_states=x,
                w1=block_layout[0],
                w2=block_layout[1],
                topk_weights=weights,
                topk_ids=ids,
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
        return output

    @staticmethod
    def finalize_expert_rows(base: Tensor, delta: Optional[Tensor], weights: Tensor) -> Tensor:
        """The engine's sum over the experts of a token: ``[T, C]`` from ``[T * top_k, C]`` rows in (token, k) order."""
        from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
            bi_trtllm_moe_finalize,
        )
        from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
            TrtLlmBf16LoRAExperts,
        )

        tokens, top_k = weights.shape
        slots = torch.arange(tokens * top_k, dtype=torch.int32, device=base.device)
        if delta is None:
            return bi_trtllm_moe_finalize(base, weights, slots.view(tokens, top_k))
        output = base.new_empty((tokens, base.shape[-1]))
        TrtLlmBf16LoRAExperts._finalize_with_w2_lora(
            output, base, weights, slots, delta.view(tokens, top_k, -1), tokens, top_k
        )
        return output

    def _expert_kernels(self, block_layout: Tuple[Tensor, Tensor], top_k: int, rows: bool = False):
        """vLLM's LoRA experts for these weights. ``rows``: the variant that keeps the rows (``_row_experts``)."""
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

        experts, blocks, width, block = block_layout[1].shape
        key = (experts, top_k, width, blocks * block, rows)
        if key not in self._experts:
            if not TrtLlmBf16LoRAExperts._supports_batch_invariance():
                raise RuntimeError("Bit-exact LoRA on the routed experts needs the vLLM fork that this folder pins")
            config = FusedMoEConfig(
                num_experts=experts,
                experts_per_token=top_k,
                hidden_dim=width,
                intermediate_size=blocks * block,
                num_local_experts=experts,
                num_logical_experts=experts,
                moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                activation=MoEActivation.SILU,
                in_dtype=torch.bfloat16,
                device=self.device,
                routing_method=RoutingMethodType.Renormalize,
            )
            cls = _row_experts(TrtLlmBf16LoRAExperts) if rows else TrtLlmBf16LoRAExperts
            self._experts[key] = cls(config, FUSED_MOE_UNQUANTIZED_CONFIG)
        return self._experts[key]
