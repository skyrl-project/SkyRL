"""Ergo R3 (Rollout Routing Replay) alignment and recompute-safe context wiring.

Matches vLLM ``CapturableRouter`` / ``RoutedExpertsCapturer`` and Megatron-Bridge
``ErgoTopKRouter`` (``ergo_r3_routing_replay_context``):

- Rollout returns ``uint8`` tensor of shape ``[prompt_len + response_len - 1, num_layers, 8]``
  with ``routed_experts_prompt_start = 0``.
- Layer 0 is dense (``num_dense_blocks = 1``), so ``routed_experts[:, 0, :] == 0``.
- Active MoE layers use ABSOLUTE 0-based ``layer_id`` in ``1 .. num_layers - 1``
  (1..4 on 5L slice, 1..63 on 64L full model), NEVER 0-indexed ``moe_layer_idx``.
- Megatron sequence-parallel layers run in ``[S_local, B, H]`` order, so aligned
  ``[B, S, L, K]`` routes are TP-sliced on ``S``, transposed to ``[S_local, B, L, K]``,
  and flattened to ``[S_local * B, L, K]`` for ``ErgoTopKRouter.routing``.
- ``attach_ergo_r3_for_backward_recompute`` ensures activation-checkpoint recomputation
  during ``backward()`` re-enters the exact same R3 routing context!
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator, Optional

import torch

_FALLBACK_R3_TLS = threading.local()


def _get_ergo_r3_module():
    """Return ``(context_fn, tls_obj)`` from Megatron-Bridge ``modeling_ergo``, or local fallback."""
    try:
        from megatron.bridge.models.ergo import modeling_ergo

        return modeling_ergo.ergo_r3_routing_replay_context, modeling_ergo._R3_TLS
    except ImportError:

        @contextlib.contextmanager
        def _fallback_ctx(routed_experts: Optional[torch.Tensor]):
            prev = getattr(_FALLBACK_R3_TLS, "routed_experts", None)
            _FALLBACK_R3_TLS.routed_experts = routed_experts
            try:
                yield
            finally:
                _FALLBACK_R3_TLS.routed_experts = prev

        return _fallback_ctx, _FALLBACK_R3_TLS


def get_active_ergo_r3_tensor() -> Optional[torch.Tensor]:
    """Return the currently active thread-local R3 tensor (for diagnostics & tests)."""
    _, tls = _get_ergo_r3_module()
    return getattr(tls, "routed_experts", None)


def clear_ergo_r3_context() -> None:
    """Clear any active Ergo R3 thread-local routing replay state."""
    _, tls = _get_ergo_r3_module()
    tls.routed_experts = None


def validate_ergo_routed_experts(
    routed_experts: torch.Tensor,
    *,
    num_hidden_layers: int,
    num_experts: int = 256,
    top_k: int = 8,
    num_dense_blocks: int = 1,
    valid_token_mask: Optional[torch.Tensor] = None,
) -> None:
    """Validate Ergo R3 shape, dense-L0 zero invariant, and distinct expert IDs.

    Args:
        routed_experts: ``[T, num_hidden_layers, top_k]`` integer tensor (prompt_start=0).
        num_hidden_layers: Total layers including dense L0 (5 on slice, 64 on full model).
        num_experts: Total routed experts per MoE layer (256).
        top_k: Experts selected per token (8).
        num_dense_blocks: Number of leading dense layers (1 -> layer 0 is dense).
        valid_token_mask: Optional ``[T]`` boolean mask; padding rows (False) are skipped.
    """
    if routed_experts.ndim != 3:
        raise ValueError(
            f"Expected 3D Ergo routed_experts [T, num_layers, top_k], got shape {tuple(routed_experts.shape)}"
        )
    T, L, K = routed_experts.shape
    if L != num_hidden_layers:
        raise ValueError(
            f"Ergo routed_experts layer axis {L} != num_hidden_layers={num_hidden_layers} "
            "(must include dense layer 0 with absolute layer_id indexing 1..num_layers-1)"
        )
    if K != top_k:
        raise ValueError(f"Ergo routed_experts top_k={K} != expected {top_k}")
    if T == 0:
        return

    rows = routed_experts[valid_token_mask.bool()] if valid_token_mask is not None else routed_experts
    if rows.shape[0] == 0:
        return

    # 1. Dense layer 0 (and any leading dense blocks) must be identically zero.
    if num_dense_blocks > 0:
        dense_slice = rows[:, :num_dense_blocks, :]
        if not torch.all(dense_slice == 0):
            bad_max = int(dense_slice.max().item())
            raise ValueError(
                f"Ergo R3 invariant violated: dense layer(s) 0..{num_dense_blocks - 1} must be 0, "
                f"found max value {bad_max} (check absolute layer_id vs 0-indexed moe_layer_idx!)"
            )

    # 2. Active MoE layers (1..num_layers-1) must contain valid distinct expert IDs in [0, num_experts-1].
    moe_slice = rows[:, num_dense_blocks:, :]
    if moe_slice.numel() == 0:
        return
    min_id = int(moe_slice.min().item())
    max_id = int(moe_slice.max().item())
    if min_id < 0 or max_id >= num_experts:
        raise ValueError(f"Ergo R3 expert IDs out of range [0, {num_experts - 1}]: min={min_id}, max={max_id}")
    sorted_ids = torch.sort(moe_slice, dim=-1).values
    if torch.any(sorted_ids[..., 1:] == sorted_ids[..., :-1]):
        raise ValueError(f"Ergo R3 invariant violated: duplicate expert IDs found within a top-{top_k} row")


def align_ergo_r3_for_megatron(
    routed_experts_bslk: torch.Tensor,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    sequence_parallel: bool = True,
) -> torch.Tensor:
    """Convert batch-first ``[B, S, L, K]`` R3 indices to Megatron ``[S_local * B, L, K]``.

    Megatron's ``ErgoTopKRouter.routing`` receives flattened ``[S_local * B, E]`` logits
    in sequence-first ``(s_local, b)`` order after sequence-parallel TP slicing along ``S``.
    """
    if routed_experts_bslk.ndim != 4:
        raise ValueError(f"Expected 4D [B, S, L, K] aligned routed_experts, got {tuple(routed_experts_bslk.shape)}")
    B, S, L, K = routed_experts_bslk.shape
    if sequence_parallel and tp_size > 1:
        if S % tp_size != 0:
            raise ValueError(f"Sequence length {S} must be divisible by tp_size={tp_size} for SP R3 replay")
        chunk = S // tp_size
        sliced = routed_experts_bslk[:, tp_rank * chunk : (tp_rank + 1) * chunk, :, :]
    else:
        sliced = routed_experts_bslk
    # [B, S_local, L, K] -> [S_local, B, L, K] -> [S_local * B, L, K]
    return sliced.transpose(0, 1).contiguous().reshape(-1, L, K)


def pad_sequence_routed_experts_prompt_start0(
    per_seq_routes: list[torch.Tensor],
    *,
    seq_len: int,
    num_hidden_layers: int,
    top_k: int = 8,
    pad_value: int = -1,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Pad variable-length ``[prompt_len + response_len - 1, L, K]`` sequences into ``[B, seq_len, L, K]``.

    Preserves exact ``routed_experts_prompt_start=0`` causal alignment where row ``p``
    is causal input token ``seq[p]`` predicting ``seq[p + 1]``. Trailing final-token
    and right-pad positions receive ``pad_value`` (``-1``, handled as invalid mask by
    ``ErgoTopKRouter.routing``).
    """
    B = len(per_seq_routes)
    target_device = device if device is not None else (per_seq_routes[0].device if B > 0 else torch.device("cpu"))
    out = torch.full(
        (B, seq_len, num_hidden_layers, top_k),
        fill_value=pad_value,
        dtype=torch.int64,
        device=target_device,
    )
    for b, r in enumerate(per_seq_routes):
        t = min(int(r.shape[0]), seq_len)
        if t > 0:
            out[b, :t] = r[:t].to(device=target_device, dtype=torch.int64)
    return out


class _ErgoR3BackwardAttach(torch.autograd.Function):
    """Restores ``_R3_TLS.routed_experts`` at the entry of ``backward()`` for recompute."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, r3_local: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.r3_local = r3_local
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        _, tls = _get_ergo_r3_module()
        tls.routed_experts = ctx.r3_local
        return grad_output, None


def attach_ergo_r3_for_backward_recompute(
    output: torch.Tensor,
    r3_local: Optional[torch.Tensor],
) -> torch.Tensor:
    """Attach ``r3_local`` so activation-checkpoint recomputation sees identical R3 IDs."""
    if r3_local is None or not torch.is_grad_enabled() or not output.requires_grad:
        return output
    return _ErgoR3BackwardAttach.apply(output, r3_local)


@contextlib.contextmanager
def ergo_r3_replay_context(
    r3_local: Optional[torch.Tensor],
) -> Iterator[None]:
    """Enter ``ergo_r3_routing_replay_context`` from Megatron-Bridge (or fallback)."""
    ctx_fn, _ = _get_ergo_r3_module()
    with ctx_fn(r3_local):
        yield


@contextlib.contextmanager
def ergo_r3_schedule_cleanup() -> Iterator[None]:
    """Guarantee ``_R3_TLS.routed_experts`` is cleared after a forward/backward schedule.

    ``_ErgoR3BackwardAttach.backward`` installs the microbatch R3 tensor into thread-local
    storage so activation-checkpoint recomputation sees the exact forward routes. Wrapping
    Megatron's ``forward_backward_func`` in this context manager ensures no stale R3 tensor
    can leak into subsequent eval, reference, or non-R3 forwards even on exception.
    """
    try:
        yield
    finally:
        clear_ergo_r3_context()


def compute_packed_valid_r3_mask(
    router_padding_mask: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    num_packed_rows: int,
) -> Optional[torch.Tensor]:
    """Derive a packed ``[num_packed_rows]`` boolean valid-token mask excluding trailing padding rows.

    SkyRL packs ``rollout_expert_indices`` over real tokens where ``attention_mask == 1``
    (including the final sequence token whose route is a synthetic ``replay_padding_row``
    marked True in ``router_padding_mask``). Excluding ``router_padding_mask == True`` rows
    prevents false-positive dense-L0 validation failures on those trailing padding rows.
    """
    if router_padding_mask is None or attention_mask is None:
        return None
    attn = attention_mask.to(torch.bool)
    valid_2d = ~router_padding_mask.to(torch.bool)
    packed_valid = valid_2d[attn]
    if packed_valid.shape[0] != num_packed_rows:
        return None
    return packed_valid
