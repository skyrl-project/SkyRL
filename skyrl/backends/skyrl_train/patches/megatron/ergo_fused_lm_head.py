"""Fused tiled Triton linear log-prob & entropy kernel for Ergo's 262,144-vocab FP32 lm_head.

Computes exact FP32 online log-sum-exp, target-token log-probabilities, and optional
exact FP32 online Shannon entropy across vocabulary tiles WITHOUT materializing the full
``[B, S, 262144]`` (or ``[B, S, vocab_local]``) FP32 logits tensor in HBM.

Supports:
- Both FP32 ``lm_head`` weights (IEEE FP32 dot product) and BF16 ``lm_head``
  weights accumulating directly into FP32 logits (matching ``ErgoOutputLayer`` without
  intermediate BF16 logit output rounding).
- Optional ``lm_head`` LoRA adapter delta (``lora_a [r, H]``, ``lora_b [V_local, r]``,
  ``lora_scaling``) fused directly inside the vocab tile loop with exact analytical
  backward for ``d_hidden``, ``d_weight``, ``d_lora_a`` (TP-all-reduced across vocab
  shards), and ``d_lora_b``.
- Optional online Shannon entropy ``H = log(l) - sum_j p_j * (z_j - m)`` (cancellation-free
  even for large logits) with optional ``entropy_requires_grad=True`` exact backward.
- Vocab-parallel Tensor Parallelism (``TP >= 1``) via ``tp_group`` global max /
  sum-exp / entropy-stat / target-logit reductions, with safe OOV target masking in both
  forward and backward.
- Clean PyTorch chunked fallback when Triton/CUDA is unavailable (CPU tests).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def _mm_fp32_out(a: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    """Compute ``a @ b_t`` accumulating into FP32 without intermediate BF16 logit rounding."""
    if a.dtype == torch.float32 and b_t.dtype == torch.float32:
        return torch.matmul(a, b_t)
    # Use native FP32-output tensor-core matmul on CUDA when supported; fall back to FP32 matmul.
    if a.is_cuda and b_t.is_cuda and a.dtype == b_t.dtype:
        try:
            return torch.mm(a, b_t, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.matmul(a.float(), b_t.float())


if _TRITON_AVAILABLE:

    @triton.jit
    def _ergo_fused_logprob_fwd_split_kernel(
        hidden_ptr,
        weight_ptr,
        target_ptr,
        lora_u_ptr,
        lora_b_ptr,
        split_max_ptr,
        split_sumexp_ptr,
        split_sumexp_dz_ptr,
        split_target_logit_ptr,
        M,
        H,
        V_local,
        R,
        vocab_start,
        vocab_per_split,
        inv_temp,
        stride_hm: tl.int64,
        stride_hk: tl.int64,
        stride_wn: tl.int64,
        stride_wk: tl.int64,
        stride_um: tl.int64,
        stride_ur: tl.int64,
        stride_bn: tl.int64,
        stride_br: tl.int64,
        stride_sm: tl.int64,
        stride_ss: tl.int64,
        HAS_LORA: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_s = tl.program_id(axis=1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_k = tl.arange(0, BLOCK_K)

        targets = tl.load(target_ptr + offs_m, mask=mask_m, other=-1).to(tl.int64)
        local_targets = targets - vocab_start

        split_v_start = pid_s * vocab_per_split
        split_v_end = tl.minimum(split_v_start + vocab_per_split, V_local)

        m_running = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_running = tl.zeros((BLOCK_M,), dtype=tl.float32)
        s_running = tl.zeros((BLOCK_M,), dtype=tl.float32)
        t_logit = tl.zeros((BLOCK_M,), dtype=tl.float32)

        if HAS_LORA:
            offs_r = tl.arange(0, BLOCK_R)
            mask_r = offs_r < R
            u_tile = tl.load(
                lora_u_ptr + offs_m[:, None] * stride_um + offs_r[None, :] * stride_ur,
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)

        v_cur = split_v_start
        while v_cur < split_v_end:
            offs_n = v_cur + tl.arange(0, BLOCK_N)
            mask_n = offs_n < split_v_end

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                k_idx = k0 + offs_k
                mask_k = k_idx < H
                h_tile = tl.load(
                    hidden_ptr + offs_m[:, None] * stride_hm + k_idx[None, :] * stride_hk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    weight_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                if USE_IEEE_FP32:
                    acc = tl.dot(h_tile.to(tl.float32), tl.trans(w_tile.to(tl.float32)), acc, input_precision="ieee")
                else:
                    acc = tl.dot(h_tile, tl.trans(w_tile), acc)

            if HAS_LORA:
                b_tile = tl.load(
                    lora_b_ptr + offs_n[:, None] * stride_bn + offs_r[None, :] * stride_br,
                    mask=mask_n[:, None] & mask_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(u_tile, tl.trans(b_tile), input_precision="ieee")

            logits = acc * inv_temp

            # Target logit gather for targets inside this vocab tile.
            is_target = (local_targets[:, None] == offs_n[None, :]) & mask_n[None, :] & mask_m[:, None]
            t_logit += tl.sum(tl.where(is_target, logits, 0.0), axis=1)

            # Online log-sum-exp & shifted-logit entropy accumulator with OOB masked to -inf.
            logits_lse = tl.where(mask_n[None, :], logits, float("-inf"))
            tile_max = tl.max(logits_lse, axis=1)
            new_max = tl.maximum(m_running, tile_max)
            has_prev = m_running != float("-inf")
            delta = tl.where(has_prev, m_running - new_max, 0.0)
            alpha = tl.where(has_prev, tl.exp(delta), 0.0)
            dz_tile = tl.where(mask_n[None, :], logits_lse - new_max[:, None], 0.0)
            exp_tile = tl.where(mask_n[None, :], tl.exp(dz_tile), 0.0)
            if COMPUTE_ENTROPY:
                # S = sum_j exp(z_j - m) * (z_j - m) updates stably under shift m_old -> m_new:
                # S_new = alpha * (S_old + delta * l_old) + sum_tile exp(z - m_new) * (z - m_new)
                s_running = alpha * (s_running + delta * l_running) + tl.sum(exp_tile * dz_tile, axis=1)
            l_running = l_running * alpha + tl.sum(exp_tile, axis=1)
            m_running = new_max

            v_cur += BLOCK_N

        out_off = offs_m * stride_sm + pid_s * stride_ss
        tl.store(split_max_ptr + out_off, m_running, mask=mask_m)
        tl.store(split_sumexp_ptr + out_off, l_running, mask=mask_m)
        if COMPUTE_ENTROPY:
            tl.store(split_sumexp_dz_ptr + out_off, s_running, mask=mask_m)
        tl.store(split_target_logit_ptr + out_off, t_logit, mask=mask_m)


def _select_vocab_splits(M: int, V_local: int) -> Tuple[int, int]:
    """Choose a balanced vocab split count keeping staging buffers tiny (<2 MiB)."""
    if V_local <= 4096:
        return 1, V_local
    num_splits = min(32, max(4, (V_local + 4095) // 4096))
    if M >= 4096:
        num_splits = min(num_splits, 16)
    vocab_per_split = math.ceil(V_local / num_splits)
    vocab_per_split = ((vocab_per_split + 127) // 128) * 128
    num_splits = math.ceil(V_local / vocab_per_split)
    return num_splits, vocab_per_split


def _forward_tiled_triton(
    hidden_2d: torch.Tensor,
    weight_2d: torch.Tensor,
    target_1d: torch.Tensor,
    vocab_start_index: int,
    temperature: float,
    lora_a: Optional[torch.Tensor],
    lora_b: Optional[torch.Tensor],
    lora_scaling: float,
    compute_entropy: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run Triton tiled forward returning ``(m_local, l_local, t_local, s_local)``."""
    M, H = hidden_2d.shape
    V_local = weight_2d.shape[0]
    device = hidden_2d.device
    num_splits, vocab_per_split = _select_vocab_splits(M, V_local)

    has_lora = lora_a is not None and lora_b is not None
    if has_lora:
        assert lora_a is not None and lora_b is not None
        R = int(lora_a.shape[0])
        lora_u = torch.matmul(hidden_2d.float(), lora_a.float().t()) * float(lora_scaling)
        lora_u = lora_u.contiguous()
        lora_b_c = lora_b.contiguous()
        block_r = max(16, 1 << (R - 1).bit_length())
    else:
        R = 0
        lora_u = torch.empty((1, 1), dtype=torch.float32, device=device)
        lora_b_c = torch.empty((1, 1), dtype=torch.float32, device=device)
        block_r = 16

    use_ieee_fp32 = weight_2d.dtype == torch.float32
    if use_ieee_fp32:
        h_in = hidden_2d.to(torch.float32).contiguous()
        w_in = weight_2d.contiguous()
        block_m, block_n, block_k = 32, 64, 32
    else:
        h_in = hidden_2d.to(weight_2d.dtype).contiguous()
        w_in = weight_2d.contiguous()
        block_m, block_n, block_k = 32, 128, 64

    split_max = torch.empty((M, num_splits), dtype=torch.float32, device=device)
    split_sumexp = torch.empty((M, num_splits), dtype=torch.float32, device=device)
    split_sumexp_dz = (
        torch.empty((M, num_splits), dtype=torch.float32, device=device)
        if compute_entropy
        else torch.empty((1, 1), dtype=torch.float32, device=device)
    )
    split_tlogit = torch.empty((M, num_splits), dtype=torch.float32, device=device)

    grid = (triton.cdiv(M, block_m), num_splits)
    _ergo_fused_logprob_fwd_split_kernel[grid](
        h_in,
        w_in,
        target_1d.contiguous(),
        lora_u,
        lora_b_c,
        split_max,
        split_sumexp,
        split_sumexp_dz,
        split_tlogit,
        M,
        H,
        V_local,
        R,
        int(vocab_start_index),
        int(vocab_per_split),
        float(1.0 / temperature),
        h_in.stride(0),
        h_in.stride(1),
        w_in.stride(0),
        w_in.stride(1),
        lora_u.stride(0),
        lora_u.stride(1),
        lora_b_c.stride(0),
        lora_b_c.stride(1),
        split_max.stride(0),
        split_max.stride(1),
        HAS_LORA=has_lora,
        COMPUTE_ENTROPY=compute_entropy,
        USE_IEEE_FP32=use_ieee_fp32,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=2,
    )

    m_local = split_max.max(dim=1).values
    valid_s = split_max != float("-inf")
    delta_s = torch.where(valid_s, split_max - m_local.unsqueeze(1), torch.zeros_like(split_max))
    alpha_s = torch.where(valid_s, torch.exp(delta_s), torch.zeros_like(split_max))
    l_local = (split_sumexp * alpha_s).sum(dim=1)
    s_local = (alpha_s * (split_sumexp_dz + delta_s * split_sumexp)).sum(dim=1) if compute_entropy else None
    t_local = split_tlogit.sum(dim=1)
    return m_local, l_local, t_local, s_local


def _forward_tiled_torch(
    hidden_2d: torch.Tensor,
    weight_2d: torch.Tensor,
    target_1d: torch.Tensor,
    vocab_start_index: int,
    temperature: float,
    lora_a: Optional[torch.Tensor],
    lora_b: Optional[torch.Tensor],
    lora_scaling: float,
    compute_entropy: bool,
    vocab_tile_size: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Memory-bounded PyTorch tiled fallback (exact FP32 online LSE & entropy, zero full-vocab allocation)."""
    M = hidden_2d.shape[0]
    V_local = weight_2d.shape[0]
    device = hidden_2d.device
    inv_temp = 1.0 / float(temperature)
    local_targets = target_1d - int(vocab_start_index)

    has_lora = lora_a is not None and lora_b is not None
    lora_u = (
        torch.matmul(hidden_2d.float(), lora_a.float().t()) * float(lora_scaling)
        if has_lora and lora_a is not None
        else None
    )

    m_running = torch.full((M,), float("-inf"), dtype=torch.float32, device=device)
    l_running = torch.zeros((M,), dtype=torch.float32, device=device)
    s_running = torch.zeros((M,), dtype=torch.float32, device=device) if compute_entropy else None
    t_logit = torch.zeros((M,), dtype=torch.float32, device=device)
    h_in = hidden_2d.to(weight_2d.dtype)

    for v0 in range(0, V_local, vocab_tile_size):
        v1 = min(v0 + vocab_tile_size, V_local)
        w_tile = weight_2d[v0:v1]
        logits = _mm_fp32_out(h_in, w_tile.t())
        if has_lora and lora_u is not None and lora_b is not None:
            logits = logits + torch.matmul(lora_u, lora_b[v0:v1].float().t())
        if inv_temp != 1.0:
            logits = logits * inv_temp

        in_tile = (local_targets >= v0) & (local_targets < v1)
        if in_tile.any():
            idx = (local_targets[in_tile] - v0).unsqueeze(1)
            t_logit[in_tile] = logits[in_tile].gather(1, idx).squeeze(1)

        tile_max = logits.max(dim=1).values
        new_max = torch.maximum(m_running, tile_max)
        has_prev = m_running != float("-inf")
        delta = torch.where(has_prev, m_running - new_max, torch.zeros_like(m_running))
        alpha = torch.where(has_prev, torch.exp(delta), torch.zeros_like(m_running))
        dz_tile = logits - new_max.unsqueeze(1)
        exp_tile = torch.exp(dz_tile)
        if compute_entropy and s_running is not None:
            s_running = alpha * (s_running + delta * l_running) + (exp_tile * dz_tile).sum(dim=1)
        l_running = l_running * alpha + exp_tile.sum(dim=1)
        m_running = new_max

    return m_running, l_running, t_logit, s_running


class ErgoFusedLinearLogprobTriton(torch.autograd.Function):
    """Tiled Triton FP32 online-LSE log-prob (& optional entropy) op for Ergo's 262k lm_head.

    Never materializes ``[B, S, V]`` logits in HBM. Supports frozen FP32/BF16 ``lm_head``,
    optional ``lm_head`` LoRA (``lora_a``, ``lora_b``, ``lora_scaling``), vocab-parallel
    TP reductions (including TP-all-reduced ``d_lora_a``), and optional exact Shannon
    entropy with optional ``entropy_requires_grad``.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
        tp_group: Optional[dist.ProcessGroup] = None,
        temperature: float = 1.0,
        lora_a: Optional[torch.Tensor] = None,
        lora_b: Optional[torch.Tensor] = None,
        lora_scaling: float = 1.0,
        vocab_tile_size: int = 4096,
        token_chunk_size: int = 512,
        inference_only: bool = False,
        return_entropy: bool = False,
        entropy_requires_grad: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if hidden.ndim != 3:
            raise ValueError(f"Expected 3D hidden [B, S, H], got {tuple(hidden.shape)}")
        if target.shape != hidden.shape[:2]:
            raise ValueError(f"Expected target shape {tuple(hidden.shape[:2])}, got {tuple(target.shape)}")

        B, S, H = hidden.shape
        M = B * S
        hidden_2d = hidden.reshape(M, H)
        target_1d = target.reshape(M).to(torch.int64)

        use_triton = _TRITON_AVAILABLE and hidden.is_cuda and weight.is_cuda
        if use_triton:
            m_local, l_local, t_local, s_local = _forward_tiled_triton(
                hidden_2d,
                weight,
                target_1d,
                vocab_start_index,
                temperature,
                lora_a,
                lora_b,
                lora_scaling,
                compute_entropy=bool(return_entropy),
            )
        else:
            m_local, l_local, t_local, s_local = _forward_tiled_torch(
                hidden_2d,
                weight,
                target_1d,
                vocab_start_index,
                temperature,
                lora_a,
                lora_b,
                lora_scaling,
                compute_entropy=bool(return_entropy),
                vocab_tile_size=vocab_tile_size,
            )

        tp_world_size = 1 if tp_group is None else dist.get_world_size(tp_group)
        if tp_world_size > 1:
            m_global = m_local.clone()
            dist.all_reduce(m_global, op=dist.ReduceOp.MAX, group=tp_group)
            delta_tp = m_local - m_global
            alpha_tp = torch.exp(delta_tp)
            l_global = l_local * alpha_tp
            dist.all_reduce(l_global, op=dist.ReduceOp.SUM, group=tp_group)
            t_global = t_local.clone()
            dist.all_reduce(t_global, op=dist.ReduceOp.SUM, group=tp_group)
            if return_entropy and s_local is not None:
                s_global = alpha_tp * (s_local + delta_tp * l_local)
                dist.all_reduce(s_global, op=dist.ReduceOp.SUM, group=tp_group)
            else:
                s_global = None
        else:
            m_global = m_local
            l_global = l_local
            t_global = t_local
            s_global = s_local

        l_safe = l_global.clamp(min=1e-30)
        log_l = torch.log(l_safe)
        log_probs_1d = t_global - (m_global + log_l)

        entropy_1d: Optional[torch.Tensor] = None
        if return_entropy and s_global is not None:
            entropy_1d = (log_l - s_global / l_safe).clamp(min=0.0)

        # Zero out fully OOV targets (matching SkyRL DistributedLogprob contract).
        owned_here = ((target_1d >= vocab_start_index) & (target_1d < vocab_end_index)).to(torch.int32)
        if tp_world_size > 1:
            owned_anywhere = owned_here.clone()
            dist.all_reduce(owned_anywhere, op=dist.ReduceOp.SUM, group=tp_group)
        else:
            owned_anywhere = owned_here
        owned_mask = owned_anywhere > 0
        log_probs_1d = log_probs_1d.masked_fill(~owned_mask, 0.0)

        if not inference_only:
            has_lora = lora_a is not None and lora_b is not None
            saved = [hidden_2d, weight, target_1d, m_global, l_global, owned_mask]
            if return_entropy and entropy_1d is not None:
                saved.append(entropy_1d)
            if has_lora:
                assert lora_a is not None and lora_b is not None
                saved.extend([lora_a, lora_b])
            ctx.save_for_backward(*saved)
            ctx.B = B
            ctx.S = S
            ctx.H = H
            ctx.hidden_dtype = hidden.dtype
            ctx.vocab_start_index = int(vocab_start_index)
            ctx.tp_group = tp_group
            ctx.tp_world_size = tp_world_size
            ctx.temperature = float(temperature)
            ctx.has_lora = has_lora
            ctx.lora_scaling = float(lora_scaling)
            ctx.vocab_tile_size = int(vocab_tile_size)
            ctx.token_chunk_size = int(token_chunk_size)
            ctx.return_entropy = bool(return_entropy)
            ctx.entropy_requires_grad = bool(return_entropy and entropy_requires_grad)

        log_probs_out = log_probs_1d.reshape(B, S).to(torch.float32)
        if return_entropy and entropy_1d is not None:
            entropy_out = entropy_1d.reshape(B, S).to(torch.float32)
            if not entropy_requires_grad:
                ctx.mark_non_differentiable(entropy_out)
            return log_probs_out, entropy_out
        return log_probs_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        grad_log_probs = grad_outputs[0]
        grad_entropy = grad_outputs[1] if (ctx.return_entropy and len(grad_outputs) > 1) else None

        saved = ctx.saved_tensors
        hidden_2d, weight, target_1d, m_global, l_global, owned_mask = saved[:6]
        idx = 6
        entropy_1d = saved[idx] if ctx.return_entropy else None
        if ctx.return_entropy:
            idx += 1
        lora_a = saved[idx] if ctx.has_lora else None
        lora_b = saved[idx + 1] if ctx.has_lora else None

        B, S, H = ctx.B, ctx.S, ctx.H
        M = B * S
        V_local = int(weight.shape[0])
        inv_temp = 1.0 / ctx.temperature
        vocab_start = ctx.vocab_start_index
        tile_v = max(128, ctx.vocab_tile_size)
        chunk_m = max(1, ctx.token_chunk_size)

        if grad_log_probs is not None:
            # Zero log-prob gradients for fully-OOV targets whose forward log_prob was masked to 0.
            g_lp = grad_log_probs.reshape(M).to(torch.float32).contiguous().masked_fill(~owned_mask, 0.0)
        else:
            g_lp = torch.zeros((M,), dtype=torch.float32, device=hidden_2d.device)

        use_entropy_grad = bool(ctx.entropy_requires_grad and grad_entropy is not None and entropy_1d is not None)
        g_ent = (
            grad_entropy.reshape(M).to(torch.float32).contiguous()
            if use_entropy_grad and grad_entropy is not None
            else None
        )

        need_d_hidden = bool(ctx.needs_input_grad[0])
        need_d_weight = bool(ctx.needs_input_grad[1])
        need_d_lora_a = bool(ctx.has_lora and ctx.needs_input_grad[7])
        need_d_lora_b = bool(ctx.has_lora and ctx.needs_input_grad[8])

        d_hidden_fp32 = torch.zeros((M, H), dtype=torch.float32, device=hidden_2d.device) if need_d_hidden else None
        d_weight_fp32 = torch.zeros_like(weight, dtype=torch.float32) if need_d_weight else None

        if ctx.has_lora:
            assert lora_a is not None and lora_b is not None
            R = int(lora_a.shape[0])
            lora_a_fp32 = lora_a.float()
            d_u_fp32 = (
                torch.zeros((M, R), dtype=torch.float32, device=hidden_2d.device)
                if (need_d_hidden or need_d_lora_a)
                else None
            )
            d_lora_b_fp32 = torch.zeros_like(lora_b, dtype=torch.float32) if need_d_lora_b else None
        else:
            lora_a_fp32 = None
            d_u_fp32 = None
            d_lora_b_fp32 = None

        local_targets_all = target_1d - vocab_start
        l_safe_all = l_global.clamp(min=1e-30)
        log_z_all = m_global + torch.log(l_safe_all)

        # Tiled over both token chunks and vocab tiles so [chunk_m, tile_v] stays < 16 MiB!
        for m0 in range(0, M, chunk_m):
            m1 = min(m0 + chunk_m, M)
            h_chunk = hidden_2d[m0:m1]
            h_chunk_in = h_chunk.to(weight.dtype)
            h_chunk_fp32 = h_chunk.float()
            g_chunk = g_lp[m0:m1]
            g_ent_chunk = g_ent[m0:m1] if g_ent is not None else None
            m_chunk = m_global[m0:m1]
            inv_l_chunk = 1.0 / l_safe_all[m0:m1]
            log_z_chunk = log_z_all[m0:m1]
            ent_chunk = entropy_1d[m0:m1] if (use_entropy_grad and entropy_1d is not None) else None
            t_chunk = local_targets_all[m0:m1]

            if ctx.has_lora and lora_a_fp32 is not None:
                u_chunk = torch.matmul(h_chunk_fp32, lora_a_fp32.t()) * ctx.lora_scaling
            else:
                u_chunk = None

            for v0 in range(0, V_local, tile_v):
                v1 = min(v0 + tile_v, V_local)
                w_tile = weight[v0:v1]
                w_tile_fp32 = w_tile.float()

                # Accumulate directly to FP32 (matching Triton forward, no BF16 logit rounding).
                logits = _mm_fp32_out(h_chunk_in, w_tile.t())
                if ctx.has_lora and u_chunk is not None and lora_b is not None:
                    b_tile_fp32 = lora_b[v0:v1].float()
                    logits = logits + torch.matmul(u_chunk, b_tile_fp32.t())
                else:
                    b_tile_fp32 = None

                if inv_temp != 1.0:
                    logits = logits * inv_temp

                probs = torch.exp(logits - m_chunk.unsqueeze(1)) * inv_l_chunk.unsqueeze(1)
                # dL_lp/da_j = (g_lp / T) * (1_{j == y} - p_j)
                scale = (g_chunk * inv_temp).unsqueeze(1)
                d_z = -probs * scale
                in_tile = (t_chunk >= v0) & (t_chunk < v1)
                if in_tile.any():
                    rows = torch.nonzero(in_tile, as_tuple=False).squeeze(1)
                    cols = t_chunk[rows] - v0
                    d_z[rows, cols] += g_chunk[rows] * inv_temp

                # dH/da_j = (1 / T) * (-p_j * (z_j - logZ + H))
                if use_entropy_grad and g_ent_chunk is not None and ent_chunk is not None:
                    log_p_plus_h = (logits - log_z_chunk.unsqueeze(1)) + ent_chunk.unsqueeze(1)
                    d_z = d_z - probs * log_p_plus_h * (g_ent_chunk * inv_temp).unsqueeze(1)

                if d_hidden_fp32 is not None:
                    d_hidden_fp32[m0:m1].addmm_(d_z, w_tile_fp32)
                if d_weight_fp32 is not None:
                    d_weight_fp32[v0:v1].addmm_(d_z.t(), h_chunk_fp32)
                if ctx.has_lora:
                    if d_u_fp32 is not None and b_tile_fp32 is not None:
                        d_u_fp32[m0:m1].addmm_(d_z, b_tile_fp32)
                    if d_lora_b_fp32 is not None and u_chunk is not None:
                        d_lora_b_fp32[v0:v1].addmm_(d_z.t(), u_chunk)

        d_lora_a: Optional[torch.Tensor] = None
        if ctx.has_lora and d_u_fp32 is not None and lora_a is not None and lora_a_fp32 is not None:
            if d_hidden_fp32 is not None:
                d_hidden_fp32.addmm_(d_u_fp32, lora_a_fp32, alpha=ctx.lora_scaling)
            if need_d_lora_a:
                d_lora_a_fp32 = torch.matmul(d_u_fp32.t(), hidden_2d.float()) * ctx.lora_scaling
                # lora_a is replicated across TP while lora_b is vocab-sharded -> sum partials across TP.
                if ctx.tp_world_size > 1 and ctx.tp_group is not None:
                    dist.all_reduce(d_lora_a_fp32, op=dist.ReduceOp.SUM, group=ctx.tp_group)
                d_lora_a = d_lora_a_fp32.to(lora_a.dtype)

        d_hidden = d_hidden_fp32.reshape(B, S, H).to(ctx.hidden_dtype) if d_hidden_fp32 is not None else None
        d_weight = d_weight_fp32.to(weight.dtype) if d_weight_fp32 is not None else None
        d_lora_b = d_lora_b_fp32.to(lora_b.dtype) if (d_lora_b_fp32 is not None and lora_b is not None) else None

        return (
            d_hidden,
            d_weight,
            None,  # target
            None,  # vocab_start_index
            None,  # vocab_end_index
            None,  # tp_group
            None,  # temperature
            d_lora_a,
            d_lora_b,
            None,  # lora_scaling
            None,  # vocab_tile_size
            None,  # token_chunk_size
            None,  # inference_only
            None,  # return_entropy
            None,  # entropy_requires_grad
        )


def fused_linear_logprob_triton(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    *,
    vocab_start_index: int = 0,
    vocab_end_index: Optional[int] = None,
    tp_group: Optional[dist.ProcessGroup] = None,
    temperature: float = 1.0,
    lora_a: Optional[torch.Tensor] = None,
    lora_b: Optional[torch.Tensor] = None,
    lora_scaling: float = 1.0,
    vocab_tile_size: int = 4096,
    token_chunk_size: int = 512,
    inference_only: bool = False,
    return_entropy: bool = False,
    entropy_requires_grad: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute exact FP32 vocab-parallel target log-probs (and optional entropy) via tiled Triton kernel."""
    v_end = vocab_start_index + int(weight.shape[0]) if vocab_end_index is None else int(vocab_end_index)
    return ErgoFusedLinearLogprobTriton.apply(
        hidden,
        weight,
        target,
        int(vocab_start_index),
        v_end,
        tp_group,
        float(temperature),
        lora_a,
        lora_b,
        float(lora_scaling),
        int(vocab_tile_size),
        int(token_chunk_size),
        bool(inference_only),
        bool(return_entropy),
        bool(entropy_requires_grad),
    )


def extract_output_layer_lora(output_layer: Any) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]:
    """Extract ``(lora_a, lora_b, scaling)`` if ``output_layer`` is LoRA-wrapped, else ``(None, None, 1.0)``."""
    adapter = getattr(output_layer, "adapter", None)
    if adapter is None:
        return None, None, 1.0
    linear_in = getattr(adapter, "linear_in", None) or getattr(adapter, "lora_A", None)
    linear_out = getattr(adapter, "linear_out", None) or getattr(adapter, "lora_B", None)
    if linear_in is None or linear_out is None:
        return None, None, 1.0
    lora_a = getattr(linear_in, "weight", None)
    lora_b = getattr(linear_out, "weight", None)
    if lora_a is None or lora_b is None:
        return None, None, 1.0
    scaling = getattr(adapter, "scaling", None)
    if scaling is None:
        alpha = float(getattr(adapter, "alpha", getattr(adapter, "lora_alpha", 1.0)))
        dim = float(getattr(adapter, "dim", getattr(adapter, "r", lora_a.shape[0])))
        scaling = alpha / max(dim, 1.0)
    return lora_a, lora_b, float(scaling)
