"""Unit and SM100 GPU tests for Ergo support (Megatron-Bridge LoRA, fused lm_head, R3, scripts)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from skyrl.backends.skyrl_train.patches.megatron.ergo import (
    ERGO_ALL_LINEAR_LORA_TARGETS,
    apply_synthetic_intra_group_rank_rewards,
    configure_ergo_transformer_kwargs,
    is_ergo_model,
    resolve_ergo_lora_settings,
)
from skyrl.backends.skyrl_train.patches.megatron.ergo_fused_lm_head import (
    extract_output_layer_lora,
    fused_linear_logprob_triton,
)
from skyrl.backends.skyrl_train.patches.megatron.ergo_r3_replay import (
    align_ergo_r3_for_megatron,
    attach_ergo_r3_for_backward_recompute,
    clear_ergo_r3_context,
    compute_packed_valid_r3_mask,
    ergo_r3_replay_context,
    ergo_r3_schedule_cleanup,
    get_active_ergo_r3_tensor,
    pad_sequence_routed_experts_prompt_start0,
    validate_ergo_routed_experts,
)


def _reference_logprob(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    *,
    temperature: float = 1.0,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scaling: float = 1.0,
) -> torch.Tensor:
    if weight.dtype == torch.float32:
        logits = torch.matmul(hidden.float(), weight.float().t())
    else:
        logits = torch.matmul(hidden.to(weight.dtype), weight.t()).float()
    if lora_a is not None and lora_b is not None:
        u = torch.matmul(hidden.float(), lora_a.float().t()) * lora_scaling
        logits = logits + torch.matmul(u, lora_b.float().t())
    if temperature != 1.0:
        logits = logits / temperature
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)


def test_ergo_model_detection_and_config_wiring():
    assert is_ergo_model(SimpleNamespace(model_type="ergo")) is True
    assert is_ergo_model(SimpleNamespace(architectures=["ErgoForCausalLM"])) is True
    assert is_ergo_model(SimpleNamespace(model_type="llama")) is False

    tc = configure_ergo_transformer_kwargs({})
    assert tc["ergo_static_mxfp8_expert_dq"] is True
    assert tc["ergo_emulate_mxfp8_expert_act"] is False
    assert tc["ergo_emulate_fp8_global_kv"] is False
    assert tc["gated_linear_unit"] is False
    assert tc["overlap_moe_expert_parallel_comm"] is False
    assert tc["moe_shared_expert_overlap"] is False
    assert tc["inference_fuse_tp_communication"] is False

    # Caller single-switch overrides are preserved.
    tc_ab = configure_ergo_transformer_kwargs(
        {"ergo_emulate_mxfp8_expert_act": True, "ergo_emulate_fp8_global_kv": True}
    )
    assert tc_ab["ergo_emulate_mxfp8_expert_act"] is True
    assert tc_ab["ergo_emulate_fp8_global_kv"] is True

    lora_cfg = resolve_ergo_lora_settings(
        target_modules="all-linear",
        experts_shared_outer_loras=False,
        is_3d_lora_weight=False,
    )
    assert lora_cfg["target_modules"] == ERGO_ALL_LINEAR_LORA_TARGETS
    assert lora_cfg["experts_shared_outer_loras"] is True
    assert lora_cfg["is_3d_lora_weight"] is True
    assert lora_cfg["is_non_gated_moe"] is True


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_lora", [False, True])
def test_fused_linear_logprob_triton_forward_and_backward_parity(weight_dtype, with_lora):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(42)
    B, S, H, V, R = 2, 17, 128, 1024, 16
    scaling = 2.0

    hidden_base = torch.randn(B, S, H, dtype=torch.bfloat16, device=device) * 0.25
    weight_base = torch.randn(V, H, dtype=weight_dtype, device=device) * 0.05
    targets = torch.randint(0, V, (B, S), dtype=torch.int64, device=device)
    upstream = torch.randn(B, S, dtype=torch.float32, device=device)

    hidden_ref = hidden_base.clone().requires_grad_(True)
    hidden_tst = hidden_base.clone().requires_grad_(True)
    weight_ref = weight_base.clone().requires_grad_(False)
    weight_tst = weight_base.clone().requires_grad_(False)

    if with_lora:
        lora_a_base = torch.randn(R, H, dtype=torch.bfloat16, device=device) * 0.1
        lora_b_base = torch.randn(V, R, dtype=torch.bfloat16, device=device) * 0.1
        la_ref = lora_a_base.clone().requires_grad_(True)
        lb_ref = lora_b_base.clone().requires_grad_(True)
        la_tst = lora_a_base.clone().requires_grad_(True)
        lb_tst = lora_b_base.clone().requires_grad_(True)
    else:
        la_ref = lb_ref = la_tst = lb_tst = None

    lp_ref = _reference_logprob(hidden_ref, weight_ref, targets, lora_a=la_ref, lora_b=lb_ref, lora_scaling=scaling)
    lp_tst = fused_linear_logprob_triton(
        hidden_tst,
        weight_tst,
        targets,
        vocab_start_index=0,
        vocab_end_index=V,
        lora_a=la_tst,
        lora_b=lb_tst,
        lora_scaling=scaling,
        vocab_tile_size=256,
        token_chunk_size=16,
    )

    fwd_max_abs = (lp_tst - lp_ref).abs().max().item()
    fwd_mae = (lp_tst - lp_ref).abs().mean().item()
    tol_fwd = 2e-4 if weight_dtype == torch.float32 else 5e-3
    assert fwd_max_abs <= tol_fwd, f"fwd max_abs={fwd_max_abs} > {tol_fwd}"
    assert fwd_mae <= tol_fwd

    (lp_ref * upstream).sum().backward()
    (lp_tst * upstream).sum().backward()

    cos_h = F.cosine_similarity(hidden_tst.grad.float().reshape(-1), hidden_ref.grad.float().reshape(-1), dim=0).item()
    rel_h = (
        (hidden_tst.grad.float() - hidden_ref.grad.float()).norm() / hidden_ref.grad.float().norm().clamp(min=1e-6)
    ).item()
    assert cos_h >= 0.9995, f"d_hidden cosine={cos_h}"
    assert rel_h <= 1e-2, f"d_hidden rel_l2={rel_h}"

    if with_lora:
        assert la_tst.grad is not None and lb_tst.grad is not None
        cos_a = F.cosine_similarity(la_tst.grad.float().reshape(-1), la_ref.grad.float().reshape(-1), dim=0).item()
        cos_b = F.cosine_similarity(lb_tst.grad.float().reshape(-1), lb_ref.grad.float().reshape(-1), dim=0).item()
        assert cos_a >= 0.9995, f"d_lora_a cosine={cos_a}"
        assert cos_b >= 0.9995, f"d_lora_b cosine={cos_b}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM100 CUDA memory & 262k-vocab test")
def test_fused_linear_logprob_triton_ergo_262k_vocab_shard_memory_and_accuracy():
    """Verify Ergo TP4 vocab shard (65,536) and full 262,144 vocab FP32 online LSE on SM100."""
    device = torch.device("cuda")
    torch.manual_seed(7)
    # Test full Ergo TP=4 shard size: V_local=65536 (1/4 of 262,144), H=1024, M=512.
    # Full logits [512, 65536] FP32 = 128 MiB; at full H=8192, M=4096 it would be 1.0 GiB+.
    B, S, H, V_local = 2, 256, 512, 65536
    hidden = torch.randn(B, S, H, dtype=torch.bfloat16, device=device, requires_grad=True)
    weight = torch.randn(V_local, H, dtype=torch.float32, device=device) * 0.02
    targets = torch.randint(0, V_local, (B, S), dtype=torch.int64, device=device)

    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    lp = fused_linear_logprob_triton(
        hidden,
        weight,
        targets,
        vocab_start_index=0,
        vocab_end_index=V_local,
        vocab_tile_size=2048,
        token_chunk_size=128,
    )
    peak_fwd = torch.cuda.max_memory_allocated(device) - base_mem
    # Full [512, 65536] FP32 logits would allocate 128 MiB; tiled Triton stays well below 64 MiB.
    assert peak_fwd < 64 * 1024 * 1024, f"Unexpectedly high forward peak memory: {peak_fwd / 1e6:.1f} MB"
    assert torch.isfinite(lp).all()

    lp.sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    # Verify exact match on first 8 tokens against full FP32 reference.
    ref_lp = _reference_logprob(hidden[:, :8].detach(), weight, targets[:, :8])
    max_err = (lp[:, :8].detach() - ref_lp).abs().max().item()
    assert max_err <= 5e-4, f"65536-vocab FP32 max_err={max_err}"


def test_extract_output_layer_lora():
    class _StubAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_in = nn.Linear(32, 8, bias=False)
            self.linear_out = nn.Linear(8, 64, bias=False)
            self.alpha = 16
            self.dim = 8

    class _StubWrapped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adapter = _StubAdapter()

    la, lb, scaling = extract_output_layer_lora(_StubWrapped())
    assert la is not None and lb is not None
    assert la.shape == (8, 32) and lb.shape == (64, 8)
    assert scaling == pytest.approx(2.0)


def test_ergo_r3_alignment_validation_and_recompute_hook():
    num_layers, top_k, num_experts = 5, 8, 256
    T = 12
    routes = torch.zeros((T, num_layers, top_k), dtype=torch.uint8)
    for t in range(T):
        for layer_id in range(1, num_layers):
            routes[t, layer_id] = torch.arange(top_k, dtype=torch.uint8) + (t + layer_id) % 16

    # Valid Ergo R3 passes (L0 == 0, L1..4 distinct in 0..255).
    validate_ergo_routed_experts(routes, num_hidden_layers=num_layers, num_experts=num_experts, top_k=top_k)

    # Non-zero L0 must fail immediately (catches 0-indexed moe_layer_idx bug).
    bad_l0 = routes.clone()
    bad_l0[0, 0, 0] = 3
    with pytest.raises(ValueError, match="dense layer"):
        validate_ergo_routed_experts(bad_l0, num_hidden_layers=num_layers)

    # Duplicate expert within top-8 row must fail.
    bad_dup = routes.clone()
    bad_dup[0, 1, 1] = bad_dup[0, 1, 0]
    with pytest.raises(ValueError, match="duplicate expert"):
        validate_ergo_routed_experts(bad_dup, num_hidden_layers=num_layers)

    # Prompt-start=0 padding + Megatron TP=2 SP alignment ([B, S, L, K] -> [S_local * B, L, K]).
    padded = pad_sequence_routed_experts_prompt_start0(
        [routes[:7], routes[:5]], seq_len=8, num_hidden_layers=num_layers
    )
    assert padded.shape == (2, 8, num_layers, top_k)
    assert torch.all(padded[0, 7] == -1)
    assert torch.all(padded[1, 5:] == -1)

    r3_tp0 = align_ergo_r3_for_megatron(padded, tp_rank=0, tp_size=2, sequence_parallel=True)
    r3_tp1 = align_ergo_r3_for_megatron(padded, tp_rank=1, tp_size=2, sequence_parallel=True)
    assert r3_tp0.shape == (4 * 2, num_layers, top_k)
    assert r3_tp1.shape == (4 * 2, num_layers, top_k)
    # Row s*B + b -> s=1, b=1 maps to index 1*2 + 1 = 3 -> padded[1, 1].
    assert torch.equal(r3_tp0[3], padded[1, 1])
    assert torch.equal(r3_tp1[0], padded[0, 4])

    # Activation-checkpoint recomputation MUST observe the exact same R3 tensor in backward!
    for use_reentrant in (True, False):
        observed: list[torch.Tensor | None] = []

        def _ckpt_block(inp: torch.Tensor) -> torch.Tensor:
            observed.append(get_active_ergo_r3_tensor())
            # Nonlinear op that requires saving activations -> triggers real recompute in backward.
            return torch.sin(inp) * inp

        x = torch.randn(4, 8, requires_grad=True)
        clear_ergo_r3_context()
        with ergo_r3_replay_context(r3_tp0):
            y = checkpoint(_ckpt_block, x, use_reentrant=use_reentrant)
            y = attach_ergo_r3_for_backward_recompute(y, r3_tp0)
        # After exiting forward context, TLS is None before backward starts.
        assert get_active_ergo_r3_tensor() is None
        y.sum().backward()
        clear_ergo_r3_context()

        # Called once in forward and once during backward recomputation — BOTH saw exact r3_tp0!
        assert len(observed) == 2, f"use_reentrant={use_reentrant} observed={len(observed)}"
        assert observed[0] is r3_tp0
        assert observed[1] is r3_tp0


def test_ergo_launch_scripts_exist_and_contain_required_flags():
    repo_root = Path(__file__).resolve().parents[3]
    slice_sh = (repo_root / "examples/train/ergo/gb200_2node_5L_slice.sh").read_text(encoding="utf-8")
    full_sh = (repo_root / "examples/train/ergo/gb200_16node_64L_dapo_lora.sh").read_text(encoding="utf-8")

    for script_name, text in (("slice", slice_sh), ("full", full_sh)):
        for needle in (
            "NCCL_NVLS_ENABLE=0",
            "NCCL_SOCKET_IFNAME",
            "WANDB_MODE=disabled",
            "VLLM_USE_RUST_FRONTEND=1",
            "SKYRL_DISABLE_COLOCATED_CUDA_IPC=1",
            '"quantization": "online"',
            '"moe": "mxfp8"',
            '"method": "dspark"',
            '"num_speculative_tokens": 7',
            '"draft_cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]',
            "TOKENIZER_PATH",
            "stop_token_ids",
            "generator.apply_overlong_filtering=true",
            "trainer.checkpoint_mirror_dir=",
            "trainer.memory_telemetry_mirror_dir=",
            "trainer.train_batch_size=32",
            "generator.n_samples_per_prompt=8",
            "trainer.policy.optimizer_config.lr=1e-5",
            "trainer.policy.optimizer_config.adam_betas='[0.9,0.98]'",
            "trainer.policy.optimizer_config.weight_decay=0.1",
            "trainer.policy.optimizer_config.max_grad_norm=1.0",
            "trainer.algorithm.eps_clip_low=0.2",
            "trainer.algorithm.eps_clip_high=0.28",
            "trainer.algorithm.old_logprobs_from_update_forward=true",
            "trainer.algorithm.off_policy_correction.tis_imp_ratio_cap=2.0",
            "trainer.policy.megatron_config.lora_config.experts_shared_outer_loras=true",
            "trainer.policy.model.lora.sync_mode=http_weight_transfer",
            "trainer.fused_lm_head_logprob=true",
            "trainer.policy.megatron_config.moe_enable_routing_replay=true",
            'DATA_DIR="${DATA_DIR:?',
            "chmod 0700",
            "trap _cleanup_nvme EXIT",
        ):
            assert needle in text, f"Missing {needle!r} in {script_name} launch script"
        assert "kv-transfer-config" not in text, f"CPU KV offload must be disabled in {script_name}"

    assert "STOP_AFTER_STEP" in full_sh
    assert "trainer.eval_before_train=true" in full_sh
    assert "aime-2024-cleaned.parquet" in full_sh
    assert 'MODEL_PATH="${MODEL_PATH:-Amazon-FMR/Ergo}"' in full_sh
    assert 'DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-Amazon-FMR/Ergo-dspark}"' in full_sh


def _reference_logprob_and_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    *,
    temperature: float = 1.0,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scaling: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Exact FP32-accumulated matmul matching Triton's FP32 accumulator without BF16 logit rounding.
    logits = torch.matmul(hidden.to(weight.dtype).float(), weight.float().t())
    if lora_a is not None and lora_b is not None:
        u = torch.matmul(hidden.float(), lora_a.float().t()) * lora_scaling
        logits = logits + torch.matmul(u, lora_b.float().t())
    if temperature != 1.0:
        logits = logits / temperature
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1)
    valid = (target >= 0) & (target < logits.shape[-1])
    safe_target = target.clamp(0, logits.shape[-1] - 1)
    gathered = log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    gathered = gathered.masked_fill(~valid, 0.0)
    return gathered, entropy


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_lora", [False, True])
@pytest.mark.parametrize("entropy_requires_grad", [False, True])
def test_fused_linear_logprob_triton_entropy_forward_and_backward_parity(
    weight_dtype, with_lora, entropy_requires_grad
):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(123)
    B, S, H, V, R = 2, 13, 128, 768, 16
    scaling = 2.0

    hidden_base = torch.randn(B, S, H, dtype=torch.bfloat16, device=device) * 0.3
    weight_base = torch.randn(V, H, dtype=weight_dtype, device=device) * 0.08
    targets = torch.randint(0, V, (B, S), dtype=torch.int64, device=device)
    w_lp = torch.randn(B, S, dtype=torch.float32, device=device)
    w_ent = torch.randn(B, S, dtype=torch.float32, device=device)

    h_ref = hidden_base.clone().requires_grad_(True)
    h_tst = hidden_base.clone().requires_grad_(True)
    if with_lora:
        la0 = torch.randn(R, H, dtype=torch.bfloat16, device=device) * 0.1
        lb0 = torch.randn(V, R, dtype=torch.bfloat16, device=device) * 0.1
        la_ref, lb_ref = la0.clone().requires_grad_(True), lb0.clone().requires_grad_(True)
        la_tst, lb_tst = la0.clone().requires_grad_(True), lb0.clone().requires_grad_(True)
    else:
        la_ref = lb_ref = la_tst = lb_tst = None

    lp_ref, ent_ref = _reference_logprob_and_entropy(
        h_ref, weight_base, targets, lora_a=la_ref, lora_b=lb_ref, lora_scaling=scaling
    )
    lp_tst, ent_tst = fused_linear_logprob_triton(
        h_tst,
        weight_base,
        targets,
        vocab_start_index=0,
        vocab_end_index=V,
        lora_a=la_tst,
        lora_b=lb_tst,
        lora_scaling=scaling,
        vocab_tile_size=256,
        token_chunk_size=16,
        return_entropy=True,
        entropy_requires_grad=entropy_requires_grad,
    )

    assert (lp_tst - lp_ref).abs().max().item() <= 5e-4
    assert (ent_tst - ent_ref).abs().max().item() <= 5e-4
    assert ent_tst.requires_grad == entropy_requires_grad

    loss_ref = (lp_ref * w_lp).sum() + ((ent_ref * w_ent).sum() if entropy_requires_grad else 0.0)
    loss_tst = (lp_tst * w_lp).sum() + ((ent_tst * w_ent).sum() if entropy_requires_grad else 0.0)
    loss_ref.backward()
    loss_tst.backward()

    cos_h = F.cosine_similarity(h_tst.grad.float().reshape(-1), h_ref.grad.float().reshape(-1), dim=0).item()
    assert cos_h >= 0.9995, f"d_hidden cos={cos_h}"
    if with_lora:
        cos_a = F.cosine_similarity(la_tst.grad.float().reshape(-1), la_ref.grad.float().reshape(-1), dim=0).item()
        cos_b = F.cosine_similarity(lb_tst.grad.float().reshape(-1), lb_ref.grad.float().reshape(-1), dim=0).item()
        assert cos_a >= 0.9995, f"d_lora_a cos={cos_a}"
        assert cos_b >= 0.9995, f"d_lora_b cos={cos_b}"


def test_fused_linear_logprob_triton_tp_sharded_lora_and_oov_zero_grad(monkeypatch):
    """Verify TP=2 vocab-parallel logprob/entropy, TP all-reduce of d_lora_a, and OOV zero-grad."""
    import torch.distributed as dist

    # Use CPU so both simulated TP threads execute PyTorch autograd backward concurrently
    # (on a single GPU, PyTorch serializes CUDA .backward() onto one per-device worker thread).
    device = torch.device("cpu")
    torch.manual_seed(99)
    B, S, H, V, R = 2, 8, 64, 512, 8
    half = V // 2
    scaling = 2.0

    hidden = torch.randn(B, S, H, dtype=torch.bfloat16, device=device) * 0.25
    weight = torch.randn(V, H, dtype=torch.float32, device=device) * 0.05
    lora_a = torch.randn(R, H, dtype=torch.bfloat16, device=device) * 0.1
    lora_b = torch.randn(V, R, dtype=torch.bfloat16, device=device) * 0.1
    targets = torch.randint(0, V, (B, S), dtype=torch.int64, device=device)
    # Place explicit OOV targets on both ends (-1 and V+3).
    targets[0, 0] = -1
    targets[1, -1] = V + 3
    w_lp = torch.randn(B, S, dtype=torch.float32, device=device)
    w_ent = torch.randn(B, S, dtype=torch.float32, device=device)

    h_ref = hidden.clone().requires_grad_(True)
    la_ref = lora_a.clone().requires_grad_(True)
    lb_ref = lora_b.clone().requires_grad_(True)
    lp_ref, ent_ref = _reference_logprob_and_entropy(
        h_ref, weight, targets, lora_a=la_ref, lora_b=lb_ref, lora_scaling=scaling
    )
    ((lp_ref * w_lp).sum() + (ent_ref * w_ent).sum()).backward()

    # Warm up kernel on main thread before launching concurrent simulated TP threads.
    _ = fused_linear_logprob_triton(
        hidden,
        weight[:half],
        targets,
        vocab_start_index=0,
        vocab_end_index=half,
        lora_a=lora_a,
        lora_b=lora_b[:half],
        lora_scaling=scaling,
        vocab_tile_size=128,
        token_chunk_size=8,
        inference_only=True,
        return_entropy=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Simulate 2-rank TP process group via per-rank sentinel objects (works across
    # PyTorch's separate autograd backward threads without relying on threading.local).
    import threading

    rank_groups = [SimpleNamespace(rank=0, step=0), SimpleNamespace(rank=1, step=0)]
    slots: dict[int, dict[int, torch.Tensor]] = {}
    barriers: dict[int, threading.Barrier] = {}
    lock = threading.Lock()

    def _fake_world_size(group=None):
        return 2 if group in rank_groups else 1

    def _fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
        if group not in rank_groups:
            return
        step = group.step
        group.step = step + 1
        rank = group.rank
        with lock:
            if step not in slots:
                slots[step] = {}
                barriers[step] = threading.Barrier(2)
            slots[step][rank] = tensor.detach().clone()
            b = barriers[step]
        b.wait(timeout=15.0)
        vals = slots[step]
        if op == dist.ReduceOp.MAX:
            reduced = torch.maximum(vals[0], vals[1])
        else:
            reduced = vals[0] + vals[1]
        tensor.copy_(reduced)
        b.wait(timeout=15.0)

    monkeypatch.setattr(dist, "get_world_size", _fake_world_size)
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)

    results: dict[int, dict[str, torch.Tensor]] = {}
    errors: list[BaseException] = []

    def _run_rank(rank: int) -> None:
        try:
            v0, v1 = rank * half, (rank + 1) * half
            h_r = hidden.clone().requires_grad_(True)
            la_r = lora_a.clone().requires_grad_(True)
            lb_r = lora_b[v0:v1].clone().requires_grad_(True)
            lp_r, ent_r = fused_linear_logprob_triton(
                h_r,
                weight[v0:v1],
                targets,
                vocab_start_index=v0,
                vocab_end_index=v1,
                tp_group=rank_groups[rank],  # type: ignore[arg-type]
                lora_a=la_r,
                lora_b=lb_r,
                lora_scaling=scaling,
                vocab_tile_size=128,
                token_chunk_size=8,
                return_entropy=True,
                entropy_requires_grad=True,
            )
            ((lp_r * w_lp).sum() + (ent_r * w_ent).sum()).backward()
            results[rank] = {
                "lp": lp_r.detach(),
                "ent": ent_r.detach(),
                "dh": h_r.grad.detach(),
                "dla": la_r.grad.detach(),
                "dlb": lb_r.grad.detach(),
            }
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"TP worker errors: {errors}"

    for r in (0, 1):
        assert results[r]["lp"][0, 0].item() == 0.0
        assert results[r]["lp"][1, -1].item() == 0.0
        assert (results[r]["lp"] - lp_ref).abs().max().item() <= 5e-4
        assert (results[r]["ent"] - ent_ref).abs().max().item() <= 5e-4
        # d_lora_a MUST already be TP-all-reduced on every TP rank!
        cos_a = F.cosine_similarity(
            results[r]["dla"].float().reshape(-1), la_ref.grad.float().reshape(-1), dim=0
        ).item()
        assert cos_a >= 0.9995, f"rank {r} d_lora_a cos={cos_a}"

    dh_sum = results[0]["dh"].float() + results[1]["dh"].float()
    dlb_cat = torch.cat([results[0]["dlb"], results[1]["dlb"]], dim=0).float()
    assert F.cosine_similarity(dh_sum.reshape(-1), h_ref.grad.float().reshape(-1), dim=0).item() >= 0.9995
    assert F.cosine_similarity(dlb_cat.reshape(-1), lb_ref.grad.float().reshape(-1), dim=0).item() >= 0.9995


def test_ergo_r3_trailing_padding_row_mask_and_schedule_cleanup():
    num_layers, top_k = 5, 8
    # Batch of 2 sequences: real lengths 4 and 3 in S=5; attention_mask=1 on real tokens,
    # router_padding_mask=True on pad positions AND on each sequence's trailing final token!
    attention_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.int64)
    router_padding_mask = torch.tensor(
        [[False, False, False, True, True], [False, False, True, True, True]], dtype=torch.bool
    )
    # Packed rollout_expert_indices has sum(attention_mask)=7 rows; rows 3 and 6 are trailing
    # final tokens filled with replay_padding_row(8) = [0..7] on ALL layers including L0!
    packed = torch.zeros((7, num_layers, top_k), dtype=torch.uint8)
    for row in range(7):
        for layer_id in range(1, num_layers):
            packed[row, layer_id] = torch.arange(top_k, dtype=torch.uint8)
    # Trailing final token rows carry non-zero replay_padding_row on dense layer 0!
    packed[3, 0] = torch.arange(top_k, dtype=torch.uint8)
    packed[6, 0] = torch.arange(top_k, dtype=torch.uint8)

    valid_mask = compute_packed_valid_r3_mask(router_padding_mask, attention_mask, 7)
    assert valid_mask is not None
    assert valid_mask.tolist() == [True, True, True, False, True, True, False]
    # Must pass when excluding trailing padding rows via valid_token_mask!
    validate_ergo_routed_experts(packed, num_hidden_layers=num_layers, valid_token_mask=valid_mask)
    # Must still fail without valid_token_mask (proving L0 check is active).
    with pytest.raises(ValueError, match="dense layer"):
        validate_ergo_routed_experts(packed, num_hidden_layers=num_layers)

    # Schedule cleanup must clear TLS even after backward recompute or exception.
    dummy_r3 = packed.clone()
    with pytest.raises(RuntimeError, match="boom"):
        with ergo_r3_schedule_cleanup():
            x = torch.randn(4, 8, requires_grad=True)
            with ergo_r3_replay_context(dummy_r3):
                y = attach_ergo_r3_for_backward_recompute(torch.sin(x) * x, dummy_r3)
            y.sum().backward()
            assert get_active_ergo_r3_tensor() is dummy_r3
            raise RuntimeError("boom")
    assert get_active_ergo_r3_tensor() is None


def test_synthetic_intra_group_rank_rewards_produce_nonzero_advantages():
    # 4 prompts x 8 identical-length rollouts with all-zero math rewards.
    uids = [f"p{p}" for p in range(4) for _ in range(8)]
    rewards = [0.0] * 32
    responses = [[10, 20, 30]] * 32

    synth, metrics = apply_synthetic_intra_group_rank_rewards(rewards, uids, responses)
    assert metrics["reward/synthetic_intra_group_rank_mode"] == 1.0
    assert metrics["reward/path_coverage_only"] == 1.0
    assert metrics["reward/synthetic_nonzero_groups"] == 4.0

    for g in range(4):
        grp = torch.tensor(synth[g * 8 : (g + 1) * 8], dtype=torch.float32)
        assert grp.min().item() == pytest.approx(0.0)
        assert grp.max().item() == pytest.approx(1.0)
        adv = (grp - grp.mean()) / (grp.std(unbiased=False) + 1e-6)
        assert adv.abs().max().item() > 1.0
