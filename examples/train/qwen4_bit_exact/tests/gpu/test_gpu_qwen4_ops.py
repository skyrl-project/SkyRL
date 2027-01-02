"""GPU tests: the Qwen4 bit-exact ops at Qwen4-35B-A3B's layer shapes (sm_100, patched vLLM).

Needs the patched vLLM of the ``qwen4-bit-exact`` extra. Run alone, so
that ``VLLM_BATCH_INVARIANT`` is set before vLLM is imported:
VLLM_BATCH_INVARIANT=1 uv run --frozen --extra qwen4-bit-exact --extra dev pytest examples/train/qwen4_bit_exact/tests/gpu/test_gpu_qwen4_ops.py
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10
    or os.environ.get("VLLM_BATCH_INVARIANT") != "1",
    reason="needs sm_100 (B200/B300) and VLLM_BATCH_INVARIANT=1",
)
pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.bi_hc_down_silu_cuda", reason="needs the patched vLLM")

from examples.train.qwen4_bit_exact.kernels import qwen4_ops as ops  # noqa: E402
from examples.train.qwen4_bit_exact.kernels.vllm_kernels import (  # noqa: E402
    VLLMLoRAKernel,
    init_vllm_batch_invariance,
)

C, N, RANK, EPS = 2048, 4, 256, 1e-6
HK, HV, DK, DV, CONV_K = 16, 32, 128, 128, 4
PLE_DIM, PLE_K, DILATION = 2048, 4, 3
LENGTHS = (700, 1, 64, 65, 333)  # one-token, chunk-aligned and partial-chunk sequences


@pytest.fixture(scope="module", autouse=True)
def _batch_invariant_mode():
    init_vllm_batch_invariance()


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _cu(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")


def _assert_sequences_do_not_depend_on_packing(fn, *token_inputs):
    """``fn(*token_inputs, cu_seqlens)`` gives each sequence the bits it gets when it is packed alone."""
    packed = fn(*token_inputs, _cu(LENGTHS))
    start = 0
    for length in LENGTHS:
        alone = fn(*(t[start : start + length] for t in token_inputs), _cu((length,)))
        assert torch.equal(alone, packed[start : start + length]), length
        start += length


def _hc_weights(use_combine=True):
    return (
        _randn(N * C, seed=1, scale=0.1),
        _randn(RANK, N * C, seed=2, scale=0.02),
        _randn(N, N * C, seed=3, scale=0.02) if use_combine else None,
        _randn(N * C, RANK, seed=4, scale=0.02),
    )


def _gdn_weights():
    key_dim, val_dim = HK * DK, HV * DV
    return (
        _randn(2 * key_dim + val_dim, C, seed=10, scale=0.02),
        _randn(val_dim, C, seed=11, scale=0.02),
        _randn(HV, C, seed=12, scale=0.02),
        _randn(HV, C, seed=13, scale=0.02),
        _randn(2 * key_dim + val_dim, 1, CONV_K, seed=14, scale=0.3),
        _randn(HV, seed=15).float(),
        _randn(HV, seed=16).float(),
        _randn(DV, seed=17, scale=0.1) + 1,
        _randn(C, val_dim, seed=18, scale=0.02),
    )


def _ple_weights():
    return (
        _randn(N * C, PLE_DIM, seed=20, scale=0.02),
        _randn(C, PLE_DIM, seed=21, scale=0.02),
        _randn(N * C, seed=22, scale=0.1),
        _randn(N * C, seed=23, scale=0.1),
        _randn(N * C, seed=24, scale=0.1),
        _randn(N * C, 1, PLE_K, seed=25, scale=0.3),
    )


GDN_GEOMETRY = dict(num_k_heads=HK, head_k_dim=DK, num_v_heads=HV, head_v_dim=DV, eps=EPS)


@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_mix_rows_do_not_depend_on_batch_and_match_the_reference(use_combine):
    weights = _hc_weights(use_combine)
    x = _randn(sum(LENGTHS), N * C, seed=0)

    def mixed(t):
        out = ops.hc_mix_op(t, *weights, hc_count=N, eps=EPS)
        return torch.cat(out, dim=-1) if use_combine else out

    full = mixed(x)
    for m in (1, 7, 64):
        assert torch.equal(mixed(x[100 : 100 + m]), full[100 : 100 + m]), m

    ref_mixed, ref_logits = ops.hc_mix_reference(x, weights[0], weights[1], weights[2], weights[3], EPS, N)
    torch.testing.assert_close(full[:, :C].float(), ref_mixed.float(), rtol=0.05, atol=0.05)
    if use_combine:
        torch.testing.assert_close(full[:, C:].float(), ref_logits.float(), rtol=0.05, atol=0.05)


def test_hc_combine_and_mix_matches_the_reference_and_has_gradients():
    weights = _hc_weights()
    x = _randn(512, N * C, seed=0).requires_grad_()
    y = _randn(512, C, seed=5).requires_grad_()
    logits = _randn(512, N, seed=6).requires_grad_()

    new_res, mixed, next_logits = ops.hc_combine_and_mix_op(x, y, logits, *weights, hc_count=N, eps=EPS)
    ref_res = ops.hc_combine_reference(x, y, logits, N)
    torch.testing.assert_close(new_res.float(), ref_res.float(), rtol=0.05, atol=0.05)
    assert mixed.shape == (512, C) and next_logits.shape == (512, N)

    grads = torch.autograd.grad(mixed.float().sum() + new_res.float().sum(), (x, y, logits))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)


def test_gdn_sequences_do_not_depend_on_packing():
    weights = _gdn_weights()
    x = _randn(sum(LENGTHS), C, seed=0)
    _assert_sequences_do_not_depend_on_packing(lambda t, cu: ops.gdn_op(t, *weights, cu, **GDN_GEOMETRY), x)


def test_gdn_matches_the_reference_and_has_gradients():
    weights = [w.requires_grad_() for w in _gdn_weights()]
    lengths = (130, 70, 1, 65)
    x = _randn(sum(lengths), C, seed=0).requires_grad_()

    out = ops.gdn_op(x, *weights, _cu(lengths), **GDN_GEOMETRY)
    ref = ops.gdn_reference(x, *weights, _cu(lengths), **GDN_GEOMETRY)
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.1, atol=0.1)

    g = torch.randn_like(ref)
    for got, want in zip(torch.autograd.grad(out, (x, *weights), g), torch.autograd.grad(ref, (x, *weights), g)):
        assert got.isfinite().all()
        cosine = torch.nn.functional.cosine_similarity(got.float().flatten(), want.float().flatten(), dim=0)
        # The decay parameters (a_log, dt_bias, w_a) are the sensitive ones: the delta rule kernel gives a
        # wrong gradient for them when it gets FP32 inputs.
        assert cosine > 0.9998, cosine


def test_ple_sequences_do_not_depend_on_packing_and_match_the_reference():
    weights = _ple_weights()
    x = _randn(sum(LENGTHS), N * C, seed=0)
    emb = _randn(sum(LENGTHS), PLE_DIM, seed=7)

    def run(res, e, cu):
        return ops.ple_op(res, e, *weights, cu, hc_count=N, eps=EPS, dilation=DILATION)

    _assert_sequences_do_not_depend_on_packing(run, x, emb)
    ref = ops.ple_reference(x, emb, *weights, _cu(LENGTHS), hc_count=N, eps=EPS, dilation=DILATION).float()
    got = run(x, emb, _cu(LENGTHS)).float()
    # A few of the ~1e7 BF16 outputs round to the next value; compare by norm.
    assert (got - ref).norm() / ref.norm() < 1e-2


# Sparse attention, MoE and LM head at Qwen4-35B-A3B's shapes.
HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
INDEX_HEADS, INDEX_KV_HEADS, INDEX_DIM = 4, 1, 128
COMPRESS, BUDGET, MROPE = 4, 2048, (11, 11, 10)
EXPERTS, TOP_K, MOE_DIM, SHARED_DIM = 256, 8, 512, 512
QSA_GEOMETRY = dict(
    num_heads=HEADS,
    num_kv_heads=KV_HEADS,
    head_dim=HEAD_DIM,
    index_heads=INDEX_HEADS,
    index_kv_heads=INDEX_KV_HEADS,
    index_head_dim=INDEX_DIM,
    compress_ratio=COMPRESS,
    indexer_budget=BUDGET,
    mrope_section=MROPE,
    eps=EPS,
)


def _qsa_weights():
    return (
        _randn(HEADS * 2 * HEAD_DIM, C, seed=30, scale=0.02),
        _randn(KV_HEADS * HEAD_DIM, C, seed=31, scale=0.02),
        _randn(KV_HEADS * HEAD_DIM, C, seed=32, scale=0.02),
        _randn((INDEX_HEADS + INDEX_KV_HEADS) * INDEX_DIM, C, seed=33, scale=0.02),
        _randn(HEAD_DIM, seed=34, scale=0.1),
        _randn(HEAD_DIM, seed=35, scale=0.1),
        _randn(INDEX_DIM, seed=36, scale=0.1),
        _randn(INDEX_DIM, seed=37, scale=0.1),
        _randn(C, HEADS * HEAD_DIM, seed=38, scale=0.02),
    )


def _positions(lengths):
    return torch.cat([torch.arange(n, device="cuda") for n in lengths])


@pytest.mark.parametrize("lengths", [LENGTHS, (2500, 300)], ids=["dense", "sparse"])
def test_qsa_sequences_do_not_depend_on_packing_and_match_the_reference(lengths):
    """Sequences of at most 2048 tokens attend densely; the 2500-token one reads the indexer's blocks."""
    weights = _qsa_weights()
    cos_sin = ops.rope_cos_sin_cache(65536, int(HEAD_DIM * 0.25), 1e7, torch.device("cuda"))
    x = _randn(sum(lengths), C, seed=0)

    def run(t, cu):
        seq_lengths = (cu[1:] - cu[:-1]).tolist()
        return ops.qsa_op(t, *weights, _positions(seq_lengths), cu, cos_sin, **QSA_GEOMETRY)

    packed = run(x, _cu(lengths))
    start = 0
    for n in lengths:
        assert torch.equal(run(x[start : start + n], _cu((n,))), packed[start : start + n]), n
        start += n

    if max(lengths) <= BUDGET:
        ref = ops.qsa_reference(
            x,
            *weights[:3],
            weights[4],
            weights[5],
            weights[8],
            _positions(lengths),
            _cu(lengths),
            cos_sin,
            None,
            num_heads=HEADS,
            num_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            compress_ratio=COMPRESS,
            indexer_budget=BUDGET,
            eps=EPS,
        )
        # The kernel reads NVFP4 keys and values; the reference reads them unquantized.
        cosine = torch.nn.functional.cosine_similarity(packed.float().flatten(), ref.float().flatten(), dim=0)
        assert cosine > 0.95, cosine


@pytest.mark.parametrize("engine_max_model_len", [16384, 32768])
def test_qsa_rows_do_not_depend_on_the_longest_row(engine_max_model_len):
    """The engine length selects the attention path, not the micro-batch: a short row keeps its bits."""
    weights = _qsa_weights()
    cos_sin = ops.rope_cos_sin_cache(65536, int(HEAD_DIM * 0.25), 1e7, torch.device("cuda"))
    n, neighbors = 6000, [m for m in (12000, 17000, 32768) if m <= engine_max_model_len]
    x = _randn(n + max(neighbors), C, seed=0)

    def run(*lengths):
        return ops.qsa_op(
            x[: sum(lengths)],
            *weights,
            _positions(lengths),
            _cu(lengths),
            cos_sin,
            engine_max_model_len=engine_max_model_len,
            **QSA_GEOMETRY,
        )[:n]

    with torch.no_grad():
        alone = run(n)
        for m in neighbors:
            assert torch.equal(run(n, m), alone), m


def test_qsa_runs_more_rows_than_one_launch_holds():
    """vLLM splits the 70000 rows after row 65535, inside the second sequence. No row may change."""
    weights = _qsa_weights()
    cos_sin = ops.rope_cos_sin_cache(65536, int(HEAD_DIM * 0.25), 1e7, torch.device("cuda"))
    lengths = (30000, 40000)
    x = _randn(sum(lengths), C, seed=0)

    def run(t, lengths):
        return ops.qsa_op(t, *weights, _positions(lengths), _cu(lengths), cos_sin, **QSA_GEOMETRY)

    with torch.no_grad():
        packed = run(x, lengths)
        assert packed.isfinite().all()
        start = 0
        for n in lengths:
            assert torch.equal(run(x[start : start + n], (n,)), packed[start : start + n]), n
            start += n


def test_qsa_has_gradients_for_every_weight():
    weights = [w.requires_grad_() for w in _qsa_weights()]
    cos_sin = ops.rope_cos_sin_cache(65536, int(HEAD_DIM * 0.25), 1e7, torch.device("cuda"))
    lengths = (2100, 40)
    x = _randn(sum(lengths), C, seed=0).requires_grad_()
    out = ops.qsa_op(x, *weights, _positions(lengths), _cu(lengths), cos_sin, **QSA_GEOMETRY)
    grads = torch.autograd.grad(out.float().sum(), (x, *weights), allow_unused=True)
    # The indexer weights (positions 4, 7, 8 of the inputs) only choose blocks: no gradient reaches them.
    for i, g in enumerate(grads):
        if i in (4, 7, 8):
            assert g is None or not g.any(), i
        else:
            assert g is not None and g.isfinite().all() and g.abs().sum() > 0, i


def _moe_weights():
    return (
        _randn(EXPERTS, C, seed=40, scale=0.05),
        _randn(EXPERTS, 2 * MOE_DIM, C, seed=41, scale=0.02),
        _randn(EXPERTS, C, MOE_DIM, seed=42, scale=0.02),
        _randn(SHARED_DIM, C, seed=43, scale=0.02),
        _randn(SHARED_DIM, C, seed=44, scale=0.02),
        _randn(C, SHARED_DIM, seed=45, scale=0.02),
        _randn(1, C, seed=46, scale=0.02),
    )


def test_moe_rows_do_not_depend_on_batch_and_match_the_reference():
    weights = _moe_weights()
    x = _randn(1100, C, seed=0)

    def run(t):
        return torch.cat(ops.moe_op(t, *weights, top_k=TOP_K), dim=-1)

    full = run(x)
    for m in (1, 2, 33, 512):
        assert torch.equal(run(x[200 : 200 + m]), full[200 : 200 + m]), m

    ref = torch.cat(ops.moe_reference(x, *weights, top_k=TOP_K), dim=-1)
    torch.testing.assert_close(full.float(), ref.float(), rtol=0.05, atol=0.05)


def test_moe_has_gradients_and_feeds_the_gated_residual():
    weights = [w.requires_grad_() for w in _moe_weights()]
    x = _randn(256, C, seed=0).requires_grad_()
    triple = ops.moe_op(x, *weights, top_k=TOP_K)

    residual = _randn(256, N * C, seed=1)
    logits = _randn(256, N, seed=2)
    new_res, mixed, _ = ops.hc_combine_and_mix_op(residual, triple, logits, *_hc_weights(), hc_count=N, eps=EPS)
    merged = ops._moe_block_output_reference(triple)
    torch.testing.assert_close(
        new_res.float(), ops.hc_combine_reference(residual, merged, logits, N).float(), rtol=0.05, atol=0.05
    )
    assert torch.equal(ops.hc_combine_op(residual, triple, logits, hc_count=N), new_res)

    grads = torch.autograd.grad(mixed.float().sum(), (x, *weights))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)


def _expert_adapters(rank=4):
    a, b = _randn(EXPERTS, rank, C, seed=50, scale=0.02), _randn(EXPERTS, 2 * MOE_DIM, rank, seed=51, scale=0.02)
    a2, b2 = _randn(EXPERTS, rank, MOE_DIM, seed=52, scale=0.02), _randn(EXPERTS, C, rank, seed=53, scale=0.02)
    return a, b, a2, b2


def _expert_lora_moe(x, weights, adapters=None, slots=4, **kwargs):
    lora = {}
    if adapters is not None:
        a, b, a2, b2 = adapters
        lora["expert_gate_up"] = ops.LoRAFactors((a, a), b.chunk(2, dim=1), 1.0)
        lora["expert_down"] = ops.LoRAFactors((a2,), (b2,), 1.0)
    kernel = VLLMLoRAKernel(torch.device("cuda"), max_lora_rank=32)
    return ops.moe_op(
        x, *weights, top_k=TOP_K, lora=lora, lora_kernel=kernel, max_lora_rank=32, max_expert_lora_rank=slots, **kwargs
    )


def test_expert_lora_rows_do_not_depend_on_batch_and_match_the_merged_reference():
    weights, adapters = _moe_weights(), _expert_adapters()
    a, b, a2, b2 = (t.float() for t in adapters)
    x = _randn(1100, C, seed=0)
    full = torch.cat(_expert_lora_moe(x, weights, adapters), dim=-1)
    for m in (1, 2, 33, 257, 512):
        part = torch.cat(_expert_lora_moe(x[200 : 200 + m], weights, adapters), dim=-1)
        assert torch.equal(part, full[200 : 200 + m]), m

    merged = list(weights)
    merged[1], merged[2] = (weights[1].float() + b @ a).bfloat16(), (weights[2].float() + b2 @ a2).bfloat16()
    ref = torch.cat(ops.moe_reference(x, *merged, top_k=TOP_K), dim=-1)
    torch.testing.assert_close(full.float(), ref.float(), rtol=0.05, atol=0.05)

    # Zero factors, no factors and larger slots give the bits that an engine gives for them.
    base = torch.cat(_expert_lora_moe(x, weights), dim=-1)
    zeros = tuple(torch.zeros_like(t) for t in adapters)
    assert torch.equal(torch.cat(_expert_lora_moe(x, weights, zeros), dim=-1), base)
    assert not torch.equal(base, full)
    assert torch.equal(torch.cat(_expert_lora_moe(x, weights, adapters, slots=16), dim=-1), full)


def test_expert_lora_has_gradients_that_match_the_merged_experts():
    weights = _moe_weights()
    adapters = tuple(t.requires_grad_() for t in _expert_adapters())
    x = _randn(600, C, seed=0).requires_grad_()
    frozen = ops.FrozenExperts(ops.moe_block_layout(weights[1], weights[2]), lambda: (weights[1], weights[2]))
    held = (weights[0], None, None, *weights[3:])
    out = _expert_lora_moe(x, held, adapters, frozen_experts=frozen)[0]
    assert torch.equal(out, _expert_lora_moe(x, weights, adapters)[0])
    probe = _randn(*out.shape, seed=7).float()
    grads = torch.autograd.grad((out.float() * probe).sum(), (x, *adapters))

    a, b, a2, b2 = adapters
    merged = list(weights)
    merged[1] = (weights[1].float() + b.float() @ a.float()).bfloat16()
    merged[2] = (weights[2].float() + b2.float() @ a2.float()).bfloat16()
    ref = ops.moe_op(x, *merged, top_k=TOP_K)[0]
    want = torch.autograd.grad((ref.float() * probe).sum(), (x, *adapters))
    for i, (g, w) in enumerate(zip(grads, want)):
        assert g.abs().sum() > 0, i
        assert torch.nn.functional.cosine_similarity(g.float().flatten(), w.float().flatten(), dim=0) > 0.99, i


def test_token_logprobs_rows_do_not_depend_on_batch_or_chunking():
    vocab = 248320
    w = _randn(vocab, C, seed=50, scale=0.02).requires_grad_()
    hidden = _randn(700, C, seed=0).requires_grad_()
    ids = torch.randint(0, vocab, (700,), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))

    full = ops.token_logprobs_op(hidden, w, ids)
    assert full.dtype == torch.float32
    assert torch.equal(ops.token_logprobs_op(hidden, w, ids, chunk_size=64), full)
    assert torch.equal(ops.token_logprobs_op(hidden[300:301], w, ids[300:301]), full[300:301])
    torch.testing.assert_close(full, ops.token_logprobs_reference(hidden, w, ids), rtol=0.02, atol=0.02)

    grads = torch.autograd.grad(full.sum(), (hidden, w))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)
