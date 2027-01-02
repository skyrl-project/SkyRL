"""Expert parallel (EP) helpers of the bit-exact MoE, on gloo processes (CPU, fp32).

Each process is one EP rank. The ranks hold different token counts, as data-parallel micro-batches do.
"""

import pytest
import torch

from examples.train.qwen4_bit_exact.kernels import qwen4_ops as ops

HIDDEN, INTER, EXPERTS, TOP_K = 16, 8, 8, 3
COUNTS = [5, 3, 6, 4]


def _init(rank: int, world: int, init_file: str):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    return dist.group.WORLD


def _inputs():
    """The same tensors on every rank: all tokens, all experts and the routing."""
    g = torch.Generator().manual_seed(0)
    total = sum(COUNTS)
    return dict(
        x=torch.randn(total, HIDDEN, generator=g),
        w_router=torch.randn(EXPERTS, HIDDEN, generator=g),
        w_gate_up=torch.randn(EXPERTS, 2 * INTER, HIDDEN, generator=g) / 4,
        w_down=torch.randn(EXPERTS, HIDDEN, INTER, generator=g) / 4,
        shared=[torch.randn(INTER, HIDDEN, generator=g) / 4 for _ in range(2)]
        + [torch.randn(HIDDEN, INTER, generator=g) / 4, torch.randn(1, HIDDEN, generator=g)],
        grad=torch.randn(total, HIDDEN, generator=g),
    )


def _send_rows_home_worker(rank, world, init_file):
    from examples.train.qwen4_bit_exact.kernels import expert_parallel

    group = _init(rank, world, init_file)
    per_rank = EXPERTS // world
    total = sum(COUNTS)
    g = torch.Generator().manual_seed(1)
    experts = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOP_K] for _ in range(total)])
    # A row that names its (token, k) slot: every rank sends the rows of the pairs that its experts serve.
    slot = torch.arange(total * TOP_K, dtype=torch.float32)
    mine = (experts // per_rank == rank).flatten()
    rows = slot[mine][:, None].expand(-1, 2).contiguous()
    out = expert_parallel.send_rows_home(rows, experts, COUNTS, per_rank, group)
    start = sum(COUNTS[:rank])
    expected = slot[start * TOP_K : (start + COUNTS[rank]) * TOP_K]
    assert torch.equal(out[:, 0], expected)

    send, recv = expert_parallel.split_sizes(experts, COUNTS, per_rank, group)
    owner = experts // per_rank
    starts = [sum(COUNTS[:r]) for r in range(world)]
    assert send == [int((owner[s : s + n] == rank).sum()) for s, n in zip(starts, COUNTS)]
    assert recv == [int((owner[start : start + COUNTS[rank]] == r).sum()) for r in range(world)]
    # The stable sort that moe_op uses picks the same pairs, in the same order, as the boolean mask.
    pairs = torch.argsort((~mine).to(torch.int8), stable=True)[: sum(send)]
    assert torch.equal(pairs, mine.nonzero().squeeze(1))
    out_given = expert_parallel.send_rows_home(rows, experts, COUNTS, per_rank, group, splits=(send, recv))
    assert torch.equal(out_given, out)


def _exchange_worker(rank, world, init_file):
    from examples.train.qwen4_bit_exact.kernels import expert_parallel

    group = _init(rank, world, init_file)
    per_rank = EXPERTS // world
    total, start = sum(COUNTS), sum(COUNTS[:rank])
    g = torch.Generator().manual_seed(1)
    # Two ranks serve no pair, or few.
    for experts in (
        torch.stack([torch.randperm(EXPERTS, generator=g)[:TOP_K] for _ in range(total)]),
        torch.stack([torch.randperm(TOP_K, generator=g) for _ in range(total)]),
    ):
        ex = expert_parallel.exchange_tokens(experts[start : start + COUNTS[rank]], per_rank, group)
        # Each rank gets the tokens that its experts serve, once, in order.
        token = torch.arange(total, dtype=torch.float32)
        needed = (experts // per_rank == rank).any(dim=1)
        got = expert_parallel.send_tokens(token[start : start + COUNTS[rank], None], ex)
        assert torch.equal(got[:, 0], token[needed])
        # Its pairs are the (token, k) pairs of its experts, in order.
        pair_slot = got[:, 0].long()[ex.slots // TOP_K] * TOP_K + ex.slots % TOP_K
        mine = (experts // per_rank == rank).flatten().nonzero().squeeze(1)
        assert torch.equal(pair_slot, mine)
        assert torch.equal(ex.experts, experts.flatten()[mine] - rank * per_rank)
        # Every row comes back to its (token, k) slot.
        home = expert_parallel.return_pairs(pair_slot[:, None].float(), ex)
        assert torch.equal(home[:, 0], torch.arange(start * TOP_K, (start + COUNTS[rank]) * TOP_K).float())
    # The gradient sums the pairs of a token.
    x = torch.randn(4, 2, generator=g, dtype=torch.float64).requires_grad_(True)
    slots = torch.tensor([0, 2, 3, 7, 10])
    rows = expert_parallel.PairRows.apply(x, slots, TOP_K)
    assert torch.equal(rows, x[slots // TOP_K])
    grad = torch.randn(5, 2, generator=g, dtype=torch.float64)
    rows.backward(grad)
    torch.testing.assert_close(
        x.grad, torch.zeros(4, 2).double().index_add(0, slots // TOP_K, grad), rtol=1e-6, atol=1e-6
    )


def _gradient_only_worker(rank, world, init_file):
    from examples.train.qwen4_bit_exact.kernels import expert_parallel

    group = _init(rank, world, init_file)
    t = _inputs()
    per_rank = EXPERTS // world
    start, count = sum(COUNTS[:rank]), COUNTS[rank]
    experts_slice = slice(rank * per_rank, (rank + 1) * per_rank)
    experts = torch.topk(t["x"] @ t["w_router"].T, k=TOP_K, dim=-1).indices
    own = experts[start : start + count]
    exchange = expert_parallel.exchange_tokens(own, per_rank, group)
    grads = []
    for routed_value, given in ((True, None), (False, None), (False, exchange)):
        leaves = [
            t["x"][start : start + count].clone().requires_grad_(True),
            t["w_router"].clone().requires_grad_(True),
            t["w_gate_up"][experts_slice].clone().requires_grad_(True),
            t["w_down"][experts_slice].clone().requires_grad_(True),
        ]
        routed, _, _ = ops.moe_reference(
            *leaves,
            *t["shared"],
            top_k=TOP_K,
            experts=own,
            ep_group=group,
            exchange=given,
            routed_value=routed_value,
        )
        if not routed_value:
            assert torch.equal(routed, torch.zeros_like(routed))
        routed.backward(t["grad"][start : start + count])
        grads.append([leaf.grad for leaf in leaves])
    for with_value, *others in zip(*grads):
        for other in others:
            assert torch.equal(with_value, other)


def _reference_worker(rank, world, init_file):
    import torch.distributed as dist

    group = _init(rank, world, init_file)
    t = _inputs()
    per_rank = EXPERTS // world
    start, count = sum(COUNTS[:rank]), COUNTS[rank]
    experts_slice = slice(rank * per_rank, (rank + 1) * per_rank)

    # One rank with every token and every expert.
    full = {k: t[k].clone().requires_grad_(True) for k in ("x", "w_router", "w_gate_up", "w_down")}
    routed, _, _ = ops.moe_reference(
        full["x"], full["w_router"], full["w_gate_up"], full["w_down"], *t["shared"], top_k=TOP_K
    )
    routed.backward(t["grad"])

    # EP: this rank's tokens and experts.
    x = t["x"][start : start + count].clone().requires_grad_(True)
    w_router = t["w_router"].clone().requires_grad_(True)
    w_gate_up = t["w_gate_up"][experts_slice].clone().requires_grad_(True)
    w_down = t["w_down"][experts_slice].clone().requires_grad_(True)
    routed_ep, _, _ = ops.moe_reference(x, w_router, w_gate_up, w_down, *t["shared"], top_k=TOP_K, ep_group=group)
    routed_ep.backward(t["grad"][start : start + count])

    torch.testing.assert_close(routed_ep, routed[start : start + count].detach())
    torch.testing.assert_close(x.grad, full["x"].grad[start : start + count])
    torch.testing.assert_close(w_gate_up.grad, full["w_gate_up"].grad[experts_slice])
    torch.testing.assert_close(w_down.grad, full["w_down"].grad[experts_slice])
    # Each rank holds the router gradient of the pairs that its experts serve; data parallel sums them.
    dist.all_reduce(w_router.grad, group=group)
    torch.testing.assert_close(w_router.grad, full["w_router"].grad)


def _expert_lora_worker(rank, world, init_file):
    group = _init(rank, world, init_file)
    t = _inputs()
    per_rank = EXPERTS // world
    start, count = sum(COUNTS[:rank]), COUNTS[rank]
    experts_slice = slice(rank * per_rank, (rank + 1) * per_rank)
    g = torch.Generator().manual_seed(2)
    shapes = [(2, HIDDEN), (2 * INTER, 2), (2, INTER), (HIDDEN, 2)]
    adapters = [torch.randn(EXPERTS, *shape, generator=g) / 4 for shape in shapes]
    weights = (t["w_router"], t["w_gate_up"], t["w_down"])

    def run(x, weights, factors, grad, **kwargs):
        x = x.clone().requires_grad_(True)
        a, b, a2, b2 = factors = [f.clone().requires_grad_(True) for f in factors]
        lora = dict(
            expert_gate_up=ops.LoRAFactors((a, a), b.chunk(2, dim=1), 0.5),
            expert_down=ops.LoRAFactors((a2,), (b2,), 0.5),
        )
        routed, _, _ = ops.moe_reference(x, *weights, *t["shared"], top_k=TOP_K, lora=lora, **kwargs)
        routed.backward(grad)
        return routed.detach(), x.grad, [f.grad for f in factors]

    full = run(t["x"], weights, adapters, t["grad"])
    own = slice(start, start + count)
    ep = run(
        t["x"][own],
        (weights[0], weights[1][experts_slice], weights[2][experts_slice]),
        [f[experts_slice] for f in adapters],
        t["grad"][own],
        ep_group=group,
    )
    torch.testing.assert_close(ep[0], full[0][own])
    torch.testing.assert_close(ep[1], full[1][own])
    for got, want in zip(ep[2], full[2], strict=True):
        assert want.abs().sum() > 0
        torch.testing.assert_close(got, want[experts_slice])


@pytest.mark.parametrize(
    "worker", [_send_rows_home_worker, _exchange_worker, _reference_worker, _gradient_only_worker, _expert_lora_worker]
)
def test_expert_parallel(worker, tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_run_and_exit, args=(worker, len(COUNTS), str(tmp_path / "init")), nprocs=len(COUNTS))


def _run_and_exit(rank, worker, world, init_file):
    """Runs ``worker``, then closes the process group and exits without interpreter finalization.

    A gloo or autograd thread that takes the GIL during finalization aborts the process (SIGABRT), which
    ``mp.spawn`` reports as a failure. An exception from ``worker`` still propagates before the exit.
    """
    import os

    import torch.distributed as dist

    worker(rank, world, init_file)
    dist.barrier()
    dist.destroy_process_group()
    os._exit(0)
