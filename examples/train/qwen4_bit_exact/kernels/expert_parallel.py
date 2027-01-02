"""Expert parallelism (EP) for the bit-exact MoE: every rank holds ``E / ep`` experts.

The rollout engine runs all experts on one GPU and sums the ``top_k`` expert rows of a token in a fixed order.
The EP forward keeps that sum on the token's own rank (its home rank):

1. The ranks that hold the experts of a token get the token.
2. They run the engine's expert kernel on it. A row depends only on its token and its expert, so it has the same
   bits as in the engine.
3. They send each (token, k) row to the home rank, which sums the ``top_k`` rows in the engine's order.

With LoRA slots on the routed experts, and for every gradient, the home rank routes its own tokens and
``exchange_tokens`` sends a token only to the ranks that serve it. A rank then works on the pairs that its experts
serve, so its work does not grow with the EP size.

Without slots, every rank gathers all tokens and routes them inside FlashInfer's MoE kernel. All ranks then know
which rank holds each row, and ``send_rows_home`` sends rows without index metadata.

The gradient path sums the partial expert outputs on the home rank. Its sum order is free, because only the
gradient comes from it.
"""

import functools
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor


def group_size(group: Optional[dist.ProcessGroup]) -> int:
    return dist.get_world_size(group) if group is not None else 1


def _labelled(fn):
    """Runs ``fn`` inside a profiler range ``bit_exact/comm/<name>``."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.profiler.record_function(f"bit_exact/comm/{fn.__name__}"):
            return fn(*args, **kwargs)

    return wrapper


@_labelled
def token_counts(num_tokens: int, group: dist.ProcessGroup, device) -> List[int]:
    """The token count of every rank in ``group``, in rank order."""
    mine = torch.tensor([num_tokens], dtype=torch.int64, device=device)
    every = [torch.empty_like(mine) for _ in range(group_size(group))]
    dist.all_gather(every, mine, group=group)
    return [int(c) for c in torch.cat(every).tolist()]


@_labelled
def all_gather_v(x: Tensor, counts: List[int], group: dist.ProcessGroup) -> Tensor:
    """The rows of every rank, rank after rank: ``[sum(counts), ...]``. Ranks can hold different row counts."""
    longest = max(counts)
    padded = x.new_zeros((longest,) + tuple(x.shape[1:]))
    padded[: x.shape[0]] = x
    parts = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(parts, padded.contiguous(), group=group)
    return torch.cat([p[:n] for p, n in zip(parts, counts)])


@_labelled
def all_to_all_v(x: Tensor, send: List[int], recv: List[int], group: dist.ProcessGroup) -> Tensor:
    """Sends ``send[r]`` rows of ``x`` to every rank ``r``, in rank order; returns the ``recv[r]`` rows of each rank."""
    out = x.new_empty((sum(recv),) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), output_split_sizes=recv, input_split_sizes=send, group=group)
    return out


class TokenExchange(NamedTuple):
    """Which tokens go to which rank, and the (token, k) pairs that this rank's experts serve.

    A received token is a row that another rank (or this one) sent here. Received tokens are in (home rank, token)
    order, and the pairs are in (received token, k) order.
    """

    group: dist.ProcessGroup
    num_tokens: int  # this rank's tokens
    top_k: int
    send_index: Tensor  # [sum(send)]: this rank's token in each row that it sends, rank after rank
    send: List[int]  # rows to each rank
    recv: List[int]  # received tokens from each rank
    slots: Tensor  # [P]: ``received token * top_k + k`` of each pair
    experts: Tensor  # [P]: this rank's index of the expert of each pair
    served: List[int]  # the pairs of each rank's tokens that this rank serves; they sum to P
    returned: List[int]  # the pairs of this rank's tokens that each rank serves
    home_slots: Tensor  # [num_tokens * top_k]: ``token * top_k + k`` of each row that the ranks return


def _true_first(mask: Tensor, count: int) -> Tensor:
    """The indices of the ``count`` true entries of a flat mask, in order, without a device sync."""
    return torch.argsort((~mask).to(torch.int8), stable=True)[:count]


@_labelled
def exchange_tokens(experts: Tensor, experts_per_rank: int, group: dist.ProcessGroup) -> TokenExchange:
    """The exchange for ``experts``: ``[num_tokens, top_k]`` global expert ids of this rank's tokens.

    Rank ``r`` holds the experts ``[r * experts_per_rank, ...)``. All ranks of ``group`` call this together. It
    copies the split sizes to the host once.
    """
    rank, size = dist.get_rank(group), group_size(group)
    num_tokens, top_k = experts.shape
    experts = experts.long()
    owner = experts // experts_per_rank
    needed = torch.zeros((num_tokens, size), dtype=torch.bool, device=experts.device).scatter_(1, owner, True)
    mine = torch.stack([needed.sum(dim=0), torch.bincount(owner.flatten(), minlength=size)], dim=1)
    theirs = torch.empty_like(mine)
    dist.all_to_all_single(theirs, mine.contiguous(), group=group)
    send, returned, recv, served = torch.cat([mine, theirs], dim=1).t().tolist()
    send_index = _true_first(needed.t().flatten(), sum(send)) % max(num_tokens, 1)
    ids = all_to_all_v(experts.index_select(0, send_index).to(torch.int32), send, recv, group).flatten().long()
    slots = _true_first(ids // experts_per_rank == rank, sum(served))
    return TokenExchange(
        group=group,
        num_tokens=num_tokens,
        top_k=top_k,
        send_index=send_index,
        send=send,
        recv=recv,
        slots=slots,
        experts=ids.index_select(0, slots) - rank * experts_per_rank,
        served=served,
        returned=returned,
        home_slots=torch.argsort(owner.flatten(), stable=True),
    )


def send_tokens(x: Tensor, ex: TokenExchange) -> Tensor:
    """The received tokens' rows of ``x``, whose rows are this rank's tokens."""
    return all_to_all_v(x.index_select(0, ex.send_index), ex.send, ex.recv, ex.group)


def return_pairs(rows: Tensor, ex: TokenExchange) -> Tensor:
    """The rows of this rank's tokens in (token, k) order, from every rank's ``rows`` of the pairs that it serves."""
    received = all_to_all_v(rows, ex.served, ex.returned, ex.group)
    out = torch.empty_like(received)
    out[ex.home_slots] = received
    return out


def _return_sums(rows: Tensor, ex: TokenExchange) -> Tensor:
    """The FP32 sum over the ranks of their ``rows`` (one per received token) on each token's home rank."""
    out = rows.new_zeros((ex.num_tokens,) + tuple(rows.shape[1:]), dtype=torch.float32)
    back = all_to_all_v(rows, ex.recv, ex.send, ex.group)
    # One rank sends at most one row per token. So each ``index_add_`` adds at an index once, and the sum has a
    # fixed order.
    for index, part in zip(ex.send_index.split(ex.send), back.split(ex.send)):
        out.index_add_(0, index, part.float())
    return out


class SendTokens(torch.autograd.Function):
    """``send_tokens`` whose backward sums the gradient of each token on its home rank."""

    @staticmethod
    def forward(ctx, x: Tensor, ex: TokenExchange) -> Tensor:
        ctx.ex = ex
        return send_tokens(x, ex)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return _return_sums(grad, ctx.ex).to(grad.dtype), None


class PairRows(torch.autograd.Function):
    """The row of ``x`` (received tokens) of each pair in ``slots``.

    The backward sums the pairs of a token in the order of ``k``, so that repeated runs give the same bits.
    """

    @staticmethod
    def forward(ctx, x: Tensor, slots: Tensor, top_k: int) -> Tensor:
        ctx.slots, ctx.top_k, ctx.num_tokens = slots, top_k, x.shape[0]
        return x.index_select(0, slots // top_k)

    @staticmethod
    def backward(ctx, grad: Tensor):
        token, k_of = ctx.slots // ctx.top_k, ctx.slots % ctx.top_k
        total = grad.new_zeros((ctx.num_tokens, grad.shape[1]), dtype=torch.float32)
        for k in range(ctx.top_k):
            # The last row takes the pairs of the other ``k``.
            part = grad.new_zeros((ctx.num_tokens + 1, grad.shape[1]))
            part.index_copy_(0, torch.where(k_of == k, token, ctx.num_tokens), grad)
            total += part[:-1]
        return total.to(grad.dtype), None, None


class ReturnSums(torch.autograd.Function):
    """Sums ``partial`` (one row per received token) over the ranks on each token's home rank, in ``dtype``.

    With ``value_needed=False`` the forward sends nothing and returns zeros, for a caller that uses only the
    gradient. The backward sends the gradient in ``dtype`` to the ranks that serve the token.
    """

    @staticmethod
    def forward(ctx, partial: Tensor, ex: TokenExchange, dtype: torch.dtype, value_needed: bool) -> Tensor:
        ctx.ex, ctx.partial_dtype = ex, partial.dtype
        if not value_needed:
            return partial.new_zeros((ex.num_tokens,) + tuple(partial.shape[1:]), dtype=dtype)
        return _return_sums(partial, ex).to(dtype)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return send_tokens(grad, ctx.ex).to(ctx.partial_dtype), None, None, None


@functools.lru_cache(maxsize=8)
def _token_ranks(counts: Tuple[int, ...], device: torch.device) -> Tensor:
    """The rank of every gathered token, ``[sum(counts)]``. The MoE layers of one micro-batch share it, so the
    host-to-device copy of ``counts`` runs once."""
    return torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts)).to(device)


@_labelled
def split_sizes(
    experts: Tensor, counts: List[int], experts_per_rank: int, group: dist.ProcessGroup
) -> Tuple[List[int], List[int]]:
    """The ``send_rows_home`` split sizes of this rank, with one device-to-host copy.

    Returns ``(send, recv)``. ``send[r]``: the (token, k) pairs of rank ``r``'s tokens that this rank's experts
    serve. ``recv[r]``: the (token, k) pairs of this rank's tokens that rank ``r``'s experts serve. Arguments
    as in ``send_rows_home``.
    """
    rank, size = dist.get_rank(group), group_size(group)
    owner = (experts.long() // experts_per_rank).view(len(experts), -1)
    token_rank = _token_ranks(tuple(counts), experts.device)
    send = torch.bincount(token_rank, weights=(owner == rank).sum(dim=1).double(), minlength=size)
    start = sum(counts[:rank])
    recv = torch.bincount(owner[start : start + counts[rank]].flatten(), minlength=size)
    both = torch.cat([send.long(), recv]).tolist()
    return both[:size], both[size:]


@_labelled
def send_rows_home(
    rows: Tensor,
    experts: Tensor,
    counts: List[int],
    experts_per_rank: int,
    group: dist.ProcessGroup,
    splits: Optional[Tuple[List[int], List[int]]] = None,
) -> Tensor:
    """The expert output rows of this rank's tokens, in (token, k) order: ``[counts[rank] * top_k, C]``.

    Args:
        rows: This rank's rows for the (token, k) pairs of all ranks that its experts serve, in (token, k) order
            over the gathered tokens.
        experts: ``[sum(counts), top_k]`` global expert ids of the gathered tokens. All ranks hold the same ids.
        counts: Token count of every rank.
        experts_per_rank: Experts on one rank; rank ``r`` holds experts ``[r * experts_per_rank, ...)``.
        splits: ``split_sizes(experts, counts, experts_per_rank, group)``, when the caller already has it.
    """
    rank = dist.get_rank(group)
    owner = (experts.long() // experts_per_rank).view(len(experts), -1)
    start = sum(counts[:rank])
    own = owner[start : start + counts[rank]].flatten()
    send_splits, recv_splits = splits if splits is not None else split_sizes(experts, counts, experts_per_rank, group)
    received = rows.new_empty((own.numel(), rows.shape[-1]))
    dist.all_to_all_single(
        received, rows.contiguous(), output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group
    )
    # ``received`` holds the rows of source rank 0 first, each source in (token, k) order. A stable sort of the
    # owners lists the (token, k) slots in the same order.
    out = torch.empty_like(received)
    out[torch.argsort(own, stable=True)] = received
    return out
