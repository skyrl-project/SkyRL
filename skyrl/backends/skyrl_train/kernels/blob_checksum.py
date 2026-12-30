"""Checksum of a packed weight blob, computed on the GPU.

With the blob read as int32 words ``w[i]``::

    checksum = sum_i (2 * i + 1) * w[i]   mod 2**64   (stored as int64)

What the weights ``2 * i + 1`` buy over a plain sum:

- one wrong word always changes the checksum: an odd weight is invertible mod 2**64;
- two swapped, unequal words always change it, for blobs under 8 GiB.

Other corruptions are missed only if their weighted errors cancel. This detects transfer faults; it is not a
cryptographic hash. It says nothing about identity either: an older intact blob matches its own checksum, so the
caller must also compare the sync id and chunk id.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Words per program (256 KiB) and per loop iteration. Neither changes the result: the weights use the word's index
# in the whole blob, and wraparound addition is associative.
_BLOCK_WORDS = 1 << 16
_TILE_WORDS = 1 << 11


@triton.jit
def _blob_checksum_kernel(words_ptr, partial_ptr, num_words, BLOCK: tl.constexpr, TILE: tl.constexpr):
    """Write program ``pid``'s share of the weighted sum to ``partial_ptr[pid]``."""
    pid = tl.program_id(0)
    # int64 before the multiply: the word index must not overflow on multi-GiB blobs.
    start = pid.to(tl.int64) * BLOCK
    lane = tl.arange(0, TILE).to(tl.int64)
    acc = tl.zeros([TILE], dtype=tl.int64)
    for t in range(0, BLOCK, TILE):
        idx = start + t + lane
        word = tl.load(words_ptr + idx, mask=idx < num_words, other=0)
        acc += word.to(tl.int64) * (2 * idx + 1)
    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))


def _as_words(blob: torch.Tensor) -> torch.Tensor:
    if blob.dtype != torch.uint8 or blob.dim() != 1 or not blob.is_contiguous():
        raise ValueError(f"expected a contiguous 1-D uint8 blob, got {blob.dtype} with shape {tuple(blob.shape)}")
    if blob.numel() == 0 or blob.numel() % 4:
        raise ValueError(f"blob size must be a positive multiple of 4 bytes, got {blob.numel()}; pad it first")
    return blob.view(torch.int32)


def blob_checksum(blob: torch.Tensor) -> torch.Tensor:
    """Return the checksum of a ``uint8`` blob as a 0-dim int64 tensor on the same device.

    Runs on the current CUDA stream and does not wait for the result. CPU blobs take the PyTorch reference.
    """
    words = _as_words(blob)
    if not blob.is_cuda:
        return blob_checksum_reference(blob)
    num_words = words.numel()
    num_programs = triton.cdiv(num_words, _BLOCK_WORDS)
    with torch.cuda.device(blob.device):
        partial = torch.empty(num_programs, dtype=torch.int64, device=blob.device)
        # num_warps is pinned to 4: 8 can hit a Triton race on B200 (triton-lang/triton#10590).
        _blob_checksum_kernel[(num_programs,)](
            words, partial, num_words, BLOCK=_BLOCK_WORDS, TILE=_TILE_WORDS, num_warps=4
        )
        return partial.sum()


def blob_checksum_reference(blob: torch.Tensor) -> torch.Tensor:
    """The same checksum in plain PyTorch, on any device. Needs temporaries of several times the blob."""
    words = _as_words(blob).to(torch.int64)
    weights = 2 * torch.arange(words.numel(), dtype=torch.int64, device=blob.device) + 1
    return (words * weights).sum()
