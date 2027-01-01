"""CPU tests of the blob checksum's definition, on the PyTorch reference.

The Triton kernel is compared with this reference in ``gpu/gpu_ci/test_blob_checksum.py``.
"""

import pytest
import torch

pytest.importorskip("triton")

from skyrl.backends.skyrl_train.kernels.blob_checksum import (  # noqa: E402
    blob_checksum,
    blob_checksum_reference,
)


def _blob(num_bytes: int) -> torch.Tensor:
    return torch.randint(0, 256, (num_bytes,), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))


def test_matches_exact_integer_arithmetic():
    blob = _blob(4096)
    exact = sum((2 * i + 1) * w for i, w in enumerate(blob.view(torch.int32).tolist())) % 2**64
    assert blob_checksum_reference(blob).item() % 2**64 == exact


def test_wraps_mod_2_64():
    # All words at int32 min: the exact sum is -2**31 * n**2, which leaves the int64 range at n = 2**17.
    n = 1 << 17
    blob = torch.full((n,), -(2**31), dtype=torch.int32).view(torch.uint8)
    assert blob_checksum_reference(blob).item() % 2**64 == (-(2**31) * n * n) % 2**64


def test_detects_any_flipped_bit():
    blob = _blob(64)
    want = blob_checksum_reference(blob).item()
    for byte in range(blob.numel()):
        for bit in range(8):
            bad = blob.clone()
            bad[byte] ^= 1 << bit
            assert blob_checksum_reference(bad).item() != want


def test_detects_swapped_words():
    words = torch.arange(16, dtype=torch.int32)
    swapped = words.clone()
    swapped[[3, 11]] = swapped[[11, 3]]
    assert blob_checksum_reference(words.view(torch.uint8)) != blob_checksum_reference(swapped.view(torch.uint8))


@pytest.mark.parametrize("bad", [torch.zeros(6, dtype=torch.uint8), torch.zeros(0, dtype=torch.uint8), torch.zeros(4)])
def test_rejects_bad_blobs(bad):
    with pytest.raises(ValueError):
        blob_checksum_reference(bad)


def test_cpu_blobs_take_the_reference():
    assert blob_checksum(_blob(64)) == blob_checksum_reference(_blob(64))
