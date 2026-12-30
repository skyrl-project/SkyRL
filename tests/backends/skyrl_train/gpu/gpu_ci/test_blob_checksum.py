"""GPU parity test: the Triton blob checksum equals the PyTorch reference exactly.

uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/test_blob_checksum.py
"""

import pytest
import torch

pytest.importorskip("triton")

from skyrl.backends.skyrl_train.kernels.blob_checksum import (  # noqa: E402
    _BLOCK_WORDS,
    blob_checksum,
    blob_checksum_reference,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.mark.parametrize(
    "num_words", [1, 3, _BLOCK_WORDS - 1, _BLOCK_WORDS, _BLOCK_WORDS + 1, 5 * _BLOCK_WORDS + 12345]
)
def test_matches_reference(num_words):
    blob = torch.randint(0, 256, (4 * num_words,), dtype=torch.uint8, device="cuda")
    assert blob_checksum(blob).item() == blob_checksum_reference(blob).item()


def test_ignores_bytes_past_the_blob():
    """The serve buffer is larger than the blob; its tail must not be read."""
    buffer = torch.randint(0, 256, (4 * _BLOCK_WORDS,), dtype=torch.uint8, device="cuda")
    blob = buffer[: 4 * 1000]
    before = blob_checksum(blob).item()
    buffer[4 * 1000 :] = 7
    assert blob_checksum(blob).item() == before == blob_checksum_reference(blob).item()


def test_detects_one_flipped_bit():
    blob = torch.randint(0, 256, (12 * _BLOCK_WORDS,), dtype=torch.uint8, device="cuda")
    before = blob_checksum(blob).item()
    blob[7 * _BLOCK_WORDS + 3] ^= 1
    assert blob_checksum(blob).item() != before
