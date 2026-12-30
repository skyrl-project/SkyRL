"""End-to-end check of each packed ``sharded_rdt`` pull (``SKYRL_RDT_CHECKSUM=1``).

The producer appends a trailer to every packed blob, so it lands in the same NIXL read as the weights::

    [ packed slices | pad to 16 B | checksum, sync_id, owner, share_group, seq, layout_hash ]   (6 x int64)

- ``checksum`` covers the slices and the padding (``kernels/blob_checksum.py``).
- The other fields are the blob's identity. The consumer knows all of them without reading the blob: ``sync_id``
  comes with ``update_weights`` and the rest from its static plan. Without them a read that delivers nothing would
  pass, because the previous blob still matches its own checksum.

This covers the producer -> vLLM worker hop only. Weights already wrong when the producer packs them get a valid
trailer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import torch

TRAILER_FIELDS = ("checksum", "sync_id", "owner", "share_group", "seq", "layout_hash")
_TRAILER_BYTES = 8 * len(TRAILER_FIELDS)


def _trailer_offset(payload_bytes: int) -> int:
    return (payload_bytes + 15) & ~15


def wire_bytes(payload_bytes: int) -> int:
    """Size of a blob with ``payload_bytes`` of packed slices, padding and trailer included."""
    return _trailer_offset(payload_bytes) + _TRAILER_BYTES


def layout_hash(layout: Iterable[tuple[int, torch.dtype, Sequence[int]]]) -> int:
    """Hash of a packed layout, one ``(byte offset, dtype, shape)`` per slice, as a signed 64-bit int."""
    text = ";".join(f"{off}:{dtype}:{tuple(shape)}" for off, dtype, shape in layout)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little", signed=True)


def first_sync_id(server_names: Sequence[str]) -> int:
    """Where a fleet's sync ids start. The names carry a random part per launch and every rank holds the same list,
    so all ranks agree, and a blob left in GPU memory by an earlier launch does not match."""
    return int.from_bytes(hashlib.sha256("\n".join(server_names).encode()).digest()[:6], "little")


def _checksum(blob: torch.Tensor, payload_bytes: int) -> torch.Tensor:
    # Imported here: the kernel needs triton, and the check is off by default.
    from skyrl.backends.skyrl_train.kernels.blob_checksum import blob_checksum

    return blob_checksum(blob[: _trailer_offset(payload_bytes)])


def _trailer(blob: torch.Tensor, payload_bytes: int) -> torch.Tensor:
    return blob[_trailer_offset(payload_bytes) : wire_bytes(payload_bytes)].view(torch.int64)


def write_trailer(blob: torch.Tensor, payload_bytes: int, identity: Sequence[int]) -> None:
    """Fill in ``blob``'s trailer. ``identity`` is ``TRAILER_FIELDS`` without the checksum."""
    trailer = _trailer(blob, payload_bytes)
    trailer[1:].copy_(torch.tensor(identity, dtype=torch.int64, device=blob.device))
    trailer[0].copy_(_checksum(blob, payload_bytes))


def compare_trailer(blob: torch.Tensor, payload_bytes: int, identity: Sequence[int]) -> torch.Tensor:
    """Return ``[expected, received]`` trailers, shape ``[2, 6]``, on ``blob``'s device.

    Queues GPU work on the current stream and does not wait for it. The result does not alias ``blob``.
    """
    expected = torch.cat(
        [
            _checksum(blob, payload_bytes).reshape(1),
            torch.tensor(identity, dtype=torch.int64, device=blob.device),
        ]
    )
    return torch.stack([expected, _trailer(blob, payload_bytes)])


def describe_mismatch(expected: Sequence[int], received: Sequence[int]) -> str | None:
    """One line naming the fields that differ, or None when the trailers match."""
    bad = [f"{f}: expected {e}, got {r}" for f, e, r in zip(TRAILER_FIELDS, expected, received) if e != r]
    return ", ".join(bad) or None
