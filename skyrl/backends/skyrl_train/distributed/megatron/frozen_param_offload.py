"""Pinned-host bounce + POSIX_FADV_DONTNEED NVMe file-backed frozen-base offload.

During colocated LoRA RL rollouts, frozen base parameters (``requires_grad=False``
and not part of any LoRA adapter) are immutable across the entire run. Offloading
them into a SINGLE per-rank unlinked NVMe backing file via a reusable pinned-host
bounce buffer + ``fdatasync`` + ``POSIX_FADV_DONTNEED``:

1. Uses strictly **1 open file descriptor per rank** regardless of model layer/expert
   count (avoiding ``EMFILE`` even under ``ulimit -n = 1024`` on 1,500+ frozen params).
2. Frees GPU HBM for the colocated inference engine before rollout without
   consuming anonymous or pinned host RAM.
3. Evicts Linux page-cache pages immediately after write and after reload so
   colocated host memory stays bounded well below the cgroup/Ray kill line.
4. Writes each immutable frozen parameter to NVMe only once; subsequent
   offloads simply release GPU storage in O(1) time.
5. Leaves all LoRA adapter parameters and FP32 Adam optimizer states untouched.

Strictly model-agnostic and testable on both CPU and CUDA.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_MEMORY_FILESYSTEMS = frozenset({"tmpfs", "ramfs"})
_DEFAULT_BOUNCE_BYTES = 64 * 1024 * 1024  # 64 MiB reusable pinned host buffer
_OFFSET_ALIGNMENT = 4096  # 4 KiB page alignment for clean fadvise ranges


def _filesystem_type(path: str, mounts: str = "/proc/mounts") -> str:
    """Return filesystem type for ``path`` from ``/proc/mounts`` (empty if unavailable)."""
    if not os.path.exists(mounts):
        return ""
    resolved = os.path.realpath(path)
    best_mount, best_fstype = "", ""
    try:
        with open(mounts, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace("\\040", " ")
                if (resolved == mp or resolved.startswith(mp.rstrip("/") + "/")) and len(mp) > len(best_mount):
                    best_mount, best_fstype = mp, parts[2]
    except OSError:
        return ""
    return best_fstype


def validate_nvme_offload_dir(offload_dir: str, *, allow_memory_fs: bool = False) -> str:
    """Validate and create the node-local NVMe offload directory."""
    if not offload_dir or offload_dir == "0":
        raise ValueError("offload_dir must be a non-empty filesystem path")
    os.makedirs(offload_dir, exist_ok=True)
    if not allow_memory_fs:
        fstype = _filesystem_type(offload_dir)
        if fstype in _MEMORY_FILESYSTEMS:
            raise ValueError(
                f"Frozen-parameter NVMe offload directory {offload_dir!r} is on a memory-backed "
                f"filesystem ({fstype}); use node-local NVMe storage instead."
            )
    return offload_dir


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    """Best-effort ``POSIX_FADV_DONTNEED`` to drop page-cache residency."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fadvise(fd, offset, length, dontneed)
    except OSError as exc:
        logger.debug("posix_fadvise(POSIX_FADV_DONTNEED) failed on fd=%d: %s", fd, exc)


def _pwrite_all(fd: int, buf: memoryview, offset: int) -> None:
    """Write the entire buffer at ``offset`` handling partial writes."""
    written = 0
    total = len(buf)
    while written < total:
        n = os.pwrite(fd, buf[written:], offset + written)
        if n <= 0:
            raise OSError(f"os.pwrite returned {n} at offset {offset + written}")
        written += n


def _pread_all(fd: int, dst: memoryview, offset: int) -> None:
    """Read exactly ``len(dst)`` bytes from ``offset`` into ``dst``."""
    read_total = 0
    total = len(dst)
    while read_total < total:
        chunk = os.pread(fd, total - read_total, offset + read_total)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF reading frozen offload fd={fd} at offset {offset + read_total} "
                f"(expected {total} bytes)"
            )
        n = len(chunk)
        dst[read_total : read_total + n] = chunk
        read_total += n


def is_frozen_base_parameter(name: str, param: nn.Parameter) -> bool:
    """Return True if ``param`` is a frozen non-adapter base weight eligible for offload."""
    if param.requires_grad:
        return False
    lower = name.lower()
    if "adapter" in lower or ".lora_a" in lower or ".lora_b" in lower:
        return False
    return True


def _align_up(value: int, alignment: int = _OFFSET_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class _OffloadedEntry:
    name: str
    file_offset: int
    shape: Tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    device_type: str
    device_index: Optional[int]
    sha256: Optional[str] = None


@dataclass
class OffloadStats:
    num_params_offloaded: int
    num_params_written_to_nvme: int
    total_bytes_freed: int
    bytes_written_to_nvme: int
    duration_seconds: float

    @property
    def bandwidth_gb_s(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return (self.bytes_written_to_nvme / (1024.0**3)) / self.duration_seconds


@dataclass
class ReloadStats:
    num_params_reloaded: int
    total_bytes_reloaded: int
    duration_seconds: float

    @property
    def bandwidth_gb_s(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return (self.total_bytes_reloaded / (1024.0**3)) / self.duration_seconds


class FrozenParamNVMeOffloader:
    """Streams immutable frozen base parameters into one packed NVMe backing FD per rank.

    The single backing file is unlinked immediately after ``os.open`` (when
    ``unlink_backing_files`` is True), keeping the inode alive only through
    ``self._backing_fd`` so even SIGKILL cannot leak NVMe disk space and open FD
    count stays strictly bounded to 1 per rank.
    """

    def __init__(
        self,
        offload_dir: str,
        *,
        bounce_buffer_bytes: int = _DEFAULT_BOUNCE_BYTES,
        rank: Optional[int] = None,
        unlink_backing_files: bool = True,
        allow_memory_fs: bool = False,
        compute_sha256: bool = False,
    ) -> None:
        if bounce_buffer_bytes < 4096:
            raise ValueError(f"bounce_buffer_bytes must be >= 4096, got {bounce_buffer_bytes}")
        self.offload_dir = validate_nvme_offload_dir(offload_dir, allow_memory_fs=allow_memory_fs)
        self.bounce_buffer_bytes = int(bounce_buffer_bytes)
        if rank is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
            else:
                rank = 0
        self.rank = int(rank)
        self.unlink_backing_files = bool(unlink_backing_files)
        self.compute_sha256 = bool(compute_sha256)
        self._rank_dir = os.path.join(self.offload_dir, f"rank{self.rank}")
        os.makedirs(self._rank_dir, exist_ok=True)
        self._entries: Dict[int, _OffloadedEntry] = {}
        self._backing_fd: Optional[int] = None
        self._next_file_offset: int = 0
        self._bounce_u8: Optional[torch.Tensor] = None

    @property
    def open_fd_count(self) -> int:
        return 1 if self._backing_fd is not None else 0

    def _ensure_backing_fd(self) -> int:
        if self._backing_fd is None:
            path = os.path.join(self._rank_dir, f"frozen_base_slab-{os.getpid()}.bin")
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            if self.unlink_backing_files:
                try:
                    os.unlink(path)
                except OSError:
                    os.close(fd)
                    raise
            self._backing_fd = fd
            self._next_file_offset = 0
        return self._backing_fd

    def _get_bounce_buffer(self, needed_bytes: int, use_pinned: bool) -> torch.Tensor:
        size = min(self.bounce_buffer_bytes, max(1, needed_bytes))
        if self._bounce_u8 is None or self._bounce_u8.numel() < size:
            alloc_size = min(self.bounce_buffer_bytes, max(size, 1024 * 1024))
            buf = torch.empty((alloc_size,), dtype=torch.uint8, device="cpu")
            if use_pinned and torch.cuda.is_available():
                buf = buf.pin_memory()
            self._bounce_u8 = buf
        elif use_pinned and torch.cuda.is_available() and not self._bounce_u8.is_pinned():
            self._bounce_u8 = self._bounce_u8.pin_memory()
        return self._bounce_u8

    def _write_param_to_nvme(self, name: str, param: nn.Parameter) -> _OffloadedEntry:
        data = param.data.detach().contiguous()
        # reshape(-1) before view(uint8) handles 0-D scalar parameters safely.
        raw_u8 = data.reshape(-1).view(torch.uint8)
        nbytes = int(raw_u8.numel())
        is_cuda = data.is_cuda
        fd = self._ensure_backing_fd()
        file_offset = self._next_file_offset
        hasher = hashlib.sha256() if self.compute_sha256 else None

        if nbytes > 0:
            bounce = self._get_bounce_buffer(nbytes, use_pinned=is_cuda)
            chunk_cap = int(bounce.numel())
            rel_offset = 0
            while rel_offset < nbytes:
                chunk_len = min(chunk_cap, nbytes - rel_offset)
                host_slice = bounce[:chunk_len]
                host_slice.copy_(raw_u8[rel_offset : rel_offset + chunk_len], non_blocking=is_cuda)
                if is_cuda:
                    torch.cuda.current_stream().synchronize()
                mv = memoryview(host_slice.numpy())
                _pwrite_all(fd, mv, file_offset + rel_offset)
                if hasher is not None:
                    hasher.update(mv)
                rel_offset += chunk_len
            self._next_file_offset = _align_up(file_offset + nbytes)
            os.fdatasync(fd)
            _fadvise_dontneed(fd, file_offset, _align_up(nbytes))

        return _OffloadedEntry(
            name=name,
            file_offset=file_offset,
            shape=tuple(data.shape),
            dtype=data.dtype,
            nbytes=nbytes,
            device_type=data.device.type,
            device_index=data.device.index,
            sha256=hasher.hexdigest() if hasher is not None else None,
        )

    @torch.no_grad()
    def offload_models(self, models: Iterable[nn.Module], *, cuda_only: bool = True) -> OffloadStats:
        """Offload all frozen base parameters in ``models`` to NVMe and free device storage."""
        started = time.perf_counter()
        num_offloaded = 0
        num_written = 0
        bytes_freed = 0
        bytes_written = 0

        for model in models:
            for name, param in model.named_parameters():
                if not is_frozen_base_parameter(name, param):
                    continue
                if cuda_only and not param.is_cuda:
                    continue
                if param.data.untyped_storage().size() == 0:
                    continue
                pid = id(param)
                entry = self._entries.get(pid)
                if entry is None:
                    entry = self._write_param_to_nvme(name, param)
                    self._entries[pid] = entry
                    num_written += 1
                    bytes_written += entry.nbytes
                # Release device storage while keeping shape/dtype metadata in self._entries.
                param._offload_cuda_numel = param.data.numel()
                param.data = torch.empty(0, dtype=param.data.dtype, device=param.data.device)
                num_offloaded += 1
                bytes_freed += entry.nbytes

        if num_written > 0 and self._backing_fd is not None:
            os.fdatasync(self._backing_fd)
            _fadvise_dontneed(self._backing_fd, 0, self._next_file_offset)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - started
        stats = OffloadStats(
            num_params_offloaded=num_offloaded,
            num_params_written_to_nvme=num_written,
            total_bytes_freed=bytes_freed,
            bytes_written_to_nvme=bytes_written,
            duration_seconds=elapsed,
        )
        if num_offloaded > 0:
            logger.info(
                "Frozen NVMe offload (rank=%d, fds=%d): freed %d params (%.2f GiB), newly written %d (%.2f GiB) in %.2fs",
                self.rank,
                self.open_fd_count,
                num_offloaded,
                bytes_freed / (1024.0**3),
                num_written,
                bytes_written / (1024.0**3),
                elapsed,
            )
        return stats

    @torch.no_grad()
    def reload_models(
        self,
        models: Iterable[nn.Module],
        *,
        device: Optional[torch.device | int] = None,
        verify_sha256: bool = False,
    ) -> ReloadStats:
        """Reload all offloaded frozen base parameters from NVMe via pinned bounce buffer."""
        started = time.perf_counter()
        num_reloaded = 0
        bytes_reloaded = 0
        fd = self._backing_fd

        for model in models:
            for _, param in model.named_parameters():
                pid = id(param)
                entry = self._entries.get(pid)
                if entry is None:
                    continue
                if param.data.untyped_storage().size() != 0:
                    continue

                if device is not None:
                    target_device = torch.device(device)
                elif entry.device_type == "cuda":
                    idx = (
                        entry.device_index
                        if entry.device_index is not None
                        else torch.cuda.current_device()
                    )
                    target_device = torch.device("cuda", idx)
                else:
                    target_device = torch.device(entry.device_type)

                is_cuda = target_device.type == "cuda"
                restored = torch.empty(entry.shape, dtype=entry.dtype, device=target_device)
                raw_dst = restored.reshape(-1).view(torch.uint8)
                hasher = hashlib.sha256() if (verify_sha256 and entry.sha256 is not None) else None

                if entry.nbytes > 0:
                    assert fd is not None, "Backing NVMe FD unexpectedly closed before reload"
                    bounce = self._get_bounce_buffer(entry.nbytes, use_pinned=is_cuda)
                    chunk_cap = int(bounce.numel())
                    rel_offset = 0
                    while rel_offset < entry.nbytes:
                        chunk_len = min(chunk_cap, entry.nbytes - rel_offset)
                        host_slice = bounce[:chunk_len]
                        mv = memoryview(host_slice.numpy())
                        _pread_all(fd, mv, entry.file_offset + rel_offset)
                        if hasher is not None:
                            hasher.update(mv)
                        raw_dst[rel_offset : rel_offset + chunk_len].copy_(
                            host_slice, non_blocking=is_cuda
                        )
                        if is_cuda:
                            torch.cuda.current_stream().synchronize()
                        rel_offset += chunk_len
                    _fadvise_dontneed(fd, entry.file_offset, _align_up(entry.nbytes))

                if hasher is not None and hasher.hexdigest() != entry.sha256:
                    raise RuntimeError(
                        f"Frozen NVMe reload checksum mismatch for {entry.name}: "
                        f"expected {entry.sha256}, got {hasher.hexdigest()}"
                    )

                param.data = restored
                num_reloaded += 1
                bytes_reloaded += entry.nbytes

        if fd is not None and num_reloaded > 0:
            _fadvise_dontneed(fd, 0, self._next_file_offset)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - started
        stats = ReloadStats(
            num_params_reloaded=num_reloaded,
            total_bytes_reloaded=bytes_reloaded,
            duration_seconds=elapsed,
        )
        if num_reloaded > 0:
            logger.info(
                "Frozen NVMe reload (rank=%d): restored %d params (%.2f GiB) in %.2fs (%.2f GiB/s)",
                self.rank,
                num_reloaded,
                bytes_reloaded / (1024.0**3),
                elapsed,
                stats.bandwidth_gb_s,
            )
        return stats

    def tracked_bytes(self) -> int:
        return sum(e.nbytes for e in self._entries.values())

    def close(self) -> None:
        """Close the single per-rank NVMe backing FD and drop the pinned bounce buffer."""
        if self._backing_fd is not None:
            try:
                os.close(self._backing_fd)
            except OSError:
                pass
            self._backing_fd = None
        self._entries.clear()
        self._next_file_offset = 0
        self._bounce_u8 = None

    def __del__(self) -> None:
        self.close()
