"""Chunked shared-filesystem mirror helper with fdatasync, DONTNEED, and node staggering.

Designed for large parallel filesystems where large single-call
writes or concurrent multi-node bursts can trigger hybrid direct-IO faults or
page-cache pressure:

- Enforces ``write_chunk_bytes <= 1 MiB`` and ``read_chunk_bytes <= 4 MiB``.
- Uses ``bytearray`` buffers with automatic ``EFAULT`` retry on a fresh buffer.
- Calls ``os.fdatasync`` and ``os.posix_fadvise(POSIX_FADV_DONTNEED)`` on both
  source and destination file descriptors.
- Verifies SHA256 digest by re-reading the destination in ``<= 4 MiB`` chunks.
- Coordinates staggered one-node-at-a-time mirroring via a filesystem lock file
  and a transition guard that forbids mirroring during sleep/wake/weight-sync.

Strictly model-agnostic and CPU unit-testable.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

MAX_SAFE_WRITE_CHUNK_BYTES = 1024 * 1024      # 1 MiB hard ceiling
MAX_SAFE_READ_CHUNK_BYTES = 4 * 1024 * 1024   # 4 MiB hard ceiling


@dataclass
class ChunkedMirrorConfig:
    """Configuration for chunked, staggered shared-filesystem mirroring."""

    write_chunk_bytes: int = MAX_SAFE_WRITE_CHUNK_BYTES
    read_chunk_bytes: int = MAX_SAFE_READ_CHUNK_BYTES
    max_efault_retries: int = 4
    verify_sha256: bool = True
    stagger_one_node_at_a_time: bool = True
    lock_poll_interval_seconds: float = 0.25

    def __post_init__(self) -> None:
        if not (4096 <= self.write_chunk_bytes <= MAX_SAFE_WRITE_CHUNK_BYTES):
            raise ValueError(
                f"write_chunk_bytes must be in [4096, {MAX_SAFE_WRITE_CHUNK_BYTES}], "
                f"got {self.write_chunk_bytes}"
            )
        if not (4096 <= self.read_chunk_bytes <= MAX_SAFE_READ_CHUNK_BYTES):
            raise ValueError(
                f"read_chunk_bytes must be in [4096, {MAX_SAFE_READ_CHUNK_BYTES}], "
                f"got {self.read_chunk_bytes}"
            )
        if self.max_efault_retries < 1:
            raise ValueError(f"max_efault_retries must be >= 1, got {self.max_efault_retries}")


@dataclass
class MirrorFileResult:
    src_path: str
    dst_path: str
    bytes_copied: int
    sha256: str
    duration_seconds: float
    efault_retries: int = 0


@dataclass
class MirrorDirectoryResult:
    src_dir: str
    dst_dir: str
    files_copied: int
    total_bytes: int
    duration_seconds: float
    file_results: List[MirrorFileResult] = field(default_factory=list)


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fadvise(fd, offset, length, dontneed)
    except OSError:
        pass


def _write_chunk_with_efault_retry(
    fd: int,
    chunk: bytes | bytearray | memoryview,
    *,
    max_retries: int,
) -> int:
    """Write ``chunk`` completely to ``fd``, retrying with a fresh bytearray on EFAULT."""
    retries = 0
    buf = bytearray(chunk)
    view = memoryview(buf)
    written = 0
    total = len(view)
    while written < total:
        try:
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"os.write returned {n}")
            written += n
        except OSError as exc:
            if exc.errno == errno.EFAULT and retries < max_retries:
                retries += 1
                # Allocate a fresh userspace bytearray to clear stale page mapping.
                buf = bytearray(view[written:])
                view = memoryview(buf)
                total = len(view)
                written = 0
                continue
            raise
    return retries


def sha256_file_chunked(
    path: str,
    *,
    read_chunk_bytes: int = MAX_SAFE_READ_CHUNK_BYTES,
) -> str:
    """Compute SHA256 of ``path`` using ``<= 4 MiB`` reads and ``POSIX_FADV_DONTNEED``."""
    if not (4096 <= read_chunk_bytes <= MAX_SAFE_READ_CHUNK_BYTES):
        raise ValueError(
            f"read_chunk_bytes must be in [4096, {MAX_SAFE_READ_CHUNK_BYTES}], got {read_chunk_bytes}"
        )
    hasher = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        offset = 0
        while True:
            data = os.read(fd, read_chunk_bytes)
            if not data:
                break
            hasher.update(data)
            _fadvise_dontneed(fd, offset, len(data))
            offset += len(data)
        _fadvise_dontneed(fd, 0, 0)
    finally:
        os.close(fd)
    return hasher.hexdigest()


def copy_file_chunked_safe(
    src_path: str,
    dst_path: str,
    *,
    config: Optional[ChunkedMirrorConfig] = None,
) -> MirrorFileResult:
    """Copy one file using ``<= 4 MiB`` reads, ``<= 1 MiB`` writes, ``fdatasync``, and ``DONTNEED``."""
    cfg = config or ChunkedMirrorConfig()
    started = time.perf_counter()

    dst_parent = os.path.dirname(os.path.abspath(dst_path))
    if dst_parent:
        os.makedirs(dst_parent, exist_ok=True)

    tmp_dst = f"{dst_path}.mirror_tmp.{os.getpid()}"
    src_hasher = hashlib.sha256()
    total_bytes = 0
    total_efault_retries = 0

    src_fd = os.open(src_path, os.O_RDONLY)
    dst_fd = os.open(tmp_dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        read_offset = 0
        write_offset = 0
        while True:
            read_block = os.read(src_fd, cfg.read_chunk_bytes)
            if not read_block:
                break
            src_hasher.update(read_block)
            _fadvise_dontneed(src_fd, read_offset, len(read_block))
            read_offset += len(read_block)

            block_view = memoryview(read_block)
            pos = 0
            while pos < len(block_view):
                sub = block_view[pos : pos + cfg.write_chunk_bytes]
                total_efault_retries += _write_chunk_with_efault_retry(
                    dst_fd, sub, max_retries=cfg.max_efault_retries
                )
                sub_len = len(sub)
                pos += sub_len
                total_bytes += sub_len
                os.fdatasync(dst_fd)
                _fadvise_dontneed(dst_fd, write_offset, sub_len)
                write_offset += sub_len

        os.fdatasync(dst_fd)
        _fadvise_dontneed(dst_fd, 0, 0)
        _fadvise_dontneed(src_fd, 0, 0)
    except Exception:
        os.close(dst_fd)
        os.close(src_fd)
        try:
            os.unlink(tmp_dst)
        except OSError:
            pass
        raise
    else:
        os.close(dst_fd)
        os.close(src_fd)

    os.replace(tmp_dst, dst_path)
    src_digest = src_hasher.hexdigest()

    if cfg.verify_sha256:
        dst_digest = sha256_file_chunked(dst_path, read_chunk_bytes=cfg.read_chunk_bytes)
        if dst_digest != src_digest:
            raise IOError(
                f"Mirrored file SHA256 mismatch for {dst_path}: "
                f"src={src_digest}, dst={dst_digest}"
            )

    return MirrorFileResult(
        src_path=src_path,
        dst_path=dst_path,
        bytes_copied=total_bytes,
        sha256=src_digest,
        duration_seconds=time.perf_counter() - started,
        efault_retries=total_efault_retries,
    )


class StaggeredDirectoryMirror:
    """Staggered one-node-at-a-time directory mirror with transition-phase protection.

    Use :meth:`transition_guard` around sleep, wake, and weight-sync transitions so
    background or queued mirroring never overlaps with GPU/host memory transitions.
    """

    def __init__(
        self,
        *,
        lock_file_path: Optional[str] = None,
        config: Optional[ChunkedMirrorConfig] = None,
    ) -> None:
        self.lock_file_path = lock_file_path
        self.config = config or ChunkedMirrorConfig()
        self._in_transition = threading.Event()
        self._transition_lock = threading.Lock()
        self._active_transitions = 0

    @contextmanager
    def transition_guard(self, phase: str = "transition") -> Iterator[None]:
        """Mark a sleep/wake/sync transition during which mirroring is forbidden."""
        with self._transition_lock:
            self._active_transitions += 1
            self._in_transition.set()
        logger.debug("Entered mirror transition guard: %s", phase)
        try:
            yield
        finally:
            with self._transition_lock:
                self._active_transitions -= 1
                if self._active_transitions == 0:
                    self._in_transition.clear()
            logger.debug("Exited mirror transition guard: %s", phase)

    @property
    def in_transition(self) -> bool:
        return self._in_transition.is_set()

    def _acquire_node_lock(self, lock_path: str) -> int:
        parent = os.path.dirname(os.path.abspath(lock_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                time.sleep(self.config.lock_poll_interval_seconds)

    def mirror_directory(
        self,
        src_dir: str,
        dst_dir: str,
        *,
        allow_during_transition: bool = False,
        relative_paths: Optional[List[str]] = None,
    ) -> MirrorDirectoryResult:
        """Mirror ``src_dir`` into ``dst_dir`` one node at a time in safe chunks."""
        if self.in_transition and not allow_during_transition:
            raise RuntimeError(
                "Refusing to run shared-filesystem mirror during an active sleep/wake/sync transition"
            )

        started = time.perf_counter()
        os.makedirs(dst_dir, exist_ok=True)

        if relative_paths is None:
            rel_files: List[str] = []
            for dirpath, _, filenames in os.walk(src_dir):
                for fname in sorted(filenames):
                    full = os.path.join(dirpath, fname)
                    rel_files.append(os.path.relpath(full, src_dir))
            rel_files.sort()
        else:
            rel_files = list(relative_paths)

        lock_fd: Optional[int] = None
        if self.config.stagger_one_node_at_a_time:
            lock_path = self.lock_file_path or os.path.join(dst_dir, ".mirror_node.lock")
            lock_fd = self._acquire_node_lock(lock_path)

        file_results: List[MirrorFileResult] = []
        total_bytes = 0
        try:
            for rel in rel_files:
                if self.in_transition and not allow_during_transition:
                    raise RuntimeError(
                        f"Mirror aborted before {rel!r}: sleep/wake/sync transition started"
                    )
                src_file = os.path.join(src_dir, rel)
                dst_file = os.path.join(dst_dir, rel)
                res = copy_file_chunked_safe(src_file, dst_file, config=self.config)
                file_results.append(res)
                total_bytes += res.bytes_copied
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

        return MirrorDirectoryResult(
            src_dir=src_dir,
            dst_dir=dst_dir,
            files_copied=len(file_results),
            total_bytes=total_bytes,
            duration_seconds=time.perf_counter() - started,
            file_results=file_results,
        )
