"""Persistent JSONL host/cgroup/CUDA/NVMe memory telemetry and save-step OOM guard.

Records continuous per-phase snapshots (e.g., ``rollout_start``, ``rollout_peak``,
``post_sleep_l1``, ``post_offload_restore``, ``train_fwd_bwd_peak``,
``ckpt_save_peak``, ``post_wake_and_sync``) to a node-local JSONL file with
``flush`` + ``fdatasync`` so diagnostics survive sudden OOM kills or node faults.

Strictly model-agnostic and CPU unit-testable.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional

import torch

logger = logging.getLogger(__name__)


def read_proc_meminfo(path: str = "/proc/meminfo") -> Dict[str, int]:
    """Parse ``MemTotal``, ``MemAvailable``, and ``Cached`` in bytes from ``/proc/meminfo``."""
    out: Dict[str, int] = {}
    if not os.path.exists(path):
        return out
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                key = parts[0].rstrip(":")
                if key in ("MemTotal", "MemAvailable", "Cached", "MemFree"):
                    val = int(parts[1])
                    unit = parts[2].lower() if len(parts) >= 3 else "kb"
                    out[key] = val * 1024 if unit == "kb" else val
    except OSError:
        return {}
    return out


def _read_int_file(path: str) -> Optional[int]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw or raw == "max":
            return None
        return int(raw)
    except (OSError, ValueError):
        return None


def read_cgroup_memory(cgroup_root: str = "/sys/fs/cgroup") -> Dict[str, Optional[int]]:
    """Read cgroup v2 (or v1 fallback) ``memory.current``, ``memory.peak``, and ``memory.max``."""
    current = _read_int_file(os.path.join(cgroup_root, "memory.current"))
    peak = _read_int_file(os.path.join(cgroup_root, "memory.peak"))
    limit = _read_int_file(os.path.join(cgroup_root, "memory.max"))

    # cgroup v1 fallback
    if current is None:
        current = _read_int_file(os.path.join(cgroup_root, "memory", "memory.usage_in_bytes"))
    if peak is None:
        peak = _read_int_file(os.path.join(cgroup_root, "memory", "memory.max_usage_in_bytes"))
    if limit is None:
        limit = _read_int_file(os.path.join(cgroup_root, "memory", "memory.limit_in_bytes"))
        if limit is not None and limit >= (1 << 60):
            limit = None

    return {
        "cgroup_memory_current_bytes": current,
        "cgroup_memory_peak_bytes": peak,
        "cgroup_memory_max_bytes": limit,
    }


def read_nvme_usage(nvme_path: Optional[str]) -> Dict[str, Optional[int]]:
    """Return total/used/free bytes for ``nvme_path`` (None values if unavailable)."""
    if not nvme_path:
        return {
            "nvme_total_bytes": None,
            "nvme_used_bytes": None,
            "nvme_free_bytes": None,
        }
    probe = nvme_path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    if not probe or not os.path.exists(probe):
        return {
            "nvme_total_bytes": None,
            "nvme_used_bytes": None,
            "nvme_free_bytes": None,
        }
    try:
        usage = shutil.disk_usage(probe)
        return {
            "nvme_total_bytes": int(usage.total),
            "nvme_used_bytes": int(usage.used),
            "nvme_free_bytes": int(usage.free),
        }
    except OSError:
        return {
            "nvme_total_bytes": None,
            "nvme_used_bytes": None,
            "nvme_free_bytes": None,
        }


def read_cuda_memory(device: Optional[int | torch.device] = None) -> Dict[str, int]:
    """Read current and peak PyTorch CUDA memory stats (zeros on CPU-only hosts)."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return {
            "cuda_memory_allocated_bytes": 0,
            "cuda_max_memory_allocated_bytes": 0,
            "cuda_memory_reserved_bytes": 0,
            "cuda_max_memory_reserved_bytes": 0,
        }
    return {
        "cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "cuda_max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


@dataclass
class MemorySnapshot:
    timestamp: float
    step: int
    phase: str
    hostname: str
    rank: int
    mem_total_bytes: Optional[int]
    mem_available_bytes: Optional[int]
    mem_cached_bytes: Optional[int]
    cgroup_memory_current_bytes: Optional[int]
    cgroup_memory_peak_bytes: Optional[int]
    cgroup_memory_max_bytes: Optional[int]
    cuda_memory_allocated_bytes: int
    cuda_max_memory_allocated_bytes: int
    cuda_memory_reserved_bytes: int
    cuda_max_memory_reserved_bytes: int
    nvme_path: Optional[str]
    nvme_total_bytes: Optional[int]
    nvme_used_bytes: Optional[int]
    nvme_free_bytes: Optional[int]
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SaveHeadroomDecision:
    safe_to_save: bool
    projected_host_bytes: int
    kill_line_bytes: int
    safe_ceiling_bytes: int
    reason: Optional[str] = None


def check_dynamic_save_headroom(
    *,
    non_save_host_peak_bytes: int,
    measured_save_delta_bytes: int,
    host_memory_limit_bytes: int,
    ray_kill_threshold: float = 0.95,
    safety_margin_bytes: int = 64 * 1024**3,
) -> SaveHeadroomDecision:
    """Evaluate dynamic next-save OOM guard before entering a checkpoint save step."""
    kill_line = int(host_memory_limit_bytes * ray_kill_threshold)
    safe_ceiling = max(0, kill_line - int(safety_margin_bytes))
    projected = int(non_save_host_peak_bytes) + max(0, int(measured_save_delta_bytes))
    if projected > safe_ceiling:
        reason = (
            f"Projected save-step host memory {projected / (1024**3):.2f} GiB exceeds "
            f"safe ceiling {safe_ceiling / (1024**3):.2f} GiB "
            f"(kill_line={kill_line / (1024**3):.2f} GiB, margin={safety_margin_bytes / (1024**3):.1f} GiB)"
        )
        return SaveHeadroomDecision(
            safe_to_save=False,
            projected_host_bytes=projected,
            kill_line_bytes=kill_line,
            safe_ceiling_bytes=safe_ceiling,
            reason=reason,
        )
    return SaveHeadroomDecision(
        safe_to_save=True,
        projected_host_bytes=projected,
        kill_line_bytes=kill_line,
        safe_ceiling_bytes=safe_ceiling,
    )


class MemoryTelemetryLogger:
    """Appends durable JSONL memory telemetry events across every RL training phase."""

    def __init__(
        self,
        jsonl_path: str,
        *,
        nvme_path: Optional[str] = None,
        rank: int = 0,
        hostname: Optional[str] = None,
        proc_meminfo_path: str = "/proc/meminfo",
        cgroup_root: str = "/sys/fs/cgroup",
    ) -> None:
        self.jsonl_path = jsonl_path
        self.nvme_path = nvme_path
        self.rank = int(rank)
        self.hostname = hostname or socket.gethostname()
        self._proc_meminfo_path = proc_meminfo_path
        self._cgroup_root = cgroup_root
        parent = os.path.dirname(os.path.abspath(jsonl_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    def collect(
        self,
        *,
        step: int,
        phase: str,
        device: Optional[int | torch.device] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> MemorySnapshot:
        meminfo = read_proc_meminfo(self._proc_meminfo_path)
        cgroup = read_cgroup_memory(self._cgroup_root)
        cuda = read_cuda_memory(device=device)
        nvme = read_nvme_usage(self.nvme_path)
        return MemorySnapshot(
            timestamp=time.time(),
            step=int(step),
            phase=str(phase),
            hostname=self.hostname,
            rank=self.rank,
            mem_total_bytes=meminfo.get("MemTotal"),
            mem_available_bytes=meminfo.get("MemAvailable"),
            mem_cached_bytes=meminfo.get("Cached"),
            cgroup_memory_current_bytes=cgroup["cgroup_memory_current_bytes"],
            cgroup_memory_peak_bytes=cgroup["cgroup_memory_peak_bytes"],
            cgroup_memory_max_bytes=cgroup["cgroup_memory_max_bytes"],
            cuda_memory_allocated_bytes=cuda["cuda_memory_allocated_bytes"],
            cuda_max_memory_allocated_bytes=cuda["cuda_max_memory_allocated_bytes"],
            cuda_memory_reserved_bytes=cuda["cuda_memory_reserved_bytes"],
            cuda_max_memory_reserved_bytes=cuda["cuda_max_memory_reserved_bytes"],
            nvme_path=self.nvme_path,
            nvme_total_bytes=nvme["nvme_total_bytes"],
            nvme_used_bytes=nvme["nvme_used_bytes"],
            nvme_free_bytes=nvme["nvme_free_bytes"],
            extra=dict(extra) if extra else {},
        )

    def record(
        self,
        *,
        step: int,
        phase: str,
        device: Optional[int | torch.device] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> MemorySnapshot:
        """Collect and durably append one JSONL telemetry event."""
        snap = self.collect(step=step, phase=phase, device=device, extra=extra)
        line = json.dumps(asdict(snap), sort_keys=True) + "\n"
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            try:
                os.fdatasync(f.fileno())
            except OSError:
                pass
        return snap
