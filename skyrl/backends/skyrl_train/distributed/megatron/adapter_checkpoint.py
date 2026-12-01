"""Adapter-only distributed checkpoint filtering and per-rank 4-stream RNG helpers.

Ensures LoRA distributed checkpoints stay compact (``< 2 GiB/node``) by filtering
frozen base model weights out of Megatron ``sharded_state_dict`` while retaining:
- All trainable LoRA adapter parameters,
- FP32 Adam optimizer states (``exp_avg``, ``exp_avg_sq``, main params),
- LR scheduler & dataloader state, and
- All 4 RNG streams per rank (CPU Torch, CUDA Torch, Python ``random``, NumPy,
  plus optional Megatron CUDA RNG tracker states).

Import-safe without megatron-core so all filtering and validation logic is
directly unit-testable on CPU.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import torch

PER_RANK_RNG_PREFIX = "rng_state_rank"
ADAPTER_SHARD_PREFIX = "adapter_tp"


def is_adapter_parameter_key(key: str) -> bool:
    """Return True if a state-dict key belongs to a LoRA adapter parameter."""
    lower = key.lower()
    return (
        ".adapter." in lower
        or lower.startswith("adapter.")
        or ".lora_a" in lower
        or ".lora_b" in lower
    )


def filter_adapter_only_sharded_state_dict(
    sharded_state_dict: Mapping[str, Any],
) -> Dict[str, Any]:
    """Recursively keep only LoRA adapter entries in a Megatron sharded state dict.

    Frozen base weights are dropped so distributed checkpoint metadata and writes
    stay compact (< 2 GiB/node) while preserving adapter keys and any nested
    dictionary structure.
    """
    filtered: Dict[str, Any] = {}
    for key, value in sharded_state_dict.items():
        if is_adapter_parameter_key(key):
            filtered[key] = value
        elif isinstance(value, Mapping):
            sub = filter_adapter_only_sharded_state_dict(value)
            if sub:
                filtered[key] = sub
    return filtered


def collect_per_rank_rng_state(*, include_megatron_cuda_rng: bool = True) -> Dict[str, Any]:
    """Capture all 4 RNG streams (CPU, CUDA, Python, NumPy) for the current rank."""
    state: Dict[str, Any] = {
        "cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
        "cuda": None,
    }
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        state["cuda"] = torch.cuda.get_rng_state()
    if include_megatron_cuda_rng:
        try:
            from megatron.core import tensor_parallel

            tracker = tensor_parallel.get_cuda_rng_tracker()
            if tracker is not None:
                state["megatron_cuda_rng_tracker"] = tracker.get_states()
        except Exception:  # noqa: BLE001
            pass
    return state


def restore_per_rank_rng_state(rng_state: Mapping[str, Any]) -> None:
    """Restore all 4 RNG streams (CPU, CUDA, Python, NumPy) for the current rank."""
    cpu_state = rng_state["cpu"]
    if isinstance(cpu_state, torch.Tensor):
        cpu_state = cpu_state.to(device="cpu", dtype=torch.uint8)
    torch.set_rng_state(cpu_state)
    np.random.set_state(rng_state["numpy"])
    random.setstate(rng_state["random"])

    cuda_state = rng_state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        if isinstance(cuda_state, torch.Tensor):
            cuda_state = cuda_state.to(device="cpu", dtype=torch.uint8)
        torch.cuda.set_rng_state(cuda_state)

    tracker_states = rng_state.get("megatron_cuda_rng_tracker")
    if tracker_states is not None:
        try:
            from megatron.core import tensor_parallel

            tracker = tensor_parallel.get_cuda_rng_tracker()
            if tracker is not None:
                tracker.set_states(tracker_states)
        except Exception:  # noqa: BLE001
            pass


def per_rank_rng_path(ckpt_dir: str, rank: int) -> str:
    return os.path.join(ckpt_dir, f"{PER_RANK_RNG_PREFIX}{int(rank)}.pt")


def save_per_rank_rng_state(
    ckpt_dir: str,
    rank: int,
    rng_state: Optional[Mapping[str, Any]] = None,
) -> str:
    """Persist per-rank 4-stream RNG state atomically inside ``ckpt_dir``."""
    os.makedirs(ckpt_dir, exist_ok=True)
    payload = dict(rng_state) if rng_state is not None else collect_per_rank_rng_state()
    path = per_rank_rng_path(ckpt_dir, rank)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    return path


def load_per_rank_rng_state(ckpt_dir: str, rank: int) -> Dict[str, Any]:
    """Load per-rank 4-stream RNG state from ``ckpt_dir``."""
    path = per_rank_rng_path(ckpt_dir, rank)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing per-rank RNG state file: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def directory_total_bytes(root_dir: str) -> int:
    """Compute total byte size of all regular files under ``root_dir``."""
    total = 0
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                total += os.path.getsize(fpath)
            except OSError:
                pass
    return total


@dataclass
class AdapterCheckpointValidation:
    ckpt_dir: str
    total_bytes: int
    bytes_per_node: float
    adapter_shard_count: int
    rng_shard_count: int
    has_dataloader_state: bool
    ok: bool
    errors: List[str] = field(default_factory=list)


def validate_adapter_checkpoint(
    ckpt_dir: str,
    *,
    expected_world_size: int,
    num_nodes: int = 1,
    max_bytes_per_node: int = 2 * 1024**3,
    require_dataloader_state: bool = False,
    dataloader_filename: str = "data.pt",
) -> AdapterCheckpointValidation:
    """Validate an adapter-only checkpoint directory against size & completeness budgets."""
    errors: List[str] = []
    if not os.path.isdir(ckpt_dir):
        return AdapterCheckpointValidation(
            ckpt_dir=ckpt_dir,
            total_bytes=0,
            bytes_per_node=0.0,
            adapter_shard_count=0,
            rng_shard_count=0,
            has_dataloader_state=False,
            ok=False,
            errors=[f"Checkpoint directory does not exist: {ckpt_dir}"],
        )

    entries = os.listdir(ckpt_dir)
    adapter_shards = [e for e in entries if e.startswith(ADAPTER_SHARD_PREFIX) and e.endswith(".pt")]
    rng_shards = [e for e in entries if e.startswith(PER_RANK_RNG_PREFIX) and e.endswith(".pt")]

    if len(adapter_shards) < expected_world_size:
        errors.append(
            f"Expected at least {expected_world_size} adapter shards, found {len(adapter_shards)}"
        )
    if len(rng_shards) < expected_world_size:
        errors.append(
            f"Expected at least {expected_world_size} per-rank RNG shards, found {len(rng_shards)}"
        )

    has_dataloader = os.path.exists(os.path.join(ckpt_dir, dataloader_filename)) or os.path.exists(
        os.path.join(os.path.dirname(ckpt_dir.rstrip(os.sep)), dataloader_filename)
    )
    if require_dataloader_state and not has_dataloader:
        errors.append(f"Missing dataloader state file ({dataloader_filename})")

    total_bytes = directory_total_bytes(ckpt_dir)
    bytes_per_node = total_bytes / max(1, int(num_nodes))
    if max_bytes_per_node > 0 and bytes_per_node > max_bytes_per_node:
        errors.append(
            f"Adapter-only checkpoint exceeds per-node budget: "
            f"{bytes_per_node / (1024**3):.2f} GiB/node > {max_bytes_per_node / (1024**3):.2f} GiB/node"
        )

    return AdapterCheckpointValidation(
        ckpt_dir=ckpt_dir,
        total_bytes=total_bytes,
        bytes_per_node=bytes_per_node,
        adapter_shard_count=len(adapter_shards),
        rng_shard_count=len(rng_shards),
        has_dataloader_state=has_dataloader,
        ok=len(errors) == 0,
        errors=errors,
    )
