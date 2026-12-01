"""Unified HTTP + WeightTransferEngine LoRA weight transfer client.

Supports:
1. WeightTransferEngine push (`NCCL` / `IPC` into worker ``LoRAWeightSink``):
   ``/init_weight_transfer_engine`` -> ``/start_weight_update`` (with ``lora_adapter``
   spec including ``lora_int_id``, ``lora_name``, ``peft_config``, ``is_3d_lora_weight``)
   -> ``/update_weights`` -> ``/finish_weight_update`` across all DP worker servers.
2. In-memory HTTP safetensors fallback (``safetensors_b64`` payload over ``/update_weights``).
3. Post-sync ``/weight_checker`` verification (``compute_lora_checksums(lora_int_id)``)
   across every DP worker server.

This module is strictly model-agnostic and CPU unit-testable without vLLM or CUDA.
"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch
from safetensors.torch import save as safetensors_save

from skyrl.backends.skyrl_train.weight_sync.control_plane import SkyrlWeightSyncClient

logger = logging.getLogger(__name__)


class LoRASyncIntegrityError(RuntimeError):
    """Raised when post-sync LoRA verification fails on any inference worker.

    Callers should treat this as a fatal sync integrity failure and stop
    immediately WITHOUT saving a checkpoint so clean prior checkpoints are
    never overwritten.
    """


@dataclass
class HttpLoRASyncConfig:
    """Configuration for unified HTTP + WeightTransferEngine LoRA weight sync."""

    lora_name: str = "skyrl_rl_lora"
    lora_int_id: int = 1
    rank: int = 32
    alpha: float = 64.0
    is_3d_lora_weight: bool = True
    enable_moe_shared_loras: bool = True
    base_model_name: Optional[str] = None
    reset_prefix_cache: bool = True
    verify_checksums: bool = True
    transport: str = "weight_transfer_engine"  # "weight_transfer_engine" | "http_safetensors"

    def __post_init__(self) -> None:
        if not self.lora_name or not self.lora_name.strip():
            raise ValueError("lora_name must be a non-empty string")
        if self.lora_int_id < 1:
            raise ValueError(f"lora_int_id must be >= 1, got {self.lora_int_id}")
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.transport not in ("weight_transfer_engine", "http_safetensors"):
            raise ValueError(
                "transport must be 'weight_transfer_engine' or 'http_safetensors', "
                f"got {self.transport!r}"
            )


@dataclass
class LoRASyncResult:
    """Summary of one completed multi-DP LoRA synchronization round."""

    lora_name: str
    lora_int_id: int
    weight_version: Optional[str]
    transport: str
    num_servers: int
    elapsed_seconds: float
    checksums_by_server: Dict[str, Dict[str, str]] = field(default_factory=dict)


def build_lora_adapter_update_payload(
    *,
    lora_name: str,
    peft_config: Mapping[str, Any],
    lora_int_id: int = 1,
    base_model_name: Optional[str] = None,
    is_3d_lora_weight: bool = True,
) -> Dict[str, Any]:
    """Build the ``lora_adapter`` object expected by vLLM ``/start_weight_update``."""
    if not lora_name or not lora_name.strip():
        raise ValueError("lora_name must be a non-empty string")
    if int(lora_int_id) < 1:
        raise ValueError(f"lora_int_id must be >= 1, got {lora_int_id}")
    payload: Dict[str, Any] = {
        "lora_name": lora_name,
        "lora_int_id": int(lora_int_id),
        "peft_config": dict(peft_config),
        "is_3d_lora_weight": bool(is_3d_lora_weight),
    }
    if base_model_name is not None:
        payload["base_model_name"] = base_model_name
    return payload


def build_default_peft_config(
    *,
    rank: int,
    alpha: float,
    target_modules: Sequence[str],
    lora_dropout: float = 0.0,
    base_model_name_or_path: str = "",
    enable_moe_shared_loras: bool = True,
) -> Dict[str, Any]:
    """Build a standard PEFT adapter config dict for HTTP LoRA updates."""
    cfg: Dict[str, Any] = {
        "peft_type": "LORA",
        "r": int(rank),
        "lora_alpha": float(alpha) if float(alpha) != int(alpha) else int(alpha),
        "lora_dropout": float(lora_dropout),
        "bias": "none",
        "target_modules": list(target_modules),
        "base_model_name_or_path": base_model_name_or_path,
    }
    if enable_moe_shared_loras:
        cfg["enable_moe_shared_loras"] = True
    return cfg


def encode_lora_tensors_http_safetensors(tensors: Mapping[str, torch.Tensor]) -> Dict[str, str]:
    """Serialize LoRA tensors into a JSON-safe ``{"safetensors_b64": ...}`` dict.

    Copies tensors to contiguous, non-aliased CPU memory before safetensors
    serialization (safe, no pickle).
    """
    if not tensors:
        raise ValueError("tensors must not be empty")
    cpu_tensors: Dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for name, tensor in tensors.items():
        t = tensor.detach().to(device="cpu").contiguous()
        ptr = t.data_ptr()
        if ptr in seen_ptrs:
            t = t.clone()
            ptr = t.data_ptr()
        seen_ptrs.add(ptr)
        cpu_tensors[name] = t
    raw = safetensors_save(cpu_tensors)
    return {"safetensors_b64": base64.b64encode(raw).decode("ascii")}


def verify_lora_checksum_responses(
    checksums_by_server: Mapping[str, Mapping[str, str]],
    *,
    lora_int_id: int,
    expected_server_urls: Optional[Sequence[str]] = None,
    baseline_by_server: Optional[Mapping[str, Mapping[str, str]]] = None,
    expect_equal_to_baseline: bool = False,
    expect_changed_from: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> None:
    """Validate ``compute_lora_checksums(lora_int_id)`` outputs across all DP servers.

    Checks:
    - Every expected server responded with a non-empty checksum mapping.
    - Every reported ``adapter_enabled`` flag for ``lora_int_id`` equals ``"1"``.
    - If ``baseline_by_server`` and ``expect_equal_to_baseline`` are set, every
      checksum entry matches the baseline bitwise.
    - If ``expect_changed_from`` is set, at least one non-``adapter_enabled``
      buffer digest changed on every server.
    """
    if not checksums_by_server:
        raise LoRASyncIntegrityError(
            f"LoRA checksum verification failed for lora_int_id={lora_int_id}: no server responses"
        )
    if expected_server_urls is not None:
        missing = [url for url in expected_server_urls if url not in checksums_by_server]
        if missing:
            raise LoRASyncIntegrityError(
                f"LoRA checksum verification missing servers for lora_int_id={lora_int_id}: {missing}"
            )

    slot_marker = f"lora_id{int(lora_int_id)}:"
    for url, checksums in checksums_by_server.items():
        if not checksums:
            raise LoRASyncIntegrityError(
                f"Server {url} returned empty LoRA checksums for lora_int_id={lora_int_id}"
            )
        enabled_keys = [k for k in checksums if k.endswith(".adapter_enabled")]
        for k in enabled_keys:
            if str(checksums[k]) != "1":
                raise LoRASyncIntegrityError(
                    f"Server {url} adapter slot disabled after sync: {k}={checksums[k]!r}"
                )
        matching_id_keys = [k for k in checksums if slot_marker in k]
        if enabled_keys and not matching_id_keys:
            raise LoRASyncIntegrityError(
                f"Server {url} checksums do not contain expected marker {slot_marker!r}"
            )

        if baseline_by_server is not None and expect_equal_to_baseline:
            base = baseline_by_server.get(url)
            if base is None:
                raise LoRASyncIntegrityError(f"Missing baseline checksums for server {url}")
            if dict(checksums) != dict(base):
                diff_keys = sorted(
                    k for k in set(checksums) | set(base) if checksums.get(k) != base.get(k)
                )
                raise LoRASyncIntegrityError(
                    f"Server {url} LoRA checksums diverged from baseline on {len(diff_keys)} keys "
                    f"(first 5: {diff_keys[:5]})"
                )

        if expect_changed_from is not None:
            prev = expect_changed_from.get(url)
            if prev is None:
                raise LoRASyncIntegrityError(f"Missing prior checksums for server {url}")
            buffer_keys = [k for k in checksums if not k.endswith(".adapter_enabled")]
            if not any(checksums.get(k) != prev.get(k) for k in buffer_keys):
                raise LoRASyncIntegrityError(
                    f"Server {url} LoRA buffer checksums did not change after non-trivial update "
                    f"(lora_int_id={lora_int_id})"
                )


class HttpLoRAWeightTransferClient:
    """Multi-DP LoRA weight sync client over vLLM's unified HTTP RL control plane.

    Drives either:
    - ``WeightTransferEngine`` (``NCCL`` / ``IPC`` into worker ``LoRAWeightSink``), or
    - Pure-HTTP in-memory ``safetensors_b64`` transfer (diagnostic fallback),

    followed by ``/weight_checker`` verification across all DP worker endpoints.
    """

    def __init__(
        self,
        control_plane_client: SkyrlWeightSyncClient,
        config: Optional[HttpLoRASyncConfig] = None,
    ) -> None:
        self.client = control_plane_client
        self.config = config or HttpLoRASyncConfig()
        self._version_counter = 0

    @property
    def server_urls(self) -> Sequence[str]:
        return tuple(self.client._urls)

    def init_weight_transfer_engine(self, init_info: Dict[str, Any]) -> None:
        """Initialize the weight transfer engine across all DP worker servers."""
        self.client.init_weight_transfer_engine(init_info)

    def next_weight_version(self, explicit_version: Optional[str] = None) -> str:
        if explicit_version is not None:
            return str(explicit_version)
        self._version_counter += 1
        return f"lora_v{self._version_counter}"

    def build_adapter_spec(
        self,
        peft_config: Mapping[str, Any],
        *,
        lora_name: Optional[str] = None,
        lora_int_id: Optional[int] = None,
        is_3d_lora_weight: Optional[bool] = None,
    ) -> Dict[str, Any]:
        resolved_peft = dict(peft_config)
        if self.config.enable_moe_shared_loras:
            resolved_peft.setdefault("enable_moe_shared_loras", True)
        return build_lora_adapter_update_payload(
            lora_name=lora_name or self.config.lora_name,
            peft_config=resolved_peft,
            lora_int_id=self.config.lora_int_id if lora_int_id is None else lora_int_id,
            base_model_name=self.config.base_model_name,
            is_3d_lora_weight=(
                self.config.is_3d_lora_weight if is_3d_lora_weight is None else is_3d_lora_weight
            ),
        )

    def verify_lora_checksums(
        self,
        *,
        lora_int_id: Optional[int] = None,
        baseline_by_server: Optional[Mapping[str, Mapping[str, str]]] = None,
        expect_equal_to_baseline: bool = False,
        expect_changed_from: Optional[Mapping[str, Mapping[str, str]]] = None,
    ) -> Dict[str, Dict[str, str]]:
        """Query ``/weight_checker`` with ``lora_int_id`` across all DP servers and verify."""
        target_id = self.config.lora_int_id if lora_int_id is None else int(lora_int_id)
        checksums_by_server = self.client.compute_lora_checksums(target_id)
        verify_lora_checksum_responses(
            checksums_by_server,
            lora_int_id=target_id,
            expected_server_urls=self.server_urls,
            baseline_by_server=baseline_by_server,
            expect_equal_to_baseline=expect_equal_to_baseline,
            expect_changed_from=expect_changed_from,
        )
        return checksums_by_server

    def sync_via_weight_transfer_engine(
        self,
        engine: Any,
        *,
        peft_config: Mapping[str, Any],
        lora_name: Optional[str] = None,
        lora_int_id: Optional[int] = None,
        is_3d_lora_weight: Optional[bool] = None,
        weight_version: Optional[str] = None,
        reset_prefix_cache: Optional[bool] = None,
        verify_checksums: Optional[bool] = None,
        baseline_by_server: Optional[Mapping[str, Mapping[str, str]]] = None,
        expect_equal_to_baseline: bool = False,
        expect_changed_from: Optional[Mapping[str, Mapping[str, str]]] = None,
    ) -> LoRASyncResult:
        """Push one LoRA adapter through ``engine.send_weights()`` into ``LoRAWeightSink``."""
        started = time.perf_counter()
        resolved_name = lora_name or self.config.lora_name
        resolved_id = self.config.lora_int_id if lora_int_id is None else int(lora_int_id)
        resolved_version = self.next_weight_version(weight_version)
        resolved_reset = (
            self.config.reset_prefix_cache if reset_prefix_cache is None else reset_prefix_cache
        )
        adapter_spec = self.build_adapter_spec(
            peft_config,
            lora_name=resolved_name,
            lora_int_id=resolved_id,
            is_3d_lora_weight=is_3d_lora_weight,
        )

        with self.client.lora_session(
            adapter_spec,
            weight_version=resolved_version,
            reset_prefix_cache=resolved_reset,
        ):
            engine.send_weights()

        do_verify = self.config.verify_checksums if verify_checksums is None else verify_checksums
        checksums: Dict[str, Dict[str, str]] = {}
        if do_verify:
            checksums = self.verify_lora_checksums(
                lora_int_id=resolved_id,
                baseline_by_server=baseline_by_server,
                expect_equal_to_baseline=expect_equal_to_baseline,
                expect_changed_from=expect_changed_from,
            )

        elapsed = time.perf_counter() - started
        logger.info(
            "HTTP WeightTransferEngine LoRA sync complete: lora=%r id=%d version=%s servers=%d elapsed=%.3fs",
            resolved_name,
            resolved_id,
            resolved_version,
            len(self.server_urls),
            elapsed,
        )
        return LoRASyncResult(
            lora_name=resolved_name,
            lora_int_id=resolved_id,
            weight_version=resolved_version,
            transport="weight_transfer_engine",
            num_servers=len(self.server_urls),
            elapsed_seconds=elapsed,
            checksums_by_server=checksums,
        )

    def sync_via_http_safetensors(
        self,
        tensors: Mapping[str, torch.Tensor],
        *,
        peft_config: Mapping[str, Any],
        lora_name: Optional[str] = None,
        lora_int_id: Optional[int] = None,
        is_3d_lora_weight: Optional[bool] = None,
        weight_version: Optional[str] = None,
        reset_prefix_cache: Optional[bool] = None,
        verify_checksums: Optional[bool] = None,
        baseline_by_server: Optional[Mapping[str, Mapping[str, str]]] = None,
        expect_equal_to_baseline: bool = False,
        expect_changed_from: Optional[Mapping[str, Mapping[str, str]]] = None,
    ) -> LoRASyncResult:
        """Push one LoRA adapter over pure HTTP using in-memory safetensors_b64."""
        started = time.perf_counter()
        resolved_name = lora_name or self.config.lora_name
        resolved_id = self.config.lora_int_id if lora_int_id is None else int(lora_int_id)
        resolved_version = self.next_weight_version(weight_version)
        resolved_reset = (
            self.config.reset_prefix_cache if reset_prefix_cache is None else reset_prefix_cache
        )
        adapter_spec = self.build_adapter_spec(
            peft_config,
            lora_name=resolved_name,
            lora_int_id=resolved_id,
            is_3d_lora_weight=is_3d_lora_weight,
        )

        self.client.start_weight_update(lora_adapter=adapter_spec)
        self.client.update_lora_weights_http(tensors)
        self.client.finish_weight_update(
            weight_version=resolved_version,
            reset_prefix_cache=resolved_reset,
        )

        do_verify = self.config.verify_checksums if verify_checksums is None else verify_checksums
        checksums: Dict[str, Dict[str, str]] = {}
        if do_verify:
            checksums = self.verify_lora_checksums(
                lora_int_id=resolved_id,
                baseline_by_server=baseline_by_server,
                expect_equal_to_baseline=expect_equal_to_baseline,
                expect_changed_from=expect_changed_from,
            )

        elapsed = time.perf_counter() - started
        logger.info(
            "HTTP safetensors LoRA sync complete: lora=%r id=%d version=%s servers=%d tensors=%d elapsed=%.3fs",
            resolved_name,
            resolved_id,
            resolved_version,
            len(self.server_urls),
            len(tensors),
            elapsed,
        )
        return LoRASyncResult(
            lora_name=resolved_name,
            lora_int_id=resolved_id,
            weight_version=resolved_version,
            transport="http_safetensors",
            num_servers=len(self.server_urls),
            elapsed_seconds=elapsed,
            checksums_by_server=checksums,
        )


def collect_adapter_tensors(stream: Iterable[tuple[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Materialize a ``(name, tensor)`` iterator into a dictionary."""
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in stream:
        out[name] = tensor
    return out
