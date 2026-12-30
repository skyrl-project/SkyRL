"""
XPU versions of vLLM's NCCL and IPC weight-transfer engines.
- ``XCCL*``: broadcast over XCCL (non-colocated).
- ``SharedMemory*``: GPU -> ``/dev/shm`` -> GPU copy (colocated).
TODO: can be removed/deprecated once torch and vLLM support XPU broadcast and IPC natively.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from typing import Any

import torch
import torch.distributed as dist
from vllm.distributed.utils import StatelessProcessGroup
from vllm.distributed.weight_transfer.ipc_engine import (
    IPCTrainerWeightTransferEngine,
    IPCWeightTransferEngine,
)
from vllm.distributed.weight_transfer.nccl_common import _worker_group_rank
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
)
from vllm.distributed.weight_transfer.packed_tensor import pack_tensors, unpack_tensor
from vllm.logger import init_logger
from vllm.model_executor.model_loader.mtp_validation import (
    disable_mtp_completeness_check,
)

logger = init_logger("vllm.skyrl.xpu_weight_sync")

# With SKYRL_XPU_SYNC_CHECKSUM=1 the sender and every receiver log a SHA-256 of each chunk of weight bytes, so a run's
# logs show whether the bytes that arrived are the bytes that were sent.
_LOG_CHECKSUMS = os.environ.get("SKYRL_XPU_SYNC_CHECKSUM") == "1"


def _log_checksum(side: str, chunk: torch.Tensor) -> None:
    """``chunk`` is the chunk's bytes as a flat uint8 tensor."""
    if _LOG_CHECKSUMS:
        logger.info(
            "weight sync checksum %s=%s",
            side,
            hashlib.sha256(chunk.cpu().numpy()).hexdigest()[:16],
        )


# ---------------------------------------------------------------------------------------------------------------------
# Non-colocated: XCCL broadcast
# ---------------------------------------------------------------------------------------------------------------------


class XcclCommunicator:

    def __init__(self, master_address: str, master_port: int, rank: int, world_size: int) -> None:
        rendezvous = StatelessProcessGroup.create(
            host=master_address, port=master_port, rank=rank, world_size=world_size
        )
        store = dist.PrefixStore("skyrl_weight_sync_xccl", rendezvous.store)
        self._group = dist.ProcessGroupXCCL(store, rank, world_size, dist.ProcessGroupXCCL.Options())
        logger.info("Weight sync transport: XCCL broadcast, rank %d of %d", rank, world_size)

    def broadcast(self, tensor: torch.Tensor, src: int) -> None:
        """Broadcast and block until done, so the sender never runs ahead of the receivers."""
        opts = dist.BroadcastOptions()
        opts.rootRank = src
        self._group.broadcast([tensor], opts).wait()
        torch.accelerator.current_stream().synchronize()

    def destroy(self) -> None:
        self._group.shutdown()


class XCCLWeightTransferEngine(NCCLWeightTransferEngine):

    def init_transfer_engine(self, init_info: Any) -> None:
        self.packed_buffer_size_bytes = init_info.packed_buffer_size_bytes
        self.model_update_group = XcclCommunicator(
            init_info.master_address,
            init_info.master_port,
            _worker_group_rank(init_info.rank_offset, self.parallel_config),
            init_info.world_size,
        )

    def receive_weights(self, update_info: Any) -> None:
        names, shapes, dtypes, sizes, total = [], [], [], [], 0
        with disable_mtp_completeness_check():
            for name, shape, dtype_name in zip(update_info.names, update_info.shapes, update_info.dtype_names):
                dtype = getattr(torch, dtype_name)
                names.append(name)
                shapes.append(shape)
                dtypes.append(dtype)
                sizes.append(torch.Size(shape).numel() * dtype.itemsize)
                total += sizes[-1]
                # Must cut chunks exactly where the sender's ``pack_tensors`` does.
                if total > self.packed_buffer_size_bytes:
                    self._receive_chunk(names, shapes, dtypes, sizes)
                    names, shapes, dtypes, sizes, total = [], [], [], [], 0
            if names:
                self._receive_chunk(names, shapes, dtypes, sizes)

    def _receive_chunk(self, names: list, shapes: list, dtypes: list, sizes: list) -> None:
        packed = torch.empty(sum(sizes), dtype=torch.uint8, device=self.device)
        self.model_update_group.broadcast(packed, src=0)
        _log_checksum("receiver", packed)
        self.model.load_weights(unpack_tensor(packed, names, shapes, dtypes, sizes))


class XCCLTrainerWeightTransferEngine(NCCLTrainerWeightTransferEngine):

    def _open_trainer_endpoint(self, init_info: Any) -> None:
        self.model_update_group = XcclCommunicator(
            init_info.master_address, init_info.master_port, 0, init_info.world_size
        )

    def _broadcast(self, source: Any, meta: list) -> None:
        if not self.is_sender:
            super()._broadcast(source, meta)
            return
        pairs = self._checked_iter(source, meta)
        while chunk := pack_tensors(pairs, lambda item: item[1], self.packed_buffer_size_bytes):
            _log_checksum("sender", chunk.packed_tensor)
            self.model_update_group.broadcast(chunk.packed_tensor, src=0)


# ---------------------------------------------------------------------------------------------------------------------
# Colocated: shared host memory
# Used instead of Level Zero IPC, which needs hand-written bindings and fd passing.
# ---------------------------------------------------------------------------------------------------------------------


def _gpu_uuid(device_index: int) -> str:
    return str(torch.xpu.get_device_properties(device_index).uuid)


def _map_shared_file(path: str, nbytes: int) -> torch.Tensor:
    return torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)


class SharedMemoryWeightTransferEngine(IPCWeightTransferEngine):
    """vLLM's IPC receive engine, reading a ``/dev/shm`` file: the "IPC handle" is the file's path."""

    def receive_weights(self, update_info: Any) -> None:
        sizes = update_info.tensor_sizes
        packed = _map_shared_file(update_info.ipc_handles[_gpu_uuid(self.device.index)], sum(sizes))
        # The trainer reuses the buffer for the next chunk, so every weight must be a copy.
        weights = [
            (
                name,
                data.to(self.device, copy=True).view(getattr(torch, dtype_name)).view(shape),
            )
            for name, dtype_name, shape, data in zip(
                update_info.names,
                update_info.dtype_names,
                update_info.shapes,
                packed.split(sizes),
            )
        ]
        if _LOG_CHECKSUMS:  # the copies on the device, as vLLM is about to load them
            _log_checksum(
                "receiver",
                torch.cat([weight.reshape(-1).view(torch.uint8) for _, weight in weights]),
            )
        with disable_mtp_completeness_check():
            self.model.load_weights(weights)


class SharedMemoryTrainerWeightTransferEngine(IPCTrainerWeightTransferEngine):
    """vLLM's IPC trainer engine, writing to a ``/dev/shm`` file that lives for one sync.

    Needs one packed buffer of ``/dev/shm`` per trainer rank, shared with vLLM (same user). A trainer killed mid-sync
    leaves ``/dev/shm/skyrl-weight-sync-*`` behind.
    """

    def __init__(
        self,
        *,
        client: Any,
        source: Any,
        is_sender: bool,
        packed: bool,
        packed_buffer_size_bytes: int,
    ):
        # Skips IPCTrainerWeightTransferEngine.__init__, which reads the GPU UUID through torch.cuda.
        super(IPCTrainerWeightTransferEngine, self).__init__(client=client, source=source, is_sender=is_sender)
        self.packed = packed
        self.packed_buffer_size_bytes = packed_buffer_size_bytes
        self.gpu_uuid = _gpu_uuid(torch.accelerator.current_device_index())
        if is_sender:
            logger.info("Weight sync transport: /dev/shm buffer")

    @staticmethod
    def _post_send_sync() -> None:
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()

    def _send_packed(self, source: Any) -> None:
        capacity = self.packed_buffer_size_bytes
        with tempfile.NamedTemporaryFile(prefix="skyrl-weight-sync-", dir="/dev/shm") as file:
            try:
                # Reserve the space now: a full /dev/shm would otherwise be a SIGBUS in the middle of a copy.
                os.posix_fallocate(file.fileno(), 0, capacity)
            except OSError as e:
                raise RuntimeError(
                    f"Colocated weight sync on XPU needs {capacity / 1024**3:.2f} GiB free in /dev/shm per trainer "
                    "rank. In Docker, raise --shm-size."
                ) from e
            buffer = _map_shared_file(file.name, capacity)

            chunk, used = [], 0
            for name, tensor in source.iter_full():
                data = tensor.detach().contiguous().view(-1).view(torch.uint8)
                if data.numel() > capacity:
                    raise ValueError(f"{name!r} ({data.numel()} bytes) does not fit the {capacity}-byte packed buffer.")
                if used + data.numel() > capacity:
                    self._ship_chunk(file.name, chunk)
                    chunk, used = [], 0
                buffer[used : used + data.numel()].copy_(data)
                used += data.numel()
                chunk.append(
                    (
                        name,
                        str(tensor.dtype).removeprefix("torch."),
                        list(tensor.shape),
                        data.numel(),
                    )
                )
            if chunk:
                self._ship_chunk(file.name, chunk)

    def _ship_chunk(self, path: str, chunk: list) -> None:
        names, dtype_names, shapes, sizes = map(list, zip(*chunk))
        _log_checksum("sender", _map_shared_file(path, sum(sizes)))
        # The all-gather also waits for every rank to finish writing its buffer.
        handles = self._all_gather_and_merge_handles([{self.gpu_uuid: path}])[0]
        self._do_send(names, dtype_names, shapes, handles, tensor_sizes=sizes)
        self._post_send_sync()
