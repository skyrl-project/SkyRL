"""Tests for the XPU weight-transfer engines (weight_sync/xpu_engines.py).

They run on any host: the XCCL collective is replaced by a recorder, and the shared-memory path is real.
"""

import errno
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("vllm", reason="the engines subclass vLLM's")

from skyrl.backends.skyrl_train.weight_sync import (  # noqa: E402
    weight_receivers,
    weight_senders,
    xpu_engines,
)
from skyrl.backends.skyrl_train.weight_sync.control_plane import (  # noqa: E402
    _json_safe,
)

pytestmark = pytest.mark.vllm

WEIGHTS = {
    "a": torch.arange(12, dtype=torch.float32).view(3, 4),
    "b": torch.arange(8, dtype=torch.bfloat16),
    "c": torch.arange(40, dtype=torch.uint8).view(5, 8),
    "d": torch.tensor(3.0),
}
BUFFER_BYTES = 64  # smaller than the total, so both transports need more than one chunk


class _Source:
    """The trainer's weight source: yields ``WEIGHTS``, which the receiver is later checked against."""

    def iter_full(self):
        yield from WEIGHTS.items()


class _Model:
    def __init__(self):
        self.received, self.calls = {}, 0

    def load_weights(self, weights):
        self.calls += 1
        self.received.update(weights)


def _receiver(cls):
    config = SimpleNamespace(parallel_config=SimpleNamespace(), model_config=None)
    return cls(None, config, torch.device("cpu"), _Model())


def test_builders_pick_the_xpu_engines_on_xpu(monkeypatch):
    monkeypatch.setattr(weight_receivers, "device_type", lambda: "xpu")
    monkeypatch.setattr(weight_senders, "device_type", lambda: "xpu")
    assert issubclass(weight_receivers._build_skyrl_nccl_engine(), xpu_engines.XCCLWeightTransferEngine)
    assert issubclass(weight_receivers._build_skyrl_ipc_engine(), xpu_engines.SharedMemoryWeightTransferEngine)
    assert issubclass(weight_senders._build_skyrl_nccl_trainer()[1], xpu_engines.XCCLTrainerWeightTransferEngine)
    assert issubclass(weight_senders._build_skyrl_ipc_trainer()[1], xpu_engines.SharedMemoryTrainerWeightTransferEngine)


# --- XCCL ---


def test_xccl_sender_and_receiver_cut_the_same_chunks():
    sent, received = [], []  # byte size of every chunk each side broadcasts

    # Sender: cuts the weights into chunks of about BUFFER_BYTES.
    trainer = xpu_engines.XCCLTrainerWeightTransferEngine(
        client=None, source=None, packed_buffer_size_bytes=BUFFER_BYTES
    )
    trainer.model_update_group = SimpleNamespace(broadcast=lambda tensor, src: sent.append(tensor.numel()))
    trainer._broadcast(
        _Source(), [SimpleNamespace(name=n, dtype=w.dtype, shape=tuple(w.shape)) for n, w in WEIGHTS.items()]
    )

    # Receiver: knows only the weight list (names, shapes, dtypes), so it recomputes how the sender packed the chunks.
    worker = _receiver(xpu_engines.XCCLWeightTransferEngine)
    worker.packed_buffer_size_bytes = BUFFER_BYTES
    worker.model_update_group = SimpleNamespace(broadcast=lambda tensor, src: received.append(tensor.numel()))
    worker.receive_weights(
        SimpleNamespace(
            names=list(WEIGHTS),
            shapes=[list(w.shape) for w in WEIGHTS.values()],
            dtype_names=[str(w.dtype).split(".")[-1] for w in WEIGHTS.values()],
        )
    )

    assert len(sent) > 1 and sent == received  # several chunks, cut at the same places


# --- Shared memory ---


@pytest.fixture
def shm_trainer(monkeypatch):
    """A trainer with the GPU lookups faked. ``paths`` records every ``/dev/shm`` file it creates."""
    monkeypatch.setattr(xpu_engines, "_gpu_uuid", lambda index: "gpu")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    paths = []
    create = xpu_engines.tempfile.NamedTemporaryFile

    def record(**kwargs):
        file = create(**kwargs)
        paths.append(file.name)
        return file

    monkeypatch.setattr(xpu_engines.tempfile, "NamedTemporaryFile", record)
    trainer = xpu_engines.SharedMemoryTrainerWeightTransferEngine(
        client=MagicMock(), source=_Source(), is_sender=True, packed=True, packed_buffer_size_bytes=BUFFER_BYTES
    )
    return trainer, paths


def test_shared_memory_round_trip_leaves_no_file(monkeypatch, shm_trainer):
    trainer, paths = shm_trainer
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    worker = _receiver(xpu_engines.SharedMemoryWeightTransferEngine)

    def update_weights(update_info):  # stands in for the HTTP call from the trainer to the vLLM worker
        assert os.stat(paths[0]).st_mode & 0o777 == 0o600  # only the owner can read the weights
        worker.receive_weights(worker.update_info_cls(**_json_safe(update_info)))  # handles pickled in transit

    trainer.client.update_weights = update_weights
    trainer.send_weights()  # writes each chunk to /dev/shm and calls update_weights once per chunk
    for name, sent in WEIGHTS.items():
        # Each weight the worker received must match what the trainer sent
        received = worker.model.received[name]
        assert received.dtype == sent.dtype and torch.equal(received, sent)
    assert not os.path.exists(paths[0])  # the file is removed once the sync is done


def test_full_dev_shm_raises_a_clear_error_and_leaves_no_file(monkeypatch, shm_trainer):
    trainer, paths = shm_trainer

    def full(*args):  # a full /dev/shm: reserving the buffer's space fails
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "posix_fallocate", full)
    with pytest.raises(RuntimeError, match="--shm-size"):  # the error tells the user how to fix it
        trainer.send_weights()
    assert not os.path.exists(paths[0])  # the temp file is removed even though the sync failed
