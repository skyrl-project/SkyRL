"""CPU tests of the ``sharded_rdt`` checksum trailer, from the producer's pack to the worker's end-of-sync check.

No Ray, NIXL or GPU: the blob the producer returns is handed to the consumer directly, and the checksum runs its
PyTorch reference.
"""

import gc
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

pytest.importorskip("vllm")
pytestmark = pytest.mark.vllm

from skyrl.backends.skyrl_train.weight_sync.sharded_rdt import (  # noqa: E402
    sharded_rdt_trainer as trainer_mod,
)
from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_checksum import (  # noqa: E402
    layout_hash,
    wire_bytes,
)
from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_common import (  # noqa: E402
    share_group_of,
)
from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_engine import (  # noqa: E402
    SkyRLShardedRDTWeightTransferEngine,
    SkyRLShardedRDTWeightTransferUpdateInfo,
    _Chunk,
    _ProcItem,
)

RANK = 3
SPECS = [("a", (("narrow", (0, 1, 2), ()),)), ("b", ())]
# What the consumer's plan holds for SPECS: a[1:3] (24 B), then b (10 B) at the next multiple of 16.
LAYOUT = [(0, torch.float32, 6, (2, 3)), (32, torch.bfloat16, 5, (5,))]
PAYLOAD = 42


@pytest.fixture
def make_server(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda *a, **kw: 0, raising=False)
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(
        trainer_mod._RDTProducerServer, "_new_serve_buffer", lambda self, n: torch.zeros(n, dtype=torch.uint8)
    )

    def make(**kwargs):
        server = trainer_mod._RDTProducerServer(
            num_rdt_buffers=2, buffer_presize_gb=0.0, gather_lookahead=1, trainer_rank=RANK, **kwargs
        )
        server._cache = {"a": torch.randn(4, 3), "b": torch.randn(5, dtype=torch.bfloat16)}
        return server

    return make


def _chunk(seq=0, layout=LAYOUT):
    return _Chunk(
        scatters=[],
        keys=list(SPECS),
        pack_layout=layout,
        pack_bytes=PAYLOAD,
        materialize=[],
        quant=[],
        free=[],
        owner=RANK,
        seq=seq,
        layout_hash=layout_hash((off, dt, shape) for off, dt, _n, shape in layout),
    )


def _consumer(sync_id, *, consumer_id=0, share_width=0):
    engine = object.__new__(SkyRLShardedRDTWeightTransferEngine)
    engine._checksum = True
    engine._sync_id = sync_id
    engine._serve_share_group = share_group_of(consumer_id, share_width, 1)
    engine._trailer_checks = []
    return engine


def _check(engine, blob, chunk):
    engine._queue_trailer_check(_ProcItem(chunk=chunk, results={}, slot=0, blob=blob))
    engine._raise_trailer_mismatches()


def test_intact_blob_passes_and_holds_the_slices(make_server):
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    chunk = _chunk()
    assert blob.numel() == wire_bytes(PAYLOAD) == _consumer(7)._wire_bytes(chunk)
    assert torch.equal(blob[:24].view(torch.float32).reshape(2, 3), server._cache["a"][1:3])
    _check(_consumer(7), blob, chunk)


@pytest.mark.parametrize("byte", [0, 30, PAYLOAD - 1])  # a slice, the gap between slices, the last payload byte
def test_corrupt_byte_fails(make_server, byte):
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    blob[byte] ^= 1
    with pytest.raises(RuntimeError, match=r"1 of 1 chunks.*rank 3.*'a'.*checksum: expected"):
        _check(_consumer(7), blob, _chunk())


def test_stale_blob_from_the_previous_sync_fails(make_server):
    """An old blob matches its own checksum. Only the sync id gives it away."""
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    with pytest.raises(RuntimeError, match=r"\): sync_id: expected 8, got 7$"):
        _check(_consumer(8), blob, _chunk())


def test_blob_of_another_chunk_fails(make_server):
    """seq 0 and seq 2 share a serve slot in a ring of 2: a slot repacked before its read."""
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=2)
    with pytest.raises(RuntimeError, match=r"\): seq: expected 0, got 2$"):
        _check(_consumer(7), blob, _chunk(seq=0))


def test_layout_disagreement_fails(make_server):
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    transposed = [(0, torch.float32, 6, (3, 2)), LAYOUT[1]]
    with pytest.raises(RuntimeError, match=r"\): layout_hash: expected"):
        _check(_consumer(7), blob, _chunk(layout=transposed))


@pytest.mark.parametrize("share_width", [0, 2, 4])
def test_share_group_agrees_with_the_producer(make_server, share_width):
    """Four consumers: slot sharing off (0), two deployments of two (2), one deployment (4). A wrong group would be
    a false alarm."""
    server = make_server(checksum=True, workers_per_replica=share_width)
    server.begin_sync(4, [0, 1, 2, 3], 7)
    with ThreadPoolExecutor(max_workers=4) as pool:  # sharers wait for each other
        pulls = [pool.submit(server.rdt_produce_weights_batched, SPECS, c, 0) for c in range(4)]
        blobs = [p.result(timeout=20)[0] for p in pulls]
    for c, blob in enumerate(blobs):
        _check(_consumer(7, consumer_id=c, share_width=share_width), blob, _chunk())


def test_off_by_default(make_server):
    server = make_server()
    server.begin_sync(1, [0])
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    assert blob.numel() == PAYLOAD
    assert SkyRLShardedRDTWeightTransferEngine._checksum is False


def test_worker_refuses_a_sync_without_an_id():
    engine = _consumer(None)
    with pytest.raises(RuntimeError, match="no sync_id"):
        engine.receive_weights(SkyRLShardedRDTWeightTransferUpdateInfo())


@pytest.mark.parametrize("checksum", [False, True])
def test_sender_gives_producer_and_workers_the_same_id(checksum):
    calls = {}

    class Client:
        def start_weight_update(self):
            pass

        def update_weights(self, info):
            calls["update"] = info

        def finish_weight_update(self):
            pass

    cls = trainer_mod.SkyRLShardedRDTTrainerWeightTransferEngine
    engine = cls(
        client=Client(),
        source=object(),
        is_sender=True,
        init_info=trainer_mod.SkyRLShardedRDTTrainerInitInfo(rank=0, num_consumers=2, checksum=checksum),
    )
    engine._sync_id = 41
    engine._run_gather_loop = lambda update_future, consumer_ids: calls.update(producer=engine._sync_id)
    engine.send_weights()
    assert calls["producer"] == 42
    assert calls["update"] == {"sync_id": 42 if checksum else None}
