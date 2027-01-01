"""CPU tests of the ``sharded_rdt`` checksum trailer, from the producer's pack to the worker's end-of-sync check.

No Ray, NIXL or GPU: the blob the producer returns is handed to the consumer directly, and the checksum runs its
PyTorch reference.
"""

import contextlib
import gc
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

pytest.importorskip("vllm")
pytestmark = pytest.mark.vllm

from vllm.model_executor.model_loader import reload  # noqa: E402

from skyrl.backends.skyrl_train.patches.vllm import (  # noqa: E402
    patch_moe_kernel_constants,
)
from skyrl.backends.skyrl_train.weight_sync.sharded_rdt import (  # noqa: E402
    sharded_rdt_trainer as trainer_mod,
)
from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_checksum import (  # noqa: E402
    wire_bytes,
)
from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_engine import (  # noqa: E402
    SkyRLShardedRDTWeightTransferEngine,
    SkyRLShardedRDTWeightTransferUpdateInfo,
    _CallPlan,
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


def _chunk(seq=0):
    return _Chunk(
        scatters=[],
        keys=list(SPECS),
        pack_layout=LAYOUT,
        pack_bytes=PAYLOAD,
        materialize=[],
        quant=[],
        free=[],
        owner=RANK,
        seq=seq,
    )


def _consumer(sync_id):
    engine = object.__new__(SkyRLShardedRDTWeightTransferEngine)
    engine._checksum = True
    engine._sync_id = sync_id
    engine._trailer_checks = []
    # What drain_pending reads, with the background threads not started.
    engine._proc_queue = engine._quant_queue = engine._proc_stream = engine._quant_stream = None
    engine._proc_error = None
    engine._pending_frees = []
    engine._completed_syncs = 0
    return engine


def _check(engine, blob, chunk):
    engine._cached_plan = _CallPlan(chunks=[chunk], pre_free=[])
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


@pytest.mark.parametrize("share_width", [0, 2, 4])
def test_every_consumer_accepts_its_blob(make_server, share_width):
    """Four consumers: slot sharing off (0), two deployments of two (2), one deployment (4)."""
    server = make_server(checksum=True, workers_per_replica=share_width)
    server.begin_sync(4, [0, 1, 2, 3], 7)
    with ThreadPoolExecutor(max_workers=4) as pool:  # sharers wait for each other
        pulls = [pool.submit(server.rdt_produce_weights_batched, SPECS, c, 0) for c in range(4)]
        blobs = [p.result(timeout=20)[0] for p in pulls]
    for blob in blobs:
        _check(_consumer(7), blob, _chunk())


def test_blob_of_another_producer_fails(make_server):
    """``seq`` is counted per producer, so only ``owner`` separates their chunks."""
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    chunk = _chunk()
    chunk.owner = RANK + 1
    with pytest.raises(RuntimeError, match=r"\): owner: expected 4, got 3$"):
        _check(_consumer(7), blob, chunk)


@pytest.fixture
def process_on_cpu(monkeypatch):
    """Run the real ``_process_item`` without CUDA. Returns the number of queued checks at each slot release."""
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *a: contextlib.nullcontext())

    def process(engine, blob, chunk):
        released_with = []

        class Event:
            def record(self, stream):
                released_with.append(len(engine._trailer_checks))

        engine.device = torch.device("cpu")
        engine._slot_read_done = [Event()]
        engine._slot_done = [0]
        engine._slot_cv = threading.Condition()
        engine._cached_plan = _CallPlan(chunks=[chunk], pre_free=[])
        engine._process_item(_ProcItem(chunk=chunk, results={}, slot=0, blob=blob))
        return released_with

    return process


@pytest.fixture
def finish(monkeypatch):
    """The real ``finish_weight_update``, with vLLM's finalize stubbed out."""
    monkeypatch.setattr(reload, "finalize_layerwise_reload", lambda model, model_config: None)
    monkeypatch.setattr(patch_moe_kernel_constants, "restore_moe_kernel_constants", lambda model: None)

    def run(engine):
        engine.model = engine.model_config = engine._draft = None
        engine.device = torch.device("cpu")
        engine.finish_weight_update()

    return run


@pytest.mark.parametrize("corrupt", [False, True])
def test_a_sync_runs_the_check(make_server, process_on_cpu, finish, corrupt):
    """Through the two methods a sync runs. The check is queued before the slot is released for the next read."""
    server = make_server(checksum=True)
    server.begin_sync(1, [0], 7)
    (blob,) = server.rdt_produce_weights_batched(SPECS, consumer_id=0, seq=0)
    if corrupt:
        blob[0] ^= 1
    engine = _consumer(7)
    assert process_on_cpu(engine, blob, _chunk()) == [1]
    with pytest.raises(RuntimeError, match="checksum mismatch") if corrupt else contextlib.nullcontext():
        finish(engine)
    engine.drain_pending()  # shutdown drains again, with no sync to check


def test_unchecked_chunks_fail_the_sync(finish):
    engine = _consumer(7)
    engine._cached_plan = _CallPlan(chunks=[_chunk(0), _chunk(1)], pre_free=[])
    with pytest.raises(RuntimeError, match="checked 0 of 2 chunks"):
        finish(engine)


def test_finish_ignores_checks_when_off(finish):
    engine = _consumer(None)
    engine._checksum = False
    engine._cached_plan = _CallPlan(chunks=[_chunk()], pre_free=[])
    finish(engine)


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
