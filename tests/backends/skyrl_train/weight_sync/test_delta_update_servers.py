"""Fault-tolerant rollouts swap the delta backend's servers in place, keeping the
publisher and its checkpoint version."""

import pytest

pytest.importorskip("vllm", reason="the trainer engines subclass vLLM's")

pytestmark = pytest.mark.vllm

from skyrl.backends.skyrl_train.weight_sync.control_plane import (  # noqa: E402
    INIT_ENGINE_ENDPOINT,
    SkyrlWeightSyncClient,
)
from skyrl.backends.skyrl_train.weight_sync.delta.trainer import (  # noqa: E402
    DeltaTrainerInitInfo,
    DeltaTrainerWeightTransferEngine,
)


def make_engine(client, is_sender=True):
    init_info = DeltaTrainerInitInfo(
        base_model_path="Qwen/Qwen2.5-0.5B-Instruct",
        sync_dir="/tmp/sync",
        local_checkpoint_dir="/tmp/local",
        publish_staging_dir="/tmp/stage",
        rank=0,
    )
    engine = DeltaTrainerWeightTransferEngine.__new__(DeltaTrainerWeightTransferEngine)
    engine.client = client
    engine.is_sender = is_sender
    engine._init_info = init_info
    engine._publisher = object()
    return engine


@pytest.mark.parametrize("is_sender", [True, False])
def test_update_servers_keeps_the_publisher_and_reinits_receivers(monkeypatch, is_sender):
    client = SkyrlWeightSyncClient(["http://a:8000", "http://b:8000"])
    posts = []
    monkeypatch.setattr(client, "_post", lambda url, endpoint, body: posts.append((url, endpoint, body)))
    engine = make_engine(client, is_sender)
    publisher = engine._publisher

    engine.update_servers(["http://a:8000", "http://c:8000"])

    assert engine._publisher is publisher
    assert client._urls == ["http://a:8000", "http://c:8000"]
    if is_sender:
        assert [(u, e) for u, e, _ in posts] == [
            ("http://a:8000", INIT_ENGINE_ENDPOINT),
            ("http://c:8000", INIT_ENGINE_ENDPOINT),
        ]
        assert posts[0][2]["init_info"]["local_checkpoint_dir"] == "/tmp/local"
    else:
        assert posts == []
    client.close()


def test_run_id_is_stable_within_an_engine_and_unique_across_engines():
    engine = make_engine(client=None)
    run_id = engine._receiver_init_payload()["run_id"]
    assert run_id
    assert engine._receiver_init_payload()["run_id"] == run_id
    assert make_engine(client=None)._receiver_init_payload()["run_id"] != run_id
