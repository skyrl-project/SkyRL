"""CPU tests for fault-tolerant rollouts (ServerHealthManager)."""

import asyncio
import threading
from types import SimpleNamespace
from typing import List

import aiohttp
import httpx
import pytest
from aiohttp import web

from skyrl.backends.skyrl_train.inference_servers.common import get_open_port
from skyrl.backends.skyrl_train.inference_servers.health_manager import (
    PROBE_TIMEOUT_REASON,
    HealthResult,
    ServerHealth,
    ServerHealthManager,
    classify_health_response,
)
from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteGenerateClient,
)
from skyrl.train.config import FaultToleranceConfig

HEALTHY = HealthResult(ServerHealth.HEALTHY, "ready")


@pytest.mark.parametrize(
    "status, body, weight_sync_in_progress, expected",
    [
        (200, {}, False, ServerHealth.HEALTHY),
        (None, {}, False, ServerHealth.UNHEALTHY),
        (503, {"reason": "probe_failed"}, False, ServerHealth.UNHEALTHY),
        (503, {"reason": "engine_dead"}, False, ServerHealth.UNHEALTHY),
        (503, {"reason": "sleeping"}, False, ServerHealth.HEALTHY),
        (503, {"reason": "probe_timeout"}, False, ServerHealth.UNHEALTHY),
        # The EngineCore is busy in the weight update and cannot answer the probe.
        (503, {"reason": "probe_timeout"}, True, ServerHealth.HEALTHY),
        (503, {"reason": "engine_dead"}, True, ServerHealth.UNHEALTHY),
        (503, {}, False, ServerHealth.UNHEALTHY),
    ],
)
def test_classify_health_response(status, body, weight_sync_in_progress, expected):
    assert classify_health_response(status, body, weight_sync_in_progress).health == expected


class FakeGroup:
    def __init__(self, urls: List[str]):
        self.urls = urls
        self.shut_down = False

    def get_server_urls(self) -> List[str]:
        return list(self.urls)

    def start(self, blocking: bool = True):
        return []

    def shutdown(self, timeout_s=None) -> None:
        self.shut_down = True

    def recreate(self, placement_group_timeout_s=None) -> "FakeGroup":
        return FakeGroup([u.replace(":80", ":90") for u in self.urls])


class SlowGroup(FakeGroup):
    """A replacement whose start blocks until released."""

    _gate = threading.Event()

    def start(self, blocking: bool = True):
        self._gate.wait(timeout=10)
        return []

    @classmethod
    def release(cls):
        cls._gate.set()


class FakeDispatch:
    def __init__(self):
        self.calls = []

    def set_servers_for_next_sync(self, urls):
        self.calls.append(("update", urls))


def make_manager(health_by_url, **cfg_overrides):
    groups = [FakeGroup(["http://a:8000", "http://a:8001"]), FakeGroup(["http://b:8000", "http://b:8001"])]
    client = SimpleNamespace(server_urls=[u for g in groups for u in g.get_server_urls()], _world_size=(4, 1))
    cfg = FaultToleranceConfig(enabled=True, enable_inference_ft=True, unhealthy_threshold=2, max_failures_to_handle=1)
    for k, v in cfg_overrides.items():
        setattr(cfg, k, v)
    dispatch = FakeDispatch()
    manager = ServerHealthManager(groups, "http://router:30000", dispatch, client, cfg)
    router_calls = []
    manager._probe = lambda url: health_by_url.get(url, HEALTHY)
    manager._router_call = lambda endpoint, urls: router_calls.extend((endpoint, u) for u in urls)
    return manager, groups, client, dispatch, router_calls


def poll(manager):
    manager._check_and_handle(manager._cfg.unhealthy_threshold)


def wait_restores(manager):
    for t in list(manager._restore_threads.values()):
        t.join(timeout=10)


@pytest.mark.asyncio
async def test_failed_group_is_replaced_and_rejoins_at_weight_sync():
    """The workers' server set changes only at the sync; the replacement is only
    routed after it has received the sync."""
    health = {"http://b:8001": HealthResult(ServerHealth.UNHEALTHY, "engine_dead")}
    manager, groups, client, dispatch, router_calls = make_manager(health)

    poll(manager)
    assert manager.group_states()[1] == "restoring"
    assert router_calls == [("/remove_worker", "http://b:8000"), ("/remove_worker", "http://b:8001")]
    assert client.server_urls == ["http://a:8000", "http://a:8001"]
    assert dispatch.calls == [], "workers are only touched at the weight sync"

    wait_restores(manager)
    assert groups[1].shut_down
    assert manager.group_states()[1] == "pending_weight_sync"
    health.clear()

    router_calls.clear()
    await manager.pre_weight_sync()
    assert dispatch.calls == [("update", ["http://a:8000", "http://a:8001", "http://b:9000", "http://b:9001"])]
    assert client.server_urls == ["http://a:8000", "http://a:8001", "http://b:9000", "http://b:9001"]
    assert client._world_size is None
    assert router_calls == [], "not routable before it has the new weights"

    await manager.post_weight_sync()
    assert router_calls == [("/add_worker", "http://b:9000"), ("/add_worker", "http://b:9001")]
    assert manager.group_states() == ["active", "active"]

    dispatch.calls.clear()
    await manager.pre_weight_sync()
    assert dispatch.calls == []


@pytest.mark.parametrize("reason", [PROBE_TIMEOUT_REASON, "probe_timeout"])
def test_only_probe_timeouts_are_debounced(reason):
    """Our HTTP timeout and vLLM's probe_timeout (a hung or very long step) need
    ``unhealthy_threshold`` polls; conclusive reasons do not (other tests)."""
    timeout = HealthResult(ServerHealth.UNHEALTHY, reason)
    manager, _, _, _, _ = make_manager({"http://a:8000": timeout}, max_failures_to_handle=5)
    poll(manager)
    assert manager.group_states()[0] == "active", "one probe timeout is below the threshold"
    poll(manager)
    assert manager.group_states()[0] == "restoring"
    wait_restores(manager)


def test_failures_beyond_budget_are_fatal():
    """The group over the budget is still dropped and shut down, but not replaced."""
    unhealthy = HealthResult(ServerHealth.UNHEALTHY, "unreachable")
    manager, groups, client, _, router_calls = make_manager({"http://a:8000": unhealthy, "http://b:8000": unhealthy})
    with pytest.raises(RuntimeError, match="max_failures_to_handle"):
        poll(manager)
    wait_restores(manager)
    assert client.server_urls == []
    assert ("/remove_worker", "http://b:8001") in router_calls
    assert groups[0].shut_down and groups[1].shut_down
    assert manager._server_groups[1].group is groups[1], "not replaced"


@pytest.mark.asyncio
async def test_pre_weight_sync_drops_a_group_that_just_failed():
    """A server that died just before a sync must not be in its fan-out, while a
    single probe timeout is still debounced."""
    timeout = HealthResult(ServerHealth.UNHEALTHY, PROBE_TIMEOUT_REASON)
    manager, groups, client, dispatch, router_calls = make_manager({"http://b:8000": timeout}, unhealthy_threshold=3)
    await manager.pre_weight_sync()
    assert manager.group_states() == ["active", "active"]
    assert dispatch.calls == []

    manager._probe = lambda url: (
        HealthResult(ServerHealth.UNHEALTHY, "engine_dead") if url == "http://b:8000" else HEALTHY
    )
    groups[1].recreate = lambda **_: SlowGroup([])
    await manager.pre_weight_sync()
    assert client.server_urls == ["http://a:8000", "http://a:8001"]
    assert ("/remove_worker", "http://b:8000") in router_calls
    assert dispatch.calls == [("update", ["http://a:8000", "http://a:8001"])]
    assert manager.group_states()[1] == "restoring"
    manager._stop_event.set()
    SlowGroup.release()
    wait_restores(manager)


@pytest.mark.asyncio
async def test_restored_group_that_died_before_its_sync_is_not_registered():
    health = {"http://b:8000": HealthResult(ServerHealth.UNHEALTHY, "engine_dead")}
    manager, _, client, dispatch, _ = make_manager(health, max_failures_to_handle=3)
    poll(manager)
    wait_restores(manager)
    assert manager.group_states()[1] == "pending_weight_sync"

    health["http://b:9000"] = HealthResult(ServerHealth.UNHEALTHY, "unreachable")
    await manager.pre_weight_sync()
    assert dispatch.calls == [("update", ["http://a:8000", "http://a:8001"])]
    assert "http://b:9000" not in client.server_urls
    assert manager.num_failures == 2
    wait_restores(manager)


def test_replacement_that_fails_to_start_is_retried():
    """A replacement landing on a bad node counts as a failure and is retried."""
    unhealthy = HealthResult(ServerHealth.UNHEALTHY, "engine_dead")
    manager, groups, _, _, _ = make_manager({"http://b:8000": unhealthy}, max_failures_to_handle=2)
    attempts = []

    class FlakyGroup(FakeGroup):
        def start(self, blocking: bool = True):
            attempts.append(self)
            if len(attempts) == 1:
                raise TimeoutError("servers not ready")
            return []

        def recreate(self, placement_group_timeout_s=None):
            return FlakyGroup(["http://b:9000", "http://b:9001"])

    groups[1].recreate = lambda **_: FlakyGroup(["http://b:9000", "http://b:9001"])
    poll(manager)
    wait_restores(manager)
    assert len(attempts) == 2
    assert attempts[0].shut_down
    assert manager.num_failures == 2
    assert manager.group_states()[1] == "pending_weight_sync"


@pytest.mark.asyncio
async def test_restore_failures_beyond_budget_surface_at_weight_sync():
    unhealthy = HealthResult(ServerHealth.UNHEALTHY, "engine_dead")
    manager, groups, _, _, _ = make_manager({"http://b:8000": unhealthy})

    class BrokenGroup(FakeGroup):
        def start(self, blocking: bool = True):
            raise RuntimeError("bad node")

        def recreate(self, placement_group_timeout_s=None):
            return BrokenGroup(self.urls)

    groups[1].recreate = lambda **_: BrokenGroup(["http://b:9000"])
    poll(manager)
    wait_restores(manager)
    with pytest.raises(RuntimeError, match="Could not restore"):
        await manager.pre_weight_sync()


@pytest.mark.asyncio
async def test_several_changes_between_syncs_reach_the_workers_as_one_update():
    """Two groups fail and one comes back before the sync: the workers get the final set once."""
    health = {
        "http://a:8000": HealthResult(ServerHealth.UNHEALTHY, "engine_dead"),
        "http://b:8000": HealthResult(ServerHealth.UNHEALTHY, "engine_dead"),
    }
    manager, groups, _, dispatch, _ = make_manager(health, max_failures_to_handle=5)
    gate = threading.Event()

    class BlockedGroup(FakeGroup):
        def start(self, blocking: bool = True):
            gate.wait(timeout=10)
            return []

    groups[1].recreate = lambda **_: BlockedGroup([])
    poll(manager)
    manager._restore_threads[0].join(timeout=10)
    health.clear()
    assert manager.group_states() == ["pending_weight_sync", "restoring"]

    await manager.pre_weight_sync()
    assert dispatch.calls == [("update", ["http://a:9000", "http://a:9001"])]
    manager._stop_event.set()
    gate.set()
    wait_restores(manager)


def test_result_for_a_group_replaced_during_the_probe_is_ignored():
    """Probes run without the lock; a verdict on the old group must not fail its replacement."""
    manager, groups, _, _, router_calls = make_manager({})
    stale = {1: (FakeGroup(["http://b:7000"]), HealthResult(ServerHealth.UNHEALTHY, "engine_dead"))}
    manager._handle_results(stale, threshold=1)
    assert manager.group_states() == ["active", "active"]
    assert router_calls == []


def test_vllm_without_health_generate_fails_fast():
    """Falling back to /health would silently stop detecting hangs."""
    manager, _, _, _, _ = make_manager({})
    manager._http = SimpleNamespace(get=lambda url, params=None: SimpleNamespace(status_code=404))
    with pytest.raises(RuntimeError, match="/health_generate"):
        manager.start()
    assert manager._thread is None


@pytest.mark.asyncio
async def test_client_failover_window_starts_at_the_first_failure():
    """A request whose server dies after it ran longer than the window is still retried."""
    calls = []

    async def generate(request):
        calls.append(request)
        if len(calls) == 1:
            await asyncio.sleep(1.5)  # a long generation, then its server dies
            return web.json_response({"error": {"message": "engine dead"}}, status=500)
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    port = get_open_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        url = f"http://127.0.0.1:{port}/generate"
        client = RemoteGenerateClient(proxy_url=f"http://127.0.0.1:{port}", server_error_retry_window_s=1.0)
        no_ft = RemoteGenerateClient(proxy_url=f"http://127.0.0.1:{port}")
        try:
            assert await client._post(url, json={}) == {"ok": True}
            assert len(calls) == 2

            calls.clear()
            with pytest.raises(aiohttp.ClientResponseError):
                await no_ft._post(url, json={})
            assert len(calls) == 1, "without fault tolerance a 5xx is not retried"
        finally:
            await client.aclose()
            await no_ft.aclose()
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_replacement_on_the_failed_servers_url_still_updates_the_workers():
    """On the same node the replacement can reuse the dead server's port, so its URL is
    unchanged; the workers must still rebuild their weight sync for the new server."""
    health = {"http://b:8000": HealthResult(ServerHealth.UNHEALTHY, "engine_dead")}
    manager, groups, _, dispatch, router_calls = make_manager(health, max_failures_to_handle=3)
    groups[1].recreate = lambda **_: FakeGroup(["http://b:8000", "http://b:8001"])
    poll(manager)
    wait_restores(manager)
    health.clear()

    await manager.pre_weight_sync()
    assert dispatch.calls == [("update", ["http://a:8000", "http://a:8001", "http://b:8000", "http://b:8001"])]
    await manager.post_weight_sync()
    assert ("/add_worker", "http://b:8000") in router_calls


def test_probe_sends_vllm_timeout():
    """vLLM's probe timeout is a request parameter of /health_generate."""
    manager, _, _, _, _ = make_manager({}, health_generate_timeout_s=15.0)
    requests = []

    def get(url, params=None):
        requests.append((url, params))
        return SimpleNamespace(status_code=200)

    manager._http = SimpleNamespace(get=get)
    assert ServerHealthManager._probe(manager, "http://a:8000").health == ServerHealth.HEALTHY
    assert requests == [("http://a:8000/health_generate", {"timeout_s": 15.0})]


def test_health_check_timeout_must_exceed_vllm_probe_timeout():
    with pytest.raises(ValueError, match="health_check_timeout_s"):
        make_manager({}, health_check_timeout_s=20.0, health_generate_timeout_s=20.0)


@pytest.mark.asyncio
async def test_probe_timeout_is_expected_only_during_a_weight_sync():
    """Between pre_weight_sync and post_weight_sync a vLLM probe_timeout does not
    count against the group; before and after it does."""
    manager, _, _, _, _ = make_manager({})
    responses = iter([(503, {"reason": "probe_timeout"})] * 3)

    def get(url, params=None):
        status, body = next(responses)
        return SimpleNamespace(status_code=status, json=lambda: body)

    manager._http = SimpleNamespace(get=get)
    probe = lambda: ServerHealthManager._probe(manager, "http://a:8000").health  # noqa: E731
    assert probe() == ServerHealth.UNHEALTHY
    await manager.pre_weight_sync()
    assert probe() == ServerHealth.HEALTHY
    await manager.post_weight_sync()
    assert probe() == ServerHealth.UNHEALTHY


@pytest.mark.parametrize(
    "error, reason",
    [
        (httpx.ConnectError("refused"), "unreachable"),
        (httpx.ReadError("connection reset"), "probe_error"),
        (httpx.ReadTimeout("slow"), PROBE_TIMEOUT_REASON),
    ],
)
def test_only_a_refused_connection_is_conclusive(error, reason):
    """Transient HTTP errors are debounced like timeouts; a refused connection means the server is gone."""
    manager, _, _, _, _ = make_manager({})

    def get(url, params=None):
        raise error

    manager._http = SimpleNamespace(get=get)
    result = ServerHealthManager._probe(manager, "http://a:8000")
    assert (result.health, result.reason) == (ServerHealth.UNHEALTHY, reason)


@pytest.mark.parametrize(
    "setup, error",
    [
        ("valid", None),
        ("one_engine", "at least two inference engines"),
        ("simulated_training", "training workers"),
        ("custom_train_loop", "overrides train"),
    ],
)
def test_fault_tolerant_rollouts_reject_unsupported_setups(setup, error):
    """The manager only works where the training loop starts it and brackets every weight sync."""
    from skyrl.train.entrypoints.main_base import BasePPOExp
    from skyrl.train.trainer import RayPPOTrainer
    from tests.train.util import example_dummy_config

    class CustomLoopTrainer(RayPPOTrainer):
        def train(self):
            pass

    trainer_cls = CustomLoopTrainer if setup == "custom_train_loop" else RayPPOTrainer
    exp = object.__new__(BasePPOExp)
    exp.cfg = example_dummy_config()
    exp.cfg.trainer.placement.colocate_all = False
    exp.cfg.trainer.fault_tolerance.enabled = True
    exp.cfg.trainer.fault_tolerance.enable_inference_ft = True
    exp._server_groups = [FakeGroup(["http://a:8000"])] + (
        [] if setup == "one_engine" else [FakeGroup(["http://b:8000"])]
    )
    exp._inference_router = object()
    trainer = object.__new__(trainer_cls)
    trainer.dispatch = object() if setup == "simulated_training" else FakeDispatch()
    client = SimpleNamespace(proxy_url="http://router:30000", server_urls=["http://a:8000", "http://b:8000"])

    if error is None:
        exp._maybe_attach_server_health_manager(trainer, client)
        assert isinstance(trainer.server_health_manager, ServerHealthManager)
    else:
        with pytest.raises(ValueError, match=error):
            exp._maybe_attach_server_health_manager(trainer, client)


def test_group_result_is_its_worst_server():
    """A group with a sleeping server stays active; one unhealthy server fails the whole group."""
    sleeping = HealthResult(ServerHealth.HEALTHY, "sleeping")
    dead = HealthResult(ServerHealth.UNHEALTHY, "engine_dead")
    manager, _, _, _, _ = make_manager({"http://a:8000": sleeping, "http://b:8001": dead})
    results = manager._check_health()
    assert results[0][1] == sleeping
    assert results[1][1] == dead


class _SyncManager:
    def __init__(self, replacement_joins: bool, pre_delay_s: float = 0.0):
        self.replacement_joins = replacement_joins
        self.pre_delay_s = pre_delay_s
        self.calls = []

    async def pre_weight_sync(self):
        self.calls.append("pre")
        await asyncio.sleep(self.pre_delay_s)
        return self.replacement_joins

    async def post_weight_sync(self):
        self.calls.append("post")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "weight_sync_timeout_s, replacement_joins, pre_delay_s, sync_delay_s, times_out",
    [
        pytest.param(None, False, 0.0, 0.3, True, id="default-budget"),
        pytest.param(None, True, 0.0, 0.3, False, id="replacement-catching-up-is-not-bounded"),
        pytest.param(None, True, 0.3, 0.0, True, id="server-update-is-bounded"),
        pytest.param(3600.0, False, 0.0, 0.3, False, id="user-timeout-is-used-instead"),
    ],
)
async def test_weight_sync_budget(
    monkeypatch, weight_sync_timeout_s, replacement_joins, pre_delay_s, sync_delay_s, times_out
):
    """Without trainer.weight_sync_timeout_s a hung sync fails the run instead of blocking it, except
    for the sync in which a replacement joins, which may first replay many weight versions."""
    from skyrl.backends.skyrl_train.inference_servers import health_manager
    from skyrl.train.trainer import RayPPOTrainer
    from skyrl.train.utils.deadline import WeightSyncTimeoutError

    monkeypatch.setattr(health_manager, "WEIGHT_SYNC_TIMEOUT_S", 0.05)

    async def slow_sync():
        await asyncio.sleep(sync_delay_s)

    trainer = object.__new__(RayPPOTrainer)
    trainer.cfg = SimpleNamespace(trainer=SimpleNamespace(weight_sync_timeout_s=weight_sync_timeout_s))
    trainer.global_step = 1
    trainer.dispatch = SimpleNamespace(save_weights_for_sampler=slow_sync)
    trainer.server_health_manager = _SyncManager(replacement_joins, pre_delay_s)

    if times_out:
        with pytest.raises(WeightSyncTimeoutError):
            await trainer._sync_weights_with_fault_tolerance()
        assert trainer.server_health_manager.calls == ["pre"]
    else:
        await trainer._sync_weights_with_fault_tolerance()
        assert trainer.server_health_manager.calls == ["pre", "post"]
