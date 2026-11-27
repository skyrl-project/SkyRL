"""GPU test for fault-tolerant rollouts: a failed server group is replaced while
generation continues.

Two single-GPU server groups (internal placement groups) behind the router. While a
steady request load runs through ``RemoteInferenceClient``, one group's server actor
is killed. The ``ServerHealthManager`` must deregister it, bring a replacement up on
a fresh placement group, register it with the trainer at the next ``pre_weight_sync``
and with the router only after ``post_weight_sync``; no request may fail.

A second test checks the routing property fault tolerance relies on: under
``sticky_least_loaded``, removing a server and adding one back only moves the
sessions of the removed server.

Run:
    uv run --isolated --extra dev --extra fsdp pytest \
        tests/backends/skyrl_train/gpu/gpu_ci/inference_servers/test_server_health_manager.py -v -s
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import ray
from vllm_router.router_args import RouterArgs

from skyrl.backends.skyrl_train.inference_servers.common import get_open_port
from skyrl.backends.skyrl_train.inference_servers.health_manager import (
    ServerHealthManager,
)
from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteInferenceClient,
)
from skyrl.backends.skyrl_train.inference_servers.server_group import ServerGroup
from skyrl.backends.skyrl_train.inference_servers.setup import (
    FAULT_TOLERANT_ROUTER_POLICY,
)
from skyrl.backends.skyrl_train.inference_servers.vllm_router import VLLMRouter
from skyrl.train.config import FaultToleranceConfig
from skyrl.utils.tok import get_tokenizer
from tests.backends.skyrl_train.gpu.gpu_ci.inference_servers.test_inference_server_group import (
    make_vllm_cli_args,
    wait_for_url,
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

if not hasattr(pytest.importorskip("vllm.entrypoints.serve.instrumentator.health"), "health_generate"):
    pytest.skip("the installed vLLM does not serve /health_generate", allow_module_level=True)


def router_workers(router_url: str) -> set:
    resp = httpx.get(f"{router_url}/list_workers", timeout=10.0)
    resp.raise_for_status()
    return set(resp.json().get("urls", []))


class RecordingDispatch:
    """Stands in for ``WorkerDispatch``: no trainer here, just record the calls."""

    def __init__(self):
        self.calls = []

    def update_servers(self, urls):
        self.calls.append(("update", list(urls)))


async def wait_until(predicate, timeout: float, interval: float = 1.0) -> bool:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return False


@pytest.mark.asyncio
async def test_failed_server_group_is_replaced_without_failing_requests(ray_init_fixture):
    # Built by hand rather than with InferenceEngineState: fault tolerance needs one
    # internal placement group per server group, so a group can be replaced alone.
    cli_args = make_vllm_cli_args(MODEL, tp_size=1)
    groups = [ServerGroup(cli_args=cli_args, num_servers=1, start_port=get_open_port()) for _ in range(2)]
    for g in groups:
        g.start()
    server_urls = [u for g in groups for u in g.get_server_urls()]
    for url in server_urls:
        assert wait_for_url(url)

    router = VLLMRouter(
        RouterArgs(worker_urls=server_urls, host="0.0.0.0", port=get_open_port(), policy=FAULT_TOLERANT_ROUTER_POLICY)
    )
    router_url = router.start()
    assert wait_for_url(router_url)

    client = RemoteInferenceClient(
        proxy_url=router_url,
        server_urls=list(server_urls),
        model_name=MODEL,
        data_parallel_size=1,
        tokenizer=get_tokenizer(MODEL),
        server_error_retry_window_s=600,
    )
    ft_cfg = FaultToleranceConfig(
        enabled=True,
        enable_inference_ft=True,
        server_poll_interval_s=2.0,
        max_failures_to_handle=2,
        timeout_to_restore_servers_in_s=600,
    )
    dispatch = RecordingDispatch()
    manager = ServerHealthManager(groups, router_url, dispatch, client, ft_cfg)
    manager.start()

    results = {"ok": 0, "failed": 0}
    stop = asyncio.Event()

    async def load():
        while not stop.is_set():
            try:
                out = await client.completion(
                    {"json": {"prompt": "Count to five:", "max_tokens": 32, "temperature": 0.0}}
                )
                assert out["choices"][0]["text"] is not None
                results["ok"] += 1
            except Exception as e:  # noqa: BLE001 - counted and asserted below
                print(f"request failed: {e!r}")
                results["failed"] += 1

    load_tasks = [asyncio.create_task(load()) for _ in range(8)]
    try:
        await asyncio.sleep(5)
        failed_urls = groups[1].get_server_urls()
        t_kill = time.monotonic()
        # The injected fault: the group's server actor dies.
        for actor in groups[1].get_actors():
            ray.kill(actor)

        assert await wait_until(lambda: manager.group_states()[1] == "restoring", timeout=60)
        t_detect = time.monotonic() - t_kill
        assert not (router_workers(router_url) & set(failed_urls)), "failed servers still routed"
        assert client.server_urls == groups[0].get_server_urls()

        assert await wait_until(lambda: manager.group_states()[1] == "pending_weight_sync", timeout=600)
        t_restore = time.monotonic() - t_kill
        new_urls = manager._server_groups[1].group.get_server_urls()
        assert not (router_workers(router_url) & set(new_urls)), "replacement routed before weight sync"

        # Weight-sync boundary: the trainer's sync set becomes the survivors plus the
        # replacement, then the replacement becomes routable.
        await manager.pre_weight_sync()
        assert dispatch.calls == [("update", groups[0].get_server_urls() + new_urls)]
        assert set(client.server_urls) == set(groups[0].get_server_urls()) | set(new_urls)
        await manager.post_weight_sync()
        assert set(new_urls) <= router_workers(router_url)
        assert manager.group_states() == ["active", "active"]

        ok_before = results["ok"]
        await asyncio.sleep(10)
        assert results["ok"] > ok_before, "no progress after re-registration"
        print(f"detect={t_detect:.1f}s restore={t_restore:.1f}s results={results}")
    finally:
        stop.set()
        await asyncio.gather(*load_tasks, return_exceptions=True)
        manager.stop()
        await client.teardown()
        router.shutdown()
        for g in [manager._server_groups[0].group, manager._server_groups[1].group]:
            g.shutdown()

    assert results["failed"] == 0, results


def server_load(url: str) -> int:
    return httpx.get(f"{url}/load", timeout=10.0).json()["server_load"]


def serving_server(router_url: str, server_urls, session_id: str) -> str:
    """Send one request for ``session_id`` through the router; return the server that ran it.

    The request is long (``ignore_eos``) and the server is the one whose ``/load`` (in-flight
    requests, needs ``--enable-server-load-tracking``) is non-zero while it runs.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(
        httpx.post,
        f"{router_url}/v1/completions",
        json={"model": MODEL, "prompt": "Hi", "max_tokens": 512, "ignore_eos": True, "temperature": 0.0},
        headers={"X-Session-ID": session_id},
        timeout=120.0,
    )
    seen = set()
    while not future.done():
        seen |= {u for u in server_urls if server_load(u) > 0}
        time.sleep(0.02)
    future.result().raise_for_status()
    pool.shutdown()
    assert len(seen) == 1, f"{session_id}: in flight on {seen}"
    return seen.pop()


@pytest.mark.parametrize("policy", [FAULT_TOLERANT_ROUTER_POLICY, "consistent_hash"])
def test_router_keeps_healthy_sessions_across_remove_and_add(ray_init_fixture, policy):
    """Removing a server moves only its sessions; adding one back moves none under
    sticky_least_loaded. consistent_hash is run for contrast and only reported."""
    cli_args = make_vllm_cli_args(MODEL, tp_size=1)
    cli_args.enable_server_load_tracking = True
    groups = [ServerGroup(cli_args=cli_args, num_servers=1, start_port=get_open_port()) for _ in range(3)]
    for g in groups:
        g.start()
    urls = [u for g in groups for u in g.get_server_urls()]
    for url in urls:
        assert wait_for_url(url)
    router = VLLMRouter(RouterArgs(worker_urls=urls, host="0.0.0.0", port=get_open_port(), policy=policy))
    router_url = router.start()
    assert wait_for_url(router_url)
    sessions = [f"session-{i}" for i in range(12)]
    try:
        before = {s: serving_server(router_url, urls, s) for s in sessions}
        removed = urls[2]
        httpx.post(f"{router_url}/remove_worker", params={"url": removed}, timeout=60).raise_for_status()
        after_remove = {s: serving_server(router_url, urls[:2], s) for s in sessions}
        httpx.post(f"{router_url}/add_worker", params={"url": removed}, timeout=60).raise_for_status()
        after_add = {s: serving_server(router_url, urls, s) for s in sessions}

        healthy = [s for s in sessions if before[s] != removed]
        moved_on_remove = [s for s in healthy if after_remove[s] != before[s]]
        moved_on_add = [s for s in sessions if after_add[s] != after_remove[s]]
        print(
            f"policy={policy}: {len(healthy)}/{len(sessions)} sessions on healthy servers; "
            f"moved on remove={len(moved_on_remove)}, moved on add={len(moved_on_add)}; "
            f"per-server={ {u: list(before.values()).count(u) for u in urls} }"
        )
        assert len(set(before.values())) == 3, "sessions should spread over all servers"
        if policy == FAULT_TOLERANT_ROUTER_POLICY:
            assert moved_on_remove == [], moved_on_remove
            assert moved_on_add == [], moved_on_add
    finally:
        router.shutdown()
        for g in groups:
            g.shutdown()
