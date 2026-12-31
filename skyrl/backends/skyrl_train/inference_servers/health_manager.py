"""Fault tolerant rollouts: monitor inference server groups and replace failed ones.

A server group is one engine: ``data_parallel_size`` vLLM servers that step together
(DP ranks of one MoE engine share collectives), so a failure of any server takes the
whole group out. The manager:

1. polls every server's ``/health_generate`` (vLLM's generation readiness check)
   from a background thread and classifies the result;
2. on a failed group: removes its servers from the router and from the inference
   client right away, tears the group down and brings a replacement up on a fresh
   placement group;
3. at the next weight sync (:meth:`pre_weight_sync`) sends the training workers the
   current server set, so the replacement receives that sync, and only after it
   (:meth:`post_weight_sync`) registers the replacement with the router, so it never
   serves stale weights.

Training workers are only called from :meth:`pre_weight_sync`, which the trainer
runs at a known point; the background thread never calls into them.
"""

import asyncio
import enum
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import httpx
import ray
from loguru import logger

from skyrl.backends.skyrl_train.inference_servers.server_group import ServerGroup

if TYPE_CHECKING:
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
        RemoteInferenceClient,
    )
    from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch
    from skyrl.train.config import FaultToleranceConfig


class ServerHealth(enum.Enum):
    # Includes servers that are not ready on purpose (paused or asleep, or busy in a
    # weight sync); ``HealthResult.reason`` says which.
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"


@dataclass
class HealthResult:
    health: ServerHealth
    reason: str
    detail: Dict[str, Any] = field(default_factory=dict)


HEALTH_ENDPOINT = "/health_generate"

# vLLM's not-ready reason when an engine rank did not answer within ``timeout_s``:
# its busy loop is blocked, by a hung forward or collective, or by one long step.
VLLM_PROBE_TIMEOUT_REASON = "probe_timeout"
# Our own HTTP probe timed out, which a busy API server can also cause.
PROBE_TIMEOUT_REASON = "timeout"
# The probe failed with a transient HTTP error (e.g. a reset connection) or an
# unparsable answer. A refused connection is ``unreachable`` instead.
PROBE_ERROR_REASON = "probe_error"
# Inconclusive failures, debounced over ``unhealthy_threshold`` polls. Every other
# failure is conclusive.
DEBOUNCED_REASONS = frozenset({PROBE_TIMEOUT_REASON, PROBE_ERROR_REASON, VLLM_PROBE_TIMEOUT_REASON})
# Bounds the teardown of a failed group, whose actors may be dead or stuck.
GROUP_SHUTDOWN_TIMEOUT_S = 60.0
# Bounds a weight sync between the manager's hooks when ``trainer.weight_sync_timeout_s`` is unset: the
# manager does not replace servers during a sync, so a hung sync would otherwise block training.
WEIGHT_SYNC_TIMEOUT_S = 600.0


def classify_health_response(
    status: Optional[int], body: Dict[str, Any], weight_sync_in_progress: bool = False
) -> HealthResult:
    """Map a ``/health_generate`` response to a health verdict.

    ``status`` is None when the server was unreachable. During a weight sync the
    EngineCore is busy in the weight update and cannot answer the probe, so
    ``probe_timeout`` is expected then. A sync that hangs is not replaced here: the
    trainer is blocked in it until its weight-sync timeout.
    """
    if status is None:
        return HealthResult(ServerHealth.UNHEALTHY, "unreachable", body)
    if status == 200:
        return HealthResult(ServerHealth.HEALTHY, "ready")
    reason = body.get("reason", f"http_{status}")
    if reason == "sleeping" or (weight_sync_in_progress and reason == VLLM_PROBE_TIMEOUT_REASON):
        return HealthResult(ServerHealth.HEALTHY, reason, body)
    return HealthResult(ServerHealth.UNHEALTHY, reason, body)


class GroupState(enum.Enum):
    # Registered with the router and the training workers.
    ACTIVE = "active"
    # Failed; being torn down and brought up again.
    RESTORING = "restoring"
    # Up, but waiting for the next weight sync before taking traffic.
    PENDING_WEIGHT_SYNC = "pending_weight_sync"
    # Sent to the training workers in pre_weight_sync; added to the router in
    # post_weight_sync.
    SYNCED = "synced"


@dataclass
class _Group:
    group: ServerGroup
    state: GroupState = GroupState.ACTIVE
    consecutive_unhealthy: int = 0
    last_result: Optional[HealthResult] = None


class ServerHealthManager:
    """Monitor server groups and replace failed ones.

    Args:
        server_groups: The engines' server groups, in engine order.
        router_url: Base URL of the vllm-router (``/add_worker``, ``/remove_worker``).
        worker_dispatch: The trainer's ``WorkerDispatch``; receives
            ``set_servers_for_next_sync`` from :meth:`pre_weight_sync`.
        inference_client: The driver's ``RemoteInferenceClient``; its ``server_urls``
            (pause/resume and sleep/wake fan-out) is kept equal to the servers of
            non-failed groups.
        ft_cfg: ``trainer.fault_tolerance`` config.
        group_factory: Builds a fresh, unstarted replacement for a failed group.
            Defaults to :meth:`ServerGroup.recreate`, whose placement group wait is
            bounded by ``timeout_to_restore_servers_in_s``.
    """

    def __init__(
        self,
        server_groups: List[ServerGroup],
        router_url: str,
        worker_dispatch: "WorkerDispatch",
        inference_client: "RemoteInferenceClient",
        ft_cfg: "FaultToleranceConfig",
        group_factory: Optional[Callable[[ServerGroup], ServerGroup]] = None,
    ):
        self._server_groups = [_Group(g) for g in server_groups]
        self._router_url = router_url.rstrip("/")
        self._worker_dispatch = worker_dispatch
        self._inference_client = inference_client
        self._cfg = ft_cfg
        self._group_factory = group_factory or (
            lambda g: g.recreate(placement_group_timeout_s=ft_cfg.timeout_to_restore_servers_in_s)
        )
        # Guards group state and the inference client's server list; shared by the
        # polling thread, restore threads and the trainer's weight-sync hooks.
        # Never held across health probes, which can take health_check_timeout_s.
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._restore_threads: Dict[int, threading.Thread] = {}
        if ft_cfg.health_check_timeout_s <= ft_cfg.health_generate_timeout_s:
            raise ValueError(
                "trainer.fault_tolerance.health_check_timeout_s must exceed health_generate_timeout_s, "
                "the time vLLM may take to answer a /health_generate probe."
            )
        self._http = httpx.Client(timeout=ft_cfg.health_check_timeout_s)
        self._probe_params = {"timeout_s": ft_cfg.health_generate_timeout_s}
        self._num_failures = 0
        self._fatal_error: Optional[BaseException] = None
        # Set when a group leaves or (re)joins, so the next pre_weight_sync updates the
        # training workers. Not derived from URLs: a replacement can come back on the
        # failed server's URL (same node, freed port) but is a new server to sync to.
        self._workers_stale = False
        # Between pre_weight_sync and post_weight_sync; see classify_health_response.
        self._weight_sync_in_progress = False

    # ------------------------------------------------------------------ status

    @property
    def num_failures(self) -> int:
        return self._num_failures

    def group_states(self) -> List[str]:
        return [g.state.value for g in self._server_groups]

    def raise_if_fatal(self) -> None:
        """Re-raise a failure the manager could not handle (e.g. retry budget spent)."""
        if self._fatal_error is not None:
            raise self._fatal_error

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._require_health_endpoint()
        if self._thread is None:
            self._thread = threading.Thread(target=self.run, name="ServerHealthManager", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._cfg.health_check_timeout_s + 5)
            self._thread = None

    def _require_health_endpoint(self) -> None:
        """Fail fast on a vLLM without ``/health_generate``.

        Falling back to ``/health`` would still catch dead servers but silently miss hangs.
        """
        for g in self._server_groups:
            for url in g.group.get_server_urls():
                try:
                    status = self._http.get(f"{url}{HEALTH_ENDPOINT}", params=self._probe_params).status_code
                except httpx.HTTPError:
                    continue
                if status == 404:
                    raise RuntimeError(
                        f"Inference server {url} has no {HEALTH_ENDPOINT} endpoint; fault-tolerant "
                        "rollouts need vLLM 0.35.0 or newer."
                    )

    def run(self) -> None:
        """Background loop: poll server health and replace failed groups."""
        while not self._stop_event.is_set():
            try:
                self._check_and_handle(self._cfg.unhealthy_threshold)
            except Exception as e:  # noqa: BLE001 - surfaced via raise_if_fatal
                logger.exception(f"ServerHealthManager: fatal error: {e}")
                self._fatal_error = e
                return
            self._stop_event.wait(self._cfg.server_poll_interval_s)

    # --------------------------------------------------------------- polling

    def _probe(self, url: str) -> HealthResult:
        try:
            resp = self._http.get(f"{url}{HEALTH_ENDPOINT}", params=self._probe_params)
            body = {} if resp.status_code == 200 else resp.json()
            return classify_health_response(resp.status_code, body or {}, self._weight_sync_in_progress)
        except httpx.TimeoutException as e:
            return HealthResult(ServerHealth.UNHEALTHY, PROBE_TIMEOUT_REASON, {"error": repr(e)})
        except httpx.ConnectError as e:
            return classify_health_response(None, {"error": repr(e)})
        except (httpx.HTTPError, ValueError) as e:
            return HealthResult(ServerHealth.UNHEALTHY, PROBE_ERROR_REASON, {"error": repr(e)})

    def _check_health(self) -> Dict[int, Tuple[ServerGroup, HealthResult]]:
        """Probe every group that is up; a group's result is its worst server's.

        Takes the lock only to snapshot the groups, so the weight-sync hooks never
        wait on probes. Returns ``{group index: (probed ServerGroup, result)}``;
        restoring groups are skipped.
        """
        with self._lock:
            probed = {
                i: (g.group, g.group.get_server_urls())
                for i, g in enumerate(self._server_groups)
                if g.state != GroupState.RESTORING
            }
        flat = [u for _, urls in probed.values() for u in urls]
        with ThreadPoolExecutor(max_workers=max(1, len(flat))) as pool:
            by_url = dict(zip(flat, pool.map(self._probe, flat)))
        results = {}
        for i, (group, urls) in probed.items():
            server_results = [by_url[u] for u in urls]
            results[i] = (
                group,
                next(
                    (r for r in server_results if r.health == ServerHealth.UNHEALTHY),
                    next((r for r in server_results if r.reason != "ready"), server_results[0]),
                ),
            )
        return results

    def _check_and_handle(self, threshold: int) -> None:
        """One poll: probe without the lock, then act on the results under it.

        Inconclusive failures (:data:`DEBOUNCED_REASONS`) need ``threshold``
        consecutive misses; any other failure replaces the group right away.
        """
        results = self._check_health()
        with self._lock:
            self._handle_results(results, threshold)

    def _handle_results(self, results: Dict[int, Tuple[ServerGroup, HealthResult]], threshold: int) -> None:
        for i, (group, result) in results.items():
            g = self._server_groups[i]
            if g.group is not group or g.state == GroupState.RESTORING:
                # Failed or replaced while we were probing.
                continue
            g.last_result = result
            if result.health != ServerHealth.UNHEALTHY:
                g.consecutive_unhealthy = 0
                continue
            g.consecutive_unhealthy += 1
            needed = threshold if result.reason in DEBOUNCED_REASONS else 1
            logger.warning(
                f"ServerHealthManager: group {i} unhealthy "
                f"({g.consecutive_unhealthy}/{needed}): {result.reason} {result.detail}"
            )
            if g.consecutive_unhealthy >= needed:
                self._fail_group(i)

    # --------------------------------------------------- deregister / restart

    def _count_failure(self, what: str) -> None:
        self._num_failures += 1
        if self._num_failures > self._cfg.max_failures_to_handle:
            self._fatal_error = RuntimeError(
                f"{what}; {self._num_failures} failures exceed "
                f"trainer.fault_tolerance.max_failures_to_handle={self._cfg.max_failures_to_handle}"
            )
            raise self._fatal_error

    def _fail_group(self, server_group_id: int) -> None:
        # Drop and shut down the group even past the failure budget, so a hung group
        # cannot hold rollouts until the run fails at the next weight sync.
        self._deregister(server_group_id)
        try:
            self._count_failure(f"Inference server group {server_group_id} failed")
            logger.error(f"ServerHealthManager: replacing group {server_group_id} (failure {self._num_failures})")
        finally:
            thread = threading.Thread(
                target=self._restart, args=(server_group_id,), name=f"restore-group-{server_group_id}", daemon=True
            )
            self._restore_threads[server_group_id] = thread
            thread.start()

    def _deregister(self, server_group_id: int) -> None:
        """Deregister all servers of the group from the router and the inference client.

        The training workers drop them at the next weight sync (:meth:`pre_weight_sync`).
        """
        g = self._server_groups[server_group_id]
        urls = g.group.get_server_urls()
        if g.state == GroupState.ACTIVE:
            self._router_call("/remove_worker", urls)
        if g.state in (GroupState.ACTIVE, GroupState.SYNCED):
            self._workers_stale = True
        # Replace rather than mutate: the trainer's event loop may be iterating it.
        self._inference_client.server_urls = [u for u in self._inference_client.server_urls if u not in urls]
        g.state = GroupState.RESTORING

    def _restart(self, server_group_id: int) -> None:
        """Tear the group down and bring a replacement up; runs in its own thread.

        A replacement that fails to start or times out counts as a failure and is
        retried until ``max_failures_to_handle`` is exceeded.
        """
        g = self._server_groups[server_group_id]
        old = g.group
        self._shutdown_quietly(old)
        start = time.monotonic()
        while True:
            if self._stop_event.is_set() or self._fatal_error is not None:
                return
            replacement = None
            try:
                replacement = self._group_factory(old)
                self._start_group(replacement, self._cfg.timeout_to_restore_servers_in_s)
                break
            except Exception as e:  # noqa: BLE001 - e.g. a bad node or PG timeout
                logger.error(f"ServerHealthManager: replacement for group {server_group_id} failed to start: {e!r}")
                if replacement is not None:
                    self._shutdown_quietly(replacement)
                with self._lock:
                    try:
                        self._count_failure(f"Could not restore inference server group {server_group_id}")
                    except RuntimeError:
                        return
                old = replacement or old
        with self._lock:
            g.group = replacement
            g.consecutive_unhealthy = 0
            g.state = GroupState.PENDING_WEIGHT_SYNC
        logger.info(
            f"ServerHealthManager: group {server_group_id} restored in {time.monotonic() - start:.0f}s "
            f"({replacement.get_server_urls()}); waiting for the next weight sync"
        )

    @staticmethod
    def _start_group(group: ServerGroup, timeout_s: float) -> None:
        start = time.monotonic()
        refs = group.start(blocking=False)
        if refs:
            remaining = max(0.0, timeout_s - (time.monotonic() - start))
            _, not_ready = ray.wait(refs, num_returns=len(refs), timeout=remaining)
            if not_ready:
                raise TimeoutError(f"servers not ready after {timeout_s}s")
            ray.get(refs)

    @staticmethod
    def _shutdown_quietly(group: ServerGroup) -> None:
        try:
            group.shutdown(timeout_s=GROUP_SHUTDOWN_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - best effort
            logger.warning(f"ServerHealthManager: shutdown raised {e!r}")

    def _router_call(self, endpoint: str, urls: List[str]) -> None:
        for url in urls:
            try:
                resp = self._http.post(f"{self._router_url}{endpoint}", params={"url": url}, timeout=60)
                if resp.status_code >= 400:
                    logger.warning(f"router {endpoint} {url}: {resp.status_code} {resp.text[:200]}")
            except httpx.HTTPError as e:
                logger.warning(f"router {endpoint} {url}: {e!r}")

    # --------------------------------------------------- weight sync boundary

    def _register_for_weight_sync(self, server_group_id: int) -> None:
        """Add a restored group to the inference client; it receives the coming sync."""
        g = self._server_groups[server_group_id]
        urls = g.group.get_server_urls()
        current = self._inference_client.server_urls
        self._inference_client.server_urls = current + [u for u in urls if u not in current]
        g.state = GroupState.SYNCED
        self._workers_stale = True

    def _register_for_generation(self, server_group_id: int) -> None:
        g = self._server_groups[server_group_id]
        self._router_call("/add_worker", g.group.get_server_urls())
        g.state = GroupState.ACTIVE
        logger.info(f"ServerHealthManager: group {server_group_id} re-registered with the router")

    async def pre_weight_sync(self) -> bool:
        """Call before a weight sync.

        Health-checks every group that is up, so a group that failed since the last
        poll is dropped before the sync's fan-out reaches it, then hands the training
        workers the server set for this sync (``set_servers_for_next_sync``; the sync
        switches them inside its generation pause). Raises if the failure budget is spent.

        Returns:
            Whether a replacement group receives its first weights in this sync.
        """
        return await asyncio.to_thread(self._pre_weight_sync)

    def _pre_weight_sync(self) -> bool:
        self.raise_if_fatal()
        self._check_and_handle(self._cfg.unhealthy_threshold)
        with self._lock:
            self.raise_if_fatal()
            replacement_joins = False
            for i, g in enumerate(self._server_groups):
                if g.state == GroupState.PENDING_WEIGHT_SYNC:
                    self._register_for_weight_sync(i)
                    replacement_joins = True
            if self._workers_stale:
                target = [
                    u
                    for g in self._server_groups
                    if g.state in (GroupState.ACTIVE, GroupState.SYNCED)
                    for u in g.group.get_server_urls()
                ]
                # The inference world size is cached on the client; it changed.
                self._inference_client._world_size = None
                logger.info(f"ServerHealthManager: weight sync servers changed: now {target}")
                self._worker_dispatch.set_servers_for_next_sync(target)
                self._workers_stale = False
            self._weight_sync_in_progress = True
            return replacement_joins

    async def post_weight_sync(self) -> None:
        """Call after a weight sync: groups that received it start taking traffic."""
        await asyncio.to_thread(self._post_weight_sync)

    def _post_weight_sync(self) -> None:
        with self._lock:
            self._weight_sync_in_progress = False
            for i, g in enumerate(self._server_groups):
                if g.state == GroupState.SYNCED:
                    self._register_for_generation(i)
