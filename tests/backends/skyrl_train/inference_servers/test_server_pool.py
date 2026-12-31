"""CPU tests for ServerActorPool."""

import time

import pytest
import ray

from skyrl.backends.skyrl_train.inference_servers.server_pool import ServerActorPool


@ray.remote(num_cpus=0)
class _ServerActor:
    def __init__(self, shutdown_behaviour: str):
        self._shutdown_behaviour = shutdown_behaviour

    def shutdown(self) -> None:
        if self._shutdown_behaviour == "raise":
            raise RuntimeError("shutdown failed")
        if self._shutdown_behaviour == "hang":
            time.sleep(3600)

    def ping(self) -> bool:
        return True


def test_shutdown_kills_every_actor_even_if_one_fails_or_hangs():
    """A failed group's actors can be dead or stuck; all of them still release their GPUs."""
    actors = [_ServerActor.remote(b) for b in ("ok", "raise", "hang")]
    ray.get([a.ping.remote() for a in actors])

    ServerActorPool(actors).shutdown(timeout_s=2)

    for actor in actors:
        _wait_until_dead(actor)


def _wait_until_dead(actor, timeout_s: float = 30) -> None:
    """``ray.kill`` is asynchronous: a call made right after it can still run."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            ray.get(actor.ping.remote(), timeout=5)
        except ray.exceptions.RayActorError:
            return
        except ray.exceptions.GetTimeoutError:
            pass
        time.sleep(0.1)
    pytest.fail(f"{actor} still alive {timeout_s}s after shutdown")
