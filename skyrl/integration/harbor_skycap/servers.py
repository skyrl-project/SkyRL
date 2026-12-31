"""A pool of skycap servers, one Ray actor each.

Each actor runs one server (``skycap.CaptureService``) on a port it picks itself, so
servers never collide, and advertises its node's address. The actors sit in one
placement group whose strategy is configurable: ``SPREAD`` by default, so one
node going away takes one server rather than all of them. The generator spreads
trajectories over the pool's URLs round-robin.

With an exposure (``skycap.exposure``), each server also serves its harness
routes to agents inside remote sandboxes: the actor builds its own ``Exposure``
from the name and kwargs, and skycap opens and closes it with the server.
"""

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import ray
from loguru import logger
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from skyrl.backends.skyrl_train.inference_servers.common import (
    default_bind_host,
    get_node_ip,
)


@dataclass
class ExternalCompletions:
    """An external inference service that skycap calls through ``/v1/completions`` instead of SkyRL's router
    (``generator.inference_engine.external_*``)."""

    api_key_env: Optional[str] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)
    lora_uri_field: Optional[str] = None


@ray.remote(num_cpus=0)
class SkycapServerActor:
    def __init__(
        self,
        settings: Dict[str, Any],
        record_dir: Optional[str],
        ttl: float,
        exposure: Optional[Tuple[str, Dict[str, Any]]] = None,
        sample_support_logprobs: bool = False,
        external: Optional[ExternalCompletions] = None,
    ) -> None:
        from skycap import CaptureService
        from skycap.exposure import load_exposure

        from .engine import CompletionsEngine, SkyRLEngine

        node_ip = get_node_ip()
        if external is None:
            self.engine = SkyRLEngine(sample_support_logprobs=sample_support_logprobs)
        else:
            self.engine = CompletionsEngine(extra_body=external.extra_body, lora_uri_field=external.lora_uri_field)
            if external.api_key_env:
                # Read here, so the token is in no actor argument.
                if not os.environ.get(external.api_key_env):
                    raise RuntimeError(
                        f"Environment variable {external.api_key_env} (inference API key) is not set on {node_ip}"
                    )
                settings = {**settings, "api_key": os.environ[external.api_key_env]}
        self.service = CaptureService(
            mode="tokens",
            engine=self.engine,
            record_dir=record_dir,
            ttl=ttl,
            host=default_bind_host(node_ip),
            port=0,
            advertise_host=node_ip,
            exposure=load_exposure(exposure[0], **exposure[1]) if exposure is not None else None,
            **settings,
        )

    def start(self) -> str:
        return self.service.start()

    def stop(self, timeout: float) -> bool:
        return self.service.stop(timeout)

    def set_lora_uri(self, uri: str) -> None:
        self.engine.lora_uri = uri


@dataclass
class SkycapServers:
    """The running pool. ``urls`` is what the generator is given."""

    actors: List[Any]
    urls: List[str]
    pg: Any
    stop_timeout: float = 600.0
    _stopped: bool = field(default=False, repr=False)

    async def set_lora_uri(self, uri: str) -> None:
        """Make every server's model calls from now on name the adapter at ``uri`` (``ExternalCompletions``)."""
        await asyncio.gather(*[actor.set_lora_uri.remote(uri) for actor in self.actors])

    def stop(self) -> None:
        """Stop every server, writing the trajectories still in memory. Idempotent."""
        if self._stopped:
            return
        self._stopped = True
        flushed = ray.get([actor.stop.remote(self.stop_timeout) for actor in self.actors])
        for url, done in zip(self.urls, flushed):
            if not done:
                logger.error(f"skycap at {url} did not finish writing its trajectories within {self.stop_timeout}s")
        for actor in self.actors:
            ray.kill(actor)
        remove_placement_group(self.pg)


def start_servers(
    settings: Dict[str, Any],
    *,
    num_servers: int,
    num_cpus_per_server: float,
    placement_strategy: str,
    resources_per_server: Optional[Dict[str, float]] = None,
    record_dir: Optional[str],
    ttl: float,
    exposure: Optional[str] = None,
    exposure_kwargs: Optional[Dict[str, Any]] = None,
    sample_support_logprobs: bool = False,
    external: Optional[ExternalCompletions] = None,
) -> SkycapServers:
    """``num_servers`` skycap servers in token mode, in front of SkyRL's router.

    ``settings`` are ``skycap.CaptureService``'s options (``upstream_url``, ``tokenizer``, sampling, ...).
    ``exposure`` names a ``skycap.exposure`` way in for agents in remote sandboxes, built in each actor
    with ``exposure_kwargs``; for ``external_host``, server ``i`` gets ``port + i``.
    ``resources_per_server`` are custom Ray resources each server also reserves, to choose its nodes.
    ``sample_support_logprobs`` asks the engine for the sampler's logprob of each support member.
    ``external`` calls an external service's ``/v1/completions`` at ``upstream_url`` instead of the router.
    """
    if num_servers < 1:
        raise ValueError("skycap.num_servers must be at least 1")
    bundle = {"CPU": num_cpus_per_server, **(resources_per_server or {})}
    pg = placement_group([bundle] * num_servers, strategy=placement_strategy)
    ray.get(pg.ready())
    actors = [
        SkycapServerActor.options(
            num_cpus=num_cpus_per_server,
            scheduling_strategy=PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=i),
        ).remote(
            settings, record_dir, ttl, exposure_for(exposure, exposure_kwargs, i), sample_support_logprobs, external
        )
        for i in range(num_servers)
    ]
    try:
        urls = ray.get([actor.start.remote() for actor in actors])
    except BaseException:
        # A server or its exposure failed to start. Killing the actors takes their tunnels with them
        # (skycap ties cloudflared to its server's process); nothing was handed out yet, so nothing is lost.
        for actor in actors:
            ray.kill(actor)
        remove_placement_group(pg)
        raise
    logger.info(f"skycap serving at {urls}" + (f", exposed by {exposure}" if exposure else ""))
    return SkycapServers(actors=actors, urls=urls, pg=pg)


def exposure_for(
    exposure: Optional[str], kwargs: Optional[Dict[str, Any]], index: int
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Server ``index``'s exposure, as the name and kwargs its actor builds it from."""
    if exposure is None:
        return None
    kwargs = dict(kwargs or {})
    if exposure == "external_host":
        kwargs["port"] = kwargs.get("port", EXTERNAL_HOST_PORT) + index
    return exposure, kwargs


#: ``external_host``'s first port when none is given; server ``i`` gets ``EXTERNAL_HOST_PORT + i``.
EXTERNAL_HOST_PORT = 11500
