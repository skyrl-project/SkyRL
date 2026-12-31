"""
Server Group - manages server actors with placement groups.
"""

import copy
import logging
from argparse import Namespace
from typing import Any, List, Optional, Type, Union

import ray
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from skyrl.backends.skyrl_train.inference_servers.common import (
    SERVER_PORT_STRIDE,
    ServerInfo,
    server_seed,
)
from skyrl.backends.skyrl_train.inference_servers.engine_utils import (
    build_engine_runtime_env,
)
from skyrl.backends.skyrl_train.inference_servers.protocols import ServerActorProtocol
from skyrl.backends.skyrl_train.inference_servers.server_pool import ServerActorPool
from skyrl.train.utils.utils import (
    ResolvedPlacementGroup,
    get_ray_pg_ready_with_timeout,
)

logger = logging.getLogger(__name__)

# In the colocated training case, we schedule trainig and inference actors
# in the same placement group. In SkyRL, we further schedule actors to get information
# about the GPU ID to pack actors appropriately on different nodes.
# Thus we use a fractional CPU allocation for colocated actors.
COLOCATED_ACTOR_CPU_FRACTION = 0.2


class ServerGroup:
    """
    Creates and manages a group of server actors.

    This layer handles actor creation with placement group support,
    then delegates pool management to ServerActorPool.

    Supports:
    - Basic mode: Creates its own placement group
    - Colocation mode: Uses external placement group (shared with training)
    - Data Parallel: Multiple DP-enabled servers
    - PD Disaggregation: Prefill-decode disaggregation with NIXL
    """

    def __init__(
        self,
        cli_args: Namespace,
        num_servers: int,
        start_port: int = 8000,
        placement_group: Optional[ResolvedPlacementGroup] = None,
        placement_group_bundle_offset: int = 0,
        seed_offset: int = 0,
        enable_dp: bool = False,
        enable_pd: bool = False,
        nixl_side_channel_base: int = 5600,
        mooncake_bootstrap_base_port: int = 50052,
        server_actor_cls: Optional[Type[ServerActorProtocol]] = None,
        use_expandable_segments: bool = False,
        placement_group_timeout_s: Optional[float] = None,
        **server_actor_kwargs: Any,
    ):
        """
        Initialize the server group.

        Args:
            cli_args: CLI arguments for the server (engine-specific).
            num_servers: Number of server instances to create.
            start_port: Base port for server ports.
            placement_group: External placement group for colocation mode.
                If None, creates an internal placement group.
            placement_group_bundle_offset: Offset for bundle indices when using
                external placement group (e.g., if training uses first N
                bundles).
            seed_offset: Index of this group's first server in the deployment;
                server ``j`` of the group is seeded with
                ``server_seed(cli_args.seed, seed_offset + j)``.
            enable_dp: Enable data parallelism across servers.
            enable_pd: Enable prefill-decode disaggregation.
            nixl_side_channel_base: Base port for NIXL side channels. Each
                server will be assigned a "base port" of nixl_side_channel_base +
                server_idx to start searching for a free port.
            mooncake_bootstrap_base_port: Base port for Mooncake bootstrap server. Each
                server will be assigned a "base port" of mooncake_bootstrap_base_port +
                server_idx to start searching for a free port.
            server_actor_cls: Server actor class implementing
                ServerActorProtocol. Defaults to VLLMServerActor.
            placement_group_timeout_s: Fail ``start`` if the internal placement
                group is not ready within this many seconds. None waits indefinitely.
            **server_actor_kwargs: Additional keyword arguments to pass to the server actor class.
        """
        from skyrl.backends.skyrl_train.inference_servers.vllm_server_actor import (
            VLLMServerActor,
        )

        # Kept so a failed group can be replaced by an identical one (see recreate()).
        self._init_kwargs = dict(
            cli_args=cli_args,
            num_servers=num_servers,
            start_port=start_port,
            placement_group=placement_group,
            placement_group_bundle_offset=placement_group_bundle_offset,
            seed_offset=seed_offset,
            enable_dp=enable_dp,
            enable_pd=enable_pd,
            nixl_side_channel_base=nixl_side_channel_base,
            mooncake_bootstrap_base_port=mooncake_bootstrap_base_port,
            server_actor_cls=server_actor_cls,
            use_expandable_segments=use_expandable_segments,
            **server_actor_kwargs,
        )
        self._server_actor_cls = server_actor_cls or VLLMServerActor
        self._cli_args = cli_args
        self._num_servers = num_servers
        self._start_port = start_port
        self._bundle_offset = placement_group_bundle_offset
        self._seed_offset = seed_offset
        self._enable_dp = enable_dp
        self._enable_pd = enable_pd
        self._nixl_side_channel_base = nixl_side_channel_base
        self._mooncake_bootstrap_base_port = mooncake_bootstrap_base_port
        self._pool: Optional[ServerActorPool] = None
        self._internal_pg: Optional[PlacementGroup] = None
        self._placement_group_timeout_s = placement_group_timeout_s
        self._server_actor_kwargs = server_actor_kwargs
        self._use_expandable_segments = use_expandable_segments
        self._external_pg = placement_group

        # Extract the raw PG, reordered indices, and GPU IDs from ResolvedPlacementGroup.
        if placement_group is not None:
            self._external_pg = placement_group.pg
            self._reordered_bundle_indices = placement_group.reordered_bundle_indices
            self._bundle_gpu_ids = placement_group.bundle_gpu_ids
        else:
            self._external_pg = None
            self._reordered_bundle_indices = None
            self._bundle_gpu_ids = None

        # Query the actor class for GPU requirements
        self._num_gpus_per_server = self._server_actor_cls.compute_num_gpus_per_server(cli_args)

        logger.info(
            f"ServerGroup: actor_cls={self._server_actor_cls.__name__}, "
            f"num_servers={num_servers}, "
            f"gpus_per_server={self._num_gpus_per_server}, "
            f"enable_dp={enable_dp}, enable_pd={enable_pd}, "
            f"external_pg={'yes' if self._external_pg else 'no'}"
        )

    def _create_placement_group(self) -> PlacementGroup:
        """Create an internal placement group with per-GPU bundles."""
        total_bundles = self._num_servers * self._num_gpus_per_server
        logger.info(f"Creating placement group with {total_bundles} bundles...")
        pg = placement_group([{"CPU": 1, "GPU": 1} for _ in range(total_bundles)])
        if self._placement_group_timeout_s is None:
            ray.get(pg.ready())
        else:
            get_ray_pg_ready_with_timeout(pg, timeout=self._placement_group_timeout_s)
        skyrl_pg = ResolvedPlacementGroup(pg)
        self._reordered_bundle_indices = skyrl_pg.reordered_bundle_indices
        self._bundle_gpu_ids = skyrl_pg.bundle_gpu_ids
        logger.info("Placement group ready")
        return pg

    def _get_placement_group(self) -> PlacementGroup:
        """Get the placement group (external or internal)."""
        if self._external_pg is not None:
            return self._external_pg
        if self._internal_pg is None:
            self._internal_pg = self._create_placement_group()
        return self._internal_pg

    def _create_actor_class(self, pg: PlacementGroup, start_bundle_idx: int) -> Any:
        """Create actor class with scheduling constraints for a specific bundle."""
        # Engine-actor runtime_env (env vars applied before CUDA init and inherited by the
        # child vLLM workers). Currently just the expandable_segments allocator, which is
        # safe with sleep mode on vLLM >= 0.20.1.
        runtime_env = build_engine_runtime_env(use_expandable_segments=self._use_expandable_segments)
        return ray.remote(self._server_actor_cls).options(
            num_gpus=0,  # GPU allocation managed by placement group
            num_cpus=COLOCATED_ACTOR_CPU_FRACTION,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=start_bundle_idx,
            ),
            runtime_env=runtime_env,
        )

    def _get_bundle_indices_for_server(self, server_idx: int) -> List[int]:
        """Get the bundle indices for a server, using reordered indices if available."""
        gpus = self._num_gpus_per_server
        logical_base = self._bundle_offset + server_idx * gpus
        if self._reordered_bundle_indices is not None:
            return [self._reordered_bundle_indices[logical_base + k] for k in range(gpus)]
        return list(range(logical_base, logical_base + gpus))

    def _get_gpu_ids_for_server(self, server_idx: int) -> Optional[List[int]]:
        """Get the physical GPU IDs for a server, using cached gpu_ids if available."""
        if self._bundle_gpu_ids is None:
            return None
        gpus = self._num_gpus_per_server
        logical_base = self._bundle_offset + server_idx * gpus
        return [self._bundle_gpu_ids[logical_base + k] for k in range(gpus)]

    def _create_actors(self) -> List[Any]:
        """Create server actors with GPU resources."""
        pg = self._get_placement_group()

        actors = []
        dp_address, dp_rpc_port = None, None

        for server_idx in range(self._num_servers):
            bundle_indices = self._get_bundle_indices_for_server(server_idx)
            start_bundle_idx = bundle_indices[0]

            ServerActorClass = self._create_actor_class(pg, start_bundle_idx)

            gpu_ids = self._get_gpu_ids_for_server(server_idx)
            server_kwargs = self._server_actor_cls.prepare_server_kwargs(
                pg,
                start_bundle_idx,
                self._num_gpus_per_server,
                _gpu_ids=gpu_ids,
                **self._server_actor_kwargs,
            )

            # Each server samples with its own seed; a shared seed makes servers return identical samples for
            # the same prompt. The caller keeps its Namespace unchanged.
            cli_args = self._cli_args
            base_seed = getattr(self._cli_args, "seed", None)
            if base_seed is not None:
                cli_args = copy.copy(self._cli_args)
                cli_args.seed = server_seed(base_seed, self._seed_offset + server_idx)
            actor = ServerActorClass.remote(
                cli_args,
                self._start_port + server_idx * SERVER_PORT_STRIDE,
                server_idx=server_idx,
                bundle_indices=bundle_indices,
                dp_size=self._num_servers if self._enable_dp else -1,
                dp_master_address=dp_address,
                dp_rpc_port=dp_rpc_port,
                enable_pd=self._enable_pd,
                nixl_side_channel_base=self._nixl_side_channel_base + server_idx * SERVER_PORT_STRIDE,
                mooncake_bootstrap_base_port=self._mooncake_bootstrap_base_port + server_idx * SERVER_PORT_STRIDE,
                colocated_training=self._external_pg is not None,
                **server_kwargs,
            )

            # Get DP info from server 0 which is where DP0 will be
            if self._enable_dp and server_idx == 0:
                dp_address, dp_rpc_port = ray.get(actor.get_dp_info.remote())
                logger.info(f"DP0 info: address={dp_address}, rpc_port={dp_rpc_port}")

            actors.append(actor)

        return actors

    def start(self, blocking: bool = True) -> Union[List[ServerInfo], List[ray.ObjectRef]]:
        """Create actors, start the pool, and return endpoints.

        Args:
            blocking: If True (default), waits for all servers to be ready
                and returns ``List[ServerInfo]``.  If False, creates actors
                and fires off start RPCs but returns the
                ``List[ObjectRef]`` without waiting.
        """
        logger.info(f"Starting {self._num_servers} server(s)...")
        actors = self._create_actors()
        self._pool = ServerActorPool(actors)

        if blocking:
            server_infos = self._pool.start(blocking=True)
            for i, info in enumerate(server_infos):
                logger.info(f"Server {i}: {info.url}")
            return server_infos

        return self._pool.start(blocking=False)

    @property
    def server_infos(self) -> List[ServerInfo]:
        """Lazily resolved server infos (delegates to pool)."""
        if self._pool is None:
            return []
        return self._pool.server_infos

    def get_pool(self) -> Optional[ServerActorPool]:
        """Get the underlying actor pool."""
        return self._pool

    def get_server_urls(self) -> List[str]:
        """Get the list of server URLs."""
        return [info.url for info in self.server_infos]

    def get_actors(self) -> List[Any]:
        """Get the list of actor handles."""
        return self._pool.get_actors() if self._pool else []

    def recreate(self, placement_group_timeout_s: Optional[float] = None) -> "ServerGroup":
        """Return an unstarted copy of this group for fault-tolerant replacement.

        Only groups with an internal placement group can be recreated: the copy
        allocates a fresh placement group, so Ray can place it on healthy nodes.

        Args:
            placement_group_timeout_s: Fail the copy's start if its placement group
                is not ready within this many seconds.
        """
        if self._external_pg is not None:
            raise ValueError("Only server groups with an internal placement group can be recreated.")
        return ServerGroup(**self._init_kwargs, placement_group_timeout_s=placement_group_timeout_s)

    def shutdown(self, timeout_s: Optional[float] = None) -> None:
        """Shutdown all servers; see :meth:`ServerActorPool.shutdown` for ``timeout_s``."""
        try:
            if self._pool:
                logger.info("Shutting down servers...")
                self._pool.shutdown(timeout_s)
        finally:
            if self._internal_pg:
                # created pg internally, teardown
                ray.util.remove_placement_group(self._internal_pg)
