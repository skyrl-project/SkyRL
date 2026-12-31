"""Tests for the deployment launcher in ``inference_servers/setup.py`` (no servers are started)."""

import copy
import inspect
import sys
from argparse import Namespace
from types import SimpleNamespace

import pytest

import skyrl.backends.skyrl_train.inference_servers.setup as inference_setup
from skyrl.backends.skyrl_train.inference_servers.common import (
    SERVER_PORT_STRIDE,
    VLLM_START_PORT,
)
from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteInferenceClient,
)
from skyrl.backends.skyrl_train.inference_servers.server_group import ServerGroup
from skyrl.backends.skyrl_train.inference_servers.setup import (
    InferenceServerSetup,
    build_new_inference_client,
    build_new_inference_client_impl,
    create_inference_servers,
)
from skyrl.train.config import InferenceEngineConfig, SkyRLTrainConfig


class FakeServerGroup:
    """Records its constructor arguments and answers with canned server infos."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.index = len(FakeServerGroup.instances)
        FakeServerGroup.instances.append(self)

    def start(self, blocking=True):
        return [f"ref-{self.index}-{i}" for i in range(self.kwargs["num_servers"])]

    @property
    def server_infos(self):
        return [SimpleNamespace(url=f"http://server-{self.index}-{i}:8000") for i in range(self.kwargs["num_servers"])]


@pytest.fixture
def launcher_doubles(monkeypatch):
    """Replace everything that would touch Ray or start a process."""
    import skyrl.backends.skyrl_train.inference_servers.server_group as server_group_module
    import skyrl.backends.skyrl_train.inference_servers.vllm_router as vllm_router_module

    FakeServerGroup.instances = []
    monkeypatch.setattr(server_group_module, "ServerGroup", FakeServerGroup)

    class FakeRouter:
        def __init__(self, router_args, log_path):
            self.router_args = router_args
            self.log_path = log_path

        def start(self):
            return "http://router:7000"

    monkeypatch.setattr(vllm_router_module, "VLLMRouter", FakeRouter)
    monkeypatch.setattr(inference_setup, "build_router_args", lambda ie_cfg, **kwargs: kwargs)
    monkeypatch.setattr(inference_setup.ray, "get", lambda refs: refs)

    pg_requests = []

    def fake_placement_group(bundles, strategy):
        pg_requests.append((len(bundles), strategy))
        return f"raw-pg-{len(pg_requests)}"

    monkeypatch.setattr(inference_setup, "ray_placement_group", fake_placement_group)
    monkeypatch.setattr(inference_setup, "get_ray_pg_ready_with_timeout", lambda pg, timeout: None)
    monkeypatch.setattr(
        inference_setup,
        "ResolvedPlacementGroup",
        lambda pg: SimpleNamespace(pg=pg, reordered_bundle_indices=None, bundle_gpu_ids=None),
    )
    return pg_requests


PD_KV_TRANSFER_CONFIG = {"kv_connector": "NixlConnector", "kv_role": "kv_both"}


class _FakeServerActorClass:
    """Stands in for ``VLLMServerActor`` where ``ServerGroup`` reads its static methods."""

    @staticmethod
    def compute_num_gpus_per_server(cli_args):
        return cli_args.tensor_parallel_size * cli_args.pipeline_parallel_size

    @staticmethod
    def prepare_server_kwargs(pg, start_bundle_idx, num_gpus_per_server, **kwargs):
        kwargs.pop("_gpu_ids", None)
        return kwargs


@pytest.fixture
def created_server_seeds(launcher_doubles, monkeypatch):
    """Run the real ``ServerGroup`` with Ray stubbed out; return the seed of each server actor created."""
    created = []

    class ActorClass:
        @staticmethod
        def remote(cli_args, start_port, **kwargs):
            # Ray serializes the args here, so the actor keeps the seed it was created with.
            created.append(copy.deepcopy(cli_args).seed)
            return SimpleNamespace(
                start=SimpleNamespace(remote=lambda: SimpleNamespace(url=f"http://127.0.0.1:{start_port}")),
                get_dp_info=SimpleNamespace(remote=lambda: ("127.0.0.1", 29500)),
            )

    # ``server_actor_cls`` defaults to the VLLMServerActor module, which imports vLLM.
    monkeypatch.setitem(
        sys.modules,
        "skyrl.backends.skyrl_train.inference_servers.vllm_server_actor",
        SimpleNamespace(VLLMServerActor=_FakeServerActorClass),
    )
    # ``launcher_doubles`` swapped in FakeServerGroup; restore the real class for this test.
    import skyrl.backends.skyrl_train.inference_servers.server_group as server_group_module

    monkeypatch.setattr(server_group_module, "ServerGroup", ServerGroup)
    monkeypatch.setattr(ServerGroup, "_create_actor_class", lambda self, pg, start_bundle_idx: ActorClass)
    return created


@pytest.mark.parametrize(
    "seed, ie_cfg_kwargs, cli_args_extra, expected_server_seeds",
    [
        pytest.param(None, dict(num_engines=2), {}, [None, None], id="no_seed"),
        pytest.param(0, dict(num_engines=3), {}, [0, 1, 2], id="one_server_per_engine"),
        pytest.param(42, dict(num_engines=2, data_parallel_size=2), {}, [42, 43, 44, 45], id="data_parallel"),
        pytest.param(
            42,
            dict(num_engines=3, num_prefill=1, enable_pd=True),
            {"kv_transfer_config": PD_KV_TRANSFER_CONFIG},
            [42, 43, 44],
            id="prefill_decode",
        ),
        pytest.param(
            42,
            dict(num_engines=4, num_prefill=2, data_parallel_size=2, enable_pd=True),
            {"kv_transfer_config": PD_KV_TRANSFER_CONFIG},
            [42, 43, 44, 45, 46, 47, 48, 49],
            id="prefill_decode_data_parallel",
        ),
    ],
)
def test_each_server_actor_is_created_with_its_own_seed(
    created_server_seeds, seed, ie_cfg_kwargs, cli_args_extra, expected_server_seeds
):
    # Equal seeds on two servers make them return identical samples for the same prompt (states.py draws
    # each unseeded request's seed from the worker RNG seeded by --seed).
    ie_cfg = InferenceEngineConfig(**ie_cfg_kwargs)
    cli_args = Namespace(tensor_parallel_size=1, pipeline_parallel_size=1, seed=seed, **cli_args_extra)

    result = create_inference_servers(ie_cfg, cli_args, log_path="/tmp/logs")

    assert created_server_seeds == expected_server_seeds
    assert len(result.server_urls) == len(expected_server_seeds)
    assert cli_args.seed == seed  # the caller's args are not modified


def test_recreate_keeps_every_constructor_argument(monkeypatch):
    # A fault-tolerant replacement must be built like the group it replaces (same ports, seeds, ...).
    monkeypatch.setitem(
        sys.modules,
        "skyrl.backends.skyrl_train.inference_servers.vllm_server_actor",
        SimpleNamespace(VLLMServerActor=_FakeServerActorClass),
    )
    skipped = {"self", "server_actor_kwargs", "placement_group", "placement_group_timeout_s"}
    kwargs = {name: object() for name in inspect.signature(ServerGroup.__init__).parameters if name not in skipped}
    kwargs.update(
        cli_args=Namespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        placement_group=None,
        server_actor_cls=_FakeServerActorClass,
        extra_actor_kwarg=object(),
    )

    replacement = ServerGroup(**kwargs).recreate(placement_group_timeout_s=5.0)

    assert replacement._init_kwargs == kwargs
    assert replacement._placement_group_timeout_s == 5.0


def test_create_inference_servers_offsets_port_windows_from_start_port(launcher_doubles):
    ie_cfg = InferenceEngineConfig(num_engines=2, tensor_parallel_size=2, data_parallel_size=1)
    cli_args = Namespace(tensor_parallel_size=2, pipeline_parallel_size=1)

    result = create_inference_servers(ie_cfg, cli_args, log_path="/tmp/logs", start_port=8800)

    assert [g.kwargs["start_port"] for g in FakeServerGroup.instances] == [8800, 8800 + SERVER_PORT_STRIDE]
    assert [g.kwargs["placement_group_bundle_offset"] for g in FakeServerGroup.instances] == [0, 2]
    assert result.server_urls == ["http://server-0-0:8000", "http://server-1-0:8000"]
    assert result.proxy_url == "http://router:7000"
    assert launcher_doubles == [(4, "PACK")]  # one PG of num_engines * tp * pp * dp single-GPU bundles


def test_create_inference_servers_default_port_and_supplied_pg(launcher_doubles):
    ie_cfg = InferenceEngineConfig(num_engines=1)
    external_pg = SimpleNamespace(pg="colocate-pg")

    result = create_inference_servers(
        ie_cfg,
        Namespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        log_path="/tmp/logs",
        placement_group=external_pg,
    )

    assert FakeServerGroup.instances[0].kwargs["start_port"] == VLLM_START_PORT
    assert FakeServerGroup.instances[0].kwargs["placement_group"] is external_pg
    assert launcher_doubles == []  # nothing created when the caller supplied the PG
    assert result.server_urls == ["http://server-0-0:8000"]


def test_build_new_inference_client_impl_launches_with_the_role_inputs(monkeypatch):
    ie_cfg = InferenceEngineConfig(num_engines=2, data_parallel_size=2, served_model_name="teacher")
    canned = InferenceServerSetup(
        proxy_url="http://router:7000",
        server_urls=[f"http://s{i}:8000" for i in range(4)],
    )
    calls = []

    def fake_create(
        ie_cfg_arg, cli_args, log_path, placement_group, start_port, on_servers_launched, fault_tolerant=False
    ):
        calls.append((ie_cfg_arg, cli_args, log_path, placement_group, start_port))
        return canned

    monkeypatch.setattr(inference_setup, "create_inference_servers", fake_create)

    client, server_setup = build_new_inference_client_impl(
        ie_cfg,
        model_path="Qwen/Qwen3-32B",
        log_path="/tmp/logs",
        make_cli_args=lambda: "cli-args",
        start_port=8800,
    )

    assert server_setup is canned
    assert calls == [(ie_cfg, "cli-args", "/tmp/logs", None, 8800)]
    assert isinstance(client, RemoteInferenceClient)
    assert client.proxy_url == "http://router:7000"
    assert client.server_urls == canned.server_urls
    assert client.model_name == "teacher"  # served_model_name over the path
    assert client.data_parallel_size == 2
    # no role kwargs: the policy-only fields keep their defaults
    assert client.enable_return_routed_experts is False
    assert client.enable_return_sample_support_set is False
    assert client.enable_return_sample_support_logprobs is False
    assert client.uses_lora_weight_sync is False
    assert client.tokenizer is None


def test_build_new_inference_client_impl_external_setup_never_builds_cli_args(monkeypatch):
    ie_cfg = InferenceEngineConfig(external_proxy_url="http://p:9000", external_server_urls=["http://s0:8000"])
    monkeypatch.setattr(inference_setup, "create_inference_servers", lambda *_args, **_kwargs: pytest.fail("launched"))

    client, server_setup = build_new_inference_client_impl(
        ie_cfg,
        model_path="m",
        log_path="/tmp/logs",
        make_cli_args=lambda: pytest.fail("built vLLM args for an external setup"),
    )

    assert server_setup.proxy_url == client.proxy_url == "http://p:9000"
    assert client.server_urls == ["http://s0:8000"]


def test_build_new_inference_client_launched_and_external_clients_get_the_same_policy_flags(monkeypatch):
    # Launched and external servers share one client construction, so they get the same policy fields.
    # When they did not, launched engines lost score centering's flag.
    cfg = SkyRLTrainConfig()
    ie_cfg = cfg.generator.inference_engine
    ie_cfg.enable_return_sample_support_set = True
    cfg.trainer.algorithm.enable_score_centering = True
    canned = InferenceServerSetup(proxy_url="http://router:7000", server_urls=["http://s0:8000"])
    monkeypatch.setattr(inference_setup, "build_vllm_cli_args", lambda _cfg: "cli-args")
    monkeypatch.setattr(inference_setup, "create_inference_servers", lambda *_args, **_kwargs: canned)

    launched, _ = build_new_inference_client(cfg, tokenizer=None)
    ie_cfg.external_proxy_url = canned.proxy_url
    ie_cfg.external_server_urls = canned.server_urls
    external, _ = build_new_inference_client(cfg, tokenizer=None)

    assert launched.enable_return_sample_support_logprobs is True
    for name in (
        "model_name",
        "enable_return_routed_experts",
        "enable_return_sample_support_set",
        "candidate_top_k",
        "enable_return_sample_support_logprobs",
        "uses_lora_weight_sync",
        "data_parallel_size",
    ):
        assert getattr(launched, name) == getattr(external, name), name


def test_launch_hook_runs_after_all_start_rpcs_before_readiness(launcher_doubles, monkeypatch):
    events = []

    def start(group, *, blocking):
        assert not blocking
        events.append(f"launch {group.index}")
        return [group.index]

    monkeypatch.setattr(FakeServerGroup, "start", start)
    monkeypatch.setattr(inference_setup.ray, "get", lambda refs: events.append(("wait", refs)))
    create_inference_servers(
        InferenceEngineConfig(num_engines=2),
        Namespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        log_path="/tmp/logs",
        on_servers_launched=lambda: events.append("launch training"),
    )
    assert events == ["launch 0", "launch 1", "launch training", ("wait", [0, 1])]


def test_build_new_inference_client_passes_the_candidate_width(monkeypatch):
    cfg = SkyRLTrainConfig()
    ie_cfg = cfg.generator.inference_engine
    ie_cfg.enable_return_sample_support_set = True
    ie_cfg.candidate_top_k = 16
    canned = InferenceServerSetup(proxy_url="http://router:7000", server_urls=["http://s0:8000"])
    monkeypatch.setattr(inference_setup, "build_vllm_cli_args", lambda _cfg: "cli-args")
    monkeypatch.setattr(inference_setup, "create_inference_servers", lambda *_args, **_kwargs: canned)

    client, _ = build_new_inference_client(cfg, tokenizer=None)

    assert client.candidate_top_k == 16
    # The width does not imply member logprobs; their own flag or score centering does.
    assert client.enable_return_sample_support_logprobs is False

    ie_cfg.enable_return_sample_support_logprobs = True
    client, _ = build_new_inference_client(cfg, tokenizer=None)
    assert client.enable_return_sample_support_logprobs is True
