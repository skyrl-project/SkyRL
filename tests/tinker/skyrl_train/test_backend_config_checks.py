"""CPU tests for the backend_config checks (engine startup and config build) and the per-step AdamParams application."""

import dataclasses
import re
from dataclasses import FrozenInstanceError
from operator import attrgetter
from unittest.mock import Mock

import pytest

pytest.importorskip("skyrl.backends.skyrl_train_backend")

from skyrl.backends import skyrl_train_backend  # noqa: E402
from skyrl.backends.skyrl_train_backend import (  # noqa: E402
    FSDPBackendOverrides,
    SkyRLTrainBackend,
    _build_skyrl_train_config,
    _mutable_config_copy,
)
from skyrl.tinker import types  # noqa: E402
from skyrl.tinker.config import EngineConfig, flatten_backend_config  # noqa: E402
from skyrl.tinker.engine import TinkerEngine  # noqa: E402
from skyrl.train.config import get_config_as_dict, get_config_as_yaml_str  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-0.6B"
CHECKPOINT = {"base_model_checkpoint_path": "/models/custom"}
LORA = {"lora_config": types.LoraConfig(rank=8, alpha=32, seed=0)}
FULL_FT = {"lora_config": types.LoraConfig(rank=0, alpha=32, seed=0)}


def _build(backend_config: dict, lora_config: types.LoraConfig | None = None, runtime_role: str = "combined"):
    overrides = FSDPBackendOverrides(runtime_role=runtime_role, **backend_config)
    return _build_skyrl_train_config(BASE_MODEL, overrides, lora_config)


# One case per rule: differing server values, always-replaced keys, outright client-carried
# keys, operator-only features, and the request-replaced loss type.
@pytest.mark.parametrize(
    ("backend_config", "kwargs", "expected"),
    [
        ({"trainer.strategy": "megatron"}, {}, "trainer.strategy='megatron': set by --backend ('fsdp')"),
        ({"trainer.algorithm.use_kl_loss": True}, {}, "use_kl_loss=True"),
        # Client-carried LoRA keys are rejected outright once a request carries them (#2464),
        # even when the value equals the request's.
        ({"trainer.policy.model.lora.rank": 32}, FULL_FT, "may not set ['trainer.policy.model.lora.rank']"),
        ({"trainer.critic": {"optimizer_config": {"lr": 1e-5}}}, {}, "replaced by AdamParams.learning_rate"),
        # set_optimizer_hparams rewrites the param groups before every step, so the same holds
        # for the kwargs spelling and the other AdamParams fields.
        (
            {"trainer.policy.megatron_config.optimizer_config_kwargs": {"lr": 1e-5}},
            {},
            "replaced by AdamParams.learning_rate",
        ),
        ({"trainer.critic.optimizer_config.weight_decay": 0.1}, {}, "replaced by AdamParams.weight_decay"),
        ({"trainer.policy": {"torch_profiler_config": {"enable": True}}}, {}, "--torch-profiler"),
        # The request always carries loss_fn and picks the loss; only "dual_clip" is honoured.
        (
            {"trainer.algorithm.policy_loss_type": "gspo"},
            {},
            "comes from each request's loss_fn, so this value would be ignored",
        ),
        ({"use_ray": False}, {}, "use_ray"),
    ],
)
def test_rejected(backend_config, kwargs, expected):
    """A backend_config value the server would not use as given is an error that says why."""
    with pytest.raises(ValueError, match=re.escape(expected)):
        _build(backend_config, **kwargs)


@pytest.mark.parametrize(
    ("backend_config", "kwargs", "key", "value"),
    [
        ({"trainer.strategy": "fsdp"}, {}, "trainer.strategy", "fsdp"),
        # "dual_clip" is the one policy_loss_type the server honours: ppo_policy_loss reads it
        # from the config to dual-clip loss_fn="ppo".
        ({"trainer.algorithm.policy_loss_type": "dual_clip"}, {}, "trainer.algorithm.policy_loss_type", "dual_clip"),
        # The request's train_attn/train_mlp reach the config (via _server_values(), #2464).
        (
            {},
            {"lora_config": types.LoraConfig(rank=8, alpha=32, seed=0, train_attn=False, train_mlp=True)},
            "trainer.policy.model.lora.train_attn",
            False,
        ),
        # An inference-only runtime receives no training requests, so backend_config is its only
        # way to enable vLLM LoRA serving.
        (
            {"trainer.policy.model.lora.rank": 32},
            {"runtime_role": "inference", **FULL_FT},
            "trainer.policy.model.lora.rank",
            32,
        ),
        ({"trainer.policy.model.lora": {"alpha": 128}}, LORA, "trainer.policy.model.lora.alpha", 128),
        # __post_init__ normalizes these itself, with a warning; that is not the server overriding them.
        ({"generator.inference_engine.enforce_eager": True}, LORA, "generator.inference_engine.enforce_eager", False),
    ],
)
def test_accepted(backend_config, kwargs, key, value):
    """Values equal to the server's, nested spellings and SkyRL-Train's own normalization build without an error."""
    assert attrgetter(key)(_build(backend_config, **kwargs)) == value


def test_flatten_backend_config():
    """Nested mappings become dot-keys; lists and empty mappings stay as values."""
    assert flatten_backend_config({"a": {"b": 1, "c": {"d": [2]}}, "e": {}}) == {"a.b": 1, "a.c.d": [2], "e": {}}


def _start_engine(monkeypatch, backend_config: dict, backend: str = "fsdp", **kwargs) -> None:
    """Construct a TinkerEngine whose backend is a stub."""
    monkeypatch.setattr("skyrl.tinker.engine.get_backend_classes", lambda *_a, **_k: (lambda *_: object(), dict))
    TinkerEngine(
        EngineConfig(
            base_model=BASE_MODEL,
            backend=backend,
            backend_config=backend_config,
            database_url="sqlite:///:memory:",
            **kwargs,
        )
    )


@pytest.mark.parametrize(
    ("backend_config", "kwargs", "expected"),
    [
        ({"strategy": "megatron"}, {}, "strategy='megatron': set by --backend ('fsdp')"),
        # The nested spelling stops the server at startup like the flattened one.
        ({"trainer": {"strategy": "megatron"}}, {}, "trainer.strategy='megatron': set by --backend ('fsdp')"),
        ({"generator.inference_engine": {"served_model_name": "x"}}, CHECKPOINT, "served_model_name='x'"),
    ],
)
def test_engine_rejects_values_it_overwrites(monkeypatch, backend_config, kwargs, expected):
    """The engine sets these on the backend overrides itself, so a different value stops it at startup."""
    with pytest.raises(ValueError, match=re.escape(expected)):
        _start_engine(monkeypatch, backend_config, **kwargs)


@pytest.mark.parametrize(
    ("backend_config", "kwargs"),
    [
        ({"strategy": "fsdp"}, {}),
        ({"strategy": "megatron", "use_ray": True}, {"backend": "jax"}),
    ],
)
def test_engine_accepts(monkeypatch, backend_config, kwargs):
    """Values equal to the engine's are redundant, and the jax backend is not checked."""
    _start_engine(monkeypatch, backend_config, **kwargs)


def test_optim_step_applies_the_requests_adam_params_on_every_step(monkeypatch):
    """Every optim_step hands the full AdamParams to the workers, so no configured optimizer value rules."""
    monkeypatch.setattr(skyrl_train_backend, "logger", Mock())
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = FSDPBackendOverrides()
    backend._model_ids_to_role = {"m": "policy"}
    backend._dispatch = Mock(**{"optim_step.return_value": 0.5})

    sdk_adam = types.AdamParams(
        learning_rate=1e-4, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.0, grad_clip_norm=0.0
    )
    server_defaults = sdk_adam.model_copy(
        update={"beta2": 0.999, "eps": 1e-8, "weight_decay": 0.01, "grad_clip_norm": 1.0}
    )
    for adam_params in (server_defaults, sdk_adam):
        backend.optim_step("m", types.OptimStepInput(adam_params=adam_params))

    assert [
        (call.args[0], call.args[1], call.kwargs["model_id"])
        for call in backend._dispatch.set_optimizer_hparams.call_args_list
    ] == [
        ("policy", server_defaults, "m"),
        ("policy", sdk_adam, "m"),
    ]


def test_built_config_is_read_only():
    """Direct attribute writes and nested dict/list mutations on the built Tinker config fail."""
    cfg = _build(
        {
            "generator.inference_engine.engine_init_kwargs": {"nested": {"flag": True}},
            "trainer.policy.model.lora.target_modules": ["q_proj"],
        }
    )

    with pytest.raises(FrozenInstanceError):
        cfg.trainer.strategy = "megatron"
    with pytest.raises(FrozenInstanceError):
        cfg.trainer.policy.model.lora.rank = 16
    with pytest.raises(FrozenInstanceError):
        del cfg.trainer.seed
    with pytest.raises(TypeError):
        cfg.generator.inference_engine.engine_init_kwargs["extra"] = 1
    with pytest.raises(TypeError):
        cfg.generator.inference_engine.engine_init_kwargs["nested"]["flag"] = False
    with pytest.raises(TypeError):
        cfg.trainer.policy.model.lora.target_modules[0] = "k_proj"
    with pytest.raises(AttributeError):
        cfg.trainer.policy.model.lora.target_modules.append("v_proj")

    assert cfg.generator.inference_engine.engine_init_kwargs == {"nested": {"flag": True}}
    assert cfg.trainer.policy.model.lora.target_modules == ["q_proj"]


def test_read_only_config_supports_dict_yaml_and_worker_copy():
    """Serialization helpers and detached worker copies work without mutating the read-only config."""
    cfg = _build({"generator.inference_engine.engine_init_kwargs": {"nested": {"flag": True}}})

    engine_kwargs = get_config_as_dict(cfg.generator.inference_engine.engine_init_kwargs)
    engine_kwargs["nested"]["flag"] = False
    assert cfg.generator.inference_engine.engine_init_kwargs["nested"]["flag"] is True
    assert get_config_as_dict(cfg)["trainer"]["strategy"] == "fsdp"
    assert "strategy: fsdp" in get_config_as_yaml_str(cfg)

    worker_cfg = _mutable_config_copy(cfg.trainer)
    assert dataclasses.is_dataclass(worker_cfg)
    assert dataclasses.asdict(worker_cfg.algorithm)["value_clip"] == cfg.trainer.algorithm.value_clip
    worker_cfg.algorithm.value_clip = 0.99
    assert cfg.trainer.algorithm.value_clip != 0.99


def test_update_cfg_checks_backend_config_and_stays_read_only():
    """Legitimate post-build updates go through _update_cfg, reject conflicts, and keep _cfg read-only."""
    overrides = FSDPBackendOverrides(**{"trainer.critic": {"model": {"lora": {"alpha": 64}}}})
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = overrides
    backend._cfg = _build_skyrl_train_config(BASE_MODEL, overrides, LORA["lora_config"])
    backend._dispatch = Mock(cfg=backend._cfg)

    with pytest.raises(ValueError, match=re.escape("trainer.critic.model.lora.alpha=64: filled in by the API server")):
        backend._update_cfg(
            {
                "trainer.critic.model.lora.rank": (8, "set by request"),
                "trainer.critic.model.lora.alpha": (32, "filled in by the API server"),
            }
        )
    assert backend._cfg.trainer.critic.model.lora.rank == 0

    with pytest.raises(AttributeError, match="no config field"):
        backend._update_cfg(
            {
                "trainer.critic.model.lora.rank": (8, "set by request"),
                "trainer.critic.model.lora.nonexistent": (1, "bad path"),
            }
        )
    assert backend._cfg.trainer.critic.model.lora.rank == 0

    updated = backend._update_cfg({"trainer.critic.model.lora.rank": (8, "set by request")})
    assert updated is backend._cfg
    assert backend._dispatch.cfg is backend._cfg
    assert backend._cfg.trainer.critic.model.lora.rank == 8
    assert backend._cfg.trainer.critic.model.lora.alpha == 64
    with pytest.raises(FrozenInstanceError):
        backend._cfg.trainer.critic.model.lora.rank = 16


def test_build_critic_keeps_cfg_read_only_and_restores_on_failure(monkeypatch):
    """_build_critic passes a mutable trainer copy to workers, keeps _cfg read-only, and rolls back on init failure."""
    overrides = FSDPBackendOverrides()
    backend = object.__new__(SkyRLTrainBackend)
    backend.config = overrides
    backend._cfg = _build_skyrl_train_config(BASE_MODEL, overrides, LORA["lora_config"])
    backend._colocate_pg = None
    backend._tokenizer = Mock(pad_token_id=0)
    backend._dispatch = Mock(cfg=backend._cfg)
    backend._dispatch.init_model.side_effect = RuntimeError("critic init failed")

    captured = {}

    def fake_actor_group(trainer_cfg, *args, **kwargs):
        captured["trainer_cfg"] = trainer_cfg
        captured["cfg_during_build"] = backend._cfg
        return Mock()

    monkeypatch.setattr(skyrl_train_backend, "PPORayActorGroup", fake_actor_group)

    with pytest.raises(RuntimeError, match="critic init failed"):
        backend._build_critic(CriticWorker=Mock(), lora_config=types.LoraConfig(rank=8, alpha=32, seed=0))

    assert dataclasses.is_dataclass(captured["trainer_cfg"])
    assert captured["trainer_cfg"].critic.model.lora.rank == 8
    with pytest.raises(FrozenInstanceError):
        captured["cfg_during_build"].trainer.critic.model.lora.rank = 16
    assert backend._cfg.trainer.critic.model.lora.rank == 0
    assert backend._dispatch.cfg is backend._cfg
