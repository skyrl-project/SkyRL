"""Rollouts must request the synced LoRA adapter, not the base model it is served next to."""

import importlib
from types import SimpleNamespace

import pytest

from skyrl.train.config import SkyRLTrainConfig

pytestmark = pytest.mark.integrations

# (package it needs, entrypoint, experiment, the generator it builds, the argument with the model name)
ENTRYPOINTS = [
    (
        "harbor",
        "examples.train_integrations.harbor.entrypoints.main_harbor",
        "HarborExp",
        "HarborGenerator",
        "policy_model_name",
    ),
    (
        "verifiers",
        "examples.train_integrations.verifiers.entrypoints.main_verifiers",
        "VerifiersEntrypoint",
        "VerifiersGenerator",
        "model_name",
    ),
    (
        "minisweagent",
        "examples.train.mini_swe_agent.main_mini_swe",
        "MiniSWEPPOExp",
        "MiniSweAgentGenerator",
        "model_name",
    ),
]


@pytest.mark.parametrize("package,module,experiment,generator,argument", ENTRYPOINTS)
@pytest.mark.parametrize(
    "strategy,rank,merge_lora,expected",
    [("megatron", 0, False, "policy"), ("megatron", 32, True, "policy"), ("megatron", 32, False, "skyrl-lora")]
    + [("fsdp", 0, True, "policy"), ("fsdp", 32, True, "skyrl-lora")],
)
def test_entrypoints_name_the_policy(
    monkeypatch, package, module, experiment, generator, argument, strategy, rank, merge_lora, expected
) -> None:
    pytest.importorskip(package)
    if package == "harbor":
        main = importlib.import_module(module)
    else:  # these two examples do not import with every release of their package
        main = pytest.importorskip(module, exc_type=ImportError)
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = strategy
    cfg.trainer.policy.model.lora.rank = rank
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = merge_lora
    cfg.generator.inference_engine.served_model_name = "policy"
    cfg.harbor_trial_config = {}
    built = []
    monkeypatch.setattr(main, generator, lambda **kwargs: built.append(kwargs))

    getattr(main, experiment).get_generator(SimpleNamespace(cfg=cfg), cfg, None, None)

    assert [kwargs[argument] for kwargs in built] == [expected]


def test_harbor_generate_names_the_base_model(monkeypatch) -> None:
    """It never trains, so with LoRA no adapter is loaded that it could request."""
    pytest.importorskip("harbor")
    main = importlib.import_module("examples.train_integrations.harbor.entrypoints.main_harbor_generate")
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "fsdp"
    cfg.trainer.policy.model.lora.rank = 32
    cfg.generator.inference_engine.served_model_name = "policy"
    cfg.harbor_trial_config = {}
    built = []
    monkeypatch.setattr(main, "HarborGenerator", lambda **kwargs: built.append(kwargs))

    main.HarborGenerateExp.get_generator(SimpleNamespace(cfg=cfg), cfg, None, None)

    assert [kwargs["policy_model_name"] for kwargs in built] == ["policy"]


@pytest.mark.parametrize("policy_model_name,expected", [(None, "policy"), ("skyrl-lora", "skyrl-lora")])
def test_harbor_trials_request_the_policy(policy_model_name, expected) -> None:
    pytest.importorskip("harbor")
    generator = harbor_generator(uses_lora=policy_model_name is not None, policy_model_name=policy_model_name)
    assert generator._harbor_trial_config_template["agent"]["model_name"] == f"hosted_vllm/{expected}"
    assert expected in generator._compute_cache_salt()


def test_harbor_refuses_lora_without_the_policy_name() -> None:
    pytest.importorskip("harbor")
    with pytest.raises(ValueError, match="policy_model_name"):
        harbor_generator(uses_lora=True)


def harbor_generator(uses_lora: bool, policy_model_name: str | None = None):
    from skyrl.integration.harbor.harbor_generator import HarborGenerator

    cfg = SkyRLTrainConfig().generator
    cfg.inference_engine.served_model_name = "policy"
    cfg.step_wise_trajectories = cfg.merge_stepwise_output = cfg.use_cache_salt = True
    client = SimpleNamespace(
        get_endpoint_url=lambda: "http://engine", uses_lora_weight_sync=uses_lora, weight_version=1
    )
    return HarborGenerator(cfg, {}, client, tokenizer=None, max_seq_len=1024, policy_model_name=policy_model_name)
