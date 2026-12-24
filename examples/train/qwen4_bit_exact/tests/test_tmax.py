"""The overrides of ``run_tmax.sh`` give a config that every check accepts, for each way to roll out."""

import os
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("harbor")

import examples.train.qwen4_bit_exact.logprobs  # noqa: E402, F401  (registers the LM-head backend)
from examples.train.qwen4_bit_exact.config import apply_bit_exact_cfg  # noqa: E402
from examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap import (  # noqa: E402
    load_config,
)
from examples.train_integrations.harbor_skycap.tmax.main_tmax import (  # noqa: E402
    register_loss,
)
from skyrl.train.early_backward import validate_early_backward_cfg  # noqa: E402
from skyrl.train.utils import validate_cfg  # noqa: E402

SCRIPT = Path(__file__).parents[1] / "run_tmax.sh"
REMOTE = {
    "ROLLOUT": "remote",
    "SERVICE_URL": "https://service",
    "PUBLISH_URI": "s3://bucket/adapters",
    "INFERENCE_API_KEY": "key",
}


@pytest.fixture(scope="module", autouse=True)
def _loss():
    register_loss()  # once per process: a second registration raises


def _dry_run(tmp_path, **env) -> subprocess.CompletedProcess:
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "OUTPUT_ROOT": str(tmp_path), "DRY_RUN": "1"}
    base |= {"SANDBOX_OWNER": "me", "DAYTONA_API_KEY": "key"}
    return subprocess.run(["bash", str(SCRIPT)], env=base | env, capture_output=True, text=True)


@pytest.mark.parametrize("rollout, early_backward", [("local", False), ("remote", False), ("remote", True)])
def test_the_launch_script_gives_a_valid_config(tmp_path, monkeypatch, rollout, early_backward):
    env = (REMOTE if rollout == "remote" else {}) | ({"EARLY_BACKWARD": "1"} if early_backward else {})
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    result = _dry_run(tmp_path, **env)
    assert result.returncode == 0, result.stderr
    cfg = load_config(result.stdout.splitlines())
    apply_bit_exact_cfg(cfg)
    validate_cfg(cfg)
    assert cfg.trainer.algorithm.policy_loss_type == "dppo_capped" and cfg.trainer.algorithm.check_logprobs_mismatch
    assert (cfg.generator.inference_engine.external_generate_api == "completions") == (rollout == "remote")
    assert cfg.trainer.placement.colocate_all == (rollout == "local")
    assert cfg.trainer.early_backward_min_prompts == (1 if early_backward else None)
    if early_backward:
        validate_early_backward_cfg(cfg)


@pytest.mark.parametrize("env", [{}, REMOTE], ids=["local", "remote"])
def test_the_launch_script_takes_the_context_of_the_recipe(tmp_path, monkeypatch, env):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    env = env | {"NUM_GPUS": "8", "MAX_MODEL_LEN": "67584", "CONTEXT_PARALLEL": "2"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cfg = load_config(_dry_run(tmp_path, **env).stdout.splitlines())
    apply_bit_exact_cfg(cfg)
    validate_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.context_parallel_size == 2
    assert cfg.trainer.max_tokens_per_microbatch == cfg.trainer.algorithm.max_seq_len == 67584


def test_early_backward_needs_remote_rollouts(tmp_path):
    result = _dry_run(tmp_path, EARLY_BACKWARD="1")
    assert result.returncode != 0 and "ROLLOUT=remote" in result.stderr
