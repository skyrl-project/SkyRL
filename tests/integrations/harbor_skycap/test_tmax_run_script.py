"""run_tmax.sh's overrides parse, pass SkyRL's validation and hold the settings that reproduced Tmax's 4B result."""

import os
import subprocess
from pathlib import Path

from skyrl.train.entrypoints import main_harbor_skycap

REPO = Path(__file__).parents[3]
SCRIPT = REPO / "examples/train_integrations/harbor_skycap/tmax/run_tmax.sh"


def script_config(tmp_path: Path, *overrides: str, **env: str) -> main_harbor_skycap.HarborSkycapConfig:
    """The config run_tmax.sh launches with: a stand-in `uv` records the command instead of running it."""
    fake_uv = tmp_path / "bin" / "uv"
    fake_uv.parent.mkdir()
    fake_uv.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > {tmp_path}/argv\n")
    fake_uv.chmod(0o755)
    path = f"{fake_uv.parent}:{os.environ['PATH']}"
    subprocess.run(
        ["bash", str(SCRIPT), *overrides],
        cwd=REPO,
        env={"PATH": path, "ENV_FILE": "tmax.env", "STORAGE_ROOT": str(tmp_path), **env},
        check=True,
        capture_output=True,
    )
    argv = (tmp_path / "argv").read_text().split("\0")[:-1]
    module = argv.index("-m") + 1
    assert argv[module] == main_harbor_skycap.__name__
    cfg = main_harbor_skycap.HarborSkycapConfig.from_cli_overrides(argv[module + 1 :])
    cfg.harbor_trial_config = main_harbor_skycap.load_harbor_trial_config(cfg.harbor_trial_config)
    return cfg


def test_the_defaults_are_the_reproduction(tmp_path, monkeypatch) -> None:
    cfg = script_config(tmp_path)
    monkeypatch.setenv("WANDB_API_KEY", "unused")
    main_harbor_skycap.validate_cfg(cfg)

    trainer, algorithm, generator = cfg.trainer, cfg.trainer.algorithm, cfg.generator
    assert (trainer.policy.model.path, trainer.policy.model.lora.rank) == ("Qwen/Qwen3.5-4B", 0)
    assert (trainer.max_training_steps, trainer.train_batch_size, generator.n_samples_per_prompt) == (500, 8, 32)
    assert trainer.policy.optimizer_config.lr == 1e-6
    assert (algorithm.policy_loss_type, algorithm.loss_reduction) == ("dppo", "token_mean")
    assert (algorithm.dppo.delta_low, algorithm.dppo.delta_high, algorithm.dppo.ratio_cap) == (0.1, 0.1, 10.0)
    assert trainer.fully_async.enabled and trainer.fully_async.sample_full_batch
    assert generator.train_timeouts and generator.require_submission
    engine = generator.inference_engine.engine_init_kwargs
    assert engine["max_model_len"] == algorithm.max_seq_len == 67584
    assert engine["hf_overrides"]["head_dtype"] == "float32"


def test_a_smaller_run_and_extra_overrides_validate(tmp_path) -> None:
    cfg = script_config(
        tmp_path,
        "trainer.max_training_steps=2",
        LOGGER="console",
        NUM_GPUS_PER_TRAIN_NODE="4",
        NUM_INFERENCE_ENGINES="4",
        MAX_CONCURRENCY="64",
    )
    main_harbor_skycap.validate_cfg(cfg)
    assert cfg.trainer.max_training_steps == 2
    assert (cfg.generator.inference_engine.num_engines, cfg.skycap.num_servers) == (4, 1)
