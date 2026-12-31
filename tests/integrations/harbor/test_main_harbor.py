"""The Harbor entrypoints pick their trainer from ``trainer.fully_async.enabled``."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("harbor")

from skyrl.train.entrypoints import main_harbor  # noqa: E402

pytestmark = pytest.mark.integrations


@pytest.mark.parametrize("fully_async", [False, True], ids=["sync", "fully async"])
def test_the_flag_picks_the_trainer(monkeypatch, fully_async) -> None:
    monkeypatch.setattr(main_harbor, "RayPPOTrainer", lambda **kwargs: "sync")
    monkeypatch.setattr(main_harbor, "FullyAsyncRayPPOTrainer", lambda **kwargs: "fully async")
    cfg = main_harbor.HarborSkyRLConfig()
    cfg.trainer.fully_async.enabled = fully_async
    exp = object.__new__(main_harbor.HarborExp)

    trainer = exp.get_trainer(cfg, None, None, None, None, None, None, None)

    assert trainer == ("fully async" if fully_async else "sync")


def test_the_fully_async_example_refuses_a_synchronous_run() -> None:
    """Tests that the ``main_harbor_fully_async`` example fails without ``trainer.fully_async.enabled=true``
    instead of training synchronously."""
    result = subprocess.run(
        [sys.executable, "-m", "examples.train_integrations.harbor.entrypoints.main_harbor_fully_async"],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode != 0
    assert "set trainer.fully_async.enabled=true" in result.stderr
