"""``HarborExp`` picks its trainer from ``trainer.fully_async.enabled``."""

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
