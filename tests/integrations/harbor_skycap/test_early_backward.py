"""``trainer.early_backward_min_prompts`` with skycap's rows: several rows per trial, and one generator call per prompt."""

from collections import Counter

import pytest
import torch

pytest.importorskip("harbor")

from skyrl.integration.harbor_skycap import harbor_generator  # noqa: E402
from skyrl.integration.harbor_skycap.harbor_generator import (  # noqa: E402
    HarborSkycapGenerator,
)
from skyrl.train.generators.base import TrajectoryID  # noqa: E402
from tests.train.test_early_backward import (  # noqa: E402
    NUM_PROMPTS,
    SAMPLES,
    _cfg,
    _trainer,
)

from .fakes import FakeTrial  # noqa: E402
from .test_harbor_skycap import (  # noqa: E402, F401
    generator_cfg,
    harbor_cfg,
    router,
    service_for,
)


class MixedTrial(FakeTrial):
    """The first trial of a task solves it in a two-turn chat. The second one summarizes (two rows) and fails."""

    started: Counter = Counter()

    async def run(self):
        task = str(self.config["task"]["path"])
        self.started[task] += 1
        if self.started[task] % 2 == 1:
            return await super().run()
        self.config["task"]["path"] = "summarize"
        result = await super().run()
        result.verifier_result.rewards["reward"] = 0.0
        return result


async def _run_step(router, tmp_path, monkeypatch, min_prompts):  # noqa: F811
    MixedTrial.started, FakeTrial.configs, FakeTrial.trials_root = Counter(), [], tmp_path
    monkeypatch.setattr(harbor_generator, "Trial", MixedTrial)
    cfg = _cfg(min_prompts=min_prompts)
    cfg.generator.step_wise_trajectories = True
    cfg.trainer.algorithm.max_seq_len = 512
    service = service_for(router, tmp_path / "record")
    service.start()
    generator = HarborSkycapGenerator(generator_cfg(), harbor_cfg(), [service.url], None)
    try:
        trainer = _trainer(cfg)
        trainer.generator = generator
        generator.backwards = 0  # `_trainer` counts the passes here.
        trainer.dispatch.logits = torch.linspace(-1, 1, 400, dtype=torch.float64).requires_grad_()
        dataset = type(trainer.train_dataset)
        monkeypatch.setattr(
            dataset,
            "__getitem__",
            lambda self, i: {"prompt": "task" + "x" * i, "env_class": None, "env_extras": {}, "uid": str(i)},
        )
        await trainer.train()
    finally:
        await generator.close()
        service.stop()
    log = next(c.args[0] for c in trainer.tracker.log.call_args_list if "policy/policy_loss" in c.args[0])
    return trainer, log


@pytest.mark.asyncio
async def test_early_backward_on_skycap_rows_gives_the_full_batch_gradient(
    router, tmp_path, monkeypatch  # noqa: F811
) -> None:
    router.routes = False
    full, full_log = await _run_step(router, tmp_path / "full", monkeypatch, None)
    early, early_log = await _run_step(router, tmp_path / "early", monkeypatch, 1)
    assert sorted(i for event in early.events if isinstance(event, list) for i in event) == list(range(NUM_PROMPTS))
    assert sum(early.dispatch.passes) >= NUM_PROMPTS * (SAMPLES + 1)  # the summarizing trial has two rows
    largest = full.dispatch.applied_grad.abs().max().item()
    assert largest > 0
    torch.testing.assert_close(early.dispatch.applied_grad, full.dispatch.applied_grad, rtol=0, atol=1e-6 * largest)
    for key in ("policy/policy_loss", "policy/rollout_train_logprobs_num_tokens"):
        assert early_log[key] == pytest.approx(full_log[key], rel=1e-5), key


@pytest.mark.asyncio
async def test_the_first_batch_check_covers_all_calls_of_a_split_batch(router, tmp_path, monkeypatch):  # noqa: F811
    FakeTrial.configs, FakeTrial.trials_root = [], tmp_path
    monkeypatch.setattr(harbor_generator, "Trial", FakeTrial)
    service = service_for(router, tmp_path / "record")
    service.start()

    async def run(*scripts):
        generator = HarborSkycapGenerator(generator_cfg(), harbor_cfg(), [service.url], None, first_batch_trials=2)
        try:
            for script in scripts:
                ids = [TrajectoryID(instance_id=script, repetition_id=0)]
                await generator.generate({"prompts": [script], "trajectory_ids": ids})
        finally:
            await generator.close()

    try:
        await run("crash", "linear", "crash")
        await run("linear", "crash", "crash")
        with pytest.raises(RuntimeError, match=r"first batch \(2\)"):
            await run("crash", "crash")
    finally:
        service.stop()
