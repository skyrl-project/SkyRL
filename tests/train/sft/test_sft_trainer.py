from unittest.mock import MagicMock

import pytest

from skyrl.train.config.sft_config import (
    SFTConfig,
    SFTPlacementConfig,
    build_skyrl_config_for_sft,
)
from skyrl.train.sft_trainer import SFTTrainer
from tests.train.sft.util import attach_mock_sft_deps


def _build_test_sft_config() -> SFTConfig:
    cfg = SFTConfig()
    cfg.strategy = "fsdp"
    # model.path / train_datasets are unused — we never load the model and
    # monkeypatch _load_and_tokenize. eval_datasets must be non-empty so
    # load_eval_datasets actually invokes _load_and_tokenize.
    cfg.model.path = "unused"
    cfg.placement = SFTPlacementConfig(num_nodes=1, num_gpus_per_node=1)
    cfg.train_datasets = ["unused-monkeypatched"]
    cfg.train_dataset_splits = ["train"]
    cfg.eval_datasets = ["unused-monkeypatched"]
    cfg.eval_dataset_splits = ["train"]
    # Shorthand logging name: eval metrics land under eval/evalset/...
    cfg.eval_dataset_names = ["evalset"]
    cfg.eval_interval = 1
    cfg.eval_before_train = False
    cfg.num_steps = 2
    cfg.num_epochs = None
    cfg.batch_size = 1
    cfg.micro_train_batch_size_per_gpu = 1
    cfg.max_length = 16
    cfg.remove_microbatch_padding = False
    cfg.logger = "console"
    # ckpt_path must be truthy so the save block isn't gated out. The actual
    # save is monkeypatched below so nothing is written to disk.
    cfg.ckpt_path = "/fake/sft-callback-test"
    cfg.ckpt_interval = -1
    cfg.hf_save_interval = -1
    return cfg


def _dummy_tokenized() -> list[dict]:
    """A synthetic example (10 input tokens, 4 response tokens each) for SFT."""
    example = {
        "input_ids": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "attention_mask": [1] * 10,
        "num_actions": 4,
        "loss_mask": [1, 1, 1, 1],
    }
    return [example]


def _build_minimal_trainer(dispatch_mock: MagicMock) -> SFTTrainer:
    """Build an SFTTrainer with mocked dispatch."""
    cfg = _build_test_sft_config()
    skyrl_cfg = build_skyrl_config_for_sft(cfg)
    trainer = SFTTrainer(cfg, skyrl_cfg=skyrl_cfg)
    attach_mock_sft_deps(trainer, dispatch_mock)
    return trainer


def test_sft_train_step_opts_out_of_per_token_outputs(mock_dispatch):
    """train_step opts out of unused per-token outputs."""
    trainer = _build_minimal_trainer(mock_dispatch)
    batch = trainer.collator(_dummy_tokenized(), batch_size=1)

    trainer.train_step(batch, step=1)

    mock_dispatch.forward_backward.assert_called_once()
    call = mock_dispatch.forward_backward.call_args
    assert call.kwargs["loss_fn"] == "cross_entropy"
    assert call.kwargs["return_per_token_outputs"] is False


def test_sft_run_eval_opts_out_of_per_token_outputs(mock_dispatch):
    """run_eval reads only ``output.metrics["loss"]``; it skips per-token outputs."""
    trainer = _build_minimal_trainer(mock_dispatch)
    trainer.eval_dataloaders = [("evalset", trainer.build_eval_dataloader(_dummy_tokenized()))]

    metrics, _ = trainer.run_eval()

    assert "evalset/loss" in metrics
    mock_dispatch.forward.assert_called()
    for call in mock_dispatch.forward.call_args_list:
        assert call.kwargs["loss_fn"] == "cross_entropy"
        assert call.kwargs["return_per_token_outputs"] is False


@pytest.mark.parametrize("in_flight", [False, True])
def test_save_checkpoint_marks_latest_only_once_write_is_durable(mock_dispatch, tmp_path, in_flight):
    """An async save's step becomes `latest` (and old checkpoints are pruned) only after it is finalized."""
    trainer = _build_minimal_trainer(mock_dispatch)
    trainer.sft_cfg.ckpt_path = str(tmp_path)
    trainer.sft_cfg.max_ckpts_to_keep = 1
    trainer.train_dataloader = None
    mock_dispatch.save_checkpoint.return_value = not in_flight
    latest = tmp_path / "latest_ckpt_global_step.txt"

    def read_latest():
        return latest.read_text() if latest.exists() else None

    # Record what `latest` said each time a pending write was finalized.
    latest_at_finalize = []
    mock_dispatch.finalize_pending_saves.side_effect = lambda model: latest_at_finalize.append(read_latest())

    trainer.global_step = 1
    trainer.save_checkpoint()
    assert read_latest() == (None if in_flight else "1")

    trainer.global_step = 2
    trainer.save_checkpoint()
    if in_flight:
        # Step 1 was finalized before it became `latest`; step 2 is still being written, so it is
        # neither `latest` nor counted when pruning: step 1 survives max_ckpts_to_keep=1.
        assert latest_at_finalize[-1] is None
        assert read_latest() == "1"
        assert sorted(p.name for p in tmp_path.glob("global_step_*")) == ["global_step_1", "global_step_2"]
    else:
        assert read_latest() == "2"

    # With a write in flight, the next save finalizes step 2, marks it `latest`, then prunes step 1.
    trainer.global_step = 3
    trainer.save_checkpoint()
    if in_flight:
        assert latest_at_finalize[-1] == "1"
        assert read_latest() == "2"
        assert sorted(p.name for p in tmp_path.glob("global_step_*")) == ["global_step_2", "global_step_3"]
    else:
        assert read_latest() == "3"
        assert [p.name for p in tmp_path.glob("global_step_*")] == ["global_step_3"]


def test_load_checkpoint_removes_stale_newer_step_on_latest_resume(mock_dispatch, tmp_path):
    """Resuming from `latest` removes stale higher-step checkpoint directories."""
    (tmp_path / "global_step_10").mkdir()
    (tmp_path / "global_step_20").mkdir()
    (tmp_path / "latest_ckpt_global_step.txt").write_text("10")

    trainer = _build_minimal_trainer(mock_dispatch)
    trainer.sft_cfg.ckpt_path = str(tmp_path)
    trainer.sft_cfg.ckpt_interval = 10
    trainer.sft_cfg.max_ckpts_to_keep = 1
    trainer.sft_cfg.resume_from = "latest"
    trainer.train_dataloader = None
    mock_dispatch.save_checkpoint.return_value = True

    resumed_step = trainer.load_checkpoint()
    assert resumed_step == 10
    assert [p.name for p in tmp_path.glob("global_step_*")] == ["global_step_10"]

    trainer.global_step = 15
    trainer.save_checkpoint()
    assert (tmp_path / "latest_ckpt_global_step.txt").read_text() == "15"
    assert [p.name for p in tmp_path.glob("global_step_*")] == ["global_step_15"]


def test_load_checkpoint_preserves_newer_step_when_not_latest_or_invalid(mock_dispatch, tmp_path):
    """Explicit resume paths, failed consistency checks, and missing target dirs do not delete newer folders."""
    (tmp_path / "global_step_10").mkdir()
    (tmp_path / "global_step_50").mkdir()
    (tmp_path / "latest_ckpt_global_step.txt").write_text("10")

    trainer = _build_minimal_trainer(mock_dispatch)
    trainer.sft_cfg.ckpt_path = str(tmp_path)
    trainer.sft_cfg.ckpt_interval = 10

    trainer.sft_cfg.resume_from = "latest"
    with pytest.raises(ValueError, match="Inconsistent checkpoint folder"):
        trainer.load_checkpoint()
    assert sorted(p.name for p in tmp_path.glob("global_step_*")) == ["global_step_10", "global_step_50"]

    trainer.sft_cfg.resume_from = str(tmp_path / "global_step_10")
    assert trainer.load_checkpoint() == 10
    assert sorted(p.name for p in tmp_path.glob("global_step_*")) == ["global_step_10", "global_step_50"]

    # If the target directory at `latest` is missing, raise FileNotFoundError without deleting newer dirs.
    (tmp_path / "global_step_10").rmdir()
    (tmp_path / "global_step_50").rmdir()
    (tmp_path / "global_step_20").mkdir()
    trainer.sft_cfg.resume_from = "latest"
    with pytest.raises(FileNotFoundError):
        trainer.load_checkpoint()
    assert [p.name for p in tmp_path.glob("global_step_*")] == ["global_step_20"]
