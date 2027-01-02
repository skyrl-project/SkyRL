"""
uv run --isolated --extra dev --extra skyrl-train pytest -s tests/train/test_tracking.py
"""

import gc
import signal
import weakref
from unittest.mock import MagicMock, patch

import pytest

from skyrl.train.utils.tracking import Tracking


@pytest.fixture
def mlflow_mock():
    """Provide a mocked mlflow module with no active run so the adapter starts one."""
    mlflow = MagicMock()
    mlflow.active_run.return_value = None
    with patch.dict("sys.modules", {"mlflow": mlflow}):
        yield mlflow


@pytest.fixture(autouse=True)
def restore_sigterm():
    """Tracking installs a SIGTERM handler; restore the default after each test."""
    original = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, original)


def test_wandb_init_receives_tags():
    """Tags passed to Tracking are forwarded to wandb.init."""
    with patch.dict("sys.modules", {"wandb": MagicMock()}) as mocked:
        wandb_mock = mocked["wandb"]
        Tracking(
            project_name="proj",
            experiment_name="exp",
            backend="wandb",
            config={},
            tags=["foo", "bar"],
        )

        wandb_mock.init.assert_called_once()
        kwargs = wandb_mock.init.call_args.kwargs
        assert kwargs["tags"] == ["foo", "bar"]
        assert kwargs["project"] == "proj"
        assert kwargs["name"] == "exp"


def test_wandb_init_tags_default_none():
    """When tags are not provided, wandb.init receives tags=None."""
    with patch.dict("sys.modules", {"wandb": MagicMock()}) as mocked:
        wandb_mock = mocked["wandb"]
        Tracking(
            project_name="proj",
            experiment_name="exp",
            backend="wandb",
            config={},
        )

        wandb_mock.init.assert_called_once()
        assert wandb_mock.init.call_args.kwargs["tags"] is None


def test_mlflow_finish_default_status_finished(mlflow_mock):
    """Tracking.finish() ends the MLflow run with FINISHED by default."""
    tracker = Tracking(project_name="proj", experiment_name="exp", backend="mlflow", config=None)

    tracker.finish()

    mlflow_mock.end_run.assert_called_once_with(status="FINISHED")


def test_mlflow_finish_forwards_status(mlflow_mock):
    """A status passed to Tracking.finish is forwarded to mlflow.end_run."""
    tracker = Tracking(project_name="proj", experiment_name="exp", backend="mlflow", config=None)

    tracker.finish(exit_code=1)

    mlflow_mock.end_run.assert_called_once_with(status="FAILED")


def test_mlflow_finish_is_idempotent(mlflow_mock):
    """Repeated finish() calls (signal + atexit + __del__) only end the run once."""
    tracker = Tracking(project_name="proj", experiment_name="exp", backend="mlflow", config=None)

    tracker.finish(exit_code=1)
    tracker.finish()

    mlflow_mock.end_run.assert_called_once_with(status="FAILED")


def test_sigterm_handler_finishes_run_as_killed(mlflow_mock):
    """A SIGTERM after Tracking init ends the MLflow run with status KILLED.

    Regression test for runs left in RUNNING when the process is killed by a
    signal (e.g. SLURM scancel) rather than exiting cleanly via __del__.
    """
    calls = []

    def previous(signum, frame):
        calls.append((signum, frame))

    signal.signal(signal.SIGTERM, previous)
    tracker = Tracking(project_name="proj", experiment_name="exp", backend="mlflow", config=None)
    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert calls == [(signal.SIGTERM, None)]
    assert signal.getsignal(signal.SIGTERM) is previous
    tracker.finish()
    mlflow_mock.end_run.assert_called_once_with(status="KILLED")


def test_finish_releases_instance_for_gc(mlflow_mock):
    """After finish(), the atexit/SIGTERM hooks must not keep the instance alive."""
    tracker = Tracking(project_name="proj", experiment_name="exp", backend="mlflow", config=None)
    ref = weakref.ref(tracker)
    tracker.finish()

    del tracker
    gc.collect()
    assert ref() is None


def test_vllm_history_metrics_disable_automatic_summaries_once():
    with patch.dict("sys.modules", {"wandb": MagicMock()}) as mocked:
        wandb_mock = mocked["wandb"]
        tracker = Tracking("proj", "exp", backend="wandb", config={})
        tracker.log({"vllm/train/generation_throughput_tok_s": 50, "train/loss": 1}, step=1)
        tracker.log({"vllm/train/generation_throughput_tok_s": 25}, step=2)
        wandb_mock.define_metric.assert_called_once_with("vllm/train/generation_throughput_tok_s", summary="none")
        assert wandb_mock.log.call_count == 2
        assert wandb_mock.log.call_args.kwargs["data"] == {"vllm/train/generation_throughput_tok_s": 25}
        tracker.finish()


def test_finish_removes_regular_sdk_summary_but_preserves_other_metrics():
    with patch.dict("sys.modules", {"wandb": MagicMock()}) as mocked:
        wandb_mock = mocked["wandb"]
        summary = {"vllm/train/rate": 25, "train/loss": 1}
        wandb_mock.run.summary = summary
        tracker = Tracking("proj", "exp", backend="wandb", config={})
        tracker.log({"vllm/train/rate": 25}, step=1)
        tracker.update_summary({"vllm_correct_aggregate/train/rate": 30})
        tracker.finish()
        assert summary == {"train/loss": 1, "vllm_correct_aggregate/train/rate": 30, "run_status": "success"}
        wandb_mock.Api.assert_not_called()
        wandb_mock.finish.assert_called_once()


def test_existing_mlflow_run_keeps_its_own_handler(mlflow_mock):
    mlflow_mock.active_run.return_value = object()
    previous = signal.getsignal(signal.SIGTERM)
    tracker = Tracking("proj", "exp", backend="mlflow")
    tracker.finish()
    assert signal.getsignal(signal.SIGTERM) is previous
    mlflow_mock.end_run.assert_not_called()
