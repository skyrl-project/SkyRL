"""Logprob-diff moments pool tokens within a step, but average moments across steps."""

from unittest.mock import MagicMock

import pytest
import torch

from skyrl.backends.skyrl_train.workers.worker_utils import (
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_MAX_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_MIN_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY,
    MINIBATCH_ROLLOUT_LOGPROB_DIFF_STD_KEY,
    all_reduce_metrics,
    compute_minibatch_rollout_logprob_diff_metrics,
    reduce_metrics,
)
from skyrl.train.utils.trainer_utils import finalize_minibatch_rollout_logprob_diff_std


def _pool_step(ranks, sum_loss_metrics):
    """Exercise production helpers with simulated DP arithmetic, not real collectives."""
    local_metrics = []
    for microbatches in ranks:
        metrics = [
            compute_minibatch_rollout_logprob_diff_metrics(-diff, torch.zeros_like(diff), mask)
            for diff, mask in microbatches
        ]
        local_metrics.append(
            reduce_metrics({key: [metric[key] for metric in metrics] for key in metrics[0]}, sum_loss_metrics)
        )
    assert all(set(metrics) == set(local_metrics[0]) for metrics in local_metrics)

    def all_reduce(metrics, op, group=None):
        reducers = {"sum": sum, "mean": lambda values: sum(values) / len(values), "min": min, "max": max}
        return {key: reducers[op]([local[key] for local in local_metrics]) for key in metrics}

    strategy = MagicMock()
    strategy.all_reduce.side_effect = all_reduce
    result = all_reduce_metrics(local_metrics[0], strategy, sum_loss_metrics=sum_loss_metrics)
    # Raw accumulation fields must not leak into worker/Tinker consumers or cross-step reduction.
    assert set(result) == {
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY,
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY,
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_MAX_KEY,
        MINIBATCH_ROLLOUT_LOGPROB_DIFF_MIN_KEY,
    }
    return result


@pytest.mark.parametrize("sum_loss_metrics", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    "partitions",
    [
        [[(0, 1, 2, 3)]],
        [[(0, 1), (2, 3)]],
        [[(0,), (1, 2, 3)]],
        [[(0, 1)], [(2, 3)]],
        [[(0,)], [(1, 2, 3)]],
        [[(0, 1, 2, 3), (4, 5)]],
        [[(0, 1, 2, 3)], [(4, 5)]],
        [[(0, 1, 4), (2, 3, 5)]],
        [[(4,)], [(5,)]],
    ],
    ids=[
        "one",
        "equal_micro",
        "unequal_micro",
        "equal_dp",
        "unequal_dp",
        "empty_micro",
        "empty_dp",
        "padding",
        "globally_empty",
    ],
)
def test_logprob_diff_partition_invariance(partitions, masked, sum_loss_metrics):
    if not masked and any(index >= 4 for rank in partitions for batch in rank for index in batch):
        pytest.skip("Empty partitions and padding require a mask")
    diffs = torch.tensor([1, 2, 2, 2, 999, 777], dtype=torch.float64)
    mask = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.float64) if masked else None
    ranks = [
        [(diffs[list(indices)], mask[list(indices)] if masked else None) for indices in rank] for rank in partitions
    ]
    # Oracle selects and concatenates eligible observations independently of production helpers.
    eligible = torch.cat(
        [diff[loss_mask.bool()] if loss_mask is not None else diff for rank in ranks for diff, loss_mask in rank]
    )
    result = _pool_step(ranks, sum_loss_metrics)
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY] == pytest.approx(
        eligible.mean().item() if eligible.numel() else 0.0
    )
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY] == pytest.approx(
        eligible.square().mean().item() if eligible.numel() else 0.0
    )
    finalize_minibatch_rollout_logprob_diff_std(result)
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_STD_KEY] == pytest.approx(
        eligible.std(unbiased=False).item() if eligible.numel() else 0.0
    )


def test_logprob_diff_keeps_equal_step_weighting():
    """Unequal optimizer-step token counts must not turn into cross-step token weighting."""
    steps = [
        _pool_step([[(torch.tensor([1.0]), None)]], True),
        _pool_step([[(torch.tensor([2.0, 2.0, 2.0]), None)]], True),
    ]
    result = reduce_metrics({key: [step[key] for step in steps] for key in steps[0]})
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_MEAN_KEY] == 1.5
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_SQ_MEAN_KEY] == 2.5
    finalize_minibatch_rollout_logprob_diff_std(result)
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_STD_KEY] == 0.5


def test_logprob_diff_variance_includes_between_partition_means():
    diffs = [torch.tensor([0.0, 0.0]), torch.tensor([10.0, 10.0, 10.0, 10.0])]
    result = _pool_step([[(diff, None) for diff in diffs]], True)
    finalize_minibatch_rollout_logprob_diff_std(result)
    assert result[MINIBATCH_ROLLOUT_LOGPROB_DIFF_STD_KEY] == pytest.approx(torch.cat(diffs).std(unbiased=False).item())


def test_unrelated_sum_and_count_suffixes_still_average():
    result = reduce_metrics({"unrelated_sum": [1.0, 3.0], "unrelated_count": [1.0, 3.0]})
    assert result == {"unrelated_sum": 2.0, "unrelated_count": 2.0}
