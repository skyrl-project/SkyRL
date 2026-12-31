"""Which failed Harbor trials are masked, and the plain Harbor generator's rows for them."""

import pytest

pytest.importorskip("harbor")

from examples.train_integrations.harbor.entrypoints.main_harbor import (  # noqa: E402
    HarborGeneratorConfig,
)
from skyrl.integration.harbor.harbor_generator import (  # noqa: E402
    HarborTrajectoryOutput,
    build_step_wise_generator_output,
)
from skyrl.integration.harbor.masking import mask_failed_trials  # noqa: E402
from skyrl.train.generators.base import TrajectoryID  # noqa: E402

pytestmark = pytest.mark.integrations


@pytest.mark.parametrize(
    "stop_reasons, fraction, masked_whole",
    [
        # 1 of 8 is below the default share: masked by itself, its siblings train.
        (["agent_timeout"] + ["complete"] * 7, 0.25, False),
        # 2 of 8 reaches it, and so does 1 of 4: the share counts, not the number.
        (["agent_timeout"] * 2 + ["complete"] * 6, 0.25, True),
        (["agent_timeout"] + ["complete"] * 3, 0.25, True),
        (["agent_timeout"] * 3 + ["complete"] * 13, 0.25, False),
        # 0 masks the instance on any timeout; 1 only once every trial timed out.
        (["agent_timeout"] + ["complete"] * 7, 0.0, True),
        (["agent_timeout"] * 7 + ["complete"], 1.0, False),
        # 7 of 25 is exactly 0.28, which comparing against 0.28 * 25 would miss.
        (["agent_timeout"] * 7 + ["complete"] * 18, 0.28, True),
        # A failure masks its instance whatever the fraction; a context-length stop is no failure.
        (["error", "agent_timeout", "complete"], 1.0, True),
        (["context_length", "complete"], 0.0, False),
    ],
)
def test_failed_trials_mask_themselves_or_their_instance(stop_reasons, fraction, masked_whole) -> None:
    # A second, healthy instance in the batch is never touched.
    trials = [("a", stop_reason) for stop_reason in stop_reasons] + [("b", "complete")]

    masked, counts = mask_failed_trials(trials, fraction)

    timeouts = stop_reasons.count("agent_timeout")
    alone = [stop_reason == "agent_timeout" for stop_reason in stop_reasons]
    assert masked == ([True] * len(stop_reasons) if masked_whole else alone) + [False]
    assert counts == {
        "num_timeout_trajectories": timeouts,
        "num_error_trajectories": stop_reasons.count("error"),
        "num_masked_instances": int(masked_whole),
        "num_instance_with_timeouts_unmasked": int(not masked_whole and timeouts > 0),
        "num_traj_masked_individually": 0 if masked_whole else timeouts,
    }


@pytest.mark.parametrize("fraction", [0.0, 0.25, 1.0])
def test_with_train_timeouts_a_timeout_masks_nothing_and_a_failure_still_masks_its_instance(fraction) -> None:
    trials = [("a", "agent_timeout"), ("a", "agent_timeout"), ("a", "complete"), ("b", "agent_timeout"), ("b", "error")]

    masked, counts = mask_failed_trials(trials, fraction, train_timeouts=True)

    assert masked == [False, False, False, True, True]
    assert counts == {
        "num_timeout_trajectories": 3,
        "num_error_trajectories": 1,
        "num_masked_instances": 1,
        "num_instance_with_timeouts_unmasked": 1,
        "num_traj_masked_individually": 0,
    }


@pytest.mark.parametrize("stop_reasons", [["agent_timeout"] * 2 + ["complete"] * 2, ["error", "agent_timeout"]])
def test_in_eval_each_failed_trial_is_masked_by_itself(stop_reasons) -> None:
    trials = [("a", stop_reason) for stop_reason in stop_reasons] + [("b", "complete")]

    masked, counts = mask_failed_trials(trials, 0.25, mask_groups=False)

    timeouts = stop_reasons.count("agent_timeout")
    assert masked == [stop_reason in ("agent_timeout", "error") for stop_reason in stop_reasons] + [False]
    assert counts == {
        "num_timeout_trajectories": timeouts,
        "num_error_trajectories": stop_reasons.count("error"),
        "num_masked_instances": 0,
        "num_instance_with_timeouts_unmasked": 1,
        "num_traj_masked_individually": timeouts,
    }


@pytest.mark.parametrize(
    "fraction, mask_groups, rewards, loss_masks, stop_reasons",
    [
        (0.25, True, [0.0, 0.0], [[0], [0]], ["error", "error"]),
        (1.0, True, [0.0, 1.0], [[0], [1]], ["error", "complete"]),
        # Eval: the timeout scores 0 alone, though 1 of 2 reaches the fraction.
        (0.25, False, [0.0, 1.0], [[0], [1]], ["agent_timeout", "complete"]),
    ],
    ids=["training-share-reached", "training-share-not-reached", "eval"],
)
def test_the_plain_harbor_generator_masks_a_lone_timeout_by_itself(
    fraction, mask_groups, rewards, loss_masks, stop_reasons
) -> None:
    turn = [{"prompt_token_ids": [[1, 2]], "completion_token_ids": [[3]], "logprobs": [[-0.5]]}]
    timed_out = HarborTrajectoryOutput(trajectory_id=TrajectoryID("a", 0), stop_reason="agent_timeout")
    passed = HarborTrajectoryOutput(
        trajectory_id=TrajectoryID("a", 1), rollout_details=turn, reward=1.0, stop_reason="complete"
    )

    out = build_step_wise_generator_output(
        [timed_out, passed],
        overlong_filtering=False,
        timeout_mask_instance_fraction=fraction,
        mask_groups=mask_groups,
    )

    assert out["rewards"] == rewards and out["loss_masks"] == loss_masks
    assert out["stop_reasons"] == stop_reasons


def test_the_harbor_generator_config_still_fills_the_generator_defaults() -> None:
    assert HarborGeneratorConfig().eval_sampling_params is not None


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_the_timeout_fraction_must_be_between_zero_and_one(fraction) -> None:
    with pytest.raises(ValueError, match="timeout_mask_instance_fraction must be between 0 and 1"):
        HarborGeneratorConfig(timeout_mask_instance_fraction=fraction)
