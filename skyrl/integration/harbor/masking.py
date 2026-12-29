"""Which failed Harbor trials to mask before training, shared by the ``harbor`` and ``harbor_skycap`` generators.

Each generator classifies its trials by stop reason (``complete``, ``context_length``, ``agent_timeout`` or
``error``; ``harbor_skycap`` also ``verifier_timeout``, which trains) and builds its own rows;
``mask_failed_trials`` decides which trials become masked placeholder rows.
"""

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

#: Default for ``generator.timeout_mask_instance_fraction``: a group of 8 is masked at two timeouts.
TIMEOUT_MASK_INSTANCE_FRACTION = 0.25


def mask_failed_trials(
    trials: Sequence[Tuple[str, str]],
    timeout_mask_instance_fraction: float = TIMEOUT_MASK_INSTANCE_FRACTION,
    *,
    mask_groups: bool = True,
    train_timeouts: bool = False,
) -> Tuple[List[bool], Dict[str, int]]:
    """Which trials to mask, from each trial's ``(instance_id, stop_reason)``, and the counts for metrics.

    An instance with an ``error`` trial is masked whole: that trial was never measured, and an advantage estimator
    that compares an instance's trials with each other (``grpo``, ``rloo``, ``maxrl``) would count it as reward 0.
    So is an instance where at least ``timeout_mask_instance_fraction`` of its trials are ``agent_timeout``, since
    a group with that many timeouts points at the task or the infrastructure rather than at one rollout. Below it,
    only the timed-out trials are masked and the rest of the instance trains; those estimators still count a trial
    masked alone as reward 0. The fraction bounds that: masking k of n trials alone lowers the group's mean by k/n
    of the trained trials' mean.

    ``mask_groups=False`` is for eval, which computes no advantage: no instance is masked whole, and each
    ``agent_timeout`` or ``error`` trial is masked alone (it scores 0) while the rest of its instance keeps its rewards.

    With ``train_timeouts``, an ``agent_timeout`` trial masks nothing: it trains with its own reward (0), and
    ``timeout_mask_instance_fraction`` no longer applies. ``num_timeout_trajectories`` still counts it.
    """
    trials_of: Dict[str, List[int]] = defaultdict(list)
    for index, (instance_id, _) in enumerate(trials):
        trials_of[instance_id].append(index)

    masked = [False] * len(trials)
    counts = {
        "num_timeout_trajectories": sum(stop_reason == "agent_timeout" for _, stop_reason in trials),
        "num_error_trajectories": sum(stop_reason == "error" for _, stop_reason in trials),
        "num_masked_instances": 0,
        "num_instance_with_timeouts_unmasked": 0,
        "num_traj_masked_individually": 0,
    }
    for indices in trials_of.values():
        timeouts = [i for i in indices if trials[i][1] == "agent_timeout"]
        errors = [i for i in indices if trials[i][1] == "error"]
        masked_timeouts = [] if train_timeouts else timeouts
        # A division, not ``fraction * len(indices)``: 7 / 25 == 0.28 but 0.28 * 25 > 7 in floating point.
        too_many = bool(masked_timeouts) and len(masked_timeouts) / len(indices) >= timeout_mask_instance_fraction
        if mask_groups and (errors or too_many):
            counts["num_masked_instances"] += 1
            to_mask = indices
        else:
            # With mask_groups, an instance with an error is masked whole above, so errors is empty here.
            to_mask = masked_timeouts + errors
            if timeouts:
                counts["num_instance_with_timeouts_unmasked"] += 1
                counts["num_traj_masked_individually"] += len(masked_timeouts)
        for i in to_mask:
            masked[i] = True
    return masked, counts
