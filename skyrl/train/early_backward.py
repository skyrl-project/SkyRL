"""Backward passes on a part of the training batch, before the rest of its rollouts are finished.

`RayPPOTrainer` uses this with `trainer.early_backward_min_microbatches`. The training stays synchronous: the weights change
once per step, after all rollouts of the step.

The policy loss of a step is a sum over tokens, divided by one denominator of the whole batch (tokens, sequences or
prompts, depending on `trainer.algorithm.loss_reduction`). That denominator is known only when the last rollout is
finished. So every partial backward divides by the same placeholder denominator, and the optimizer step multiplies the
accumulated gradient by placeholder / actual. The result is the gradient of the full batch, up to floating-point
rounding.
"""

import math
from typing import Any, Dict, List, Tuple

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.utils.loss_normalization import (
    MinibatchLossNormalization,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    AdvantageEstimator,
    count_trained_prompts,
)
from skyrl.backends.skyrl_train.workers.worker_utils import MINIBATCH_SUM_METRICS
from skyrl.train.generators.base import GeneratorOutput

# The advantage of a row depends only on the rows of the same prompt.
_PER_PROMPT_ESTIMATORS = (AdvantageEstimator.GRPO, AdvantageEstimator.RLOO, AdvantageEstimator.MAXRL)

# loss_reduction -> the denominator it uses. "token_mean_legacy" is absent: it depends on the micro-batch split.
_DENOMINATOR = {
    "token_mean": "num_loss_tokens",
    "sequence_mean": "num_sequences",
    "seq_mean_token_sum_norm": "num_sequences",
    "prompt_mean": "num_prompts",
}

_LOGPROB_DIFF = "policy/rollout_train_logprobs_abs_diff"
_BIT_MISMATCHES = "policy/rollout_train_logprobs_bit_mismatches"
_NUM_TOKENS = "policy/rollout_train_logprobs_num_tokens"


def validate_early_backward_cfg(cfg: Any) -> None:
    """Reject the settings with which a partial backward would not add up to the full batch's gradient."""
    trainer, algorithm = cfg.trainer, cfg.trainer.algorithm
    min_microbatches = trainer.early_backward_min_microbatches
    megatron = trainer.strategy == "megatron"
    rejected = {
        f"early_backward_min_microbatches={min_microbatches}: it must be above 0": min_microbatches <= 0,
        "policy_mini_batch_size != train_batch_size: it does one optimizer step per training batch": (
            trainer.policy_mini_batch_size != trainer.train_batch_size
        ),
        "trainer.fully_async.enabled=true: it is an option of the synchronous trainer": trainer.fully_async.enabled,
        "trainer.placement.colocate_all=true: generation and training must run at the same time": (
            trainer.placement.colocate_all
        ),
        "dynamic_sampling: it selects from the full batch": algorithm.dynamic_sampling.type is not None,
        "trainer.update_epochs_per_batch > 1: it needs the full batch again": trainer.update_epochs_per_batch != 1,
        "a critic model": trainer.critic.model.path is not None,
        f"advantage_estimator={algorithm.advantage_estimator}: it must be one of "
        f"{[e.value for e in _PER_PROMPT_ESTIMATORS]}": algorithm.advantage_estimator not in _PER_PROMPT_ESTIMATORS,
        "advantage_batch_normalize=true: it needs the advantages of the full batch": (
            algorithm.advantage_batch_normalize
        ),
        f"loss_reduction={algorithm.loss_reduction}: it must be one of {list(_DENOMINATOR)}": (
            algorithm.loss_reduction not in _DENOMINATOR
        ),
        "use_entropy_loss, use_kl_loss or use_kl_in_reward: their denominators differ from the policy loss's": (
            algorithm.use_entropy_loss or algorithm.use_kl_loss or algorithm.use_kl_in_reward
        ),
        "trainer.mtp.enabled=true: the draft loss has its own denominator": trainer.mtp.enabled,
        "a MoE load-balancing loss: Megatron averages it over the micro-batches of one call": (
            megatron and trainer.policy.megatron_config.moe_router_load_balancing_type != "none"
        ),
    }
    reasons = [reason for reason, is_rejected in rejected.items() if is_rejected]
    if reasons:
        raise ValueError("trainer.early_backward_min_microbatches does not support: " + "; ".join(reasons))


def filled_microbatches(generator_output: GeneratorOutput, trainer_cfg: Any, dp_size: int) -> float:
    """How many micro-batches per data-parallel rank these rollouts fill, without the ones the trainer skips.

    It reads the loss masks of the generator. Responses that the trainer masks later (zero-variance filter) still count.
    """
    lengths = [
        len(prompt) + len(response)
        for prompt, response, loss_mask in zip(
            generator_output["prompt_token_ids"], generator_output["response_ids"], generator_output["loss_masks"]
        )
        if any(loss_mask) or not trainer_cfg.skip_masked_responses
    ]
    max_tokens = trainer_cfg.max_tokens_per_microbatch
    if max_tokens > 0:
        # A longer response gets one micro-batch of its own.
        return sum(min(length, max_tokens) for length in lengths) / max_tokens / dp_size
    return len(lengths) / trainer_cfg.micro_train_batch_size_per_gpu / dp_size


def placeholder_normalization(num_prompts: int, samples_per_prompt: int, tokens_per_sample: int):
    """The denominators that every partial backward of a step shares. Their values do not matter, except that they
    keep the accumulated gradient at a normal magnitude."""
    num_sequences = float(num_prompts * samples_per_prompt)
    num_tokens = num_sequences * max(1, tokens_per_sample)
    return MinibatchLossNormalization(
        num_sequences=num_sequences,
        num_loss_tokens=num_tokens,
        # Only the MTP loss reads these three, and the config check rejects it.
        num_model_tokens=num_tokens,
        num_segments=num_sequences,
        min_segment_length=math.inf,
        num_prompts=float(num_prompts),
    )


def actual_normalization(
    full_batch: TrainingInputBatch, prompt_boundaries: List[Tuple[int, int]]
) -> MinibatchLossNormalization:
    """The denominators of the complete batch."""
    counted = MinibatchLossNormalization.from_batch(full_batch)
    return MinibatchLossNormalization(
        counted.num_sequences,
        counted.num_loss_tokens,
        counted.num_model_tokens,
        counted.num_segments,
        counted.min_segment_length,
        num_prompts=float(count_trained_prompts(full_batch["loss_mask"], prompt_boundaries)),
    )


def gradient_scale(
    loss_reduction: str, placeholder: MinibatchLossNormalization, actual: MinibatchLossNormalization
) -> float:
    """placeholder / actual for the denominator of ``loss_reduction``."""
    name = _DENOMINATOR[loss_reduction]
    return getattr(placeholder, name) / max(1.0, getattr(actual, name))


def merge_backward_metrics(chunks: List[Dict[str, float]], loss_scale: float, token_scale: float) -> Dict[str, float]:
    """Combine the metrics of a step's partial backwards into the metrics of the full batch.

    ``loss_scale`` corrects the policy loss as it corrects the gradient. ``token_scale`` does so for the entropy, which
    is always a mean over tokens. Other means are weighted by the micro-batches of each chunk.
    """
    weights = [chunk.get("num_microbatches", 1.0) for chunk in chunks]
    merged: Dict[str, float] = {}
    for key in dict.fromkeys(key for chunk in chunks for key in chunk):
        pairs = [(chunk[key], weight) for chunk, weight in zip(chunks, weights) if key in chunk]
        values = [value for value, _ in pairs]
        if key.endswith("_max"):
            merged[key] = max(values)
        elif key.endswith("_min"):
            merged[key] = min(values)
        elif key in ("num_microbatches", "num_padding_microbatches"):
            merged[key] = sum(values)
        elif key in MINIBATCH_SUM_METRICS:
            merged[key] = sum(values) * token_scale
        elif key == "loss" or key.endswith("_loss"):
            merged[key] = sum(values) * loss_scale
        else:
            merged[key] = sum(value * weight for value, weight in pairs) / sum(weight for _, weight in pairs)
    return merged


def merge_logprob_check_metrics(chunks: List[Dict[str, float]]) -> Dict[str, float]:
    """Combine the rollout-versus-trainer logprob metrics of a step's chunks, as if computed over all tokens at once.

    Returns ``{}`` when no chunk compared logprobs.
    """
    chunks = [chunk for chunk in chunks if chunk.get(_NUM_TOKENS)]
    if not chunks:
        return {}
    counts = [chunk[_NUM_TOKENS] for chunk in chunks]
    total = sum(counts)
    means = [chunk[f"{_LOGPROB_DIFF}_mean"] for chunk in chunks]
    mean = sum(m * n for m, n in zip(means, counts)) / total
    # torch.std divides by n - 1, and is NaN for one token.
    squares = 0.0
    for chunk, m, n in zip(chunks, means, counts):
        within = chunk[f"{_LOGPROB_DIFF}_std"] ** 2 * (n - 1) if n > 1 else 0.0
        squares += within + n * (m - mean) ** 2
    return {
        f"{_LOGPROB_DIFF}_max": max(chunk[f"{_LOGPROB_DIFF}_max"] for chunk in chunks),
        f"{_LOGPROB_DIFF}_min": min(chunk[f"{_LOGPROB_DIFF}_min"] for chunk in chunks),
        f"{_LOGPROB_DIFF}_mean": mean,
        f"{_LOGPROB_DIFF}_std": math.sqrt(squares / (total - 1)) if total > 1 else math.nan,
        _BIT_MISMATCHES: sum(chunk[_BIT_MISMATCHES] for chunk in chunks),
        _NUM_TOKENS: total,
    }
