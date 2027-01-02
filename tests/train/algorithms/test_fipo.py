"""CPU checks for the FIPO scan, influence weights and policy gradient."""

import math

import cloudpickle
import numpy as np
import pytest
import torch

from skyrl.backends.skyrl_train.utils.fipo import (
    compute_discounted_future_kl,
    compute_fipo_influence,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    PolicyLossRegistry,
    apply_loss_reduction_to_advantages_minibatch,
    fipo_policy_loss,
    ppo_policy_loss,
)
from skyrl.train.config import AlgorithmConfig, FIPOConfig, OffPolicyCorrectionConfig


def test_registered_loss_cloudpickle_round_trip():
    restored = cloudpickle.loads(cloudpickle.dumps(PolicyLossRegistry.get("fipo")))
    x = torch.tensor([[0.1, -0.2]], requires_grad=True)
    args = (x, torch.zeros_like(x), torch.ones_like(x), AlgorithmConfig(policy_loss_type="fipo"))
    loss, metrics = restored(*args)
    expected, expected_metrics = fipo_policy_loss(*args)
    assert metrics == expected_metrics
    assert torch.equal(loss, expected)
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.autograd.grad(expected, x)[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("decay_rate", [1e-300, 1e-12, 1e12])
def test_extreme_half_lives_preserve_unit_diagonal(dtype, decay_rate):
    # Each row is an impulse at a different position, including across block boundaries.
    x = torch.eye(7, dtype=dtype)
    result = compute_discounted_future_kl(x, decay_rate=decay_rate, chunk_size=3)
    assert torch.equal(result.diagonal(), torch.ones(7, dtype=dtype))
    expected = [[2 ** (-(i - j) / decay_rate) if j <= i else 0 for j in range(7)] for i in range(7)]
    torch.testing.assert_close(result, x.new_tensor(expected), rtol=1e-14, atol=0)


@pytest.mark.parametrize("decay_rate", [0.5, 1.0, 3.75, 32.0])
def test_constant_and_impulse(decay_rate):
    x = torch.zeros(2, 19, dtype=torch.float64)
    x[0] = -0.25
    x[1, 13] = 2.0
    gamma = 2 ** (-1 / decay_rate)
    t = torch.arange(19, dtype=x.dtype)
    actual = compute_discounted_future_kl(x, decay_rate=decay_rate, chunk_size=4)
    torch.testing.assert_close(actual[0], -0.25 * (1 - gamma ** (19 - t)) / (1 - gamma))
    torch.testing.assert_close(actual[1], torch.where(t <= 13, 2 * gamma ** (13 - t), 0.0))


@pytest.fixture(scope="module", params=[1, 2, 7, 16, 128, 129, 255, 256, 513, 2048])
def scan_reference(request):
    """Compute each suffix independently in fp64 once per sequence length."""
    length = request.param
    generator = torch.Generator().manual_seed(length)
    x = torch.randn(3, length, generator=generator)
    mask = torch.randint(0, 4, x.shape, generator=generator) / 2
    participation = torch.rand(x.shape, generator=generator) > 0.2
    values = x.double() * mask * participation
    discounts = 2.0 ** (-torch.arange(length, dtype=torch.float64) / 32)
    expected = torch.stack([(values[:, t:] * discounts[: length - t]).sum(1) for t in range(length)], dim=1)
    return x, mask, participation, expected


@pytest.mark.parametrize("chunk_size", [1, 3, 16, 64, 128, 512])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("autocast", [False, True])
def test_scan_matches_direct_sum(scan_reference, chunk_size, dtype, autocast):
    x, mask, participation, expected = scan_reference
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        result = compute_discounted_future_kl(x.to(dtype), mask, participation, chunk_size=chunk_size)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(result, expected.to(dtype), atol=tol, rtol=tol)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_scan_filters_nonfinite_inputs_before_weighting(invalid):
    x = torch.tensor([[1.0, invalid, invalid, 2.0]])
    mask = torch.tensor([[0.5, 0.0, 2.0, 1.5]])
    participation = torch.tensor([[1, 1, 0, 1]])
    result = compute_discounted_future_kl(x, mask, participation, decay_rate=1, chunk_size=2)
    torch.testing.assert_close(result, torch.tensor([[0.875, 0.75, 1.5, 3.0]]))


@pytest.mark.parametrize("param", ["decay_rate", "chunk_size"])
@pytest.mark.parametrize("value", [True, False, 0, -1, math.inf, -math.inf, math.nan, None])
def test_invalid_scan_parameters(param, value):
    with pytest.raises(ValueError, match=param):
        compute_discounted_future_kl(torch.ones(2, 3), **{param: value})


def test_invalid_shapes():
    x = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="rollout_logprobs"):
        fipo_policy_loss(x, x, x, AlgorithmConfig(policy_loss_type="fipo"), rollout_logprobs=x[:1])
    with pytest.raises(ValueError, match="2D"):
        compute_discounted_future_kl(x[0])
    for name in ("participation_mask", "loss_mask"):
        with pytest.raises(ValueError, match=name):
            compute_discounted_future_kl(x, **{name: x[:1]})
    with pytest.raises(ValueError, match="2D"):
        compute_fipo_influence(x[0], x[0], x[0], FIPOConfig())
    for name in ("old_log_probs", "advantages", "loss_mask"):
        inputs = {"old_log_probs": x, "advantages": x, "loss_mask": x}
        inputs[name] = x[:1]
        with pytest.raises(ValueError, match=name):
            compute_fipo_influence(x, fipo_config=FIPOConfig(), **inputs)


def test_fractional_mask_scales_contributions_and_preserves_distance():
    x = torch.tensor([[0.2, 0.0, 0.4]])
    mask = torch.tensor([[0.5, 0.0, 2.0]])
    config = FIPOConfig(decay_rate=1.0, clip_range=None)
    weights, metrics = compute_fipo_influence(x, torch.zeros_like(x), torch.ones_like(x), config, loss_mask=mask)
    # F[0] includes the final contribution two positions away, even across a gap.
    torch.testing.assert_close(weights, torch.tensor([[0.3, 0.0, 0.8]]).exp())
    assert metrics["fipo_future_kl_mean"] == pytest.approx(0.55)
    assert metrics["fipo_influence_weight_mean"] == pytest.approx((math.exp(0.3) + math.exp(0.8)) / 2)


@pytest.mark.parametrize("clip_ratio_c", [0.5, 1.0, True, np.bool_(True), "3", math.inf, -math.inf, math.nan, None])
@pytest.mark.parametrize("dual,participate", [(True, False), (False, True), (True, True), (False, False)])
def test_clip_ratio_c_validation(clip_ratio_c, dual, participate):
    x = torch.zeros(1, 2)
    fipo = FIPOConfig(use_dual_clip=dual, dual_clip_participation_mask=participate)
    config = AlgorithmConfig(policy_loss_type="fipo", fipo=fipo, clip_ratio_c=clip_ratio_c)
    if participate:
        with pytest.raises(ValueError, match="clip_ratio_c"):
            compute_fipo_influence(x, x, x, fipo, clip_ratio_c=clip_ratio_c)
    else:
        compute_fipo_influence(x, x, x, fipo, clip_ratio_c=clip_ratio_c)
    if dual or participate:
        with pytest.raises(ValueError, match="clip_ratio_c"):
            fipo_policy_loss(x, x, x, config)
    else:
        assert fipo_policy_loss(x, x, x, config)[0] == 0


def test_numpy_scan_and_clip_parameters():
    x = torch.tensor([[0.0, 0.25, 1.5]])
    actual = compute_discounted_future_kl(x, decay_rate=np.float64(1), chunk_size=np.int64(2))
    torch.testing.assert_close(actual, x.new_tensor([[0.5, 1.0, 1.5]]))
    args = (x, torch.zeros_like(x), -torch.ones_like(x))
    for c in (np.float64(3), np.int64(3)):
        loss, metrics = fipo_policy_loss(*args, AlgorithmConfig(policy_loss_type="fipo", clip_ratio_c=c))
        expected = fipo_policy_loss(*args, AlgorithmConfig(policy_loss_type="fipo"))
        torch.testing.assert_close((loss, metrics), expected, rtol=0, atol=0)


@pytest.mark.parametrize("participate", [True, False])
def test_participation_excludes_only_ratios_above_c(participate):
    x = torch.tensor([[0.0, math.log(4), math.log(2)]], dtype=torch.float64)
    config = FIPOConfig(decay_rate=1, clip_range=None, dual_clip_participation_mask=participate, use_dual_clip=False)
    weights, metrics = compute_fipo_influence(x, torch.zeros_like(x), torch.ones_like(x), config, clip_ratio_c=2)
    middle = (0 if participate else math.log(4)) + 0.5 * math.log(2)
    expected = x.new_tensor([[0.5 * middle, middle, math.log(2)]])
    torch.testing.assert_close(weights, expected.exp())
    assert metrics["fipo_future_kl_mean"] == pytest.approx(expected.mean().item())


@pytest.mark.parametrize("threshold", [2.0, None])
def test_negative_high_is_safety_bounds(threshold):
    # First row hits the lower bound, second hits the upper, third is positive, fourth equals the threshold.
    ratios = torch.tensor([[2.5, 0.01], [2.5, 1.0], [2.5, 1.0], [2.0, 1.0]], dtype=torch.float64)
    adv = torch.tensor([[-1, -1], [-1, -1], [1, 1], [-1, -1]])
    config = FIPOConfig(clip_range=None, decay_rate=1.0, safety_threshold=threshold, safety_min_weight=0.65)
    weights, metrics = compute_fipo_influence(ratios.log(), torch.zeros_like(ratios), adv, config)
    expected = [0.65, 1.0, 2.5, 2.0] if threshold is not None else [0.25, 2.5, 2.5, 2.0]
    torch.testing.assert_close(weights[:, 0], ratios.new_tensor(expected))
    assert metrics["fipo_safety_keep_ratio"] == (0.75 if threshold is not None else 1.0)


@pytest.mark.parametrize(
    "clip_range, high_only, expected, clipfrac",
    [
        (0.2, True, [1, 1, 1.1, 1.2], 0.75),
        (0.2, False, [0.8, 0.9, 1.1, 1.2], 0.5),
        (0.0, True, [1, 1, 1, 1], 1.0),
        (1.5, False, [0.1, 0.9, 1.1, 2.5], 0.25),
        (None, True, [0.1, 0.9, 1.1, 3], 0.0),
    ],
)
def test_weight_clipping(clip_range, high_only, expected, clipfrac):
    x = torch.tensor([[0.1], [0.9], [1.1], [3.0]], dtype=torch.float64).log()
    config = FIPOConfig(clip_range=clip_range, clip_high_only=high_only)
    weights, metrics = compute_fipo_influence(x, torch.zeros_like(x), torch.ones_like(x), config)
    torch.testing.assert_close(weights[:, 0], x.new_tensor(expected))
    assert metrics["fipo_clipfrac"] == clipfrac
    assert metrics["fipo_influence_weight_mean"] == pytest.approx(sum(expected) / len(expected))


@pytest.mark.parametrize("dual", [True, False])
@pytest.mark.parametrize("clip_range", [0.0, 0.2, None])
def test_detached_weights_scale_ppo_gradients(dual, clip_range):
    ratios = torch.tensor([[1.1, 0.95, 1.5, 0.5, 4.0, 1.1]])
    log_probs = ratios.log().requires_grad_()
    old = torch.zeros_like(log_probs)
    adv = torch.tensor([[1.0, -1.0, 1.0, -1.0, -1.0, 1.0]])
    fipo = FIPOConfig(use_dual_clip=dual, clip_range=clip_range, clip_high_only=False, safety_threshold=None)
    config = AlgorithmConfig(policy_loss_type="fipo", fipo=fipo)
    base = AlgorithmConfig(policy_loss_type="dual_clip" if dual else "regular")
    weights, _ = compute_fipo_influence(log_probs, old, adv, fipo)
    assert not weights.requires_grad and weights.grad_fn is None
    loss, metrics = fipo_policy_loss(log_probs, old, adv, config)
    base_loss, base_metrics = ppo_policy_loss(log_probs, old, adv, base)
    grad = torch.autograd.grad(loss, log_probs)[0]
    base_grad = torch.autograd.grad(base_loss, log_probs)[0]
    assert metrics["clip_ratio"] == base_metrics["clip_ratio"] == pytest.approx(2 / 6)
    assert (grad != 0).tolist() == [[True, True, False, False, not dual, True]]
    torch.testing.assert_close(grad, weights * base_grad, rtol=0, atol=0)
    if clip_range == 0:
        assert torch.equal(loss, base_loss)
        assert torch.equal(grad, base_grad)
    else:
        assert not torch.equal(grad, base_grad)


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_zero_clip_range_recovers_masked_ppo(dual, dtype):
    x = torch.tensor([[0.1, -0.2, 0.7, 1.5, 0.1]], dtype=dtype, requires_grad=True)
    old = torch.zeros_like(x)
    adv = x.new_tensor([[1.25, -0.75, 0.8, -1.25, 0.5]])
    mask = x.new_tensor([[1, 1, 1, 1, 0]])
    base = AlgorithmConfig(policy_loss_type="dual_clip" if dual else "regular")
    config = AlgorithmConfig(policy_loss_type="fipo", fipo=FIPOConfig(clip_range=0.0, use_dual_clip=dual))
    loss, metrics = fipo_policy_loss(x, old, adv, config, mask)
    # The fp16 surrogate uses fp32 so exp(20) remains representable.
    if dtype == torch.float16:
        expected, base_metrics = ppo_policy_loss(x.float(), old.float(), adv.float(), base, mask)
    else:
        expected, base_metrics = ppo_policy_loss(x, old, adv, base, mask)
    assert torch.equal(loss, expected)
    assert metrics["clip_ratio"] == base_metrics["clip_ratio"]
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.autograd.grad(expected, x)[0])


@pytest.mark.parametrize("dual", [False, True])
def test_zero_clip_range_large_fp16_ratio(dual):
    x = torch.tensor([[0.0, 0.0]], dtype=torch.float16, requires_grad=True)
    old = torch.full_like(x, -15.0)
    adv = x.new_tensor([[-0.001, 0.0]])
    config = AlgorithmConfig(policy_loss_type="fipo", fipo=FIPOConfig(clip_range=0.0, use_dual_clip=dual))
    loss, _ = fipo_policy_loss(x, old, adv, config)
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(-adv[0, 0].item() * (3 if dual else math.exp(15)))
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, 0] == (0 if dual else loss.detach().half())


@pytest.mark.parametrize("clip_range", [0.0, 0.2, None])
def test_bf16_autocast_preserves_fp32_advantages(clip_range):
    x = torch.tensor([[-0.125, -0.75, -1.0]], dtype=torch.bfloat16, requires_grad=True)
    old = x.new_tensor([[-0.25, -0.625, -1.5]])
    adv = torch.tensor([[1.0001, -0.9999, 0.5001]])
    config = AlgorithmConfig(policy_loss_type="fipo", fipo=FIPOConfig(clip_range=clip_range))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = fipo_policy_loss(x, old, adv, config)
    expected, reference_metrics = fipo_policy_loss(x.float(), old.float(), adv, config)
    assert loss.dtype == torch.float32
    assert torch.equal(loss, expected) and metrics == reference_metrics
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.autograd.grad(expected, x)[0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("max_future_kl", [100.0, 1000.0])
@pytest.mark.parametrize("clip_range", [None, 1e308])
def test_exponent_ceiling(dtype, max_future_kl, clip_range):
    fipo = FIPOConfig(
        clip_range=clip_range, clip_high_only=False, max_future_kl=max_future_kl, dual_clip_participation_mask=False
    )
    x = torch.full((2, 64), 20.0, dtype=dtype)
    x[1].neg_()
    x[:, 0] = 0
    x.requires_grad_()
    old, adv = torch.zeros_like(x), torch.ones_like(x)
    weights, metrics = compute_fipo_influence(x, old, adv, fipo)
    limit = min(max_future_kl, 0.5 * math.log(torch.finfo(dtype).max))
    assert weights.dtype == dtype
    assert torch.isfinite(weights).all()
    assert weights[0, 0].item() == pytest.approx(math.exp(limit), rel=0.005)
    assert weights[1, 0].item() == pytest.approx(math.exp(-limit), rel=0.005, abs=0)
    assert all(math.isfinite(v) for v in metrics.values())
    loss, _ = fipo_policy_loss(x, old, adv, AlgorithmConfig(policy_loss_type="fipo", fipo=fipo))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_no_mask_is_equivalent_to_all_active_with_tis():
    x = torch.tensor([[0.2, -0.1, 0.1]], requires_grad=True)
    old = torch.zeros_like(x)
    adv = torch.ones_like(x)
    config = AlgorithmConfig(
        policy_loss_type="fipo", off_policy_correction=OffPolicyCorrectionConfig(tis_ratio_type="token")
    )
    rollout = old - 0.1
    actual = fipo_policy_loss(x, old, adv, config, None, rollout)
    expected = fipo_policy_loss(x, old, adv, config, torch.ones_like(x), rollout)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


CORRECTIONS = [
    ({"tis_ratio_type": "token"}, "tis_token_clip_high_ratio"),
    ({"tis_ratio_type": "sequence"}, "tis_seq_clip_high_ratio"),
    ({"sequence_mask_metric": "product"}, "product_sequence_mask_masked_ratio"),
    ({"sequence_mask_metric": "geometric"}, "geo_sequence_mask_masked_ratio"),
    ({"outlier_token_is_threshold_high": 2.0}, "outlier_seq_masked_ratio"),
    ({"token_mask_is_threshold_low": 0.5, "token_mask_is_threshold_high": 2.0}, "token_mask_ratio"),
]


@pytest.mark.parametrize("correction,metric", CORRECTIONS)
@pytest.mark.parametrize("shape", [(1, 1), (2, 5)])
def test_fully_masked_corrections(shape, correction, metric):
    config = AlgorithmConfig(policy_loss_type="fipo", off_policy_correction=OffPolicyCorrectionConfig(**correction))
    x = torch.full(shape, math.nan, requires_grad=True)
    mask = torch.zeros_like(x)
    loss, metrics = fipo_policy_loss(x, x.detach(), torch.full_like(x, math.inf), config, mask, -x.detach())
    assert loss.item() == metrics[metric] == metrics["clip_ratio"] == metrics["is_ratio_std"] == 0.0
    assert all(math.isfinite(value) for value in metrics.values())
    loss.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("correction,metric", CORRECTIONS)
@pytest.mark.parametrize("padding", [math.nan, math.inf, -math.inf])
def test_nonfinite_padding_has_zero_gradient(padding, correction, metric):
    mask = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=torch.bool)
    config = AlgorithmConfig(
        policy_loss_type="fipo",
        fipo=FIPOConfig(chunk_size=2),
        off_policy_correction=OffPolicyCorrectionConfig(**correction),
    )

    def evaluate(pad):
        log_probs = torch.tensor([[0.1, pad, -0.1, pad], [pad, 1.0, 0.5, 0.1]], requires_grad=True)
        old = torch.zeros_like(log_probs).masked_fill(~mask, pad)
        adv = torch.tensor([[1.0, pad, -1.0, pad], [pad, -1.0, 1.0, -1.0]])
        weights, metrics = compute_fipo_influence(log_probs, old, adv, config.fipo, loss_mask=mask)
        rollout = old.clone()
        rollout[0, 0] = -2.0
        loss, loss_metrics = fipo_policy_loss(log_probs, old, adv, config, mask, rollout_logprobs=rollout)
        assert loss_metrics[metric] > 0
        loss.backward()
        assert (weights[~mask] == 1).all() and torch.isfinite(weights).all()
        assert torch.isfinite(loss) and torch.isfinite(log_probs.grad).all()
        assert (log_probs.grad[~mask] == 0).all()
        assert all(isinstance(v, float) and math.isfinite(v) for v in loss_metrics.values())
        return weights, metrics, loss, loss_metrics, log_probs.grad

    torch.testing.assert_close(evaluate(padding), evaluate(0.0), atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(0, 7), (2, 0), (0, 0), (2, 7)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_no_active_tokens(shape, dtype):
    x = torch.zeros(shape, dtype=dtype, requires_grad=True)
    mask = torch.zeros_like(x) if x.numel() else None
    result = compute_discounted_future_kl(x, mask)
    assert result.shape == shape and result.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    config = AlgorithmConfig(policy_loss_type="fipo")
    weights, metrics = compute_fipo_influence(x, x, x, config.fipo, loss_mask=mask)
    assert torch.equal(weights, torch.ones_like(x))
    assert metrics == {
        "fipo_future_kl_mean": 0.0,
        "fipo_influence_weight_mean": 0.0,
        "fipo_safety_keep_ratio": 1.0,
        "fipo_clipfrac": 0.0,
    }
    loss, loss_metrics = fipo_policy_loss(x, x.detach(), torch.ones_like(x), config, mask)
    assert loss.item() == 0 and loss_metrics == {"clip_ratio": 0.0, **metrics}
    loss.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize(
    "reduction", ["token_mean", "token_mean_legacy", "sequence_mean", "seq_mean_token_sum_norm", "prompt_mean"]
)
@pytest.mark.parametrize("correction,metric", CORRECTIONS)
def test_reduction_and_off_policy_correction(reduction, correction, metric):
    """Applying FIPO to scaled advantages matches PPO with the same detached weights and correction."""
    mask = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.float32)
    adv = torch.tensor([[1, -1, 2], [-1, -1, -1], [1, 2, -1], [1, 1, 1]], dtype=torch.float32)
    scaled = apply_loss_reduction_to_advantages_minibatch(
        adv, mask, reduction, micro_batch_size=2, max_seq_len=5, prompt_boundaries=[(0, 1), (1, 4)]
    )
    old = torch.full_like(mask, -3.0)
    log_probs = (old + torch.tensor([0.1, -0.1, 0.5])).requires_grad_()
    rollout = old.clone()
    rollout[0, 0] -= 2
    rollout[1, 0] += 0.2
    kwargs = {"loss_reduction": reduction, "off_policy_correction": OffPolicyCorrectionConfig(**correction)}
    config = AlgorithmConfig(policy_loss_type="fipo", **kwargs)
    base = AlgorithmConfig(policy_loss_type="dual_clip", **kwargs)
    weights, _ = compute_fipo_influence(log_probs, old, scaled, config.fipo, loss_mask=mask)
    loss, metrics = fipo_policy_loss(log_probs, old, scaled, config, mask, rollout)
    expected, base_metrics = ppo_policy_loss(log_probs, old, scaled * weights, base, mask, rollout)
    assert metrics[metric] > 0
    assert base_metrics.items() <= metrics.items()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, log_probs), torch.autograd.grad(expected, log_probs))
