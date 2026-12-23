"""The Tmax recipe's dppo_capped loss: SkyRL's dppo with each token's gradient weight capped at min(r, c)."""

import pytest
import torch

from examples.train_integrations.harbor_skycap.tmax.dppo_capped import (
    make_dppo_capped_loss,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import dppo_policy_loss
from skyrl.train.config import AlgorithmConfig


def inputs(delta: float):
    """Six tokens whose ratios r = exp(log pi - log mu) span both sides of a cap of 10."""
    log_ratio = torch.log(torch.tensor([[0.5, 1.0, 2.0, 9.0, 11.0, 50.0]]))
    rollout = torch.log(torch.tensor([[0.001, 0.02, 0.1, 0.002, 0.003, 0.0004]]))
    log_probs = (rollout + log_ratio).clone().requires_grad_(True)
    advantages = torch.tensor([[1.0, -1.0, 1.0, 1.0, -1.0, 1.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    config = AlgorithmConfig()
    config.dppo.delta_low = config.dppo.delta_high = delta
    return log_probs, rollout, advantages, loss_mask, config


def loss_and_grad(loss_fn, delta: float):
    log_probs, rollout, advantages, loss_mask, config = inputs(delta)
    loss, metrics = loss_fn(
        log_probs, rollout.clone(), advantages, config, loss_mask=loss_mask, rollout_logprobs=rollout
    )
    loss.backward()
    return loss.detach(), log_probs.grad, metrics, log_probs.detach() - rollout, advantages, loss_mask


@pytest.mark.parametrize("delta", [1.0, 0.1])
def test_no_binding_cap_is_skyrls_dppo(delta):
    """A cap no ratio reaches gives SkyRL's dppo exactly: loss, gradient and mask (delta 0.1 masks some tokens)."""
    ours = loss_and_grad(make_dppo_capped_loss(1e9), delta)
    theirs = loss_and_grad(dppo_policy_loss, delta)
    torch.testing.assert_close(ours[0], theirs[0])
    torch.testing.assert_close(ours[1], theirs[1])
    assert ours[2]["clip_ratio"] == theirs[2]["clip_ratio"]
    assert ours[2]["dppo_ratio_capped_frac"] == 0.0


def test_gradient_weight_is_min_ratio_cap():
    """With every token kept (delta 1.0), d loss / d log pi = -A * min(r, c) on unmasked tokens."""
    loss, grad, metrics, log_ratio, advantages, loss_mask = loss_and_grad(make_dppo_capped_loss(10.0), 1.0)
    weight = log_ratio.exp().clamp(max=10.0)
    torch.testing.assert_close(grad, -advantages * weight * loss_mask)
    torch.testing.assert_close(loss, (-advantages * weight * loss_mask).sum())
    # r = 11 is capped among the five unmasked tokens; r = 50 is masked out of the loss.
    assert metrics["dppo_ratio_capped_frac"] == pytest.approx(1 / 5)


@pytest.mark.parametrize("cap, registered", [("0", []), ("10", [10.0])])
def test_entrypoint_registers_the_capped_loss_only_for_a_cap(monkeypatch, cap, registered):
    """DPPO_RATIO_CAP=0 runs SkyRL's own dppo: the entrypoint must start without registering dppo_capped."""
    from examples.train_integrations.harbor_skycap.tmax import main_tmax

    calls = []
    monkeypatch.setenv("DPPO_RATIO_CAP", cap)
    monkeypatch.setattr(main_tmax, "register_dppo_capped", calls.append)
    monkeypatch.setattr(main_tmax, "harbor_skycap_main", lambda: calls.append("main"))
    main_tmax.main()
    assert calls == registered + ["main"]


@pytest.mark.parametrize("cap", [0.0, -1.0])
def test_cap_must_be_positive(cap):
    with pytest.raises(ValueError, match="must be positive"):
        make_dppo_capped_loss(cap)


def test_score_centering_is_refused():
    log_probs, rollout, advantages, loss_mask, config = inputs(1.0)
    with pytest.raises(ValueError, match="score centering"):
        make_dppo_capped_loss(10.0)(
            log_probs,
            rollout,
            advantages,
            config,
            loss_mask=loss_mask,
            rollout_logprobs=rollout,
            score_centering_term=torch.zeros_like(rollout),
        )
