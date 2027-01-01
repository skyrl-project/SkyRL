"""Packed Gated DeltaNet sequences must not leak recurrent state across trajectories."""

import pytest
import torch

pytest.importorskip("causal_conv1d")
pytest.importorskip("fla")

from skyrl.backends.skyrl_train.utils.linear_attention_packing import (  # noqa: E402
    gated_delta_net_layers,
)
from skyrl.backends.skyrl_train.workers.model_wrapper import (
    HFModelWrapper,  # noqa: E402
)

GDN_MODEL = "Qwen/Qwen3.5-0.8B"
CONTROL_MODEL = "Qwen/Qwen3-0.6B"
SEQ_LEN = 16
# Calibrated on Qwen3.5 bf16: packing noise stays well below this, a cross-sequence leak reads as >1.
MAX_DELTA = 0.5
MEAN_DELTA = 0.1


def _build_wrapper(pretrain_or_model, *, packing):
    wrapper = HFModelWrapper(
        pretrain_or_model=pretrain_or_model,
        use_flash_attention_2=True,
        bf16=True,
        sequence_parallel_size=1,
        remove_microbatch_padding=packing,
        language_model_only=True,
    )
    wrapper.model.eval()
    wrapper.model.to("cuda")
    return wrapper


def _forward(wrapper, sequences, num_actions, attention_mask=None):
    if attention_mask is None:
        attention_mask = torch.ones_like(sequences)
    return wrapper(sequences.cuda(), num_actions, attention_mask.cuda())


@torch.no_grad()
def _packed_vs_standalone(wrapper, seq_len, seed, padding_side=None):
    """Max/mean |delta| for sequence B: forwarded alone vs packed after a different sequence A."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randint(1, 1000, (1, seq_len + (8 if padding_side else 0)), generator=generator)
    b = torch.randint(1, 1000, (1, seq_len), generator=generator)
    padding = (a.shape[1] - seq_len, 0) if padding_side == "left" else (0, a.shape[1] - seq_len)
    packed = torch.cat([a, torch.nn.functional.pad(b, padding)], dim=0)
    attention_mask = (packed != 0).long()
    # Exclude padding and the pad-to-first-token prediction, not just padded target tokens.
    valid_actions = (attention_mask[1, :-1] & attention_mask[1, 1:]).bool().cuda()

    standalone = _forward(wrapper, b, seq_len - 1)[0]
    batched = _forward(wrapper, packed, packed.shape[1] - 1, attention_mask)[1]

    delta = (batched[valid_actions] - standalone).abs()
    return float(delta.max()), float(delta.mean())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed GDN kernels need a GPU")
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_packed_gated_delta_net_matches_standalone_forward(ray_init_fixture, padding_side):
    wrapper = _build_wrapper(GDN_MODEL, packing=True)
    assert gated_delta_net_layers(wrapper.model), f"{GDN_MODEL} has no Gated DeltaNet layers"

    max_delta, mean_delta = _packed_vs_standalone(wrapper, SEQ_LEN, seed=0, padding_side=padding_side)

    assert max_delta <= MAX_DELTA, f"cross-sequence leak: max |delta| {max_delta:.4f}"
    assert mean_delta <= MEAN_DELTA, f"cross-sequence leak: mean |delta| {mean_delta:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed GDN kernels need a GPU")
def test_packed_gated_delta_net_backward_with_checkpointing(ray_init_fixture):
    wrapper = _build_wrapper(GDN_MODEL, packing=True)
    wrapper.model.train()
    wrapper.gradient_checkpointing_enable()
    assert wrapper.model.is_gradient_checkpointing
    sequences = torch.randint(1, 1000, (2, SEQ_LEN), device="cuda")
    sequences[1, :5] = 0
    attention_mask = (sequences != 0).long()
    valid_actions = (attention_mask[:, :-1] & attention_mask[:, 1:]).bool()
    loss = -_forward(wrapper, sequences, SEQ_LEN - 1, attention_mask)[valid_actions].mean()
    assert torch.isfinite(loss)
    loss.backward()

    gradients = [
        p.grad for layer in gated_delta_net_layers(wrapper.model) for p in layer.parameters() if p.requires_grad
    ]
    assert gradients, "No trainable Gated DeltaNet parameters"
    assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
    assert any(grad.count_nonzero() for grad in gradients), "Gated DeltaNet gradients are all zero"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed GDN kernels need a GPU")
def test_unpacked_gated_delta_net_is_the_sanity_control(ray_init_fixture):
    wrapper = _build_wrapper(GDN_MODEL, packing=False)

    max_delta, _ = _packed_vs_standalone(wrapper, SEQ_LEN, seed=0)

    assert max_delta <= MAX_DELTA


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed kernels need a GPU")
def test_pure_attention_control_packing_is_clean(ray_init_fixture):
    wrapper = _build_wrapper(CONTROL_MODEL, packing=True)
    assert not gated_delta_net_layers(wrapper.model)

    max_delta, mean_delta = _packed_vs_standalone(wrapper, SEQ_LEN, seed=0)

    assert max_delta <= MAX_DELTA
    assert mean_delta <= MEAN_DELTA
