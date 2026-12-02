"""``run_mlp``: the MLP/MoE call of the layers that replace megatron-core's ``_forward_mlp``.

``HyperConnectionTransformerLayer`` (GLM-5.3-Flash) and ``Qwen4ExpTransformerLayer`` replace
``TransformerLayer._forward_mlp``, so they call ``run_mlp`` instead of ``TransformerLayer._run_mlp``.
The chunking and its router replay are megatron-core's (``TransformerLayer._run_mlp_in_chunks``,
tested there). These tests cover what ``run_mlp`` adds or must keep: it chunks in eval forwards as
well, and it passes the MoE keyword arguments ``TransformerLayer._run_mlp`` passes.

Runs on a stub layer with megatron-core's real ``_run_mlp_in_chunks`` and a toy top-k MoE, on CPU.
"""

import types

import pytest
import torch

pytest.importorskip("megatron.core", reason="requires the megatron extra")

from megatron.core.transformer.transformer_layer import TransformerLayer  # noqa: E402

from skyrl.backends.skyrl_train.patches.megatron.mcore_ext.mhc_transformer_layer import (  # noqa: E402
    run_mlp,
)

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

H, E, K = 16, 6, 2
PACKED = object()  # stands in for a PackedSeqParams; run_mlp only passes it through


class ToyMoE(torch.nn.Module):
    """Top-k routed experts; masked tokens contribute zero. Returns ``(output, bias)`` like MoELayer."""

    def __init__(self):
        super().__init__()
        self.router = torch.nn.Linear(H, E, bias=False)
        self.experts = torch.nn.ModuleList(torch.nn.Linear(H, H) for _ in range(E))
        self.calls = []

    def forward(self, x, padding_mask=None, **kwargs):
        self.calls.append((tuple(x.shape), padding_mask, kwargs))
        probs, idx = torch.topk(torch.softmax(self.router(x), dim=-1), K, dim=-1)
        out = torch.zeros_like(x)
        for k in range(K):
            for e in range(E):
                sel = (idx[..., k] == e).unsqueeze(-1)
                out = out + sel * probs[..., k : k + 1] * self.experts[e](x)
        if padding_mask is not None:  # [b, s], True = padding
            out = out * (~padding_mask).transpose(0, 1).unsqueeze(-1)
        return out, None


class StubLayer:
    """The state ``run_mlp`` and ``TransformerLayer._run_mlp_in_chunks`` read from a layer."""

    _run_mlp_in_chunks = TransformerLayer._run_mlp_in_chunks

    def __init__(self, mlp, num_chunks, is_moe_layer=True):
        self.mlp = mlp
        self.is_moe_layer = is_moe_layer
        self.config = types.SimpleNamespace(mlp_chunks_for_training=num_chunks)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("seq, num_chunks", [(32, 8), (30, 4), (5, 8), (1, 8)])
@pytest.mark.parametrize("with_mask", [False, True])
def test_chunks_in_training_and_eval(training, seq, num_chunks, with_mask):
    torch.manual_seed(0)
    mlp = ToyMoE().train(training)
    x = torch.randn(seq, 2, H)
    mask = (torch.rand(2, seq) < 0.2) if with_mask else None

    ref, _ = run_mlp(StubLayer(mlp, 1), x, mask, None, None)
    assert len(mlp.calls) == 1
    mlp.calls.clear()
    out, bias = run_mlp(StubLayer(mlp, num_chunks), x, mask, None, None)

    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)
    assert bias is None
    # megatron-core chunks in training only; these layers chunk in eval as well. Every rank makes
    # exactly num_chunks MoE calls (a shorter sequence is padded with masked dummy tokens).
    assert len(mlp.calls) == num_chunks
    assert sum(shape[0] for shape, _, _ in mlp.calls) == max(seq, num_chunks)


@pytest.mark.parametrize("num_chunks", [1, 4])
def test_moe_layer_gets_the_keyword_arguments_megatron_core_passes(num_chunks):
    seq, b = 8, 2
    mlp = ToyMoE()
    input_ids = torch.arange(b * seq).view(b, seq)  # [b, s], while x is [s, b, h]

    run_mlp(StubLayer(mlp, num_chunks), torch.randn(seq, b, H), None, input_ids, PACKED)

    assert len(mlp.calls) == num_chunks
    assert all(kwargs["packed_seq_params"] is PACKED for _, _, kwargs in mlp.calls)
    torch.testing.assert_close(torch.cat([kwargs["input_ids"] for _, _, kwargs in mlp.calls], dim=1), input_ids)

    # No token ids (ordinary MoE layers): the argument is not passed.
    mlp.calls.clear()
    run_mlp(StubLayer(mlp, num_chunks), torch.randn(seq, b, H), None, None, PACKED)
    assert all("input_ids" not in kwargs for _, _, kwargs in mlp.calls)


@pytest.mark.parametrize("num_chunks", [1, 4])
def test_dense_mlp_gets_no_moe_keyword_arguments(num_chunks):
    mlp = ToyMoE()
    input_ids = torch.arange(16).view(2, 8)

    run_mlp(StubLayer(mlp, num_chunks, is_moe_layer=False), torch.randn(8, 2, H), None, input_ids, PACKED)

    assert len(mlp.calls) == num_chunks
    assert all(kwargs == {} for _, _, kwargs in mlp.calls)
