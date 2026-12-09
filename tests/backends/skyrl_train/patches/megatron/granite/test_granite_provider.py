"""Granite's four HF scale factors reach the Megatron provider and the modules that apply them.

CPU, no model build: the full model is compared with vLLM by the ``granite-*`` rows of
``gpu_ci/megatron/test_megatron_models.py``.
"""

import types

import pytest
import torch

pytest.importorskip("megatron.core", reason="requires the megatron extra")

pytestmark = pytest.mark.megatron


def _hf_config(**overrides):
    from transformers import GraniteConfig

    kwargs = dict(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        attention_multiplier=0.015625,
        embedding_multiplier=12.0,
        residual_multiplier=0.22,
        logits_scaling=10.0,
    )
    kwargs.update(overrides)
    return GraniteConfig(**kwargs)


def _provider(hf_config):
    from skyrl.backends.skyrl_train.patches.megatron.granite.bridge import GraniteBridge

    return GraniteBridge().provider_bridge(types.SimpleNamespace(config=hf_config))


def test_granite_dispatches_to_the_granite_bridge():
    from megatron.bridge.models.conversion.model_bridge import get_model_bridge

    from skyrl.backends.skyrl_train.patches.megatron.granite.bridge import GraniteBridge

    assert isinstance(get_model_bridge("GraniteForCausalLM"), GraniteBridge)


def test_provider_carries_the_hf_scale_factors():
    from skyrl.backends.skyrl_train.patches.megatron.granite.provider import (
        GraniteModelProvider,
    )

    provider = _provider(_hf_config())
    assert isinstance(provider, GraniteModelProvider)
    assert provider.softmax_scale == 0.015625
    assert provider.embedding_multiplier == 12.0
    assert provider.residual_multiplier == 0.22
    assert provider.logits_scaling == 10.0
    assert provider.share_embeddings_and_output_weights
    assert provider.num_query_groups == 2
    assert provider.normalization == "RMSNorm"
    assert provider.gated_linear_unit


def test_hf_config_export_restores_the_scale_factors():
    from skyrl.backends.skyrl_train.patches.megatron.granite.bridge import GraniteBridge

    exported = GraniteBridge.megatron_to_hf_config(_provider(_hf_config()))
    assert exported["model_type"] == "granite"
    assert exported["attention_multiplier"] == 0.015625
    assert exported["embedding_multiplier"] == 12.0
    assert exported["residual_multiplier"] == 0.22
    assert exported["logits_scaling"] == 10.0


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("with_bias", [True, False])
def test_scaled_bias_dropout_add(training, fused, with_bias):
    from skyrl.backends.skyrl_train.patches.megatron.granite.provider import (
        scaled_bias_dropout_add,
    )

    torch.manual_seed(0)
    x, residual = torch.randn(5, 3, 8), torch.randn(5, 3, 8)
    bias = torch.randn(8) if with_bias else None
    out = scaled_bias_dropout_add(0.22)(training, fused)((x.clone(), bias), residual.clone(), 0.0)
    expected = residual + (x + (bias if with_bias else 0.0)) * 0.22
    torch.testing.assert_close(out, expected)


def test_layer_spec_scales_the_residual_branches_only_when_needed():
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

    from skyrl.backends.skyrl_train.patches.megatron.granite.provider import (
        granite_layer_spec,
    )

    scaled = granite_layer_spec(_provider(_hf_config())).submodules
    assert scaled.self_attn_bda is not get_bias_dropout_add
    assert scaled.mlp_bda is scaled.self_attn_bda

    unscaled = granite_layer_spec(_provider(_hf_config(residual_multiplier=1.0))).submodules
    assert unscaled.self_attn_bda is get_bias_dropout_add
    assert unscaled.mlp_bda is get_bias_dropout_add


def test_scale_output_hook():
    from skyrl.backends.skyrl_train.patches.megatron.granite.provider import ScaleOutput

    module = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)
    expected = module(x) * 12.0
    module.register_forward_hook(ScaleOutput(12.0))
    torch.testing.assert_close(module(x), expected)
