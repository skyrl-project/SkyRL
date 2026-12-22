"""``model.py`` replaces the stock Qwen4 bridges, and its block spec builds the bit-exact modules. CPU only."""

import types

import pytest

pytest.importorskip("megatron.bridge", reason="requires the megatron extra")
pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from examples.train.qwen4_bit_exact import model  # noqa: E402

pytestmark = pytest.mark.megatron


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_moe"])
def test_megatron_bridge_builds_the_bit_exact_provider(tmp_path, model_type):
    from megatron.bridge import AutoBridge
    from transformers import AutoConfig

    config = AutoConfig.for_model(model_type)
    text = config.text_config
    text.num_hidden_layers = 4
    text.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    text.output_gate_type = "sigmoid"
    text.rope_parameters = {**(text.rope_parameters or {}), "mrope_section": [3, 3, 2]}
    config.architectures = [
        {"qwen4_exp": "Qwen4ExpForConditionalGeneration", "qwen4_moe": "Qwen4MoeForConditionalGeneration"}[model_type]
    ]
    config.save_pretrained(tmp_path)

    provider = AutoBridge.from_hf_pretrained(str(tmp_path)).to_megatron_provider(load_weights=False)
    assert type(provider) is model.Qwen4BitExactModelProvider
    assert provider.transformer_layer_spec is model.build_bit_exact_layer_spec
    assert provider.qwen4_mrope_section == [3, 3, 2]


def test_block_spec_swaps_only_the_layer_and_the_final_mixer(monkeypatch):
    stock = types.SimpleNamespace(
        layer_specs=[types.SimpleNamespace(module="stock", submodules=i) for i in range(2)], layer_norm="stock"
    )
    monkeypatch.setattr(model, "build_qwen4_exp_layer_spec", lambda config, vp_stage: stock)
    spec = model.build_bit_exact_layer_spec(None)
    assert [s.module for s in spec.layer_specs] == [model.Qwen4BitExactTransformerLayer] * 2
    assert [s.submodules for s in spec.layer_specs] == [0, 1]
    assert spec.layer_norm is model.Qwen4BitExactFinalMixer
