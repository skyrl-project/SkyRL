"""CPU tests for what SkyRL needs from vLLM's Beam LoRA support: the class accepts adapters, and vLLM's LoRA
loaders map the names of a Megatron-exported Beam adapter to its modules."""

import pytest

pytest.importorskip("vllm.models.beam")

pytestmark = pytest.mark.vllm


def test_class_supports_per_expert_lora():
    from vllm.model_executor.models.interfaces import supports_lora
    from vllm.models.beam.nvidia.model import BeamForCausalLM

    assert supports_lora(BeamForCausalLM)
    assert not BeamForCausalLM.is_3d_moe_weight  # per-expert adapter keys
    packed = BeamForCausalLM.packed_modules_mapping
    assert packed["qkv_gate_proj"] == ["q_proj", "k_proj", "v_proj", "output_gate_proj"]
    assert packed["qkv_proj"] == ["q_proj", "k_proj", "v_proj"]
    assert packed["gate_up_proj"] == ["gate_proj", "up_proj"]


@pytest.mark.parametrize(
    "hf_name, module",
    [
        # The attention output gate is renamed so it packs into qkv_gate_proj / output_gate_proj...
        ("model.layers.0.self_attn.gate_proj", "model.layers.0.self_attn.output_gate_proj"),
        # ...while the dense MLP's gate_proj keeps its name and packs into gate_up_proj.
        ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.gate_proj"),
        # The rename mapper drops vLLM's stacked mappings, so q/k/v keep their constituent names.
        ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_proj"),
        ("model.layers.3.mlp.experts.7.gate_proj", "model.layers.3.mlp.experts.7.gate_proj"),
        ("model.layers.3.mlp.experts.7.down_proj", "model.layers.3.mlp.experts.7.down_proj"),
    ],
)
def test_adapter_names_through_the_loaders_mapper(hf_name, module):
    from vllm.lora.utils import parse_fine_tuned_lora_name
    from vllm.models.beam.nvidia.model import BeamForCausalLM

    # What WorkerLoRAManager._load_adapter and patch_lora_in_memory pass to the LoRA model.
    mapper = BeamForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    for ab, is_a in (("A", True), ("B", False)):
        assert parse_fine_tuned_lora_name(f"base_model.model.{hf_name}.lora_{ab}.weight", mapper) == (module, is_a)
