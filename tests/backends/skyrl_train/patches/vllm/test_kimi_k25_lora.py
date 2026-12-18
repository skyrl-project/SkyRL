"""CPU tests for ``vllm_kimi_k25_lora`` against the installed vLLM.

The LoRA manager reads the packed-module mapping off the outer Kimi K2.5 model. The DeepSeek decoder
adds ``fused_qkv_a_proj`` to a per-instance copy of its mapping, so the outer class must let vLLM
infer the mapping from its ``language_model`` child rather than share the decoder's class dict.
"""

import inspect

import pytest
import torch

pytest.importorskip("vllm")

pytestmark = pytest.mark.vllm


def test_outer_model_resolves_decoder_instance_mapping():
    from vllm.lora.utils import process_packed_modules_mapping
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM
    from vllm.model_executor.models.interfaces import supports_lora
    from vllm.model_executor.models.kimi_k25 import KimiK25ForConditionalGeneration

    from skyrl.backends.skyrl_train.patches.vllm_kimi_k25_lora import (
        apply_kimi_k25_lora_patch,
    )

    apply_kimi_k25_lora_patch()
    # The decoder fills a per-instance copy; this test stands in for that instance.
    assert "dict(self.packed_modules_mapping)" in inspect.getsource(DeepseekV2ForCausalLM.__init__)
    assert "fused_qkv_a_proj" not in DeepseekV2ForCausalLM.packed_modules_mapping

    decoder = torch.nn.Module()
    decoder.packed_modules_mapping = {
        **DeepseekV2ForCausalLM.packed_modules_mapping,
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    model = KimiK25ForConditionalGeneration.__new__(KimiK25ForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = decoder

    assert supports_lora(model)
    mapping = process_packed_modules_mapping(model)
    assert mapping["fused_qkv_a_proj"] == ["q_a_proj", "kv_a_proj_with_mqa"]
    assert mapping["gate_up_proj"] == ["gate_proj", "up_proj"]
