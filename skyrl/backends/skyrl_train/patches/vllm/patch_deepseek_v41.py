"""``vllm.general_plugins`` entry point: serve DeepSeek-V4.1 checkpoints with vLLM's text-only class.

vLLM registers ``DeepseekV41ForCausalLM`` to its vision-language wrapper, which the frontend treats as
multimodal. The text-only ``DeepseekV41LLMForCausalLM`` (LoRA, drops ``vision.*`` / ``aligner.*`` /
``image_*`` / ``mtp.*`` on load) has no registry entry of its own. Other vLLM code keys engram, cudagraph
and tokenizer handling on the architecture string, so the text class is registered under the same name
rather than a new one.

Installed in every vLLM process (the frontend and the engine core must agree on the class). Set
``SKYRL_DEEPSEEK_V41_TEXT_ONLY=0`` to keep vLLM's vision-language class.

TODO: remove. Since vLLM 0.36 the vision-language class supports LoRA and layerwise reload, so
``language_model_only=True`` can replace this module (it skips the vision tower and multimodal input
handling). To remove it: set that option for V4.1, drop this module, its entry point in ``pyproject.toml``
and ``SKYRL_DEEPSEEK_V41_TEXT_ONLY``, then re-run the V4.1 roundtrip test with weight sync plus a LoRA step.
"""

import os

ENV = "SKYRL_DEEPSEEK_V41_TEXT_ONLY"
TEXT_CLASS = "vllm.models.deepseek_v41.nvidia.model:DeepseekV41LLMForCausalLM"


def vllm_general_plugin() -> None:
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm import ModelRegistry
    except ImportError:
        return
    ModelRegistry.register_model("DeepseekV41ForCausalLM", TEXT_CLASS)
