"""Hugging Face <-> Megatron bridge for IBM Granite dense models (``GraniteForCausalLM``).

The parameters and their names are Llama's (``model.embed_tokens``, ``model.layers.*.self_attn.{q,k,v,o}_proj``,
``model.layers.*.mlp.{gate,up,down}_proj``, RMSNorms, ``lm_head``), so the mapping registry is inherited from
``LlamaBridge``. Granite's four scalar factors go to ``GraniteModelProvider``.
"""

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.llama.llama_bridge import LlamaBridge
from megatron.core.models.gpt.gpt_model import GPTModel

from skyrl.backends.skyrl_train.patches.megatron.granite.provider import (
    GraniteModelProvider,
)


@MegatronModelBridge.register_bridge(
    source="GraniteForCausalLM",
    target=GPTModel,
    provider=GraniteModelProvider,
    model_type="granite",
)
class GraniteBridge(LlamaBridge):
    """Megatron Bridge for Granite dense causal LMs.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("ibm-granite/granite-4.2-3b")
        >>> provider = bridge.to_megatron_provider()
    """

    # Built through GraniteModelProvider, which applies the Granite factors; LlamaBridge's
    # builder-backed model config has no place for them.
    MODEL_CONFIG_CLASS = None
    USE_MODEL_CONFIG_FOR_CONVERSION = False

    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> GraniteModelProvider:
        provider = super().provider_bridge(hf_pretrained)
        hf_config = hf_pretrained.config
        provider.softmax_scale = float(hf_config.attention_multiplier)
        provider.embedding_multiplier = float(hf_config.embedding_multiplier)
        provider.residual_multiplier = float(hf_config.residual_multiplier)
        provider.logits_scaling = float(hf_config.logits_scaling)
        return provider

    @classmethod
    def megatron_to_hf_config(cls, provider: GraniteModelProvider) -> dict:
        hf_config = super().megatron_to_hf_config(provider)
        hf_config["attention_multiplier"] = provider.softmax_scale
        hf_config["embedding_multiplier"] = provider.embedding_multiplier
        hf_config["residual_multiplier"] = provider.residual_multiplier
        hf_config["logits_scaling"] = provider.logits_scaling
        return hf_config
