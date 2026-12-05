"""Model provider for IBM Granite (``granite``)."""

from dataclasses import dataclass, field
from typing import Callable, Union

from megatron.bridge.models.gpt_provider import GPTModelProvider, default_layer_spec
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.gpt import GPTModel as MCoreGPTModel
from megatron.core.transformer.spec_utils import ModuleSpec


def scaled_bias_dropout_add(multiplier: float) -> Callable:
    """Returns a bias-dropout-add factory that computes ``residual + dropout(x + bias) * multiplier``.

    The returned function has the signature of megatron-core's ``get_bias_dropout_add`` and replaces
    it in a layer spec (``self_attn_bda`` / ``mlp_bda``).
    """

    def get_scaled_bias_dropout_add(training: bool, fused: bool) -> Callable:
        bias_dropout_add = get_bias_dropout_add(training, fused)

        def _scaled_bias_dropout_add(x_with_bias, residual, prob):
            x, bias = x_with_bias
            x = x * multiplier
            if bias is not None:
                bias = bias * multiplier
            return bias_dropout_add((x, bias), residual, prob)

        return _scaled_bias_dropout_add

    return get_scaled_bias_dropout_add


def granite_layer_spec(config: "GraniteModelProvider") -> ModuleSpec:
    """The default GPT layer spec, with ``residual_multiplier`` applied before each residual add."""
    spec = default_layer_spec(config)
    if config.residual_multiplier != 1.0:
        bias_dropout_add = scaled_bias_dropout_add(config.residual_multiplier)
        spec.submodules.self_attn_bda = bias_dropout_add
        spec.submodules.mlp_bda = bias_dropout_add
    return spec


class ScaleOutput:
    """Forward hook that multiplies a module's output by a constant."""

    def __init__(self, factor: float):
        self.factor = factor

    def __call__(self, module, args, output):
        return output * self.factor


@dataclass
class GraniteModelProvider(GPTModelProvider):
    """Megatron configuration and provider for Granite dense language models.

    ``softmax_scale`` (a ``TransformerConfig`` field) carries the HF ``attention_multiplier``. The other
    three HF factors are fields here:

    - ``embedding_multiplier`` multiplies the output of the embedding module;
    - ``residual_multiplier`` multiplies the attention and MLP outputs before their residual adds;
    - ``logits_scaling`` divides the output of the final layer norm. The LM head is linear and has no
      bias, so this equals dividing the logits, and it also holds for code that computes log-probs from
      the final hidden states and the head weight without calling the output layer.
    """

    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    logits_scaling: float = 1.0

    transformer_layer_spec: Union[ModuleSpec, Callable[["GraniteModelProvider"], ModuleSpec]] = field(
        default_factory=lambda: granite_layer_spec
    )

    def provide(self, pre_process=None, post_process=None, vp_stage=None) -> MCoreGPTModel:
        """Builds the GPT model and attaches the embedding and logit scaling."""
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        embedding = getattr(model, "embedding", None)
        if embedding is not None and self.embedding_multiplier != 1.0:
            embedding.register_forward_hook(ScaleOutput(self.embedding_multiplier))
        final_layernorm = getattr(model.decoder, "final_layernorm", None)
        if final_layernorm is not None and self.logits_scaling != 1.0:
            final_layernorm.register_forward_hook(ScaleOutput(1.0 / self.logits_scaling))
        return model
