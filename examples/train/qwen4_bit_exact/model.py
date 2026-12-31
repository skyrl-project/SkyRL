"""Megatron model of the bit-exact trainer: Qwen4 with every layer on the rollout engine's kernels.

These classes subclass SkyRL's Qwen4 provider, layer, final mixer and bridges. Importing this module makes
megatron-bridge build them, in this process, in place of the stock classes. It also registers the LM-head backend (``logprobs.py``).
``config.py`` lists it in ``megatron_config.import_modules``, so only the policy workers import it.
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import make_viewless_tensor
from torch import Tensor

import examples.train.qwen4_bit_exact.logprobs  # noqa: F401  (registers the LM-head backend)
from examples.train.qwen4_bit_exact import layers
from examples.train.qwen4_bit_exact.kernels.vllm_kernels import (
    init_vllm_batch_invariance,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.bridge import (
    Qwen4ExpBridge,
    Qwen4MoeBridge,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.layer_specs import (
    Qwen4ExpTransformerLayer,
    build_qwen4_exp_layer_spec,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.modules import (
    Qwen4ExpFinalMixer,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.provider import (
    Qwen4ExpModelProvider,
)


class Qwen4BitExactTransformerLayer(Qwen4ExpTransformerLayer):
    def forward(self, hidden_states: Tensor, *args, packed_seq_params=None, **kwargs):
        output = layers.layer_forward(self, hidden_states, packed_seq_params)
        return make_viewless_tensor(inp=output, requires_grad=output.requires_grad, keep_graph=True), None


class Qwen4BitExactFinalMixer(Qwen4ExpFinalMixer):
    def __init__(self, config: TransformerConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.engine_merges_shared = config.qwen4_bit_exact_engine_merges_shared

    def forward(self, x: Tensor) -> Tensor:
        return layers.final_mixer_forward(self, x)


def build_bit_exact_layer_spec(config: TransformerConfig, vp_stage: Optional[int] = None) -> TransformerBlockSubmodules:
    """SkyRL's Qwen4 block spec with the bit-exact layer and final mixer."""
    spec = build_qwen4_exp_layer_spec(config, vp_stage)
    for layer_spec in spec.layer_specs:
        layer_spec.module = Qwen4BitExactTransformerLayer
    spec.layer_norm = Qwen4BitExactFinalMixer
    return spec


@dataclass
class Qwen4BitExactModelProvider(Qwen4ExpModelProvider):
    """Needs VLLM_BATCH_INVARIANT=1, the patched vLLM of this folder and an SM100 GPU, at TP = PP = ETP = 1.

    ``trainer.policy.megatron_config.transformer_config_kwargs`` sets the fields. ``config.py`` fills in the ones
    that must agree with the engines.
    """

    transformer_layer_spec: Union[ModuleSpec, Callable] = build_bit_exact_layer_spec

    # mRoPE sections of the attention's rotary dims (text tokens use one position for all three).
    qwen4_mrope_section: List[int] = field(default_factory=lambda: [11, 11, 10])
    # LoRA in the bit-exact forward: True runs merged weights (merged weight sync), False runs vLLM's per-request
    # LoRA path (adapter-only sync). The config check copies ``lora_config.merge_lora`` and the engines'
    # ``max_lora_rank`` here.
    qwen4_bit_exact_merge_lora: bool = True
    # Expert parallel size of the rollout engines: their MoE output sums per-rank partials (see ``moe_op``).
    # The config check copies ``generator.inference_engine.expert_parallel_size`` here.
    qwen4_bit_exact_engine_ep_size: int = 1
    # True when the engines run data or expert parallel > 1: vLLM then adds the shared expert to the routed output
    # inside the MoE block. Copied by the config check.
    qwen4_bit_exact_engine_merges_shared: bool = False
    # ``max_model_len`` of the engines: it selects vLLM's sparse-attention path (see ``qsa_op``). Copied by the config
    # check. 0: not known.
    qwen4_bit_exact_engine_max_model_len: int = 0
    # The GDN and MoE gradient references run on Invariant-kernel's SM100 kernels (kernels/native_backward.py).
    qwen4_bit_exact_native_backward: bool = False
    qwen4_bit_exact_max_lora_rank: int = 0
    # Rank of the engines' LoRA slots on the routed experts, 0 if they have none. Slots move all requests to another
    # MoE kernel (see ``moe_op``). Set by the config check.
    qwen4_bit_exact_max_expert_lora_rank: int = 0
    # Rows of the RoPE table of the bit-exact forward: the longest sequence it can run.
    qwen4_bit_exact_max_positions: int = 262144
    # Keep the routed expert weights of every layer in the MoE kernel's layout between calls, while they are
    # frozen and have no merged adapter (per-request LoRA, or LoRA that leaves out the routed experts). It saves the conversion in every
    # forward and costs a second copy of those weights on the trainer GPU (about 64 GB for Qwen4-35B-A3B).
    qwen4_bit_exact_cache_expert_layout: bool = False

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        layers.validate_config(self)
        init_vllm_batch_invariance()
        return super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)


class _BitExactBridgeMixin:
    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> Qwen4BitExactModelProvider:
        provider = super().provider_bridge(hf_pretrained)
        rope = getattr(hf_pretrained.config.text_config, "rope_parameters", None) or {}
        provider.qwen4_mrope_section = list(rope.get("mrope_section", provider.qwen4_mrope_section))
        return provider


# A later registration for the same source replaces the stock bridge.
@MegatronModelBridge.register_bridge(
    source="Qwen4ExpForConditionalGeneration",
    target=GPTModel,
    provider=Qwen4BitExactModelProvider,
    model_type="qwen4_exp",
)
class Qwen4ExpBitExactBridge(_BitExactBridgeMixin, Qwen4ExpBridge):
    pass


@MegatronModelBridge.register_bridge(
    source="Qwen4MoeForConditionalGeneration",
    target=GPTModel,
    provider=Qwen4BitExactModelProvider,
    model_type="qwen4_moe",
)
class Qwen4MoeBitExactBridge(_BitExactBridgeMixin, Qwen4MoeBridge):
    pass
