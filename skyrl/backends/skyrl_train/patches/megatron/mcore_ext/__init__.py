"""Megatron-Core extensions that SkyRL carries ahead of the pinned ``megatron-core``.

Credit: the KDA and mHC implementations here come from @HollowMan6's
open NVIDIA/Megatron-LM PRs #7054 and #7521.

Removal plan (what retires each module, touchpoints outside this package, tests):
``skyrl/backends/skyrl_train/patches/megatron/README.md``.

Everything in this package is shaped for an upstream home in ``megatron.core``:

- ``mhc_transformer_layer``: ``HyperConnectionTransformerLayer`` with MoE MLP support and MLP
  chunking in eval forwards; ``TransformerBlock`` owns the block-boundary stream expand/contract.
- ``kda``: ``KimiDeltaAttention`` (KDA) linear attention, the Kimi-Linear / GLM-5.3-Flash
  recurrent layer, as an ``experimental_attention_variant``-style module next to
  ``megatron.core.ssm.gated_delta_net``.
"""
