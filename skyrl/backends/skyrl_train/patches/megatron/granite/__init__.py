"""IBM Granite (HF ``granite``, ``GraniteForCausalLM``) for the Megatron backend.

Granite 3.x / 4.x dense models (e.g. ``ibm-granite/granite-4.2-3b``, ``ibm-granite/granite-4.1-3b-base``)
are Llama-shaped decoders (RMSNorm, SwiGLU, grouped-query attention, RoPE) with four scalar factors
from the HF config:

- ``attention_multiplier``: replaces ``1 / sqrt(head_dim)`` as the attention softmax scale;
- ``embedding_multiplier``: multiplies the token embeddings;
- ``residual_multiplier``: multiplies each sub-layer output before the residual add;
- ``logits_scaling``: divides the logits.

No Megatron-Bridge release ships a bridge for this model. Shaped for an upstream home in
Megatron-Bridge (``megatron/bridge/models/granite/``):

- ``provider``: ``GraniteModelProvider`` and the layer spec that applies the factors.
- ``bridge``: ``GraniteBridge``; importing it registers the bridge.

The parameter mapping is Llama's, so TP, PP, CP and LoRA work as they do for Llama.

Removal plan: ``skyrl/backends/skyrl_train/patches/megatron/README.md``.
"""
