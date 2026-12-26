"""Transformer layer with Manifold-Constrained Hyper-Connections (mHC), MoE sub-layers included.

GLM-5.3-Flash needs mHC on every block, with a MoE MLP in all but the first layer. This layer was
written when megatron-core's own ``HyperConnectionTransformerLayer`` rejected MoE MLP submodules.
Since NVIDIA/Megatron-LM#7521 megatron-core's layer accepts them; ``patches/megatron/README.md``
says what is left to check before this layer is replaced by it. This layer chunks the MLP/MoE in
eval forwards as well (``run_mlp``), and it does not implement mHC activation recompute.

The n residual streams travel between layers as ``[s, b, n * hidden_size]``;
``TransformerBlock`` owns the block-boundary expand (replication) and contract (unweighted mean)
whenever ``enable_mhc_connections`` is set, so this layer only implements the per-sub-layer
residual update.

Parameter names (``self_attention_hyper_connection.*`` / ``mlp_hyper_connection.*`` with
``mapping_proj.weight``, ``bias``, ``alpha_pre``, ``alpha_post``, ``alpha_res``) match upstream so
checkpoints and HF bridges carry over unchanged.
"""

from typing import Optional

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.core.utils import make_viewless_tensor
from torch import Tensor


class HyperConnectionTransformerLayer(TransformerLayer):
    """``TransformerLayer`` whose residual paths are mHC n-stream hyper-connections.

    For each sub-layer F (self-attention, MLP/MoE) with n-stream input x ([s, b, n*C]):

        h_pre, h_post, h_res = mapping(x)           # per-token, fp32, Sinkhorn-projected h_res
        y = F(norm(h_pre @ x))                      # single-stream sub-layer
        x = h_res^T @ x + h_post ⊗ y                # residual mix + broadcast of the update

    Cross-attention is not supported.
    """

    supports_mhc_connections: bool = True

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            **kwargs,
        )
        if not getattr(config, "enable_mhc_connections", False):
            raise ValueError("HyperConnectionTransformerLayer requires enable_mhc_connections=True.")
        if not isinstance(self.cross_attention, IdentityOp):
            raise ValueError("HyperConnectionTransformerLayer does not support cross-attention.")
        if self.recompute_input_layernorm or self.recompute_pre_mlp_layernorm or self.recompute_mlp:
            raise NotImplementedError(
                "Selective 'layernorm'/'mlp' activation recompute is not supported by "
                "HyperConnectionTransformerLayer."
            )
        # megatron-core's mHC layer threads a CheckpointWithoutOutputManager through every mHC
        # site; this layer does not, and TransformerBlock builds those managers purely from the
        # config, so accepting 'mhc' here would silently drop the recompute rather than apply it.
        if config.recompute_granularity == "selective" and "mhc" in (config.recompute_modules or ()):
            raise NotImplementedError(
                "'mhc' in recompute_modules is not supported by this layer; drop it from "
                "recompute_modules (selective recompute of the other modules still applies)."
            )
        if config.fp32_residual_connection:
            raise NotImplementedError("fp32_residual_connection is not supported with mHC streams.")

        # megatron-core builds these from ``submodules.self_attention_hyper_connection`` /
        # ``mlp_hyper_connection`` specs; ``TransformerLayerSubmodules`` has no such slots, so
        # build them directly. Their parameters are fp32-marked, so the cast below only applies
        # to anything a future variant may add in the activation dtype.
        with torch.device(torch.cuda.current_device()):
            self.self_attention_hyper_connection = HyperConnectionModule(config=config, layer_number=self.layer_number)
            self.mlp_hyper_connection = HyperConnectionModule(config=config, layer_number=self.layer_number)
        if config.params_dtype is not None:
            convert_module_to_dtype_except_fp32_marked(self.self_attention_hyper_connection, config.params_dtype)
            convert_module_to_dtype_except_fp32_marked(self.mlp_hyper_connection, config.params_dtype)

    @staticmethod
    def _reject_residual_returning_norm(layernorm_output, norm_name: str):
        """mHC needs the n-stream residual captured before aggregation, so a layernorm that
        also returns a (single-stream) residual cannot be used."""
        if isinstance(layernorm_output, tuple):
            raise ValueError(
                f"HyperConnectionTransformerLayer does not support a {norm_name} that returns an "
                "(output, residual) tuple."
            )
        return layernorm_output

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        rotary_pos_cos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_context=None,
        packed_seq_params=None,
        sequence_len_offset: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        mhc_recompute_manager=None,
        **kwargs,
    ):
        """Run one mHC block over n-stream hidden states (``[s, b, n * hidden_size]``)."""
        if context is not None:
            raise ValueError("HyperConnectionTransformerLayer does not support cross-attention context.")
        if mhc_recompute_manager is not None:
            raise NotImplementedError(
                "HyperConnectionTransformerLayer does not implement mHC activation recompute; "
                "drop 'mhc' from recompute_modules."
            )

        # Self-attention site.
        residual = hidden_states
        aggregated, h_res, h_post = self.self_attention_hyper_connection(hidden_states)
        input_layernorm_output = self._reject_residual_returning_norm(
            self.input_layernorm(aggregated), "input_layernorm"
        )
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
        )
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attention_hyper_connection.fused_h_res_h_post_bda(
                h_res,
                residual,
                h_post,
                attention_output_with_bias,
                self.hidden_dropout,
                self.training,
                self.config.bias_dropout_fusion,
            )

        # MLP / MoE site.
        residual = hidden_states
        aggregated, h_res, h_post = self.mlp_hyper_connection(hidden_states)
        pre_mlp_layernorm_output = self._reject_residual_returning_norm(
            self.pre_mlp_layernorm(aggregated), "pre_mlp_layernorm"
        )
        pre_mlp_layernorm_output, moe_padding_mask, moe_input_ids, moe_unflatten_mbs = self._maybe_unflatten_for_moe(
            pre_mlp_layernorm_output, padding_mask, input_ids, packed_seq_params
        )
        mlp_output_with_bias = run_mlp(
            self, pre_mlp_layernorm_output, moe_padding_mask, moe_input_ids, packed_seq_params
        )
        if moe_unflatten_mbs is not None:
            mlp_output, mlp_bias = mlp_output_with_bias
            mlp_output = self._maybe_reflatten_from_moe(mlp_output, packed_seq_params, moe_unflatten_mbs)
            mlp_output_with_bias = (mlp_output, mlp_bias)
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.mlp_hyper_connection.fused_h_res_h_post_bda(
                h_res,
                residual,
                h_post,
                mlp_output_with_bias,
                self.hidden_dropout,
                self.training,
                self.config.bias_dropout_fusion,
            )

        output = make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)
        return output, None


def run_mlp(
    layer: TransformerLayer,
    hidden_states: Tensor,
    padding_mask: Optional[Tensor],
    input_ids: Optional[Tensor],
    packed_seq_params,
):
    """Run ``layer.mlp`` on ``hidden_states`` ([s, b, h]), in ``mlp_chunks_for_training`` chunks if set.

    megatron-core's ``TransformerLayer._run_mlp`` chunks the MLP/MoE in training forwards only. The
    layers that call this function replace ``_forward_mlp``, and they chunk in eval forwards as well:
    eval and logprob forwards see the same per-rank routing spikes as training, and without chunking
    they ran out of memory first. The chunking itself, with its router replay (R3) per chunk, is
    megatron-core's ``TransformerLayer._run_mlp_in_chunks`` (NVIDIA/Megatron-LM#8463).

    The MoE keyword arguments are the ones ``TransformerLayer._run_mlp`` passes: token ids are only
    consumed by hash-routed MoE layers, and ``packed_seq_params`` by the router and the dispatcher.
    """
    num_chunks = layer.config.mlp_chunks_for_training
    if num_chunks > 1:
        return layer._run_mlp_in_chunks(hidden_states, padding_mask, input_ids, packed_seq_params, num_chunks)
    moe_kwargs = {}
    if layer.is_moe_layer:
        if input_ids is not None:
            moe_kwargs["input_ids"] = input_ids
        moe_kwargs["packed_seq_params"] = packed_seq_params
    return layer.mlp(hidden_states, padding_mask=padding_mask, **moe_kwargs)
