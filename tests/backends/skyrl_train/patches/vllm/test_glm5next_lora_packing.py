"""CPU tests for ``patch_glm5next_lora_packing`` against the installed vLLM.

The patch runs at worker-extension import for every model, so a vLLM bump that breaks it takes
down every server. Pins the names its MHA-prefill proxy depends on, and checks that it leaves
upstream's absorbed-decode ``kv_b_proj`` LoRA alone (patching on top would add the adapter twice).
"""

import dataclasses
import inspect

import pytest

pytest.importorskip("vllm")

pytestmark = pytest.mark.vllm


def test_applies_without_touching_upstream_absorbed_lora():
    from vllm.model_executor.layers.attention import mla_attention
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    from skyrl.backends.skyrl_train.patches.vllm import (
        patch_glm5next_lora_packing as patch,
    )

    apply_lora_projection = MLAAttention._apply_lora_projection
    v_up_proj = MLAAttention._v_up_proj
    patch.apply_glm5next_lora_packing_patch()

    assert patch._PATCHED
    assert MLAAttention._skyrl_prefill_kv_b_proj_lora_patched
    assert MLAAttention._apply_lora_projection is apply_lora_projection
    assert MLAAttention._v_up_proj is v_up_proj
    # Still unfixed upstream (vllm#56718): the impl holds the unwrapped kv_b_proj.
    assert "self.kv_b_proj = kv_b_proj" in inspect.getsource(mla_attention.MLACommonBaseImpl.__init__)


def test_prefill_proxy_names_exist():
    from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonBaseImpl,
        MLACommonPrefillMetadata,
    )

    params = list(inspect.signature(MLACommonBaseImpl.forward_mha).parameters)
    assert params[:7] == ["self", "q", "kv_c_normed", "k_pe", "kv_c_and_k_pe_cache", "attn_metadata", "k_scale"]
    prefill_fields = {f.name for f in dataclasses.fields(MLACommonPrefillMetadata)}
    assert {"query_start_loc", "chunked_context"} <= prefill_fields
    assert "chunks" in {f.name for f in dataclasses.fields(MLACommonPrefillMetadata.ChunkedContextMetadata)}
    chunk_fields = {f.name for f in dataclasses.fields(MLACommonPrefillMetadata.ContextChunk)}
    assert {"request_slice", "token_to_seq", "padded_local_token_to_seq"} <= chunk_fields
    assert isinstance(inspect.getattr_static(PunicaWrapperBase, "token_lora_indices"), property)
