import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx
from transformers import AutoModelForCausalLM, AutoTokenizer

from skyrl.tx.models.configs import Qwen3_5Config
from skyrl.tx.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    chunk_gated_delta_rule,
    recurrent_gated_delta_rule,
)
from tests.tx.models.conftest import load_model


@pytest.mark.parametrize("tp", [1, 2])
def test_qwen3_5(tp: int):
    if tp > 1 and os.getenv("CI"):
        pytest.skip("TP > 1 currently runs out of memory in the CI")

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    hf_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-0.8B", attn_implementation="eager", use_safetensors=True, torch_dtype=torch.float32
    )

    inputs = ["The capital of France is", "The most popular programming language is"]
    batch = tokenizer(inputs, return_tensors="pt", padding=True)
    with torch.no_grad():
        hf_outputs = hf_model(
            batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=True, return_dict=True
        )
    del hf_model

    _, model = load_model(
        "Qwen/Qwen3.5-0.8B",
        Qwen3_5Config,
        Qwen3_5ForCausalLM,
        ("fsdp", "tp"),
        mesh_shape=(1, tp),
        max_lora_adapters=32,
        max_lora_rank=32,
    )

    outputs = model(batch.input_ids.numpy(), attention_mask=batch.attention_mask.numpy(), output_hidden_states=True)
    assert outputs.hidden_states is not None
    assert np.allclose(hf_outputs.hidden_states[0].numpy(), outputs.hidden_states[0], rtol=1e-6)
    assert np.allclose(hf_outputs.hidden_states[1].numpy(), outputs.hidden_states[1], rtol=1e-3, atol=1e-3)
    assert np.allclose(hf_outputs.hidden_states[-1].numpy(), outputs.hidden_states[-1], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("seq_len", [32, 64, 100])
@pytest.mark.parametrize("chunk_size", [16, 32])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_chunk_gated_delta_rule_matches_recurrent(batch_size: int, seq_len: int, chunk_size: int, dtype: jnp.dtype):
    """Test that chunk_gated_delta_rule produces the same results as recurrent_gated_delta_rule."""
    num_heads = 4
    k_head_dim = 16
    v_head_dim = 32

    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)

    # Generate random inputs
    query = jax.random.normal(k1, (batch_size, seq_len, num_heads, k_head_dim), dtype=dtype)
    keys = jax.random.normal(k2, (batch_size, seq_len, num_heads, k_head_dim), dtype=dtype)
    value = jax.random.normal(k3, (batch_size, seq_len, num_heads, v_head_dim), dtype=dtype)
    # g should be negative (decay)
    g = -jax.random.uniform(k4, (batch_size, seq_len, num_heads), dtype=dtype, minval=0.01, maxval=0.5)
    # beta should be in [0, 1]
    beta = jax.random.uniform(k5, (batch_size, seq_len, num_heads), dtype=dtype)

    # Test without initial state
    recurrent_out, recurrent_state = recurrent_gated_delta_rule(query, keys, value, g, beta)
    chunk_out, chunk_state = chunk_gated_delta_rule(query, keys, value, g, beta, chunk_size=chunk_size)

    # Use relaxed tolerances for bfloat16 (no float32 upcast in chunked impl)
    rtol = 2e-2 if dtype == jnp.bfloat16 else 1e-4
    atol = 2e-2 if dtype == jnp.bfloat16 else 1e-4

    assert (
        recurrent_out.shape == chunk_out.shape
    ), f"Output shapes don't match: {recurrent_out.shape} vs {chunk_out.shape}"
    assert (
        recurrent_state.shape == chunk_state.shape
    ), f"State shapes don't match: {recurrent_state.shape} vs {chunk_state.shape}"

    np.testing.assert_allclose(
        np.array(recurrent_out),
        np.array(chunk_out),
        rtol=rtol,
        atol=atol,
        err_msg="Outputs don't match between recurrent and chunked implementations",
    )
    np.testing.assert_allclose(
        np.array(recurrent_state),
        np.array(chunk_state),
        rtol=rtol,
        atol=atol,
        err_msg="Final states don't match between recurrent and chunked implementations",
    )

    # Test with initial state
    initial_state = jax.random.normal(k6, (batch_size, num_heads, k_head_dim, v_head_dim), dtype=dtype)

    recurrent_out2, recurrent_state2 = recurrent_gated_delta_rule(
        query, keys, value, g, beta, initial_state=initial_state
    )
    chunk_out2, chunk_state2 = chunk_gated_delta_rule(
        query, keys, value, g, beta, chunk_size=chunk_size, initial_state=initial_state
    )

    np.testing.assert_allclose(
        np.array(recurrent_out2),
        np.array(chunk_out2),
        rtol=rtol,
        atol=atol,
        err_msg="Outputs don't match with initial state",
    )
    np.testing.assert_allclose(
        np.array(recurrent_state2),
        np.array(chunk_state2),
        rtol=rtol,
        atol=atol,
        err_msg="Final states don't match with initial state",
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_linear_attention_state_ignores_prompt_padding(dtype: jnp.dtype):
    """A right-padded prompt must leave the same conv and recurrent states as the
    unpadded prompt, because decoding starts from those states."""
    config = Qwen3_5Config(
        {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "attention_bias": False,
            "tie_word_embeddings": True,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        },
        max_lora_adapters=2,
        max_lora_rank=4,
        shard_attention_heads=False,
    )

    mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    with jax.set_mesh(mesh):
        model = Qwen3_5ForCausalLM(config, dtype=dtype, rngs=nnx.Rngs(0))

        tokens = [5, 6, 7, 8, 9, 10]
        ids = jnp.array([tokens], dtype=jnp.int32)
        pad = 6
        padded = jnp.concatenate([ids, jnp.zeros((1, pad), dtype=jnp.int32)], axis=1)
        mask = jnp.concatenate([jnp.ones((1, len(tokens)), jnp.int32), jnp.zeros((1, pad), jnp.int32)], axis=1)

        short = model(ids, attention_mask=jnp.ones_like(ids))
        long = model(padded, attention_mask=mask)

    np.testing.assert_allclose(
        np.asarray(short.last_hidden_state, dtype=np.float32),
        np.asarray(long.last_hidden_state[:, : len(tokens)], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
        err_msg="prompt padding changed the hidden states of the real tokens",
    )

    linear_layers = [i for i, layer_type in enumerate(config.layer_types) if layer_type == "linear_attention"]
    assert linear_layers, "the test config needs at least one linear_attention layer"
    for layer_idx in linear_layers:
        assert short.kv_cache.recurrent_states[layer_idx].dtype == dtype
        assert long.kv_cache.recurrent_states[layer_idx].dtype == dtype
        np.testing.assert_allclose(
            np.asarray(short.kv_cache.conv_states[layer_idx], dtype=np.float32),
            np.asarray(long.kv_cache.conv_states[layer_idx], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"conv state of layer {layer_idx} depends on prompt padding",
        )
        np.testing.assert_allclose(
            np.asarray(short.kv_cache.recurrent_states[layer_idx], dtype=np.float32),
            np.asarray(long.kv_cache.recurrent_states[layer_idx], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"recurrent state of layer {layer_idx} depends on prompt padding",
        )
