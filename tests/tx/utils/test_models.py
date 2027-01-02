from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.numpy
import torch
from cloudpathlib import CloudPath, implementation_registry
from cloudpathlib.local import local_s3_implementation
from flax import nnx
from jax.tree_util import DictKey
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3MoeConfig
from transformers import DeepseekV3Config as HFDeepseekV3Config

from skyrl.tinker.types import LoraConfig
from skyrl.tx.layers.lora import FusedLoRALinear, init_lora_adapter
from skyrl.tx.models.configs import DeepseekV3Config, Qwen3Config
from skyrl.tx.models.deepseekv3 import DeepseekV3ForCausalLM
from skyrl.tx.models.qwen3 import Qwen3ForCausalLM
from skyrl.tx.utils import models
from skyrl.tx.utils.models import (
    extract_adapter_state,
    get_adapter_slice,
    get_expert_key,
    insert_adapter_state,
    is_stacked_path,
)
from skyrl.utils.storage import download_and_unpack


def create_test_model(base_model_name: str, rank: int, alpha: int, adapter_index: int):
    """Create a small Qwen3 model for testing with LoRA enabled."""
    base_config = AutoConfig.from_pretrained(base_model_name)
    # Make it smaller for testing
    base_config.num_hidden_layers = 1
    base_config.hidden_size = 64
    base_config.intermediate_size = 128
    base_config.num_attention_heads = 2
    base_config.num_key_value_heads = 2
    # transformers >=5.4 validates len(layer_types) == num_hidden_layers.
    layer_types = getattr(base_config, "layer_types", None)
    if layer_types is not None:
        base_config.layer_types = list(layer_types[: base_config.num_hidden_layers])

    config = Qwen3Config(base_config, max_lora_adapters=5, max_lora_rank=32, shard_attention_heads=True)

    mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    with jax.set_mesh(mesh):
        model = Qwen3ForCausalLM(config, dtype=jnp.float32, rngs=nnx.Rngs(0))
        init_lora_adapter(model, adapter_index=adapter_index, lora_config=LoraConfig(rank=rank, alpha=alpha, seed=0))

    return config, base_config, model


@pytest.mark.parametrize("storage_type", ["local", "cloud"])
def test_save_load_lora_checkpoint(storage_type: str, monkeypatch, tmp_path: Path):
    base_model_name = "Qwen/Qwen3-0.6B"
    # Setup output path for tar.gz file based on storage type
    if storage_type == "cloud":
        monkeypatch.setitem(implementation_registry, "s3", local_s3_implementation)
        client = local_s3_implementation.client_class(local_storage_dir=tmp_path)
        output_path = CloudPath("s3://bucket/checkpoint.tar.gz", client=client)
    else:
        output_path = tmp_path / "checkpoint.tar.gz"

    rank, alpha, adapter_index = 8, 16, 2
    config, base_config, model = create_test_model(base_model_name, rank, alpha, adapter_index)
    adapter_config = LoraConfig(rank=rank, alpha=alpha, seed=0)

    # Set LoRA weights to random values for testing (to catch transpose bugs)
    qkv_proj = model.model.layers[0].self_attn.qkv_proj
    rng1, rng2 = jax.random.split(jax.random.PRNGKey(42))
    qkv_proj.lora_A[...] = jax.random.normal(rng1, qkv_proj.lora_A[...].shape)
    qkv_proj.lora_B[...] = jax.random.normal(rng2, qkv_proj.lora_B[...].shape)

    # Store expected values (trimmed to rank and transposed)
    # The fused qkv_proj lora_A is shared, so q_proj gets the same lora_A
    expected_lora_A = np.array(qkv_proj.lora_A[...][adapter_index, :, :rank].T)
    # For lora_B, we need to unpack the fused output and get just the q portion
    fused_lora_B = np.array(qkv_proj.lora_B[...][adapter_index, :rank, :])
    q_lora_B, _, _ = FusedLoRALinear.split(fused_lora_B, qkv_proj.group_sizes)
    expected_lora_B = q_lora_B.T

    # Save and verify checkpoint exists
    models.save_lora_checkpoint(model, base_model_name, adapter_config, adapter_index, output_path, rank=0)
    assert output_path.exists()

    # Load with peft and verify
    with download_and_unpack(output_path) as extracted_dir:
        base_model = AutoModelForCausalLM.from_config(base_config)
        peft_model = PeftModel.from_pretrained(base_model, extracted_dir)

        assert peft_model.peft_config["default"].r == rank
        assert peft_model.peft_config["default"].lora_alpha == alpha

        q_proj_adapter = peft_model.base_model.model.model.layers[0].self_attn.q_proj
        lora_A = q_proj_adapter.lora_A["default"].weight
        lora_B = q_proj_adapter.lora_B["default"].weight

        assert torch.allclose(lora_A, torch.from_numpy(expected_lora_A), atol=1e-6)
        assert torch.allclose(lora_B, torch.from_numpy(expected_lora_B), atol=1e-6)


@pytest.mark.parametrize(
    "path,expected",
    [
        # Stacked paths (DictKey) — real NNX paths include _stacked
        (
            (
                DictKey(key="model"),
                DictKey(key="layers"),
                DictKey(key="_stacked"),
                DictKey(key="self_attn"),
                DictKey(key="lora_A"),
            ),
            True,
        ),
        (
            (
                DictKey(key="model"),
                DictKey(key="layers"),
                DictKey(key="layer_groups"),
                DictKey(key="_stacked"),
                DictKey(key="self_attn"),
                DictKey(key="lora_A"),
            ),
            True,
        ),
        # Non-stacked paths (DictKey)
        ((DictKey(key="model"), DictKey(key="embed_tokens"), DictKey(key="lora_A")), False),
        ((DictKey(key="lm_head"), DictKey(key="lora_A")), False),
        # String paths
        (("model", "layers", "_stacked", "self_attn", "lora_A"), True),
        (("model", "embed_tokens", "lora_A"), False),
    ],
    ids=["stacked_layers", "multi_stacked_layers", "embed_tokens", "lm_head", "str_stacked", "str_embed"],
)
def test_is_stacked_path(path, expected):
    """Test is_stacked_path correctly identifies stacked vs non-stacked paths."""
    assert is_stacked_path(path) is expected


def test_extract_insert_adapter_state_roundtrip():
    """Test that extract_adapter_state and insert_adapter_state are inverses."""
    base_model_name = "Qwen/Qwen3-0.6B"
    rank, alpha, adapter_index = 8, 16, 2
    _, _, model = create_test_model(base_model_name, rank, alpha, adapter_index)

    # Set LoRA weights to random values
    qkv_proj = model.model.layers[0].self_attn.qkv_proj
    rng1, rng2 = jax.random.split(jax.random.PRNGKey(123))
    qkv_proj.lora_A[...] = jax.random.normal(rng1, qkv_proj.lora_A[...].shape)
    qkv_proj.lora_B[...] = jax.random.normal(rng2, qkv_proj.lora_B[...].shape)

    # Split model to get lora_params
    _, lora_params, _ = nnx.split(model, model.is_lora_param, ...)

    # Store original values for comparison
    original_lora_A = np.array(qkv_proj.lora_A[...][adapter_index, :, :rank])
    original_lora_B = np.array(qkv_proj.lora_B[...][adapter_index, :rank, :])

    # Extract adapter state
    extracted = extract_adapter_state(adapter_index, lora_params, rank)

    # Verify extracted shape is correct (no adapter dimension)
    for path, leaf in jax.tree.leaves_with_path(extracted):
        key = path[-2].key if hasattr(path[-2], "key") else str(path[-2])
        if key in {"lora_A", "lora_B"}:
            # Stacked: should have (num_layers, ...) not (num_layers, num_adapters, ...)
            if is_stacked_path(path):
                assert leaf.shape[0] == 1  # num_layers
                assert leaf.ndim == 3  # (layers, in_dim, rank) or (layers, rank, out_dim)

    # Zero out the adapter's weights
    qkv_proj.lora_A[...] = qkv_proj.lora_A[...].at[adapter_index].set(0)
    qkv_proj.lora_B[...] = qkv_proj.lora_B[...].at[adapter_index].set(0)

    # Verify weights are zeroed
    assert np.allclose(qkv_proj.lora_A[...][adapter_index], 0)
    assert np.allclose(qkv_proj.lora_B[...][adapter_index], 0)

    # Re-split to get updated lora_params
    _, lora_params, _ = nnx.split(model, model.is_lora_param, ...)

    # Insert extracted state back (modifies lora_params in-place via nnx.update)
    insert_adapter_state(adapter_index, lora_params, extracted, rank)

    # Verify weights are restored by checking lora_params directly
    for path, leaf in jax.tree.leaves_with_path(lora_params):
        key = path[-2].key if hasattr(path[-2], "key") else str(path[-2])
        # leaf is a state wrapper with .value, or can be an array directly
        arr = leaf.value if hasattr(leaf, "value") else leaf
        if "qkv_proj" in str(path) and key == "lora_A":
            restored_lora_A = np.array(arr[0, adapter_index, :, :rank])
        elif "qkv_proj" in str(path) and key == "lora_B":
            restored_lora_B = np.array(arr[0, adapter_index, :rank, :])

    assert np.allclose(original_lora_A, restored_lora_A), "lora_A not restored correctly"
    assert np.allclose(original_lora_B, restored_lora_B), "lora_B not restored correctly"


_MOE_PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")


@pytest.fixture(scope="module")
def moe_mesh() -> jax.sharding.Mesh:
    return jax.make_mesh((1, 1, 1), ("fsdp", "ep", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 3)


def _make_tiny_qwen3_moe(mesh: jax.sharding.Mesh, num_experts: int) -> Qwen3ForCausalLM:
    base_cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=num_experts,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    config = Qwen3Config(base_cfg, max_lora_adapters=4, max_lora_rank=16, shard_attention_heads=True)
    with jax.set_mesh(mesh):
        return Qwen3ForCausalLM(config, dtype=jnp.float32, rngs=nnx.Rngs(0))


def _make_tiny_deepseek_v3(mesh: jax.sharding.Mesh) -> DeepseekV3ForCausalLM:
    base_cfg = HFDeepseekV3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        n_shared_experts=1,
    )
    config = DeepseekV3Config(base_cfg, max_lora_adapters=4, max_lora_rank=16, shard_attention_heads=True)
    with jax.set_mesh(mesh):
        return DeepseekV3ForCausalLM(config, dtype=jnp.float32, rngs=nnx.Rngs(0))


def _randomize_lora_pair(proj, adapter_index: int, rank: int, key: jax.Array) -> tuple[np.ndarray, np.ndarray]:
    """Populate random LoRA A/B active rank slices on a 3D or 4D LoRA module and return them."""
    k1, k2 = jax.random.split(key)
    a_slice = (adapter_index, Ellipsis, slice(None, rank))
    b_slice = (adapter_index, Ellipsis, slice(None, rank), slice(None))
    a_vals = jax.random.normal(k1, proj.lora_A[...][a_slice].shape)
    b_vals = jax.random.normal(k2, proj.lora_B[...][b_slice].shape)
    proj.lora_A[...] = proj.lora_A[...].at[a_slice].set(a_vals)
    proj.lora_B[...] = proj.lora_B[...].at[b_slice].set(b_vals)
    return np.array(a_vals), np.array(b_vals)


def test_get_expert_key():
    """get_expert_key formats base and LoRA expert paths via get_param_key with optional prefix."""
    base_path = ("model", "layers", "0", "mlp", "experts", "gate_proj", "weight")
    lora_a_path = ("model", "layers", "0", "mlp", "experts", "gate_proj", "lora_A")
    lora_b_path = ("model", "layers", "0", "mlp", "experts", "gate_proj", "lora_B")

    assert get_expert_key(base_path, 3) == "model.layers.0.mlp.experts.3.gate_proj.weight"
    assert get_expert_key(base_path, 3, prefix="p.") == "p.model.layers.0.mlp.experts.3.gate_proj.weight"
    assert get_expert_key(lora_a_path, 3) == "model.layers.0.mlp.experts.3.gate_proj.lora_A.weight"
    assert (
        get_expert_key(lora_b_path, 3, prefix="base_model.model.")
        == "base_model.model.model.layers.0.mlp.experts.3.gate_proj.lora_B.weight"
    )


def test_get_adapter_slice():
    """get_adapter_slice indexes 3D linear, 4D expert, connector, and None adapter paths."""
    lora_a_4d = ("model", "layers", "0", "mlp", "experts", "gate_proj", "lora_A")
    lora_b_4d = ("model", "layers", "0", "mlp", "experts", "gate_proj", "lora_B")

    assert get_adapter_slice(lora_a_4d, None, 4) is None
    assert get_adapter_slice(("model", "layers", "0", "mlp", "experts", "gate_proj", "weight"), 1, 4) is None
    assert get_adapter_slice(("model", "layers", "0", "attn_connector", "b_pre"), 2, 4) == (2,)

    arr_3d_a = jnp.zeros((3, 32, 16))
    arr_3d_b = jnp.zeros((3, 16, 64))
    arr_4d_a = jnp.zeros((3, 8, 32, 16))
    arr_4d_b = jnp.zeros((3, 8, 16, 64))
    assert arr_3d_a[get_adapter_slice(("proj", "lora_A"), 1, 4)].shape == (32, 4)
    assert arr_3d_b[get_adapter_slice(("proj", "lora_B"), 1, 4)].shape == (4, 64)
    assert arr_4d_a[get_adapter_slice(lora_a_4d, 1, 4)].shape == (8, 32, 4)
    assert arr_4d_b[get_adapter_slice(lora_b_4d, 1, 4)].shape == (8, 4, 64)
    assert arr_4d_a[get_adapter_slice(lora_a_4d, 1, None)].shape == (8, 32, 16)
    assert arr_4d_b[get_adapter_slice(lora_b_4d, 1, None)].shape == (8, 16, 64)


@pytest.mark.parametrize("rank,num_experts", [(4, 8), (12, 4)], ids=["rank_lt_experts", "rank_gt_experts"])
def test_save_load_moe_lora_checkpoint_roundtrip(
    rank: int, num_experts: int, moe_mesh: jax.sharding.Mesh, tmp_path: Path
):
    """MoE LoRA checkpoints save PEFT-prefixed per-expert tensors with exact shapes and round-trip cleanly."""
    adapter_index, reload_index, sibling_index = 2, 1, 0
    alpha = rank * 2
    model = _make_tiny_qwen3_moe(moe_mesh, num_experts=num_experts)
    num_layers = model.config.num_hidden_layers
    adapter_config = LoraConfig(rank=rank, alpha=alpha, seed=0)
    init_lora_adapter(model, adapter_index=adapter_index, lora_config=adapter_config)
    init_lora_adapter(model, adapter_index=reload_index, lora_config=adapter_config)

    # Populate distinct random weights across all layers and expert projections on adapter_index,
    # plus non-zero sentinels in sibling_index and reload_index's unused [rank:] tail.
    key = jax.random.PRNGKey(7)
    expected: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    sentinels: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for layer_idx in range(num_layers):
        experts = model.model.layers[layer_idx].mlp.experts
        for proj_name in _MOE_PROJ_NAMES:
            proj = getattr(experts, proj_name)
            key, k_main, k_tail_a, k_tail_b, k_sib_a, k_sib_b = jax.random.split(key, 6)
            expected[(layer_idx, proj_name)] = _randomize_lora_pair(proj, adapter_index, rank, k_main)

            tail_a = jax.random.normal(k_tail_a, proj.lora_A[...][reload_index, :, :, rank:].shape)
            tail_b = jax.random.normal(k_tail_b, proj.lora_B[...][reload_index, :, rank:, :].shape)
            sib_a = jax.random.normal(k_sib_a, proj.lora_A[...][sibling_index].shape)
            sib_b = jax.random.normal(k_sib_b, proj.lora_B[...][sibling_index].shape)
            proj.lora_A[...] = proj.lora_A[...].at[reload_index, :, :, :rank].set(0.0)
            proj.lora_B[...] = proj.lora_B[...].at[reload_index, :, :rank, :].set(0.0)
            proj.lora_A[...] = proj.lora_A[...].at[reload_index, :, :, rank:].set(tail_a)
            proj.lora_B[...] = proj.lora_B[...].at[reload_index, :, rank:, :].set(tail_b)
            proj.lora_A[...] = proj.lora_A[...].at[sibling_index].set(sib_a)
            proj.lora_B[...] = proj.lora_B[...].at[sibling_index].set(sib_b)
            sentinels[(layer_idx, proj_name)] = (
                np.array(tail_a),
                np.array(tail_b),
                np.array(sib_a),
                np.array(sib_b),
            )

    input_ids = jnp.array([[1, 5, 9, 12]], dtype=jnp.int32)
    attention_mask = jnp.ones_like(input_ids)
    with jax.set_mesh(moe_mesh):
        orig_out = model(input_ids, attention_mask=attention_mask, adapter_indices=jnp.array([adapter_index]))
        orig_logits = np.array(model.compute_logits(orig_out.last_hidden_state, jnp.array([adapter_index])))

    checkpoint_path = tmp_path / f"moe_lora_r{rank}_e{num_experts}.tar.gz"
    models.save_lora_checkpoint(model, "tiny-qwen3-moe", adapter_config, adapter_index, checkpoint_path, rank=0)

    # Verify saved safetensors keys, shapes, and per-expert values for every layer and projection.
    with download_and_unpack(checkpoint_path) as extracted_dir:
        saved = safetensors.numpy.load_file(extracted_dir / "adapter_model.safetensors")
        for layer_idx in range(num_layers):
            experts = model.model.layers[layer_idx].mlp.experts
            for proj_name in _MOE_PROJ_NAMES:
                proj = getattr(experts, proj_name)
                exp_a, exp_b = expected[(layer_idx, proj_name)]
                for expert_idx in range(num_experts):
                    key_a = (
                        f"base_model.model.model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}.lora_A.weight"
                    )
                    key_b = (
                        f"base_model.model.model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}.lora_B.weight"
                    )
                    assert saved[key_a].shape == (rank, proj.in_features)
                    assert saved[key_b].shape == (proj.out_features, rank)
                    np.testing.assert_allclose(saved[key_a], exp_a[expert_idx].T, atol=1e-6)
                    np.testing.assert_allclose(saved[key_b], exp_b[expert_idx].T, atol=1e-6)

    models.load_lora_checkpoint(model, adapter_config, reload_index, checkpoint_path)

    for layer_idx in range(num_layers):
        experts = model.model.layers[layer_idx].mlp.experts
        for proj_name in _MOE_PROJ_NAMES:
            proj = getattr(experts, proj_name)
            exp_a, exp_b = expected[(layer_idx, proj_name)]
            tail_a, tail_b, sib_a, sib_b = sentinels[(layer_idx, proj_name)]
            np.testing.assert_allclose(np.array(proj.lora_A[...][reload_index, :, :, :rank]), exp_a, atol=1e-6)
            np.testing.assert_allclose(np.array(proj.lora_B[...][reload_index, :, :rank, :]), exp_b, atol=1e-6)
            np.testing.assert_array_equal(np.array(proj.lora_A[...][reload_index, :, :, rank:]), tail_a)
            np.testing.assert_array_equal(np.array(proj.lora_B[...][reload_index, :, rank:, :]), tail_b)
            np.testing.assert_array_equal(np.array(proj.lora_A[...][sibling_index]), sib_a)
            np.testing.assert_array_equal(np.array(proj.lora_B[...][sibling_index]), sib_b)
            # Clear the non-zero tail sentinels so forward only reflects active [:rank] weights.
            proj.lora_A[...] = proj.lora_A[...].at[reload_index, :, :, rank:].set(0.0)
            proj.lora_B[...] = proj.lora_B[...].at[reload_index, :, rank:, :].set(0.0)

    with jax.set_mesh(moe_mesh):
        reloaded_out = model(input_ids, attention_mask=attention_mask, adapter_indices=jnp.array([reload_index]))
        reloaded_logits = np.array(model.compute_logits(reloaded_out.last_hidden_state, jnp.array([reload_index])))
    np.testing.assert_allclose(reloaded_logits, orig_logits, rtol=1e-5, atol=1e-5)


def test_save_load_deepseek_v3_mixed_dense_moe_lora_checkpoint(moe_mesh: jax.sharding.Mesh, tmp_path: Path):
    """DeepSeek-V3 checkpoints round-trip dense MLP, routed 4D experts, and 3D shared_experts together."""
    rank, alpha, adapter_index, reload_index = 4, 8, 2, 1
    model = _make_tiny_deepseek_v3(moe_mesh)
    num_experts = model.config.get_num_experts()
    adapter_config = LoraConfig(rank=rank, alpha=alpha, seed=0)
    init_lora_adapter(model, adapter_index=adapter_index, lora_config=adapter_config)
    init_lora_adapter(model, adapter_index=reload_index, lora_config=adapter_config)

    dense_mlp = model.model.layers[0].mlp
    moe_mlp = model.model.layers[1].mlp
    key = jax.random.PRNGKey(19)
    expected: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for scope, container in (("dense", dense_mlp), ("experts", moe_mlp.experts), ("shared", moe_mlp.shared_experts)):
        for proj_name in _MOE_PROJ_NAMES:
            proj = getattr(container, proj_name)
            key, subkey = jax.random.split(key)
            expected[(scope, proj_name)] = _randomize_lora_pair(proj, adapter_index, rank, subkey)
            proj.lora_A[...] = proj.lora_A[...].at[reload_index].set(0.0)
            proj.lora_B[...] = proj.lora_B[...].at[reload_index].set(0.0)

    checkpoint_path = tmp_path / "deepseek_moe_lora.tar.gz"
    models.save_lora_checkpoint(model, "tiny-deepseek-v3", adapter_config, adapter_index, checkpoint_path, rank=0)

    with download_and_unpack(checkpoint_path) as extracted_dir:
        saved = safetensors.numpy.load_file(extracted_dir / "adapter_model.safetensors")
        for proj_name in _MOE_PROJ_NAMES:
            dense_proj = getattr(dense_mlp, proj_name)
            shared_proj = getattr(moe_mlp.shared_experts, proj_name)
            expert_proj = getattr(moe_mlp.experts, proj_name)
            dense_a, dense_b = expected[("dense", proj_name)]
            shared_a, shared_b = expected[("shared", proj_name)]
            expert_a, expert_b = expected[("experts", proj_name)]

            dense_ka = f"base_model.model.model.layers.0.mlp.{proj_name}.lora_A.weight"
            dense_kb = f"base_model.model.model.layers.0.mlp.{proj_name}.lora_B.weight"
            assert saved[dense_ka].shape == (rank, dense_proj.in_features)
            assert saved[dense_kb].shape == (dense_proj.out_features, rank)
            np.testing.assert_allclose(saved[dense_ka], dense_a.T, atol=1e-6)
            np.testing.assert_allclose(saved[dense_kb], dense_b.T, atol=1e-6)

            shared_ka = f"base_model.model.model.layers.1.mlp.shared_experts.{proj_name}.lora_A.weight"
            shared_kb = f"base_model.model.model.layers.1.mlp.shared_experts.{proj_name}.lora_B.weight"
            assert saved[shared_ka].shape == (rank, shared_proj.in_features)
            assert saved[shared_kb].shape == (shared_proj.out_features, rank)
            np.testing.assert_allclose(saved[shared_ka], shared_a.T, atol=1e-6)
            np.testing.assert_allclose(saved[shared_kb], shared_b.T, atol=1e-6)

            for expert_idx in range(num_experts):
                exp_ka = f"base_model.model.model.layers.1.mlp.experts.{expert_idx}.{proj_name}.lora_A.weight"
                exp_kb = f"base_model.model.model.layers.1.mlp.experts.{expert_idx}.{proj_name}.lora_B.weight"
                assert saved[exp_ka].shape == (rank, expert_proj.in_features)
                assert saved[exp_kb].shape == (expert_proj.out_features, rank)
                np.testing.assert_allclose(saved[exp_ka], expert_a[expert_idx].T, atol=1e-6)
                np.testing.assert_allclose(saved[exp_kb], expert_b[expert_idx].T, atol=1e-6)

    models.load_lora_checkpoint(model, adapter_config, reload_index, checkpoint_path)
    for scope, container in (("dense", dense_mlp), ("experts", moe_mlp.experts), ("shared", moe_mlp.shared_experts)):
        for proj_name in _MOE_PROJ_NAMES:
            proj = getattr(container, proj_name)
            exp_a, exp_b = expected[(scope, proj_name)]
            np.testing.assert_allclose(np.array(proj.lora_A[...][reload_index, ..., :rank]), exp_a, atol=1e-6)
            np.testing.assert_allclose(np.array(proj.lora_B[...][reload_index, ..., :rank, :]), exp_b, atol=1e-6)


def test_save_load_moe_lora_train_mlp_false(moe_mesh: jax.sharding.Mesh, tmp_path: Path):
    """train_mlp=False omits MLP and expert LoRA keys while round-tripping attention LoRA weights."""
    rank, alpha, adapter_index, reload_index = 4, 8, 2, 1
    model = _make_tiny_qwen3_moe(moe_mesh, num_experts=4)
    attn_only_cfg = LoraConfig(rank=rank, alpha=alpha, train_mlp=False, seed=0)
    init_lora_adapter(model, adapter_index=adapter_index, lora_config=attn_only_cfg)

    qkv = model.model.layers[0].self_attn.qkv_proj
    exp_qkv_a, exp_qkv_b = _randomize_lora_pair(qkv, adapter_index, rank, jax.random.PRNGKey(31))
    qkv.lora_A[...] = qkv.lora_A[...].at[reload_index].set(0.0)
    qkv.lora_B[...] = qkv.lora_B[...].at[reload_index].set(0.0)

    attn_path = tmp_path / "moe_attn_only.tar.gz"
    models.save_lora_checkpoint(model, "tiny-qwen3-moe", attn_only_cfg, adapter_index, attn_path, rank=0)
    with download_and_unpack(attn_path) as extracted_dir:
        saved = safetensors.numpy.load_file(extracted_dir / "adapter_model.safetensors")
        assert saved
        assert not any(".mlp." in k or ".experts." in k for k in saved)
    models.load_lora_checkpoint(model, attn_only_cfg, reload_index, attn_path)
    np.testing.assert_allclose(np.array(qkv.lora_A[...][reload_index, :, :rank]), exp_qkv_a, atol=1e-6)
    np.testing.assert_allclose(np.array(qkv.lora_B[...][reload_index, :rank, :]), exp_qkv_b, atol=1e-6)


def test_save_load_moe_base_expert_weights(moe_mesh: jax.sharding.Mesh, tmp_path: Path):
    """Base MoE expert weights (adapter_index=None) save and reload via unprefixed expert keys."""
    model = _make_tiny_qwen3_moe(moe_mesh, num_experts=4)
    base_dir = tmp_path / "base_moe"
    base_dir.mkdir()
    orig_gate_w = np.array(model.model.layers[0].mlp.experts.gate_proj.weight[...])
    models.save_safetensors(
        model.config,
        model,
        base_dir / "model.safetensors",
        filter_fn=lambda p: not any(k in p for k in ("lora_A", "lora_B", "lora_scaling", "lora_ranks"))
        and not models.is_connector_path(p),
    )
    saved_base = safetensors.numpy.load_file(base_dir / "model.safetensors")
    for expert_idx in range(4):
        assert f"model.layers.0.mlp.experts.{expert_idx}.gate_proj.weight" in saved_base

    reloaded_model = _make_tiny_qwen3_moe(moe_mesh, num_experts=4)
    gate_weight = reloaded_model.model.layers[0].mlp.experts.gate_proj.weight
    gate_weight[...] = jnp.zeros_like(gate_weight[...])
    assert not np.allclose(np.array(gate_weight[...]), orig_gate_w)

    models.load_safetensors(base_dir, reloaded_model.config, reloaded_model, skip_lora=True)
    np.testing.assert_allclose(
        np.array(reloaded_model.model.layers[0].mlp.experts.gate_proj.weight[...]), orig_gate_w, atol=1e-6
    )
