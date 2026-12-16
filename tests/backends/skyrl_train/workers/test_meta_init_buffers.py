"""CPU unit tests for FSDP Qwen4 / transformers>=5.20 compatibility."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from skyrl.backends.skyrl_train.distributed.fsdp_utils import apply_fsdp2


class _ModelWithMixedBuffers(nn.Module):
    """Minimal causal LM stand-in with float, int64, bool, and non-persistent buffers."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or SimpleNamespace(tie_word_embeddings=False)
        self.weight = nn.Parameter(torch.empty(4, 4, dtype=torch.float32))
        self.register_buffer("float_buf", torch.empty(4, dtype=torch.float32), persistent=True)
        self.register_buffer("ngram_heads_offsets", torch.empty(4, dtype=torch.int64), persistent=True)
        self.register_buffer("mask_buf", torch.empty(4, dtype=torch.bool), persistent=True)
        self.register_buffer("inv_freq", torch.empty(4, dtype=torch.float32), persistent=False)

    def named_non_persistent_buffers(self):
        for mod_name, mod in self.named_modules():
            for buf_name in getattr(mod, "_non_persistent_buffers_set", set()):
                full_name = f"{mod_name}.{buf_name}" if mod_name else buf_name
                yield full_name, mod._buffers[buf_name]


@pytest.mark.parametrize("bf16", [True, False])
def test_meta_init_preserves_non_floating_persistent_buffers(bf16: bool) -> None:
    """meta_init must cast persistent floating-point buffers to target_dtype while
    preserving integer/bool persistent buffers (e.g. Qwen4 PLE int64 tables) and
    non-persistent fp32 buffers (e.g. RoPE inv_freq)."""
    target_dtype = torch.bfloat16 if bf16 else torch.float32
    from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper

    fake_cfg = SimpleNamespace(tie_word_embeddings=False, _attn_implementation=None, to_dict=lambda: {})

    with (
        patch(
            "skyrl.backends.skyrl_train.workers.model_wrapper.AutoConfig.from_pretrained",
            return_value=fake_cfg,
        ),
        patch(
            "skyrl.backends.skyrl_train.workers.model_wrapper.AutoModelForCausalLM.from_config",
            side_effect=lambda cfg, **kw: _ModelWithMixedBuffers(cfg),
        ),
    ):
        wrapper = HFModelWrapper(
            "dummy/qwen4-like-model",
            use_flash_attention_2=False,
            bf16=bf16,
            meta_init=True,
        )

    assert wrapper.model.weight.dtype == target_dtype
    assert wrapper.model.float_buf.dtype == target_dtype
    assert wrapper.model.ngram_heads_offsets.dtype == torch.int64
    assert wrapper.model.mask_buf.dtype == torch.bool
    assert wrapper.model.inv_freq.dtype == torch.float32


def test_fsdp_strategy_imports_get_scheduler_from_optimization() -> None:
    """transformers>=5.20 moved get_scheduler out of transformers.trainer."""
    from transformers.optimization import get_scheduler as opt_get_scheduler

    from skyrl.backends.skyrl_train.distributed.fsdp_strategy import get_scheduler

    assert get_scheduler is opt_get_scheduler


class _FakeDecoderLayer(nn.Module):
    def __init__(self, with_nested_embedding: bool = False):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        if with_nested_embedding:
            self.ngram_embedding = nn.Embedding(8, 4)


class _FakeNestedEmbeddingModel(nn.Module):
    _no_split_modules = ["_FakeDecoderLayer"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.embed_tokens = nn.Embedding(16, 4)
        self.layers = nn.ModuleList([_FakeDecoderLayer(False), _FakeDecoderLayer(True)])


def test_apply_fsdp2_shards_nested_embedding_before_parent_layer() -> None:
    """Nested nn.Embedding inside a decoder layer (e.g. Qwen4 PLE ngram_embedding)
    must receive fully_shard before its parent decoder layer and before the root model."""
    model = _FakeNestedEmbeddingModel()
    sharded: list[nn.Module] = []
    cfg = SimpleNamespace(wrap_policy={})

    with patch(
        "skyrl.backends.skyrl_train.distributed.fsdp_utils.fully_shard",
        side_effect=lambda m, **kw: sharded.append(m),
    ):
        apply_fsdp2(model, fsdp_kwargs={}, config=cfg)

    nested_emb = model.layers[1].ngram_embedding
    parent_layer = model.layers[1]
    assert nested_emb in sharded
    assert parent_layer in sharded
    assert sharded.index(nested_emb) < sharded.index(parent_layer)
    assert sharded[-1] is model


class _LargeEmbLayer(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.ngram_embedding = nn.Embedding(vocab, dim)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + self.ngram_embedding(ids)


class _LargeEmbModel(nn.Module):
    _no_split_modules = ["_LargeEmbLayer"]

    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.layer = _LargeEmbLayer(vocab, dim)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.layer(x, ids)


def _row_sharded_embedding_worker(
    rank: int, world_size: int, port: int, freeze_embedding: bool, only_shard_zero: bool
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("fsdp",))
        torch.manual_seed(42)
        vocab, dim = 100, 16  # 100 is not divisible by 3 -> tests uneven Shard(0) splits
        ref = _LargeEmbModel(vocab, dim)
        if freeze_embedding:
            ref.layer.ngram_embedding.weight.requires_grad_(False)
        ref_sd = {k: v.clone() for k, v in ref.state_dict().items()}

        if rank == 0:
            model = _LargeEmbModel(vocab, dim)
            model.load_state_dict(ref_sd)
            full_sd = model.state_dict()
        else:
            with torch.device("meta"):
                model = _LargeEmbModel(vocab, dim)
            full_sd = {}

        if freeze_embedding:
            model.layer.ngram_embedding.weight.requires_grad_(False)

        model.to("meta")
        cfg = SimpleNamespace(wrap_policy={})
        # Low threshold so our 100x16 test embedding triggers row-sharding.
        apply_fsdp2(model, fsdp_kwargs={"mesh": mesh}, config=cfg, row_shard_embedding_min_bytes=1024)
        set_model_state_dict(
            model,
            full_sd,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        )

        w = model.layer.ngram_embedding.weight
        assert isinstance(w, DTensor)
        my_sz, my_off = Shard(0)._local_shard_size_and_offset(vocab, world_size, rank)
        assert tuple(w.to_local().shape) == (my_sz, dim)

        # Variable sequence lengths across ranks, including a 0-token rank.
        # When only_shard_zero=True, every rank requests IDs strictly in shard 0 ([0, 10)),
        # leaving shards 1 and 2 completely unused (total_recv == 0) to verify backward does not hang.
        id_high = 10 if only_shard_zero else vocab
        per_rank_lens = [5, 3, 0]
        seq_len = per_rank_lens[rank]
        torch.manual_seed(100 + rank)
        x = torch.randn(1, seq_len, dim, requires_grad=True)
        ids = torch.randint(0, id_high, (1, seq_len))

        out = model(x, ids)
        ref_out = ref(x.detach().clone().requires_grad_(True), ids)
        assert torch.allclose(out, ref_out, atol=1e-6)

        out.sum().backward()

        # Verify AVG-reduced gradients match unsharded reference across all ranks.
        ref.zero_grad()
        for r in range(world_size):
            r_len = per_rank_lens[r]
            torch.manual_seed(100 + r)
            xr = torch.randn(1, r_len, dim)
            idsr = torch.randint(0, id_high, (1, r_len))
            (ref(xr, idsr).sum() / world_size).backward()

        if freeze_embedding:
            assert w.grad is None
        else:
            got_grad = w.grad.to_local() if isinstance(w.grad, DTensor) else w.grad
            want_grad = ref.layer.ngram_embedding.weight.grad[my_off : my_off + my_sz]
            assert got_grad is not None
            assert torch.allclose(got_grad, want_grad, atol=1e-5)

        gathered_sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            assert torch.allclose(
                gathered_sd["layer.ngram_embedding.weight"],
                ref_sd["layer.ngram_embedding.weight"],
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "freeze_embedding,only_shard_zero,port",
    [
        (True, False, 29531),
        (False, False, 29532),
        (False, True, 29533),
    ],
)
def test_apply_fsdp2_row_shards_oversized_embedding_without_all_gather(
    freeze_embedding: bool, only_shard_zero: bool, port: int
) -> None:
    """Oversized nn.Embedding tables stay row-sharded (Shard(0) DTensor) under FSDP2 and
    produce exact forward outputs, AVG-reduced gradients (even when some shards receive
    zero lookups), and full state_dict round-trips."""
    mp.spawn(_row_sharded_embedding_worker, args=(3, port, freeze_embedding, only_shard_zero), nprocs=3, join=True)


def test_row_sharded_embedding_uses_mesh_comm_device_when_cpu_offloaded() -> None:
    """When cpu_offload=True keeps local_w on CPU while the FSDP mesh is on CUDA,
    collectives must run on the mesh's CUDA device rather than local_w's CPU device."""
    from skyrl.backends.skyrl_train.distributed import fsdp_utils

    emb = nn.Embedding(16, 4)
    emb.weight.requires_grad_(False)

    class _FakeCudaMesh:
        ndim = 1
        device_type = "cuda"

        def size(self):
            return 2

        def get_local_rank(self):
            return 0

        def get_group(self):
            return "fake-nccl-pg"

    fake_mesh = _FakeCudaMesh()
    seen_comm_devices: list[str] = []

    def _fake_all_to_all(output, input, output_split_sizes=None, input_split_sizes=None, group=None):
        seen_comm_devices.append(input.device.type)
        output.copy_(input)

    with (
        patch.object(
            fsdp_utils.DTensor,
            "from_local",
            side_effect=lambda local, *a, **kw: local,
        ),
        patch.object(torch.cuda, "current_device", return_value=0),
    ):
        fsdp_utils._shard_large_embedding(emb, fake_mesh)

    # Verify the lookup path resolves comm_device from fsdp_mesh.device_type ("cuda"),
    # not local_w.device ("cpu"), by intercepting torch.device("cuda", 0) on CPU-only machines.
    orig_device_cls = torch.device

    def _redirect_cuda(arg, *rest):
        if arg == "cuda":
            seen_comm_devices.append("cuda_requested")
            return orig_device_cls("cpu")
        return orig_device_cls(arg, *rest)

    with (
        patch.object(fsdp_utils.torch, "device", side_effect=_redirect_cuda),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(fsdp_utils.dist, "all_to_all_single", side_effect=_fake_all_to_all),
    ):
        # Single-shard lookup (all ids in [0, 8) owned by rank 0)
        ids = torch.tensor([[0, 3, 7]], dtype=torch.long)
        out = emb(ids)

    assert "cuda_requested" in seen_comm_devices
    assert out.shape == (1, 3, 4)
    assert out.device == ids.device


def test_worker_dispatch_saves_trust_remote_code_tokenizer_on_driver(tmp_path) -> None:
    """trust_remote_code tokenizers (transformers_modules.*) must not be pickled to Ray workers
    in save_checkpoint / save_hf_model; WorkerDispatch saves them from the driver instead."""
    from unittest.mock import MagicMock

    from skyrl.backends.skyrl_train.workers.worker_dispatch import (
        WorkerDispatch,
        _is_dynamic_remote_code_tokenizer,
    )

    class _RemoteCodeTokenizer:
        __module__ = "transformers_modules.Qwen.Qwen4_hyphen_35B.tokenization_qwen4"

        def __init__(self):
            self.saved_dirs: list[str] = []

        def save_pretrained(self, save_dir: str) -> None:
            self.saved_dirs.append(save_dir)

    class _NormalTokenizer:
        def save_pretrained(self, save_dir: str) -> None:
            pass

    remote_tok = _RemoteCodeTokenizer()
    normal_tok = _NormalTokenizer()
    assert _is_dynamic_remote_code_tokenizer(remote_tok)
    assert not _is_dynamic_remote_code_tokenizer(normal_tok)
    assert not _is_dynamic_remote_code_tokenizer(None)

    dispatch = WorkerDispatch.__new__(WorkerDispatch)
    dispatch._ensure_on_gpu = MagicMock()
    dispatch.ensure_active_adapter = MagicMock()
    actor_group = MagicMock()
    actor_group.async_run_ray_method.return_value = []
    dispatch._actor_groups = {"policy": actor_group}

    ckpt_dir = str(tmp_path / "ckpt")
    export_dir = str(tmp_path / "export")
    with patch("skyrl.backends.skyrl_train.workers.worker_dispatch.deadline.ray_get", return_value=[]):
        dispatch.save_checkpoint("policy", ckpt_dir, tokenizer=remote_tok)
        dispatch.save_hf_model("policy", export_dir, tokenizer=remote_tok)
        dispatch.save_checkpoint("policy", ckpt_dir, tokenizer=normal_tok)

    calls = actor_group.async_run_ray_method.call_args_list
    assert calls[0].kwargs["tokenizer"] is None
    assert calls[1].args == ("pass_through", "save_hf_model", export_dir, None)
    assert calls[2].kwargs["tokenizer"] is normal_tok
    assert remote_tok.saved_dirs == [os.path.join(ckpt_dir, "huggingface"), export_dir]
