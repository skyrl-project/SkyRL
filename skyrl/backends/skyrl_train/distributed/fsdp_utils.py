# This code is adapted from VERL
# https://github.com/volcengine/verl/blob/main/verl/utils/fsdp_utils.py
# The original copyright is reproduced below:
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import queue
import struct
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import DictConfig
from packaging import version
from peft.utils.save_and_load import get_peft_model_state_dict
from torch.distributed import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh

from skyrl.backends.skyrl_train.utils.device import device_module, device_type
from skyrl.train.config import FSDPConfig

if version.parse(torch.__version__) >= version.parse("2.6"):
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )
elif version.parse(torch.__version__) >= version.parse("2.4"):
    from torch.distributed._composable.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )
else:
    fully_shard, MixedPrecisionPolicy, FSDPModule, CPUOffloadPolicy = None, None, None, None


def init_fn(x: torch.nn.Module):
    if torch.distributed.get_rank() != 0:
        x = x.to_empty(device=device_module().current_device(), recurse=False)
        device_module().empty_cache()
    return x


def should_use_meta_init(use_meta_tensor=True, mesh: DeviceMesh = None) -> bool:
    """Return True when this rank should create an empty model on meta device."""
    if not use_meta_tensor:
        return False
    if mesh is None:
        return torch.distributed.get_rank() != 0
    return mesh.get_coordinate()[-1] != 0


@torch.no_grad()
def offload_fsdp2_model_to_cpu(model, empty_cache: bool = True):
    # Materialize any leftover meta buffers (e.g. non-persistent inv_freq from
    # RotaryEmbedding created via from_config on meta device).  We must NOT call
    # model.to_empty() because that would wipe already-loaded FSDP parameters.
    for module in model.modules():
        for key in list(module._buffers.keys()):
            buf = module._buffers[key]
            if buf is not None and buf.device.type == "meta":
                module._buffers[key] = torch.empty(buf.shape, dtype=buf.dtype, device="cpu")
    model.to("cpu", non_blocking=True)
    if empty_cache:
        device_module().empty_cache()


@torch.no_grad()
def load_fsdp2_model_to_gpu(model):
    device = device_module().current_device()
    model.to(device, non_blocking=True)


@torch.no_grad()
def offload_fsdp_optimizer(optimizer):
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)


@torch.no_grad()
def load_fsdp_optimizer(optimizer, device_id):
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device_id, non_blocking=True)


def _sync_non_persistent_buffers(model: torch.nn.Module, loaded_sd: dict):
    """Broadcast non-persistent buffers (e.g. inv_freq) from rank 0 to all ranks.

    Non-persistent buffers are excluded from state_dict so they are never loaded
    by the parameter broadcast loop.  On non-rank-0 meta-init they remain on the
    meta device with no data; rank 0 has the correctly computed values.
    """
    for module in model.modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        for key in sorted(non_persistent):
            buf = module._buffers.get(key)
            if buf is None:
                continue
            if dist.get_rank() == 0:
                src = buf.detach().to(device_type())
            else:
                src = torch.empty(buf.shape, dtype=buf.dtype, device=device_type())
            dist.broadcast(src, src=0)
            module._buffers[key] = src.cpu()


def fsdp2_load_full_state_dict(model: torch.nn.Module, full_sd: dict, cpu_offload=None):
    """
    Loads a full state dict (assumed populated on rank 0) into a sharded FSDP2
    model by broadcasting from rank 0 and distributing per-parameter shards.

    Uses PyTorch's `set_model_state_dict` with `full_state_dict=True` +
    `broadcast_from_rank0=True`, which internally does the per-parameter
    broadcast and DTensor distribution that we used to do manually. The
    utility also releases intermediate staging tensors as it goes, so the
    caching allocator can return memory to the device pool after init.

    Args:
        model (`torch.nn.Module`):
            The model to load the state dict into, expected to be on meta
            device on all ranks except rank 0 (or on meta on all ranks and
            full_sd populated on rank 0).
        full_sd (`dict`): The full state dict to load (only rank 0 needs
            real data; non-rank-0 ranks may pass an empty dict).
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_model_state_dict,
    )

    set_model_state_dict(
        model,
        full_sd,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )

    # Broadcast non-persistent buffers (e.g. inv_freq from RotaryEmbedding)
    # that are excluded from state_dict.  On non-rank-0 meta-init these are
    # still on the meta device with no data; rank 0 has the correct values.
    _sync_non_persistent_buffers(model, {})

    if cpu_offload:
        # Caller asked for CPU-resident params; the offload path is still
        # broken for FSDP2 but we leave the request explicit so a future fix
        # has an obvious hook.
        offload_fsdp2_model_to_cpu(model)
    return model


def fsdp2_get_full_state_dict(model: torch.nn.Module, cpu_offload=True, rank0_only=True):
    """
    Get the full state dict from an FSDP2 model using proper PyTorch FSDP2 APIs.
    This function will gather the complete state dict on rank 0 only by default.

    Args:
        model (`torch.nn.Module`): The FSDP2 model to get state dict from
        cpu_offload (`bool`): Whether to offload to CPU
        rank0_only (`bool`): Whether to gather full state dict only on rank 0

    Returns:
        dict: The full state dict (only on rank 0 if rank0_only=True, empty dict on other ranks)
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    # All ranks must participate in the collective operation
    options = StateDictOptions(
        full_state_dict=True, cpu_offload=cpu_offload, broadcast_from_rank0=False  # We want to get, not set
    )

    # This must be called on all ranks for the collective operation to work
    state_dict = get_model_state_dict(model, options=options)

    # If rank0_only is True, clear the state_dict on non-rank-0 processes
    if rank0_only and dist.get_rank() != 0:
        # Clear the state dict on non-rank-0 processes to save memory
        state_dict.clear()

    return state_dict


def fsdp2_get_full_state_dict_in_dtype(model: torch.nn.Module, dtype: torch.dtype) -> dict:
    """Full state dict on rank 0's CPU, with floating-point tensors cast to ``dtype`` on the GPU.

    Unlike ``fsdp2_get_full_state_dict``, which copies the stored (e.g. fp32) tensors to CPU, this
    gathers one tensor at a time, casts it on the GPU, and only then copies it to rank 0's CPU, so the
    device-to-host copy and rank 0's host memory scale with ``dtype``. GPU memory holds one unsharded
    tensor at a time. Must be called on all ranks; returns an empty dict on the other ranks.
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )
    from torch.distributed.tensor import DTensor

    # Sharded state dict: same keys as the full one, but nothing is gathered or copied yet.
    sharded = get_model_state_dict(model, options=StateDictOptions(full_state_dict=False, cpu_offload=False))
    device = torch.device("cuda", torch.cuda.current_device())
    is_rank_0 = dist.get_rank() == 0
    state_dict = {}
    for name, tensor in sharded.items():
        if isinstance(tensor, DTensor):
            # A CPU-offloaded model keeps its shards on CPU; the all-gather needs them on the GPU.
            full = tensor.to(device).full_tensor()
        else:
            full = tensor.to(device)
        if full.is_floating_point():
            full = full.to(dtype)
        if is_rank_0:
            state_dict[name] = full.cpu()
        del full
    return state_dict


# torch dtype -> safetensors dtype tag, for the dtypes the distributed HF export writes.
_SAFETENSORS_DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def get_hf_export_keys(model: nn.Module) -> Tuple[Optional[List[str]], str]:
    """Return the state-dict keys of ``model`` if ``save_pretrained`` would write them unchanged.

    Besides writing tensors, ``save_pretrained`` drops ``_keys_to_ignore_on_save``, removes tied
    duplicates, and (transformers v5) reverts load-time weight conversions such as fused MoE experts.
    This dry-runs the reverse conversion on meta tensors and accepts the model only if the conversion
    passes every tensor through under its own name. Models with tied parameters are rejected rather
    than deduplicated.

    Returns:
        ``(keys, "")`` with the keys to write, in state-dict order, or ``(None, reason)`` if the
        model's export needs ``save_pretrained``.
    """
    if getattr(model, "hf_quantizer", None) is not None:
        return None, "the model is quantized"
    first_name_of_param = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in first_name_of_param:
            return None, f"parameters {first_name_of_param[id(param)]} and {name} are tied"
        first_name_of_param[id(param)] = name

    state_dict = model.state_dict()
    for name, tensor in state_dict.items():
        if tensor.dtype not in _SAFETENSORS_DTYPES:
            return None, f"{name} has dtype {tensor.dtype}, which the distributed export does not write"

    ignored = set(getattr(model, "_keys_to_ignore_on_save", None) or [])
    meta_state_dict = {
        name: torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="meta")
        for name, tensor in state_dict.items()
        if name not in ignored
    }
    try:
        from transformers.core_model_loading import revert_weight_conversion

        reverted = revert_weight_conversion(model, dict(meta_state_dict))
    except Exception as e:
        return None, f"dry run of transformers' save-time weight conversion failed: {e!r}"
    if reverted.keys() != meta_state_dict.keys() or any(reverted[k] is not meta_state_dict[k] for k in reverted):
        return None, "transformers converts this model's weights on save"
    return [name for name in state_dict if name in meta_state_dict], ""


def _assign_shard_owners(sizes: List[Tuple[str, int]], world_size: int) -> Dict[str, int]:
    """Assign each key to the rank with the fewest bytes so far, in key order."""
    loads = [0] * world_size
    owners = {}
    for name, nbytes in sizes:
        rank = min(range(world_size), key=loads.__getitem__)
        owners[name] = rank
        loads[rank] += nbytes
    return owners


def _safetensors_header(entries: List[Tuple[str, torch.dtype, Tuple[int, ...], int]]) -> bytes:
    """Serialize a safetensors header for tensors laid out back to back in ``entries`` order."""
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, dtype, shape, nbytes in entries:
        header[name] = {
            "dtype": _SAFETENSORS_DTYPES[dtype],
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


class _PinnedShardWriter:
    """Appends tensor bytes to a file through a pinned host buffer split into two slots.

    The caller fills one slot with async device-to-host copies while a background thread waits on the
    other slot's copy event and writes it to the file. After a write error, the writer keeps accepting
    tensors without copying them so the caller can finish its collectives; ``close`` returns the error.
    """

    def __init__(self, path: str, header: bytes, staging_buffer: torch.Tensor):
        half = staging_buffer.numel() // 2
        self._slots = [staging_buffer[:half], staging_buffer[half : 2 * half]]
        self._free_slots = queue.Queue()
        for index in range(len(self._slots)):
            self._free_slots.put(index)
        self._filled_slots = queue.Queue()
        self._slot = None
        self._fill = 0
        self.error = None
        try:
            self._file = open(path, "wb")
            self._file.write(header)
        except OSError as e:
            self._file = None
            self.error = e
        self._thread = threading.Thread(target=self._drain, name="hf-export-writer", daemon=True)
        self._thread.start()

    def append(self, tensor: torch.Tensor) -> None:
        if self.error is not None:
            return
        data = tensor.contiguous().reshape(-1).view(torch.uint8)
        offset = 0
        while offset < data.numel():
            if self._slot is None:
                self._slot = self._free_slots.get()
                self._fill = 0
            slot = self._slots[self._slot]
            nbytes = min(data.numel() - offset, slot.numel() - self._fill)
            slot[self._fill : self._fill + nbytes].copy_(data[offset : offset + nbytes], non_blocking=True)
            self._fill += nbytes
            offset += nbytes
            if self._fill == slot.numel():
                self._submit()

    def close(self) -> Optional[BaseException]:
        if self._slot is not None:
            if self._fill:
                self._submit()
            else:
                self._free_slots.put(self._slot)
                self._slot = None
        self._filled_slots.put(None)
        self._thread.join()
        if self._file is not None:
            try:
                self._file.close()
            except OSError as e:
                self.error = self.error or e
        return self.error

    def _submit(self) -> None:
        copied = torch.cuda.Event()
        copied.record()
        self._filled_slots.put((self._slot, self._fill, copied))
        self._slot = None

    def _drain(self) -> None:
        while (item := self._filled_slots.get()) is not None:
            index, nbytes, copied = item
            try:
                if self.error is None:
                    copied.synchronize()
                    self._file.write(memoryview(self._slots[index][:nbytes].numpy()))
            except BaseException as e:
                self.error = e
            finally:
                self._free_slots.put(index)


def save_fsdp2_hf_shards(
    model: nn.Module,
    keys: List[str],
    output_dir: str,
    staging_buffer: torch.Tensor,
    export_dtype: Optional[torch.dtype] = None,
) -> Tuple[Dict[str, str], int]:
    """Write ``keys`` of an FSDP2 model as HF safetensors shards, one file per rank.

    Collective: every rank calls it with the same ``keys`` and an ``output_dir`` that all ranks can
    see. Keys are assigned to ranks greedily by size, so each rank writes about ``1/world_size`` of
    the bytes. Tensors are gathered one at a time with ``full_tensor()``; the owning rank streams each
    one through ``staging_buffer`` (pinned host memory, see ``_PinnedShardWriter``) into
    ``model-{rank+1:05d}-of-{world_size:05d}.safetensors``, so host memory per rank stays bounded by
    the buffer size. Ranks that own no key write no file.

    Args:
        model: The FSDP2-wrapped model.
        keys: State-dict keys to write, e.g. from ``get_hf_export_keys``.
        output_dir: Directory to write the shards into.
        staging_buffer: 1-D pinned ``uint8`` tensor of at least 2 bytes, reused across calls.
        export_dtype: If set, floating-point tensors are cast to it on the GPU before the copy.

    Returns:
        ``(weight_map, total_size)`` for ``model.safetensors.index.json``, identical on every rank.

    Raises:
        RuntimeError: On every rank, if any rank failed to write its shard.
    """
    from torch.distributed.tensor import DTensor

    rank, world_size = dist.get_rank(), dist.get_world_size()
    state_dict = model.state_dict()
    entries = []
    for name in keys:
        tensor = state_dict[name]
        dtype = export_dtype if export_dtype is not None and tensor.is_floating_point() else tensor.dtype
        entries.append((name, dtype, tuple(tensor.shape), tensor.numel() * dtype.itemsize))
    owners = _assign_shard_owners([(name, nbytes) for name, _, _, nbytes in entries], world_size)
    filenames = [f"model-{r + 1:05d}-of-{world_size:05d}.safetensors" for r in range(world_size)]
    my_entries = [entry for entry in entries if owners[entry[0]] == rank]

    writer = None
    if my_entries:
        writer = _PinnedShardWriter(
            os.path.join(output_dir, filenames[rank]), _safetensors_header(my_entries), staging_buffer
        )
    for name in keys:
        tensor = state_dict[name]
        full_tensor = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        if owners[name] == rank:
            if export_dtype is not None and full_tensor.is_floating_point():
                full_tensor = full_tensor.to(export_dtype)
            writer.append(full_tensor)
        del full_tensor
    error = writer.close() if writer is not None else None

    num_failed = torch.tensor([0 if error is None else 1], device=torch.cuda.current_device())
    dist.all_reduce(num_failed)
    if error is not None:
        raise RuntimeError(f"Rank {rank} failed to write {filenames[rank]} in {output_dir}") from error
    if num_failed.item():
        raise RuntimeError(f"{num_failed.item()} rank(s) failed to write their HF export shard; see their logs")

    weight_map = {name: filenames[owners[name]] for name, _, _, _ in entries}
    return weight_map, sum(nbytes for _, _, _, nbytes in entries)


def apply_fsdp2(model, fsdp_kwargs, config: Union[FSDPConfig, DictConfig]):
    """model: AutoModelForCausalLM"""
    assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
    default_transformer_cls_names_to_wrap = getattr(model, "_no_split_modules", None)
    fsdp_transformer_layer_cls_to_wrap = (
        config.wrap_policy.get("transformer_layer_cls_to_wrap", None)
        if getattr(config, "wrap_policy", {}).get("transformer_layer_cls_to_wrap", None)
        else default_transformer_cls_names_to_wrap
    )

    if isinstance(fsdp_transformer_layer_cls_to_wrap, str):
        fsdp_transformer_layer_cls_to_wrap = [fsdp_transformer_layer_cls_to_wrap]
    elif isinstance(fsdp_transformer_layer_cls_to_wrap, set):
        fsdp_transformer_layer_cls_to_wrap = list(fsdp_transformer_layer_cls_to_wrap)

    assert len(fsdp_transformer_layer_cls_to_wrap) > 0 and fsdp_transformer_layer_cls_to_wrap[0] is not None

    modules = []
    for name, module in model.named_modules():
        if module.__class__.__name__ in fsdp_transformer_layer_cls_to_wrap or (
            isinstance(module, nn.Embedding) and not model.config.tie_word_embeddings
        ):
            modules.append(module)

    for idx, module in enumerate(modules):
        fully_shard(module, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)  # fsdp2 will not reshard_after_forward for root module


def fsdp2_clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """torch.nn.utils.clip_grad_norm_ can't run on cpu parameter DTensor"""
    from torch.nn.utils.clip_grad import _clip_grads_with_norm_, _get_total_norm

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        # prevent generators from being exhausted
        parameters = list(parameters)
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = _get_total_norm(grads, norm_type, error_if_nonfinite, foreach)
    total_norm = total_norm.to(device_module().current_device(), non_blocking=True)
    _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)
    return total_norm


def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh(device_type(), mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh(
            device_type(), mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"]
        )
    return device_mesh


"""
Adapted from Cruise.
"""

HALF_LIST = [16, "16", "fp16", "float16", torch.float16]
FLOAT_LIST = [32, "32", "fp32", "float32", torch.float32]
BFLOAT_LIST = ["bf16", "bfloat16", torch.bfloat16]


class PrecisionType:
    """Type of precision used.

    >>> PrecisionType.HALF == 16
    True
    >>> PrecisionType.HALF in (16, "16")
    True
    """

    HALF = "16"
    FLOAT = "32"
    FULL = "64"
    BFLOAT = "bf16"
    MIXED = "mixed"

    @staticmethod
    def supported_type(precision: Union[str, int]) -> bool:
        return any(x == precision for x in PrecisionType)

    @staticmethod
    def supported_types() -> list[str]:
        return [x.value for x in PrecisionType]

    @staticmethod
    def is_fp16(precision):
        return precision in HALF_LIST

    @staticmethod
    def is_fp32(precision):
        return precision in FLOAT_LIST

    @staticmethod
    def is_bf16(precision):
        return precision in BFLOAT_LIST

    @staticmethod
    def to_dtype(precision):
        if precision in HALF_LIST:
            return torch.float16
        elif precision in FLOAT_LIST:
            return torch.float32
        elif precision in BFLOAT_LIST:
            return torch.bfloat16
        else:
            raise RuntimeError(f"unexpected precision: {precision}")

    @staticmethod
    def to_str(precision):
        if precision == torch.float16:
            return "fp16"
        elif precision == torch.float32:
            return "fp32"
        elif precision == torch.bfloat16:
            return "bf16"
        else:
            raise RuntimeError(f"unexpected precision: {precision}")


# Reference: https://github.com/volcengine/verl/blob/main/verl/utils/fsdp_utils.py
def layered_summon_lora_params(fsdp_module) -> OrderedDict:

    def __prefix_submodules(module, prefix):
        for name, submodule in module.named_modules():
            if name.startswith(prefix) and "." not in name[len(prefix) :]:
                yield name, submodule

    lora_params = OrderedDict()
    prefix_list = [
        "base_model.model.",
        "base_model.model.model.",
        "base_model.model.model.layers.",
        "base_model.model.model.language_model.layers.",
    ]
    for prefix in prefix_list:
        for name, submodule in __prefix_submodules(fsdp_module, prefix):
            if name.endswith(".model") or name.endswith(".layers"):
                continue
            sub_lora_params = get_peft_model_state_dict(fsdp_module, state_dict=submodule.state_dict())
            sub_lora_params = {
                f"{name}.{param_name}": (
                    param.full_tensor().detach().cpu() if hasattr(param, "full_tensor") else param.detach().cpu()
                )
                for param_name, param in sub_lora_params.items()
            }
            lora_params.update(sub_lora_params)
            device_module().empty_cache()
    return lora_params


def collect_lora_params(module) -> OrderedDict:
    """
    collect lora params or full params if base model is not ready in vllm
    requires `module` to be a `PeftModel` (or an FSDP2-wrapped one).
    """
    lora_params = get_peft_model_state_dict(module)
    lora_params = {
        name: param.full_tensor().detach().cpu() if hasattr(param, "full_tensor") else param.detach().cpu()
        for name, param in lora_params.items()
    }
    device_module().empty_cache()
    return lora_params
