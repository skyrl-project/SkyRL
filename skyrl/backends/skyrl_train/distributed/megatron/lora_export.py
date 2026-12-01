"""Adapter-state transforms for the on-policy LoRA weight sync to vLLM.

Kept free of megatron imports so the transforms are unit-testable on CPU.
"""

from typing import Dict, Optional, Tuple

import torch

LORA_A_SUFFIX = ".lora_A.weight"
LORA_B_SUFFIX = ".lora_B.weight"


def normalized_moe_expert_lora_rank(lora_rank: int, moe_router_topk: int, expert_tensor_parallel_size: int = 1) -> int:
    """Return the expert LoRA rank Megatron-Bridge trains with ``normalize_moe_lora``.

    ``lora_rank // moe_router_topk``, rounded up to a multiple of the expert tensor parallel size.
    """
    etp = expert_tensor_parallel_size
    return -(-(lora_rank // moe_router_topk) // etp) * etp


def lora_rank_from_tensors(lora_a: Optional[torch.Tensor], lora_b: torch.Tensor) -> int:
    """Return the LoRA rank encoded in a ``lora_B`` (and, if given, ``lora_A``) tensor.

    Layouts *before* any vLLM flattening: ``lora_B`` is ``(out, rank)`` for a
    plain linear or ``(E, out, rank)`` for fused grouped experts; ``lora_A`` is
    ``(rank, in)`` / ``(E, rank, in)``.
    """
    if lora_b.ndim not in (2, 3):
        raise ValueError(f"lora_B must be 2D (out, rank) or 3D (E, out, rank); got shape {tuple(lora_b.shape)}")
    rank = int(lora_b.shape[-1])
    if lora_a is not None:
        if lora_a.ndim not in (2, 3):
            raise ValueError(f"lora_A must be 2D (rank, in) or 3D (E, rank, in); got shape {tuple(lora_a.shape)}")
        rank_a = int(lora_a.shape[-2])
        if rank_a != rank:
            raise ValueError(f"lora_A rank {rank_a} (shape {tuple(lora_a.shape)}) != lora_B rank {rank}")
    return rank


def fold_lora_rank_scale_for_vllm(
    adapter_state: Dict[str, torch.Tensor], *, config_rank: int
) -> Tuple[Dict[str, torch.Tensor], Dict[int, int]]:
    """Fold per-module LoRA rank differences into ``lora_B`` so vLLM's uniform
    scaling reproduces the trainer's per-module scaling.

    megatron-bridge scales every adapter's output by ``alpha / dim`` where ``dim``
    is that module's *effective* rank. With ``normalize_moe_lora`` the grouped
    expert adapters run at ``rank // moe_router_topk`` while dense adapters keep
    the full rank, so the trainer applies e.g. ``32 / 4 = 8`` to the experts and
    ``32 / 32 = 1`` to everything else.

    vLLM's PEFT loader (``PEFTHelper``) has no ``rank_pattern`` support: it derives
    a single ``lora_alpha / r`` from ``adapter_config.json`` and applies it to every
    module (``LoRALayerWeights.from_config`` -> ``optimize()`` folds it into
    ``lora_b``). Exporting raw tensors under ``r = config_rank`` therefore
    under-scales each reduced-rank adapter by ``config_rank / rank`` -- the sampled
    policy sees 1/8 of the trainer's expert update at rank 32 / top-8. Multiplying
    those ``lora_B`` tensors by the ratio makes::

        (alpha / config_rank) * (ratio * B) @ A == (alpha / rank) * B @ A

    i.e. the sampler applies exactly what the trainer trained.

    Ranks are read from the tensors themselves (see :func:`lora_rank_from_tensors`),
    so this handles both the per-expert 2D layout (``experts.<i>.<proj>``) and the
    fused 3D layout (``experts.gate_up_proj`` / ``experts.down_proj``); call it
    *before* :func:`_convert_moe_experts_lora_to_vllm` flattens the 3D tensors.
    Tensors already at ``config_rank`` pass through untouched. The scale is applied
    in float32 and cast back to the tensor's dtype (exact in bf16 for power-of-two
    ratios such as 8).

    Returns the transformed state (same keys, same order) and a ``{rank: count}``
    summary of the ``lora_B`` tensors that were rescaled.
    """
    if config_rank <= 0:
        raise ValueError(f"config_rank must be positive, got {config_rank}")

    folded: Dict[str, torch.Tensor] = {}
    rescaled: Dict[int, int] = {}
    for key, tensor in adapter_state.items():
        if key.endswith(LORA_B_SUFFIX):
            lora_a = adapter_state.get(key[: -len(LORA_B_SUFFIX)] + LORA_A_SUFFIX)
            rank = lora_rank_from_tensors(lora_a, tensor)
            if rank != config_rank:
                ratio = config_rank / rank
                tensor = (tensor.to(torch.float32) * ratio).to(tensor.dtype)
                rescaled[rank] = rescaled.get(rank, 0) + 1
        folded[key] = tensor
    return folded, rescaled


def fold_lora_alpha_for_vllm(
    adapter_state: Dict[str, torch.Tensor], *, config_rank: int, alpha: float
) -> Dict[str, torch.Tensor]:
    """Fold the adapter-wide ``alpha / config_rank`` into every ``lora_B``.

    Together with :func:`fold_lora_rank_scale_for_vllm` this leaves each module's
    ``lora_B`` carrying the trainer's full ``alpha / effective_rank``, so the
    adapter must be published with ``lora_alpha == r`` (see
    :func:`mark_alpha_folded`) and vLLM's own scale is exactly 1.

    That matters because vLLM applies its scale by multiplying ``lora_b`` *in
    place* (``LoRALayerWeights.optimize``) on every load, including the reload
    of an LRU-evicted adapter. The in-memory sync hands vLLM the staged tensors
    by reference, so a non-unit scale would compound on each reload. With the
    scale folded here, ``optimize`` returns early and the stage is never written.

    The multiply runs in float32 and casts back (exact in bf16 for power-of-two
    ratios such as alpha 64 / r 32). A no-op when ``alpha == config_rank``.
    """
    if config_rank <= 0:
        raise ValueError(f"config_rank must be positive, got {config_rank}")
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    scale = alpha / config_rank
    if scale == 1:
        return dict(adapter_state)
    folded: Dict[str, torch.Tensor] = {}
    for key, tensor in adapter_state.items():
        if key.endswith(LORA_B_SUFFIX):
            tensor = (tensor.to(torch.float32) * scale).to(tensor.dtype)
        folded[key] = tensor
    return folded


def mark_alpha_folded(adapter_config: Dict[str, object]) -> Dict[str, object]:
    """Return ``adapter_config`` with ``lora_alpha`` set to ``r``.

    Pairs with :func:`fold_lora_alpha_for_vllm`: the scale already lives in
    ``lora_B``, so any consumer computing ``lora_alpha / r`` must get 1.
    """
    if adapter_config.get("alpha_pattern"):
        raise ValueError("alpha_pattern is not supported: the alpha fold assumes one adapter-wide alpha")
    marked = dict(adapter_config)
    marked["lora_alpha"] = marked["r"]
    return marked


_SHARED_OUTER_EXPERT_RE = __import__("re").compile(
    r"^(?P<prefix>.*\.experts)\.(?P<proj>w1|w2|w3|up_proj|down_proj|gate_proj|gate_up_proj|linear_fc1|linear_fc2)"
    r"\.(?P<ab>lora_[AB])\.weight$"
)


def pack_shared_outer_moe_lora_3d(
    adapter_state: Dict[str, torch.Tensor],
    *,
    is_non_gated_moe: bool = True,
    num_moe_experts: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Pack shared-outer 3D MoE LoRA tensors onto vLLM's zero-replication wire layout.

    Matches vLLM ``is_3d_lora_weight=True`` + ``enable_moe_shared_loras=True``
    (``PackedLoRALayerWeights.pack_moe_stacked``):

    - Non-gated 2-projection MoE (``is_non_gated_moe=True``):
      * ``...experts.w1.lora_A.weight``: ``[1, r, K]`` (shared across experts, ZERO replication)
      * ``...experts.w1.lora_B.weight``: ``[E, N, r]`` (per-expert inner factor)
      * ``...experts.w2.lora_A.weight``: ``[E, r, N]`` (per-expert inner factor)
      * ``...experts.w2.lora_B.weight``: ``[1, K, r]`` (shared across experts, ZERO replication)
    - Gated 3-projection MoE (``is_non_gated_moe=False``):
      * ``experts.w1.{lora_A,lora_B}.weight`` (gate),
      * ``experts.w3.{lora_A,lora_B}.weight`` (up),
      * ``experts.w2.{lora_A,lora_B}.weight`` (down).

    Shared-outer tensors with ``dim0 == 1`` are NEVER expanded to ``E``, and 3D
    tensors are NEVER flattened to 2D. Non-expert tensors pass through unchanged.
    """
    packed: Dict[str, torch.Tensor] = {}
    stats = {
        "shared_outer_tensors": 0,
        "per_expert_3d_tensors": 0,
        "non_expert_tensors": 0,
        "saved_replication_bytes": 0,
    }

    for key, tensor in adapter_state.items():
        match = _SHARED_OUTER_EXPERT_RE.match(key)
        if match is None or tensor.ndim != 3:
            packed[key] = tensor
            stats["non_expert_tensors"] += 1
            continue

        prefix = match.group("prefix")
        proj = match.group("proj")
        ab = match.group("ab")

        if is_non_gated_moe:
            if proj in ("w1", "up_proj", "gate_up_proj", "linear_fc1"):
                wire_proj = "w1"
            elif proj in ("w2", "down_proj", "linear_fc2"):
                wire_proj = "w2"
            else:
                raise ValueError(
                    f"Unsupported non-gated MoE LoRA projection {proj!r} in key {key!r}"
                )
            wire_key = f"{prefix}.{wire_proj}.{ab}.weight"
            if wire_proj == "w1" and ab == "lora_A" and tensor.shape[0] == 1:
                stats["shared_outer_tensors"] += 1
                if num_moe_experts and num_moe_experts > 1:
                    stats["saved_replication_bytes"] += (
                        (num_moe_experts - 1) * tensor.numel() * tensor.element_size()
                    )
            elif wire_proj == "w2" and ab == "lora_B" and tensor.shape[0] == 1:
                stats["shared_outer_tensors"] += 1
                if num_moe_experts and num_moe_experts > 1:
                    stats["saved_replication_bytes"] += (
                        (num_moe_experts - 1) * tensor.numel() * tensor.element_size()
                    )
            else:
                if num_moe_experts is not None and tensor.shape[0] != num_moe_experts:
                    raise ValueError(
                        f"3D expert tensor {key!r} has expert dim {tensor.shape[0]}, "
                        f"expected {num_moe_experts}"
                    )
                stats["per_expert_3d_tensors"] += 1
            packed[wire_key] = tensor.contiguous()
        else:
            if proj in ("gate_up_proj", "linear_fc1"):
                if ab == "lora_A":
                    packed[f"{prefix}.w1.lora_A.weight"] = tensor.contiguous()
                    packed[f"{prefix}.w3.lora_A.weight"] = tensor.contiguous()
                    if tensor.shape[0] == 1:
                        stats["shared_outer_tensors"] += 2
                    else:
                        stats["per_expert_3d_tensors"] += 2
                else:
                    if tensor.shape[1] % 2 != 0:
                        raise ValueError(
                            f"Cannot split fused gated lora_B {key!r} with odd out_features={tensor.shape[1]}"
                        )
                    half = tensor.shape[1] // 2
                    packed[f"{prefix}.w1.lora_B.weight"] = tensor[:, :half, :].contiguous()
                    packed[f"{prefix}.w3.lora_B.weight"] = tensor[:, half:, :].contiguous()
                    stats["per_expert_3d_tensors"] += 2
                continue
            proj_map = {
                "w1": "w1",
                "gate_proj": "w1",
                "w2": "w2",
                "down_proj": "w2",
                "linear_fc2": "w2",
                "w3": "w3",
                "up_proj": "w3",
            }
            wire_proj = proj_map[proj]
            wire_key = f"{prefix}.{wire_proj}.{ab}.weight"
            if tensor.shape[0] == 1:
                stats["shared_outer_tensors"] += 1
            else:
                stats["per_expert_3d_tensors"] += 1
            packed[wire_key] = tensor.contiguous()

    return packed, stats


def verify_shared_outer_3d_wire_shapes(
    adapter_state: Dict[str, torch.Tensor],
    *,
    num_experts: int,
    rank: int,
    is_non_gated_moe: bool = True,
) -> int:
    """Validate zero-replication 3D shared-outer MoE tensor shapes in ``adapter_state``.

    Returns the number of validated 3D expert tensors; raises ``ValueError`` on any mismatch.
    """
    validated = 0
    for key, tensor in adapter_state.items():
        if ".experts.w1." not in key and ".experts.w2." not in key and ".experts.w3." not in key:
            continue
        if is_non_gated_moe and ".experts.w3." in key:
            raise ValueError(f"Unexpected gated w3 tensor in non-gated MoE state: {key!r}")
        if tensor.ndim != 3:
            raise ValueError(f"Expected 3D MoE LoRA tensor for {key!r}, got shape {tuple(tensor.shape)}")
        if key.endswith(".w1.lora_A.weight") or key.endswith(".w3.lora_A.weight"):
            if tensor.shape[0] != 1 or tensor.shape[1] != rank:
                raise ValueError(
                    f"Expected [1, {rank}, K] for shared-outer {key!r}, got {tuple(tensor.shape)}"
                )
        elif key.endswith(".w1.lora_B.weight") or key.endswith(".w3.lora_B.weight"):
            if tensor.shape[0] != num_experts or tensor.shape[2] != rank:
                raise ValueError(
                    f"Expected [{num_experts}, N, {rank}] for {key!r}, got {tuple(tensor.shape)}"
                )
        elif key.endswith(".w2.lora_A.weight"):
            if tensor.shape[0] != num_experts or tensor.shape[1] != rank:
                raise ValueError(
                    f"Expected [{num_experts}, {rank}, N] for {key!r}, got {tuple(tensor.shape)}"
                )
        elif key.endswith(".w2.lora_B.weight"):
            if tensor.shape[0] != 1 or tensor.shape[2] != rank:
                raise ValueError(
                    f"Expected [1, K, {rank}] for shared-outer {key!r}, got {tuple(tensor.shape)}"
                )
        validated += 1
    return validated
