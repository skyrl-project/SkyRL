"""Ergo Megatron-Bridge model & PEFT wiring for SkyRL.

Provides:
- Model architecture detection for ``ErgoForCausalLM`` / ``model_type == "ergo"``.
- Registration hook importing ``megatron.bridge.models.ergo`` (``ErgoBridge``).
- Exact Ergo Megatron ``TransformerConfig`` defaults:
  * ``ergo_static_mxfp8_expert_dq`` (load-time static SM100 MXFP8 DQ on frozen routed experts),
  * ``ergo_emulate_mxfp8_expert_act`` (configurable single-switch activation emulation),
  * ``ergo_emulate_fp8_global_kv`` (configurable single-switch FP8 global KV emulation),
  * non-gated squared-ReLU FFN (``gated_linear_unit=False``),
  * disabled incompatible overlap flags.
- Exact Ergo PEFT LoRA target module resolution (``experts_shared_outer_loras=True``,
  zero-replication 3D shared-outer non-gated MoE wire layout).
- Optional deterministic synthetic intra-group rank rewards for 5-layer structural
  slice path-coverage validation (``SKYRL_SYNTHETIC_INTRA_GROUP_RANK_REWARD=1``).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Sequence, Tuple

logger = logging.getLogger(__name__)

ERGO_MODEL_TYPE = "ergo"
ERGO_ARCHITECTURE = "ErgoForCausalLM"

# All-linear LoRA targets covering all 5 Ergo target families:
#   1) attention_wqkv (linear_qkv)
#   2) attention_wo (linear_proj)
#   3) layer0_dense_mlp (linear_fc1, linear_fc2)
#   4) moe_shared_expert (shared_experts.linear_fc1, shared_experts.linear_fc2)
#   5) moe_routed_experts_256 (experts.linear_fc1, experts.linear_fc2, shared-outer)
# output_layer (lm_head) is intentionally frozen unless explicitly requested.
ERGO_ALL_LINEAR_LORA_TARGETS: List[str] = [
    "linear_qkv",
    "linear_proj",
    "linear_fc1",
    "linear_fc2",
]


def is_ergo_model(config: Any) -> bool:
    """Return True if ``config`` describes an Ergo model (HF or Megatron config)."""
    if config is None:
        return False
    if bool(getattr(config, "ergo_architecture", False)):
        return True
    model_type = getattr(config, "model_type", None)
    if isinstance(model_type, str) and model_type.lower() == ERGO_MODEL_TYPE:
        return True
    archs = getattr(config, "architectures", None) or []
    if any(str(a) == ERGO_ARCHITECTURE for a in archs):
        return True
    return False


def ensure_ergo_bridge_registered() -> bool:
    """Import ``megatron.bridge.models.ergo`` so ``ErgoBridge`` & ``ErgoHFConfig`` register.

    Returns True if the Ergo bridge module was imported, False if ``megatron.bridge``
    or its Ergo submodule is unavailable (e.g. CPU-only unit-test environments).
    """
    try:
        import megatron.bridge.models.ergo  # noqa: F401

        return True
    except ImportError:
        return False


def configure_ergo_transformer_kwargs(
    transformer_config_kwargs: Mapping[str, Any],
    *,
    ergo_static_mxfp8_expert_dq: bool = True,
    ergo_emulate_mxfp8_expert_act: bool = False,
    ergo_emulate_fp8_global_kv: bool = False,
) -> Dict[str, Any]:
    """Return a copy of ``transformer_config_kwargs`` with Ergo invariants applied.

    Explicit caller values in ``transformer_config_kwargs`` take precedence for the
    three precision switches so single-switch A/B experiments can override them cleanly.
    """
    out = dict(transformer_config_kwargs)
    out.setdefault("ergo_static_mxfp8_expert_dq", bool(ergo_static_mxfp8_expert_dq))
    out.setdefault("ergo_emulate_mxfp8_expert_act", bool(ergo_emulate_mxfp8_expert_act))
    out.setdefault("ergo_emulate_fp8_global_kv", bool(ergo_emulate_fp8_global_kv))

    # Architectural invariants required by ErgoTransformerConfig.validate_ergo_config.
    out["gated_linear_unit"] = False
    out["overlap_moe_expert_parallel_comm"] = False
    out["moe_shared_expert_overlap"] = False
    out["inference_fuse_tp_communication"] = False
    out.setdefault("moe_grouped_gemm", True)
    return out


def resolve_ergo_lora_settings(
    *,
    target_modules: Any,
    experts_shared_outer_loras: bool = True,
    is_3d_lora_weight: bool = True,
) -> Dict[str, Any]:
    """Resolve Ergo Megatron LoRA target modules and shared-outer 3D wire flags.

    Ergo mandates ``experts_shared_outer_loras=True`` and ``is_3d_lora_weight=True``
    to preserve the zero-replication 3D shared-outer non-gated MoE LoRA wire contract.
    """
    if isinstance(target_modules, str) and target_modules.lower() == "all-linear":
        resolved_targets: Any = list(ERGO_ALL_LINEAR_LORA_TARGETS)
    else:
        resolved_targets = target_modules

    if not experts_shared_outer_loras:
        logger.warning("Forcing experts_shared_outer_loras=True for Ergo shared-outer MoE LoRA contract.")
    if not is_3d_lora_weight:
        logger.warning("Forcing is_3d_lora_weight=True for Ergo zero-replication 3D MoE LoRA contract.")

    return {
        "target_modules": resolved_targets,
        "experts_shared_outer_loras": True,
        "is_3d_lora_weight": True,
        "is_non_gated_moe": True,
    }


def apply_synthetic_intra_group_rank_rewards(
    rewards: Sequence[float],
    uids: Sequence[Any],
    response_ids: Sequence[Sequence[int]],
) -> Tuple[List[float], Dict[str, float]]:
    """Assign deterministic evenly spaced intra-group rank rewards in ``[0.0, 1.0]``.

    Used exclusively when ``SKYRL_SYNTHETIC_INTRA_GROUP_RANK_REWARD=1`` (e.g. the 5-layer
    structural slice) so truncated slices that cannot solve math problems still
    produce non-zero intra-group GRPO advantages, non-zero LoRA gradients, and genuine
    weight-sync checksum deltas. Tagged ``path_coverage_only`` in returned metrics.
    """
    n = len(rewards)
    if len(uids) != n or len(response_ids) != n:
        raise ValueError(
            f"Length mismatch for synthetic rank rewards: rewards={n}, uids={len(uids)}, responses={len(response_ids)}"
        )

    groups: Dict[Any, List[int]] = {}
    for idx, uid in enumerate(uids):
        groups.setdefault(uid, []).append(idx)

    synthetic = [0.0] * n
    nonzero_groups = 0
    for indices in groups.values():
        g = len(indices)
        if g <= 1:
            synthetic[indices[0]] = 0.0
            continue
        nonzero_groups += 1
        # Deterministic ordering by (response length, original index) guarantees
        # strictly distinct ranks across all G responses even on identical lengths.
        ordered = sorted(indices, key=lambda idx: (len(response_ids[idx]), idx))
        denom = float(g - 1)
        for rank, idx in enumerate(ordered):
            synthetic[idx] = float(rank) / denom

    metrics = {
        "reward/synthetic_intra_group_rank_mode": 1.0,
        "reward/path_coverage_only": 1.0,
        "reward/synthetic_nonzero_groups": float(nonzero_groups),
    }
    return synthetic, metrics
