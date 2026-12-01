"""Weight synchronization for distributed RL training.

SkyRL drives weight sync through vLLM's trainer-send abstraction: each training
worker builds a ``WeightSource`` over its live model (``sources.py``) and hands
it to a ``TrainerWeightTransferEngine`` (``weight_senders.py``) whose
``send_weights()`` owns the whole round trip. Four backends:

===============  ==========================================================
``nccl``         broadcast from trainer rank 0; non-colocated
``ipc``          CUDA IPC handles; colocated (``placement.colocate_all``)
``delta``        compressed checkpoint deltas via disk / ``gs://`` / ``s3://``
``sharded_rdt``  the inference workers pull slices over NIXL
===============  ==========================================================

This package imports no vLLM at module scope: half the CPU suite runs without the
(Linux-only, optional) wheel. The vLLM-facing modules -- ``sources``,
``weight_senders``, ``delta.trainer``, ``delta.engine`` -- are imported at their
call sites instead.
"""

from .base import LoraLoadRequest

#: Logical backend name -> the name its *receive*-side engine is registered
#: under in vLLM's ``WeightTransferEngineFactory``.
#:
#: NCCL and IPC take new names on both sides because SkyRL subclasses vLLM's
#: engines and ``register_engine`` refuses an already-registered name. The
#: trainer factory is separate, but its subclasses use the same SkyRL keys.
_VLLM_RECEIVE_BACKENDS = {
    "nccl": "skyrl_nccl",
    "ipc": "skyrl_ipc",
    "delta": "delta",
    "sharded_rdt": "sharded_rdt",
}


def _is_colocated_cuda_ipc_disabled(
    lora_sync_mode: str | None = None,
    allow_colocated_ipc: bool | None = None,
) -> bool:
    import os

    if allow_colocated_ipc is False:
        return True
    if lora_sync_mode == "http_weight_transfer":
        return True
    env_flag = os.environ.get("SKYRL_DISABLE_COLOCATED_CUDA_IPC", "").strip().lower()
    return env_flag in ("1", "true", "yes")


def get_transfer_strategy(
    weight_sync_backend: str,
    colocate_all: bool,
    *,
    lora_sync_mode: str | None = None,
    allow_colocated_ipc: bool | None = None,
) -> str:
    """Resolve the logical weight-sync backend from config + placement.

    A configured ``nccl`` means CUDA IPC when training and inference share GPUs
    within the same runtime, EXCEPT under ``lora_sync_mode='http_weight_transfer'``
    or ``SKYRL_DISABLE_COLOCATED_CUDA_IPC=1`` (cross-container colocated deployments
    where pickled CUDA IPC handles are not portable across Python/container runtimes),
    in which case ``nccl`` (NCCLWeightTransferEngine) is selected and ``ipc`` is rejected.
    """
    forbid_ipc = _is_colocated_cuda_ipc_disabled(
        lora_sync_mode=lora_sync_mode,
        allow_colocated_ipc=allow_colocated_ipc,
    )
    if weight_sync_backend == "ipc":
        if forbid_ipc:
            raise ValueError(
                "Cross-container CUDA IPC weight transfer ('ipc') is disabled when "
                "lora.sync_mode='http_weight_transfer' or SKYRL_DISABLE_COLOCATED_CUDA_IPC=1; "
                "use weight_sync_backend='nccl' so NCCLWeightTransferEngine is selected."
            )
        return "ipc"
    if weight_sync_backend in ("sharded_rdt", "rdt"):
        return "sharded_rdt"
    if weight_sync_backend == "delta":
        return "delta"
    if weight_sync_backend == "nccl" and colocate_all:
        if forbid_ipc:
            return "nccl"
        return "ipc"
    return "nccl"


def get_vllm_receive_backend(
    weight_sync_backend: str,
    colocate_all: bool,
    *,
    lora_sync_mode: str | None = None,
    allow_colocated_ipc: bool | None = None,
) -> str:
    """The ``WeightTransferConfig.backend`` the inference servers must be built with."""
    return _VLLM_RECEIVE_BACKENDS[
        get_transfer_strategy(
            weight_sync_backend,
            colocate_all,
            lora_sync_mode=lora_sync_mode,
            allow_colocated_ipc=allow_colocated_ipc,
        )
    ]


__all__ = [
    "LoraLoadRequest",
    "get_transfer_strategy",
    "get_vllm_receive_backend",
]
