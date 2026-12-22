from enum import StrEnum
from typing import Callable, Dict


class FusedLmHeadBackend(StrEnum):
    TORCH = "torch"
    TRITON = "triton"
    TRITON_BLOCK_SPARSE = "triton_block_sparse"


FUSED_LM_HEAD_BACKENDS = tuple(backend.value for backend in FusedLmHeadBackend)

# Backends that code outside SkyRL's core registers, by name.
CUSTOM_FUSED_LM_HEAD_BACKENDS: Dict[str, Callable] = {}


def register_fused_lm_head_backend(name: str, logprob_fn: Callable) -> None:
    """Make ``logprob_fn`` available as ``trainer.fused_lm_head_logprob_backend=<name>``.

    Register in every process that uses the name: the driver, before it parses the config, and the Megatron workers.

    ``logprob_fn`` takes the keyword arguments ``hidden``, ``weight``, ``target``, ``vocab_start_index``,
    ``vocab_end_index``, ``chunk_size``, ``tp_group``, ``active_mask``, ``compute_entropy``,
    ``entropy_requires_grad``, ``softcap`` and ``temperature``. It returns the ``[B, S]`` logprobs, or
    ``(logprobs, entropy)`` with ``compute_entropy``. ``weight`` is not divided by ``temperature``.
    """
    if name in FUSED_LM_HEAD_BACKENDS:
        raise ValueError(f"{name!r} is a built-in fused LM-head backend.")
    CUSTOM_FUSED_LM_HEAD_BACKENDS[name] = logprob_fn
