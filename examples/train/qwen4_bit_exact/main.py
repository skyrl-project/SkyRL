"""
Qwen4 training with bit-equal rollout and trainer logprobs, sync or fully async.

uv run --project examples/train/qwen4_bit_exact -m examples.train.qwen4_bit_exact.main <overrides>
"""

from examples.train.fully_async.main_fully_async import FullyAsyncPPOExp
from examples.train.qwen4_bit_exact.entrypoint import BitExactExpMixin, run_bit_exact
from skyrl.train.entrypoints.main_base import BasePPOExp


class BitExactExp(BitExactExpMixin, BasePPOExp):
    pass


class FullyAsyncBitExactExp(BitExactExpMixin, FullyAsyncPPOExp):
    pass


if __name__ == "__main__":
    run_bit_exact(BitExactExp, FullyAsyncBitExactExp)
