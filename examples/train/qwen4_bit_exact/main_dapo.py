"""
``main.py`` with the DAPO trainer (soft overlong punishment) and its config fields.

uv run --project examples/train/qwen4_bit_exact -m examples.train.qwen4_bit_exact.main_dapo <overrides>
"""

from examples.train.algorithms.dapo.main_dapo import DAPOConfig, DAPOExp
from examples.train.algorithms.dapo.main_dapo_fully_async import FullyAsyncDAPOExp
from examples.train.qwen4_bit_exact.entrypoint import BitExactExpMixin, run_bit_exact


class BitExactDAPOExp(BitExactExpMixin, DAPOExp):
    pass


class FullyAsyncBitExactDAPOExp(BitExactExpMixin, FullyAsyncDAPOExp):
    pass


if __name__ == "__main__":
    run_bit_exact(BitExactDAPOExp, FullyAsyncBitExactDAPOExp, DAPOConfig)
