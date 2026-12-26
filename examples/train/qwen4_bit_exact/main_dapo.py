"""
``main.py`` with the DAPO trainer (soft overlong punishment) and its config fields.

uv run --project examples/train/qwen4_bit_exact -m examples.train.qwen4_bit_exact.main_dapo <overrides>
"""

from examples.train.algorithms.dapo import main_dapo, main_dapo_fully_async
from examples.train.qwen4_bit_exact.main import run

if __name__ == "__main__":
    run(main_dapo, main_dapo_fully_async, main_dapo.DAPOConfig)
