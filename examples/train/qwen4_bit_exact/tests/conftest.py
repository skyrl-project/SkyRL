"""Puts the repository root on ``sys.path``, so that ``examples.train.qwen4_bit_exact`` imports."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
