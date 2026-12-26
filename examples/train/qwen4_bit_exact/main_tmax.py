"""
The Tmax recipe (multi-turn terminal tasks, ``examples/train_integrations/harbor_skycap/tmax``) with the bit-exact trainer.

``run_tmax.sh`` in this folder starts it, with local engines or with an external inference service.
"""

import sys

import examples.train.qwen4_bit_exact.logprobs  # noqa: F401  (registers the backend before the config is parsed)
from examples.train.qwen4_bit_exact.config import apply_bit_exact_cfg
from examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap import (
    load_config,
    run,
)
from examples.train_integrations.harbor_skycap.tmax.main_tmax import register_loss


def main() -> None:
    register_loss()
    cfg = load_config(sys.argv[1:])
    apply_bit_exact_cfg(cfg)
    run(cfg)


if __name__ == "__main__":
    main()
