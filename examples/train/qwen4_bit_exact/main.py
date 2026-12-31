"""
Qwen4 training with bit-equal rollout and trainer logprobs, sync or fully async.

uv run --project examples/train/qwen4_bit_exact -m examples.train.qwen4_bit_exact.main <overrides>
"""

import sys

import ray

import examples.train.qwen4_bit_exact.logprobs  # noqa: F401  (registers the backend before the config is parsed)
from examples.train.fully_async import main_fully_async
from examples.train.qwen4_bit_exact.config import apply_bit_exact_cfg
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints import main_base
from skyrl.train.utils import initialize_ray, validate_cfg


def run(sync_main, fully_async_main, config_cls=SkyRLTrainConfig) -> None:
    """Parse the command line, apply the bit-exact settings, and run the stock entrypoint of one of the two modules."""
    cfg = config_cls.from_cli_overrides(sys.argv[1:])
    apply_bit_exact_cfg(cfg)
    validate_cfg(cfg)
    initialize_ray(cfg)
    main = fully_async_main if cfg.trainer.fully_async.enabled else sync_main
    ray.get(main.skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    run(main_base, main_fully_async)
