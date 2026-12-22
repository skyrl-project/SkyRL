"""Runs any SkyRL experiment class with the bit-exact policy worker."""

import sys
from typing import Type

import ray

import examples.train.qwen4_bit_exact.logprobs  # noqa: F401  (registers the backend before the config is parsed)
from examples.train.qwen4_bit_exact.config import apply_bit_exact_cfg
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.utils import initialize_ray, validate_cfg


class BitExactExpMixin:
    """Put it before a ``BasePPOExp`` class: ``class MyBitExactExp(BitExactExpMixin, MyExp)``."""

    def get_worker_classes(self):
        from examples.train.qwen4_bit_exact.worker import BitExactPolicyWorker

        _, critic_worker, ref_worker = super().get_worker_classes()
        return BitExactPolicyWorker, critic_worker, ref_worker


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: SkyRLTrainConfig, exp_cls: Type[BasePPOExp]):
    # make sure that the training loop is not run on the head node.
    exp_cls(cfg).run()


def run_bit_exact(sync_exp: Type[BasePPOExp], fully_async_exp: Type[BasePPOExp], config_cls=SkyRLTrainConfig) -> None:
    """Parse the command line and train with ``fully_async_exp`` if ``trainer.fully_async.enabled``, else ``sync_exp``."""
    cfg = config_cls.from_cli_overrides(sys.argv[1:])
    apply_bit_exact_cfg(cfg)
    validate_cfg(cfg)
    initialize_ray(cfg)
    exp_cls = fully_async_exp if cfg.trainer.fully_async.enabled else sync_exp
    ray.get(skyrl_entrypoint.remote(cfg, exp_cls))
