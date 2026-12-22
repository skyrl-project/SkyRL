"""Policy worker of the bit-exact trainer.

Importing this module in the worker process registers the bit-exact bridges (``model.py``) and the LM-head logprob
backend (``logprobs.py``). The stock Megatron workers do not import it.
"""

import ray

import examples.train.qwen4_bit_exact.logprobs  # noqa: F401
from examples.train.qwen4_bit_exact.model import Qwen4BitExactModelProvider
from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import (
    MegatronPolicyWorkerBase,
)


class BitExactPolicyWorkerBase(MegatronPolicyWorkerBase):
    def init_configs(self, *args, **kwargs):
        super().init_configs(*args, **kwargs)
        if not isinstance(self.provider, Qwen4BitExactModelProvider):
            raise ValueError(
                f"The bit-exact trainer supports only Qwen4 models, got the provider {type(self.provider).__name__}."
            )


BitExactPolicyWorker = ray.remote(num_gpus=1)(BitExactPolicyWorkerBase)
