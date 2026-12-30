"""
Main entrypoint for training on Harbor tasks.

``trainer.fully_async.enabled=true`` trains with ``FullyAsyncRayPPOTrainer`` instead of the synchronous trainer.

    uv run --isolated --extra fsdp --extra harbor -m skyrl.train.entrypoints.main_harbor ...

For run scripts, look at ``examples/train_integrations/harbor/``.
"""

import sys

try:
    import harbor  # noqa: F401
except ModuleNotFoundError as e:
    if (e.name or "").split(".")[0] not in ("harbor",):
        raise
    raise ModuleNotFoundError(
        "main_harbor needs the harbor extra: uv run --isolated --extra fsdp --extra harbor "
        "-m skyrl.train.entrypoints.main_harbor ..."
    ) from e

import ray

from skyrl.integration.harbor.config import HarborSkyRLConfig, load_harbor_trial_config
from skyrl.integration.harbor.dataset import HarborTaskDataset
from skyrl.integration.harbor.harbor_generator import HarborGenerator
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray


class HarborExp(BasePPOExp):
    def get_generator(self, cfg, tokenizer, inference_engine_client):
        """
        Initializes the HarborGenerator.
        """
        return HarborGenerator(
            generator_cfg=cfg.generator,
            harbor_cfg=cfg.harbor_trial_config,  # Pass harbor config to the generator
            inference_engine_client=inference_engine_client,
            tokenizer=tokenizer,
            max_seq_len=cfg.trainer.algorithm.max_seq_len,
        )

    def get_trainer(
        self,
        cfg,
        tracker,
        tokenizer,
        train_dataset,
        eval_dataset,
        inference_engine_client,
        generator,
        colocate_pg,
    ) -> RayPPOTrainer:
        """Initializes ``FullyAsyncRayPPOTrainer`` when ``trainer.fully_async.enabled`` is set, else
        ``RayPPOTrainer``."""
        trainer_cls = FullyAsyncRayPPOTrainer if cfg.trainer.fully_async.enabled else RayPPOTrainer
        return trainer_cls(
            cfg=cfg,
            tracker=tracker,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            inference_engine_client=inference_engine_client,
            generator=generator,
            colocate_pg=colocate_pg,
        )

    def get_train_dataset(self):
        """Initializes the training dataset.

        Returns:
            HarborTaskDataset: The training dataset.
        """
        prompts_dataset = HarborTaskDataset(
            data_files=self.cfg.data.train_data,
        )
        assert (
            len(prompts_dataset) >= self.cfg.trainer.train_batch_size
        ), f"dataset should be atleast as large as `train_batch_size` {self.cfg.trainer.train_batch_size}, got size {len(prompts_dataset)}"
        return prompts_dataset

    def get_eval_dataset(self):
        """Initializes the evaluation dataset.

        Returns:
            HarborTaskDataset: The evaluation dataset.
        """
        if self.cfg.trainer.eval_interval > 0 and self.cfg.data.val_data:
            prompts_dataset = HarborTaskDataset(
                data_files=self.cfg.data.val_data,
            )
            return prompts_dataset
        return None


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    # make sure that the training loop is not run on the head node.
    exp = HarborExp(cfg)
    exp.run()


def main() -> None:
    cfg = HarborSkyRLConfig.from_cli_overrides(sys.argv[1:])

    cfg.harbor_trial_config = load_harbor_trial_config(cfg.harbor_trial_config)

    validate_cfg(cfg)
    if cfg.trainer.algorithm.max_seq_len is None:
        raise ValueError(
            "trainer.algorithm.max_seq_len must be explicitly set for Harbor training; "
            "it is required to truncate responses to the maximum allowed length."
        )
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.options(resources=dict(cfg.controller_resources)).remote(cfg))


if __name__ == "__main__":
    main()
