"""Train on Harbor tasks, with skycap capturing each rollout's exact tokens.

The sibling ``main_harbor`` with two changes: a pool of skycap servers (Ray
actors, see ``skyrl/integration/harbor_skycap/servers.py``) starts in front of the inference router, and the
generator points each trial at its own trajectory on one of them. Agents that
run inside their sandbox (mini-swe-agent, ...) reach it through
``skycap.exposure``.

    uv run --isolated --extra fsdp --extra harbor --extra skycap \\
        -m skyrl.train.entrypoints.main_harbor_skycap \\
        trainer.policy.model.path=Qwen/Qwen3-8B generator.inference_engine.served_model_name=policy \\
        generator.step_wise_trajectories=true data.train_data="['/path/to/harbor/tasks']" \\
        trainer.eval_interval=-1 ...

``trainer.eval_interval=-1`` turns eval off; to run it, see the Eval section of
``examples/train_integrations/harbor_skycap/README.md``.

``trainer.fully_async.enabled=true`` trains with ``FullyAsyncRayPPOTrainer`` instead of the synchronous trainer:
generation runs on its own GPUs, one group per ``generate`` call, while earlier groups train (the README's "Fully-async
training").
"""

import asyncio
import os
import resource
import sys
from typing import Any, List, Optional

try:
    import harbor  # noqa: F401

    # A submodule: from the repo root, the skycap/ project directory imports as an empty ``skycap`` package.
    from skycap.paths import BUILTIN_RULES, load_rule
except ModuleNotFoundError as e:
    if (e.name or "").split(".")[0] not in ("harbor", "skycap"):
        raise
    raise ModuleNotFoundError(
        "main_harbor_skycap needs the harbor and skycap extras: uv run --isolated --extra fsdp --extra harbor "
        "--extra skycap -m skyrl.train.entrypoints.main_harbor_skycap ..."
    ) from e

import ray
from loguru import logger

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.integration.harbor.config import load_harbor_trial_config
from skyrl.integration.harbor_skycap.config import (
    HarborSkycapConfig,
    check_eval_sampling,
    check_exposure,
    require_api_key,
)
from skyrl.integration.harbor_skycap.harbor_generator import HarborSkycapGenerator
from skyrl.integration.harbor_skycap.record_index import RecordLog, SkycapRecordIndex
from skyrl.integration.harbor_skycap.servers import (
    ExternalCompletions,
    SkycapServers,
    start_servers,
)
from skyrl.train.entrypoints.main_harbor import HarborExp
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray


def start_skycap(cfg: Any, engine_url: str) -> SkycapServers:
    """skycap servers in token mode, in front of SkyRL's router."""
    ie = cfg.generator.inference_engine
    sampling = cfg.generator.sampling_params
    engine_init = dict(ie.engine_init_kwargs or {})
    train_paths = cfg.skycap.train_paths
    external = None
    if ie.external_generate_api == "completions":
        external = ExternalCompletions(
            api_key_env=ie.external_api_key_env,
            extra_body=dict(ie.external_extra_body or {}),
            lora_uri_field=ie.external_lora_uri_field if _lora_by_uri(cfg) else None,
        )
    # Here first, so a rule that won't import fails on the driver rather than in every server actor.
    load_rule(train_paths)
    settings = {
        "upstream_url": engine_url,
        "tokenizer": cfg.skycap.tokenizer or cfg.trainer.policy.model.path,
        "renderer_pool_size": cfg.skycap.renderer_pool_size,
        # Not the served name when LoRA adapters are synced: under that name the engine answers with the
        # base model, and no update would ever reach the rollouts. An external service gets the adapter by URI,
        # next to the base model's name.
        "model": ie.served_model_name if external else resolve_policy_model_name(cfg),
        "max_model_len": engine_init.get("max_model_len") or cfg.trainer.algorithm.max_seq_len,
        # The trainer computes logprobs with these, so every rollout is sampled with them,
        # whatever the harness asks for.
        "sampling_overrides": {
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "min_p": sampling.min_p,
        },
        "sampling_mask": ie.enable_return_sample_support_set,
        "use_raw_content": cfg.skycap.use_raw_content,
        # skycap renders every prompt, so template options (e.g. a reasoning effort) go to its renderer.
        "chat_template_kwargs": dict(cfg.generator.chat_template_kwargs or {}) or None,
        "require_api_key": require_api_key(cfg),
        # A custom rule is imported by each server, under the name the generator finishes with.
        "path_rules": {} if train_paths in BUILTIN_RULES else {train_paths: train_paths},
        "record_mirror": cfg.skycap.record_mirror,
        "record_mirror_config": dict(cfg.skycap.record_mirror_config or {}) or None,
        # skycap processes images itself and sends vLLM the result, so it needs the engine's image processor
        # settings (it checks them against the engine at start).
        "processor_kwargs": engine_init.get("mm_processor_kwargs") or None,
    }
    return start_servers(
        settings,
        num_servers=cfg.skycap.num_servers,
        num_cpus_per_server=cfg.skycap.num_cpus_per_server,
        placement_strategy=cfg.skycap.placement_strategy,
        resources_per_server=dict(cfg.controller_resources),
        record_dir=cfg.skycap.record_dir or os.path.join(cfg.trainer.export_path, "skycap"),
        ttl=cfg.skycap.ttl,
        exposure=check_exposure(cfg),
        exposure_kwargs=dict(cfg.skycap.exposure.kwargs),
        sample_support_logprobs=cfg.trainer.algorithm.enable_score_centering,
        external=external,
    )


def _lora_by_uri(cfg: Any) -> bool:
    """Whether each request names the LoRA adapter by URI (``trainer.policy.model.lora.sync_mode=uri``)."""
    lora = cfg.trainer.policy.model.lora
    return lora.rank > 0 and lora.sync_mode == "uri"


class HarborSkycapExp(HarborExp):
    skycap: Optional[SkycapServers] = None
    generator: Optional[HarborSkycapGenerator] = None
    records: Optional[RecordLog] = None

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        if self.skycap is None:
            self.skycap = start_skycap(cfg, inference_engine_client.get_endpoint_url())
        if self.records is None and cfg.skycap.wandb.enabled and cfg.trainer.logger == "wandb":
            self.records = RecordLog()
        self.generator = HarborSkycapGenerator(
            generator_cfg=cfg.generator,
            harbor_cfg=cfg.harbor_trial_config,
            capture_urls=self.skycap.urls,
            inference_engine_client=inference_engine_client,
            set_lora_uri=self.skycap.set_lora_uri if _lora_by_uri(cfg) else None,
            train_paths=cfg.skycap.train_paths,
            records=self.records,
            include_images=cfg.skycap.include_images,
        )
        return self.generator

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
        fully_async = cfg.trainer.fully_async.enabled
        if fully_async and cfg.trainer.placement.colocate_all:
            # The colocated variant, PartialRolloutRayPPOTrainer, keeps agents waiting through each training step,
            # past Harbor's agent timeouts; FullyAsyncRayPPOTrainer's own error points at an entrypoint without skycap.
            raise ValueError(
                "Fully-async harbor_skycap training runs the inference engines on GPUs of their own: set "
                "trainer.placement.colocate_all=false with trainer.fully_async.enabled=true."
            )
        if fully_async and cfg.skycap.include_images:
            # Each group is composed alone, and one whose trials all fail carries no images: mixed with groups that
            # do, the batch fails to concatenate or loses its images. (Routes are padded at concatenation.)
            raise ValueError(
                "Fully-async harbor_skycap training doesn't support skycap.include_images yet: set it to false, or "
                "trainer.fully_async.enabled=false."
            )
        trainer_cls = FullyAsyncRayPPOTrainer if fully_async else RayPPOTrainer
        trainer = trainer_cls(
            cfg=cfg,
            tracker=tracker,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            inference_engine_client=inference_engine_client,
            generator=generator,
            colocate_pg=colocate_pg,
        )
        if self.records is not None:
            trainer.add_callback(SkycapRecordIndex(self.records, cfg.skycap.wandb.phases, fully_async=fully_async))
        return trainer

    def run(self):
        try:
            super().run()
        finally:
            if self.skycap is not None:
                logger.info("stopping skycap, writing the trajectories still in memory")
                self.skycap.stop()
            if self.generator is not None:
                asyncio.run(self.generator.close())


def _raise_open_file_limit() -> None:
    """Raise this process's soft limit on open files to its hard limit. The trials run in this process, each with a
    connection to its sandbox and one per LLM call in flight, so a few hundred concurrent trials exceed the usual
    soft limit of 1024."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = hard if hard != resource.RLIM_INFINITY else 1 << 20
    if soft >= target:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        logger.info(f"raised the open-file limit from {soft} to {target}")
    except (ValueError, OSError) as exc:
        logger.warning(f"could not raise the open-file limit from {soft}: {exc}")


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    _raise_open_file_limit()
    HarborSkycapExp(cfg).run()


def load_config(overrides: List[str]) -> HarborSkycapConfig:
    """The config of the command-line ``overrides``, on top of the Harbor trial defaults."""
    cfg = HarborSkycapConfig.from_cli_overrides(overrides)
    cfg.harbor_trial_config = load_harbor_trial_config(cfg.harbor_trial_config)
    return cfg


def run(cfg: HarborSkycapConfig) -> None:
    """Check ``cfg`` and train with it."""
    validate_cfg(cfg)
    check_exposure(cfg)
    check_eval_sampling(cfg)
    if cfg.trainer.algorithm.max_seq_len is None:
        raise ValueError("trainer.algorithm.max_seq_len must be set for Harbor training")
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.options(resources=dict(cfg.controller_resources)).remote(cfg))


def main() -> None:
    run(load_config(sys.argv[1:]))


if __name__ == "__main__":
    main()
