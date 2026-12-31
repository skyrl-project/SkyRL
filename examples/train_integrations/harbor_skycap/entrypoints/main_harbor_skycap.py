"""Train on Harbor tasks, with skycap capturing each rollout's exact tokens.

The sibling ``main_harbor`` with two changes: a pool of skycap servers (Ray
actors, see ``skyrl/integration/harbor_skycap/servers.py``) starts in front of the inference router, and the
generator points each trial at its own trajectory on one of them. Agents that
run inside their sandbox (mini-swe-agent, ...) reach it through
``skycap.exposure``.

    uv run --isolated --extra fsdp --extra harbor --extra skycap \\
        -m examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap \\
        trainer.policy.model.path=Qwen/Qwen3-8B generator.inference_engine.served_model_name=policy \\
        generator.step_wise_trajectories=true data.train_data="['/path/to/harbor/tasks']" \\
        trainer.eval_interval=-1 ...

``trainer.eval_interval=-1`` turns eval off; to run it, see the README's Eval section.

``trainer.fully_async.enabled=true`` trains with ``FullyAsyncRayPPOTrainer`` instead of the synchronous trainer:
generation runs on its own GPUs, one group per ``generate`` call, while earlier groups train (README, "Fully-async
training").
"""

import asyncio
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import ray
from loguru import logger
from skycap.exposure import load_exposure
from skycap.paths import BUILTIN_RULES, load_rule

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray

from ...harbor.entrypoints.main_harbor import (
    HarborExp,
    HarborGeneratorConfig,
    HarborSkyRLConfig,
    load_harbor_trial_config,
)
from skyrl.integration.harbor_skycap.harbor_generator import HarborSkycapGenerator
from skyrl.integration.harbor_skycap.record_index import RecordLog, SkycapRecordIndex
from skyrl.integration.harbor_skycap.servers import SkycapServers, exposure_for, start_servers


@dataclass
class ExposureConfig:
    type: str = "none"
    """How agents that run inside a remote sandbox (Harbor's installed agents: mini-swe-agent, Claude Code, ...)
    reach skycap; Terminus-2 calls from this cluster and never needs it. ``none`` (default); ``cloudflare``, a
    Cloudflare quick tunnel per server (development: at most 200 calls in flight per tunnel, ~125 s to a
    response's first byte); ``external_host``, server ``i`` listens on ``kwargs.port + i`` (default 11500) on its
    node and is reached at ``kwargs.host``: a relay that forwards each port to its server's node (frp), or the
    node's own address with every server on that node (``skycap.placement_strategy=STRICT_PACK``); or an
    ``Exposure`` subclass, ``"pkg.module:Class"``.
    Only the harness routes are exposed; see skycap's README."""
    kwargs: Dict[str, Any] = field(default_factory=dict)
    """The exposure's constructor arguments: ``host`` and ``port`` for ``external_host``, ``timeout`` and
    ``attempts`` for ``cloudflare``, or a custom class's own."""


@dataclass
class SkycapWandbConfig:
    enabled: bool = True
    """Index each step's skycap records in W&B when ``trainer.logger`` is wandb.

    One version per step of the artifact ``skycap-records-<phase>-<run id>``, aliased ``<phase>-step-N`` and
    ``latest``, holding a ``step.json`` (every attempt, trained or superseded, and where its record is) and,
    for records in ``record_mirror``, a reference to each record file. No record bytes are uploaded.
    Under the fully-async trainer a step's version lists the groups that step trained or dropped, whichever
    step generated them. Logging runs off the step and fails open."""
    phases: List[str] = field(default_factory=lambda: ["train"])
    """The training phases to index: ``train``, ``eval``. Each gets its own artifact."""


@dataclass
class SkycapConfig:
    num_servers: int = 1
    """skycap servers, one Ray actor each. The generator spreads trajectories over them round-robin."""
    num_cpus_per_server: float = 2.0
    """CPUs reserved per server, for rendering and HTTP."""
    placement_strategy: str = "SPREAD"
    """Ray placement-group strategy for the servers: SPREAD (default, for availability), STRICT_SPREAD, PACK."""
    tokenizer: Optional[str] = None
    """The Hugging Face model name the servers render prompts with. Defaults to ``trainer.policy.model.path``.
    Set it when that is a local directory (e.g. a merged export to resume from): ``renderers`` picks the
    renderer by exact model name, and a path falls back to its default renderer."""
    record_dir: Optional[str] = None
    """Where ended trajectories are written. Defaults to ``{trainer.export_path}/skycap``; each server writes
    on its own node, so point it at a shared filesystem to have one directory for the run."""
    record_mirror: Optional[str] = None
    """Where every server also copies its records, as an fsspec URL (``s3://bucket/prefix``).

    The copy is made in the background after the record is written to ``record_dir``, and fails open: a slow
    or failing store never fails a rollout. Needs the store's fsspec implementation (``s3fs``, ``gcsfs``)."""
    record_mirror_config: Dict[str, Any] = field(default_factory=dict)
    """The mirror's options (``skycap.mirror.RecordMirror``), e.g. ``{exclude: [experts, sampling_mask]}`` to
    leave sidecars out of the remote copy, or ``timeout``, ``attempts``, ``queue_size``, ``storage_options``.
    Needs ``record_mirror``."""
    wandb: SkycapWandbConfig = field(default_factory=SkycapWandbConfig)
    """The per-step index of the records in W&B."""
    ttl: float = 3600.0
    """Seconds an open trajectory may be idle before skycap writes it as abandoned and releases it."""
    renderer_pool_size: int = 8
    """Renderers (tokenizer copies) each server renders prompts with in parallel."""
    use_raw_content: bool = True
    """Answer with the completion's own text as ``content``, a thinking model's reasoning inline, as
    SkyRL's vLLM does (it runs no reasoning parser). For a harness that replays ``content`` alone, as
    Terminus-2 does by default: with parsed replies its replayed turns would lose their reasoning, edit
    history and fork the graph. ``false`` answers with parsed replies (``reasoning_content``,
    ``tool_calls``), for a harness that sends those fields back with each turn. Chat Completions calls
    only: Responses calls (Codex's) always get parsed replies, since that API carries reasoning as items
    of its own."""
    train_paths: str = "all"
    """Which captured paths train (skycap's path rule). ``all``: every root-to-leaf path of a rollout's graph,
    each sampled message trained once, so a reply the harness discarded and asked again for trains with the
    rollout's advantage too. ``final``: only the path to the reply of the rollout's last model call, the
    conversation the harness ended with: one row per rollout, and nothing off it trains. Or a custom rule, ``"pkg.module:function"``:
    a function of skycap's ``MessageGraph`` to ``skycap.paths.Row``s (a path and the model nodes on it to
    train), importable on every node; the skycap servers are started with it."""
    exposure: ExposureConfig = field(default_factory=ExposureConfig)
    include_images: bool = False
    """The model takes images (a vision-language model on a task whose prompts carry them). skycap renders them
    with the model's processor and its default settings (so the engine takes no ``mm_processor_kwargs``),
    sends them to the engine with each prompt (needs #2501's multimodal ``/skyrl/v1/generate``), and each row
    carries its path's ``pixel_values`` and ``image_grid_thw`` to training."""
    require_api_key: Optional[bool] = None
    """Whether a trajectory's harness routes answer only its own key, which the generator hands its agent. ``None``
    (default): whenever ``skycap.exposure`` is set, so routes reachable from outside the cluster can't be written to
    by whoever learns a URL."""
    """How agents inside remote sandboxes reach the servers."""
    # TODO: remove check_first_batch, with the generator's first-batch check, in a follow-up PR: users can spot an
    # empty first batch in the logs.
    check_first_batch: bool = True
    """Stop the run early if the first training batch has nothing to train, which usually means the agents
    can't reach skycap (a remote sandbox without ``skycap.exposure``, a tunnel that didn't come up) or the
    path rule keeps no rows. The first batch is ``trainer.train_batch_size`` x ``generator.n_samples_per_prompt``
    trajectories, wherever they come from, so with fully-async training one failing task doesn't stop the run.
    Later batches aren't checked. Set ``false`` for an agent that never calls the model, such as Harbor's
    ``oracle``."""


@dataclass
class HarborSkycapGeneratorConfig(HarborGeneratorConfig):
    """The Harbor generator config, plus how harbor_skycap scores a trial that hit a limit."""

    train_timeouts: bool = False
    """Train a trial that hit Harbor's agent or verifier timeout at reward 0 (``AgentTimeoutError``,
    ``VerifierTimeoutError``), instead of masking it. Off (default): an agent timeout is masked, alone or with its
    instance (``timeout_mask_instance_fraction``), and a verifier timeout masks its instance. On: neither masks
    anything and ``timeout_mask_instance_fraction`` no longer applies, so the model learns that running out of time
    is failing. An agent timeout skycap captured nothing usable from still counts as a 0 in its
    instance and trains nothing."""
    require_submission: bool = False
    """Score 0 a trial whose agent reports it never submitted, whatever the verifier says (Harbor grades every
    trial). The agent reports it as a bool under ``"submitted"`` in the ``metadata`` of the Harbor ``AgentContext``
    its ``run`` gets, which starts as ``None``: ``context.metadata = {**(context.metadata or {}), "submitted": ...}``.
    In a multi-step task the last step's report counts. An agent that failed and reported nothing didn't submit; a
    trial whose agent ran cleanly and reported nothing stops the run. Harbor's own agents don't report it."""


@dataclass
class HarborSkycapConfig(HarborSkyRLConfig):
    generator: HarborSkycapGeneratorConfig = field(default_factory=HarborSkycapGeneratorConfig)
    skycap: SkycapConfig = field(default_factory=SkycapConfig)


def start_skycap(cfg: Any, engine_url: str) -> SkycapServers:
    """skycap servers in token mode, in front of SkyRL's router."""
    ie = cfg.generator.inference_engine
    sampling = cfg.generator.sampling_params
    engine_init = dict(ie.engine_init_kwargs or {})
    train_paths = cfg.skycap.train_paths
    # Here first, so a rule that won't import fails on the driver rather than in every server actor.
    load_rule(train_paths)
    settings = {
        "upstream_url": engine_url,
        "tokenizer": cfg.skycap.tokenizer or cfg.trainer.policy.model.path,
        "renderer_pool_size": cfg.skycap.renderer_pool_size,
        # Not the served name when LoRA adapters are synced: under that name the engine answers with the
        # base model, and no update would ever reach the rollouts.
        "model": resolve_policy_model_name(cfg),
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
        "require_api_key": _require_api_key(cfg),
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
        exposure=_exposure(cfg),
        exposure_kwargs=dict(cfg.skycap.exposure.kwargs),
        sample_support_logprobs=cfg.trainer.algorithm.enable_score_centering,
    )


def _require_api_key(cfg: Any) -> bool:
    """``skycap.require_api_key``, on by default whenever the servers are exposed."""
    required = cfg.skycap.require_api_key
    return cfg.skycap.exposure.type != "none" if required is None else bool(required)


#: What skycap's servers apply to every call (``start_skycap``'s ``sampling_overrides``).
SKYCAP_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p")


def _check_eval_sampling(cfg: Any) -> None:
    """Raise when eval is on and ``generator.eval_sampling_params`` differ from what skycap samples with.

    skycap's servers apply ``generator.sampling_params`` to every call, eval calls included, so the trainer's
    logprobs match what was sampled.
    """
    if cfg.trainer.eval_interval <= 0 or not cfg.data.val_data:
        return
    train, evaluate = cfg.generator.sampling_params, cfg.generator.eval_sampling_params
    different = [
        f"{name} {getattr(evaluate, name)} vs {getattr(train, name)}"
        for name in SKYCAP_SAMPLING_FIELDS
        if getattr(evaluate, name) != getattr(train, name)
    ]
    if different:
        raise ValueError(
            "skycap samples every call with generator.sampling_params, eval calls included: set "
            f"generator.eval_sampling_params to the same values ({', '.join(different)}), or turn eval off "
            "with trainer.eval_interval=-1."
        )


def _exposure(cfg: Any) -> Optional[str]:
    """``skycap.exposure.type``, or None for ``none``. Raises ``ValueError`` on a config that can't be built."""
    kind = cfg.skycap.exposure.type
    if kind == "none":
        if cfg.skycap.exposure.kwargs:
            raise ValueError("skycap.exposure.kwargs is set but skycap.exposure.type is none")
        return None
    # Built here once, as the first server's would be, so a bad config fails before any actor starts.
    name, kwargs = exposure_for(kind, dict(cfg.skycap.exposure.kwargs), 0)
    load_exposure(name, **kwargs)
    return kind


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
            train_paths=cfg.skycap.train_paths,
            records=self.records,
            include_images=cfg.skycap.include_images,
            check_first_batch=cfg.skycap.check_first_batch,
            # The fully-async trainer generates a batch one group per call. The synchronous one generates it in one
            # call, which may be smaller when the batch is trimmed to split evenly across data-parallel ranks.
            first_batch_size=(
                cfg.trainer.train_batch_size * cfg.generator.n_samples_per_prompt
                if cfg.trainer.fully_async.enabled
                else None
            ),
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


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    HarborSkycapExp(cfg).run()


def main() -> None:
    cfg = HarborSkycapConfig.from_cli_overrides(sys.argv[1:])
    cfg.harbor_trial_config = load_harbor_trial_config(cfg.harbor_trial_config)
    validate_cfg(cfg)
    _exposure(cfg)
    _check_eval_sampling(cfg)
    if cfg.trainer.algorithm.max_seq_len is None:
        raise ValueError("trainer.algorithm.max_seq_len must be set for Harbor training")
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.options(resources=dict(cfg.controller_resources)).remote(cfg))


if __name__ == "__main__":
    main()
