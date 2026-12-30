"""Config for Harbor training through skycap: the ``skycap`` section, the generator and SkyRL config classes,
and their checks.

Imports without the ``harbor`` and ``skycap`` extras; ``check_exposure`` needs ``skycap`` for any exposure other than
``none``.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from skyrl.integration.harbor.config import HarborGeneratorConfig, HarborSkyRLConfig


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


def require_api_key(cfg: Any) -> bool:
    """``skycap.require_api_key``, on by default whenever the servers are exposed."""
    required = cfg.skycap.require_api_key
    return cfg.skycap.exposure.type != "none" if required is None else bool(required)


#: What skycap's servers apply to every call (``start_skycap``'s ``sampling_overrides``).
SKYCAP_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p")


def check_eval_sampling(cfg: Any) -> None:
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


def check_exposure(cfg: Any) -> Optional[str]:
    """``skycap.exposure.type``, or None for ``none``. Raises ``ValueError`` on a config that can't be built."""
    kind = cfg.skycap.exposure.type
    if kind == "none":
        if cfg.skycap.exposure.kwargs:
            raise ValueError("skycap.exposure.kwargs is set but skycap.exposure.type is none")
        return None
    from skycap.exposure import load_exposure
    from skyrl.integration.harbor_skycap.servers import exposure_for

    # Built here once, as the first server's would be, so a bad config fails before any actor starts.
    name, kwargs = exposure_for(kind, dict(cfg.skycap.exposure.kwargs), 0)
    load_exposure(name, **kwargs)
    return kind
