"""Config for Harbor training: the generator and SkyRL config classes, and Harbor's trial config.

Imports without the ``harbor`` extra.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml
from loguru import logger

from skyrl.integration.harbor.masking import TIMEOUT_MASK_INSTANCE_FRACTION
from skyrl.train.config import GeneratorConfig, SkyRLTrainConfig
from skyrl.train.utils.rate_limiter import RateLimiterConfig

# NOTE (sumanthrh): We use a YAML to store the defaults for the Harbor trial configuration
# TODO: Convert to a dataclass
HARBOR_DEFAULT_CONFIG = Path(__file__).parent / "trial_config" / "default.yaml"


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Merge overrides into base dict recursively, modifying base in-place."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_harbor_trial_config(cli_overrides: dict) -> dict:
    """Returns Harbor's trial config: the defaults in ``default.yaml`` with ``cli_overrides`` merged on top.

    Logs the ``override_*`` values that are set. Each one replaces the matching value of every task; without
    one, each task's own resources and timeouts apply.
    """
    with open(HARBOR_DEFAULT_CONFIG) as f:
        trial_config = _deep_merge(yaml.safe_load(f), cli_overrides)
    overrides = {
        f"{section}.{name}": value
        for section, values in trial_config.items()
        if isinstance(values, dict)
        for name, value in values.items()
        if name.startswith("override_") and value is not None
    }
    if overrides:
        logger.info(f"Harbor trial overrides, used for every task in place of the task's own value: {overrides}")
    else:
        logger.debug("No Harbor trial overrides are set: each task's own resources and timeouts apply.")
    return trial_config


@dataclass
class HarborGeneratorConfig(GeneratorConfig):
    """GeneratorConfig with Harbor-specific rate limiting and failure masking."""

    rate_limit: RateLimiterConfig = field(default_factory=RateLimiterConfig)
    timeout_mask_instance_fraction: float = TIMEOUT_MASK_INSTANCE_FRACTION
    """An instance is masked whole once this share of its trials timed out; below it, only those trials are.

    A timed-out trial ran out of Harbor's agent time (``AgentTimeoutError``). The default, ``0.25``, masks a group of
    8 at two timeouts and a group of 16 at four. ``0`` masks the instance on any timeout; ``1`` masks only the
    timed-out trials. Below the fraction, the instance's other trials train; advantage estimators that compare an
    instance's trials (``grpo``, ``rloo``, ``maxrl``) still count a masked trial as reward 0. A trial that fails any
    other way (a sandbox that never starts, no verifier result, a crash) always masks its instance."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 <= self.timeout_mask_instance_fraction <= 1:
            raise ValueError(
                "generator.timeout_mask_instance_fraction must be between 0 and 1, "
                f"got {self.timeout_mask_instance_fraction}."
            )


@dataclass
class HarborSkyRLConfig(SkyRLTrainConfig):
    """SkyRLTrainConfig with Harbor trial configuration."""

    harbor_trial_config: Dict[str, Any] = field(default_factory=dict)
    generator: HarborGeneratorConfig = field(default_factory=HarborGeneratorConfig)
    controller_resources: Dict[str, float] = field(default_factory=dict)
    """Custom Ray resources the training controller also reserves (with skycap, each skycap server too), e.g.
    ``{trainer: 0.001}``. On a cluster with separate sandbox nodes, name one that only the GPU node has: Ray can
    otherwise place these on a sandbox node."""
