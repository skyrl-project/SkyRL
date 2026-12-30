"""Harbor as a SkyRL generator. Needs the ``harbor`` extra.

    from skyrl.integration.harbor import HarborGenerator, HarborTaskDataset

The config classes (``skyrl.integration.harbor.config``) import without it.

The entrypoints are ``skyrl.train.entrypoints.main_harbor`` and ``main_harbor_generate``. Run scripts and
dataset preparation live in examples/train_integrations/harbor.
"""

import importlib
from typing import TYPE_CHECKING, Any, List

if TYPE_CHECKING:
    from skyrl.integration.harbor.config import (
        HarborGeneratorConfig,
        HarborSkyRLConfig,
        load_harbor_trial_config,
    )
    from skyrl.integration.harbor.dataset import HarborTaskDataset
    from skyrl.integration.harbor.harbor_generator import HarborGenerator


# Imported on first use, so that importing a submodule doesn't pull in Harbor.
_EXPORTS = {
    "HarborGeneratorConfig": "skyrl.integration.harbor.config",
    "HarborSkyRLConfig": "skyrl.integration.harbor.config",
    "load_harbor_trial_config": "skyrl.integration.harbor.config",
    "HarborGenerator": "skyrl.integration.harbor.harbor_generator",
    "HarborTaskDataset": "skyrl.integration.harbor.dataset",
}

__all__ = [
    "HarborGeneratorConfig",
    "HarborSkyRLConfig",
    "load_harbor_trial_config",
    "HarborGenerator",
    "HarborTaskDataset",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_EXPORTS))
