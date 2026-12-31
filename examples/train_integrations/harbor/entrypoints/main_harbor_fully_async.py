"""Runs ``skyrl.train.entrypoints.main_harbor``, which trains fully async with ``trainer.fully_async.enabled=true``."""

import sys

from skyrl.integration.harbor.config import HarborSkyRLConfig
from skyrl.train.entrypoints.main_harbor import main

if __name__ == "__main__":
    if not HarborSkyRLConfig.from_cli_overrides(sys.argv[1:]).trainer.fully_async.enabled:
        raise ValueError(
            "main_harbor_fully_async trains fully async: set trainer.fully_async.enabled=true, or run "
            "skyrl.train.entrypoints.main_harbor for synchronous training."
        )
    main()
