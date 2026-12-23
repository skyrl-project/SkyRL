"""The Tmax recipe's entrypoint: ``main_harbor_skycap`` with Tmax's capped DPPO loss registered first.

    DPPO_RATIO_CAP=10 uv run ... -m examples.train_integrations.harbor_skycap.tmax.main_tmax \\
        trainer.algorithm.policy_loss_type=dppo_capped ...

``DPPO_RATIO_CAP`` (default 10, Tmax's) is read here, in the driver, and baked into the registered loss, which
SkyRL ships to the training workers. ``run_tmax.sh`` sets both. ``DPPO_RATIO_CAP=0`` means SkyRL's own uncapped
``dppo`` (``run_tmax.sh`` then sets ``policy_loss_type=dppo``), so nothing is registered.
"""

import os

from examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap import main as harbor_skycap_main
from examples.train_integrations.harbor_skycap.tmax.dppo_capped import register_dppo_capped


def register_loss() -> None:
    """Register ``dppo_capped`` with the cap of ``DPPO_RATIO_CAP``. Call it before Ray starts."""
    ratio_cap = float(os.environ.get("DPPO_RATIO_CAP", "10"))
    if ratio_cap != 0:
        register_dppo_capped(ratio_cap)


def main() -> None:
    register_loss()
    harbor_skycap_main()


if __name__ == "__main__":
    main()
