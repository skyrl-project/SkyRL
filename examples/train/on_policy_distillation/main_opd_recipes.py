"""``skyrl.train.entrypoints.main_opd`` with the environments in ``env.py`` registered.

uv run --isolated --extra fsdp -m examples.train.on_policy_distillation.main_opd_recipes <overrides>
"""

import sys

import ray

from skyrl.train.entrypoints.main_opd import OPDExp
from skyrl.train.opd.config import OPDExpConfig, validate_opd_cfg
from skyrl.train.utils import initialize_ray, validate_cfg
from skyrl_gym.envs import register


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: OPDExpConfig):
    # Register the environments inside the entrypoint task (no need to modify the skyrl-gym package).
    register(id="opd_math", entry_point="examples.train.on_policy_distillation.env:MathAnswerEnv")
    register(id="opd_no_reward", entry_point="examples.train.on_policy_distillation.env:NoRewardEnv")

    exp = OPDExp(cfg)
    exp.run()


def main() -> None:
    cfg = OPDExpConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    validate_opd_cfg(cfg)

    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
