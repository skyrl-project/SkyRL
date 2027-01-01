"""Single-turn environments for the recipes in ``tml/`` and ``mopd/``.

On-policy distillation trains on the teacher's log-probabilities, so with
``trainer.algorithm.opd.use_task_reward=false`` the rewards here are only logged: as the AIME accuracy during
evaluation, and as the training accuracy on math prompts.
"""

import re
from typing import Any, Dict

from skyrl_gym.envs.aime.utils import (
    last_boxed_only_string,
    normalize_final_answer,
    remove_boxed,
)
from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

ANSWER_LINE = re.compile(r"(?i)answer\s*:\s*([^\n]+)")


def is_correct(response: str, ground_truth: str) -> bool:
    """Compare a response's final answer with the ground truth, as integers or as normalized strings.

    The final answer is the last ``\\boxed{}`` after the thinking block, or else the last ``Answer:`` line. A
    response that never closes its thinking block was cut off and counts as wrong.
    """
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[1]
    elif "<think>" in response:
        return False

    boxed = last_boxed_only_string(response)
    if boxed is not None:
        answer = remove_boxed(boxed)
    else:
        lines = ANSWER_LINE.findall(response)
        if not lines:
            return False
        answer = lines[-1]

    answer, ground_truth = normalize_final_answer(answer), normalize_final_answer(ground_truth)
    if answer.isdecimal() and ground_truth.isdecimal():
        return int(answer) == int(ground_truth)
    return answer == ground_truth


class MathAnswerEnv(BaseTextEnv):
    """Reward 1 for a correct final answer, else 0."""

    def __init__(self, env_config: Any = None, extras: Dict[str, Any] = {}):
        super().__init__()

        assert "reward_model" in extras, "reward_model field is required"
        assert "ground_truth" in extras["reward_model"], "ground_truth is required in reward_model field"
        self.ground_truth = extras["reward_model"]["ground_truth"]

    def step(self, action: str) -> BaseTextEnvStepOutput:
        reward = float(is_correct(action, self.ground_truth))
        return BaseTextEnvStepOutput(observations=[], reward=reward, done=True, metadata={"acc": reward})


class NoRewardEnv(BaseTextEnv):
    """Reward 0 for every response: for prompts that only the teacher grades."""

    def __init__(self, env_config: Any = None, extras: Dict[str, Any] = {}):
        super().__init__()

    def step(self, action: str) -> BaseTextEnvStepOutput:
        return BaseTextEnvStepOutput(observations=[], reward=0.0, done=True, metadata={})
