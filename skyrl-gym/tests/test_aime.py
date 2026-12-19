import skyrl_gym
import pytest
from omegaconf import DictConfig
from skyrl_gym.envs.aime.utils import compute_score


@pytest.mark.parametrize(
    "output, ground_truth, expected",
    [
        ("Answer: \\boxed{42}", "42", 1.0),
        ("Answer: 42", "42", 1.0),
        ("Answer: \\boxed{43}", "42", -1.0),
        ("Answer: \\boxed{\\frac{1}{2}}", "\\frac{1}{2}", 1.0),
        ("Answer: \\boxed{0.5}", "\\frac{1}{2}", -1.0),
        ("Answer: \\boxed{\\text{forty-two}}", "42", -1.0),
        # test EOS tokens
        ("<|im_start|>Answer: \\boxed{42}<|im_end|>", "42", 1.0),
        ("<|im_start|>Answer: \\boxed{42}im_end|>", "42", -1.0),
        ("Answer: \\boxed{42}<|eot_id|>", "42", 1.0),
        ("Answer: \\boxed{42}|eot_id|>", "42", -1.0),
        # bold Markdown labels
        ("**Answer:** 42", "42", 1.0),
        ("**answer :** 42", "42", 1.0),
        ("**Answer**: 42", "42", 1.0),
        ("**Answer:**\n\n42", "42", 1.0),
        ("**Answer:** \\boxed{42}<|im_end|>", "42", 1.0),
        ("**Answer:** 43", "42", -1.0),
        # Emphasis can cover the answer as well as the label.
        ("**Answer: $42$**", "42", 1.0),
        ("*Answer: $42$*", "42", 1.0),
        ("**Answer: $43$**", "42", -1.0),
        ("*Answer: $43$*", "42", -1.0),
        ("Answer:**$42$**", "42", 1.0),
        ("Answer: **$42$**", "42", 1.0),
        ("Answer:**$43$**", "42", -1.0),
        ("Answer: **$43$**", "42", -1.0),
        ("*Answer:**$42$***", "42", 1.0),
        ("*Answer:**$43$***", "42", -1.0),
        ("Answer: $0$\n**Answer: $42$**", "42", 1.0),
        ("Answer: $42$\n**Answer: $43$**", "42", -1.0),
        # Empty bold labels still do not supply an answer.
        ("**Answer:**", "42", -1.0),
        ("**Answer:**   ", "42", -1.0),
        ("**Answer:**\n\n", "42", -1.0),
        ("**Answer:**<|im_end|>", "42", -1.0),
        ("**Answer:**   <|im_end|>", "42", -1.0),
    ],
)
def test_compute_score(output, ground_truth, expected):
    env = skyrl_gym.make(
        "aime",
        env_config=DictConfig({"env_class": "aime"}),
        extras={"reward_model": {"method": "rule", "ground_truth": ground_truth}},
    )
    step_output = env.step(output)
    assert step_output["reward"] == expected


@pytest.mark.parametrize("output", ["**Answer:**", "**Answer:**<|im_end|>"])
def test_empty_bold_answer_prediction(output):
    assert compute_score(output, "42")["pred"] == "[INVALID]"
