"""
uv run --isolated --extra skyrl-train --extra dev --with pytest-asyncio pytest \
    tests/train/generators/test_singleturn_eos_logprobs.py

Regression tests for #2866: with `use_conversation_multi_turn=false`, a sampled
final EOS used to lose its rollout logprob. The single-turn state update sliced
the EOS (and its logprob) off the turn, and finalization re-appended an EOS
with logprob 0.0, so the last EOS position trained against 0.0 instead of the
engine's probability.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from skyrl.train.config import GeneratorConfig
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator
from skyrl_gym.envs.base_text_env import BaseTextEnvStepOutput

# Mock constants, where 4 is the eos token id
EOS = 4
MOCK_TOKENIZER_ENCODED_IDS = [1, 2, 3, 4]


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()

    def mock_apply_chat_template(x, **kwargs):
        if not kwargs.get("tokenize", True):
            return "".join([str(i["content"]) for i in x])
        if kwargs.get("return_dict", False):
            return {"input_ids": [1, 10, 12, EOS], "assistant_masks": [1, 1, 1, 1]}
        if isinstance(x, list) and len(x) > 0 and isinstance(x[0], list):
            return [MOCK_TOKENIZER_ENCODED_IDS.copy() for _ in x]
        return MOCK_TOKENIZER_ENCODED_IDS.copy()

    def mock_encode(x, **kwargs):
        if x != "":
            return MOCK_TOKENIZER_ENCODED_IDS.copy()
        return []

    tokenizer.apply_chat_template.side_effect = mock_apply_chat_template
    tokenizer.decode.side_effect = lambda x: "decoded_output"
    tokenizer.encode.side_effect = mock_encode
    tokenizer.eos_token_id = EOS
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.return_value = {"input_ids": MOCK_TOKENIZER_ENCODED_IDS.copy()}
    return tokenizer


@pytest.fixture
def mock_env():
    mock_env_instance = MagicMock()
    mock_env_instance.step.side_effect = lambda x: BaseTextEnvStepOutput(
        observations=[], reward=1.0, done=True, metadata={}
    )
    mock_env_instance.close.return_value = None
    mock_env_instance.init.return_value = ([{"role": "user", "content": "Initial input"}], {})
    return mock_env_instance


@pytest.fixture
def mock_llm():
    mock = MagicMock()
    mock.finish_session = AsyncMock()
    return mock


@pytest.fixture
def generator_cfg():
    cfg = GeneratorConfig()
    cfg.sampling_params.max_generate_length = 5
    cfg.sampling_params.logprobs = 0  # capture rollout logprobs
    cfg.apply_overlong_filtering = False
    cfg.max_input_length = 512
    cfg.batched = False
    cfg.max_turns = 1
    cfg.chat_template_kwargs = {}
    cfg.chat_template.source = "name"
    cfg.chat_template.name_or_path = None
    cfg.use_conversation_multi_turn = False
    return cfg


@pytest.fixture
def mock_env_cfg():
    cfg = MagicMock()
    cfg.max_env_workers = 0
    cfg.env_class = "gsm8k"
    return cfg


def make_generator(generator_cfg, mock_env_cfg, mock_llm, mock_tokenizer):
    generator = SkyRLGymGenerator(
        generator_cfg=generator_cfg,
        skyrl_gym_cfg=mock_env_cfg,
        inference_engine_client=mock_llm,
        tokenizer=mock_tokenizer,
    )
    generator.base_conversation_token_ids = []
    return generator


def set_engine_output(mock_llm, turns):
    """turns: list of (response_ids, response_logprobs) returned in order."""
    outputs = iter(turns)

    def mock_generate(_, model=None):
        response_ids, response_logprobs = next(outputs)
        return {
            "responses": ["mocked output"],
            "response_ids": [response_ids],
            "stop_reasons": ["stop"],
            "response_logprobs": [response_logprobs],
        }

    mock_llm.generate = AsyncMock(side_effect=mock_generate)


async def run_agent_loop(generator, mock_env_cfg):
    return await generator.agent_loop(
        [{"role": "user", "content": "What is 2 + 2?"}],
        mock_env_cfg.env_class,
        {"answer": "4"},
        max_tokens=8,
        max_input_length=512,
    )


@pytest.mark.asyncio
@patch("skyrl_gym.make")
async def test_single_turn_sampled_eos_keeps_engine_logprob(
    mock_make, mock_tokenizer, mock_llm, mock_env, generator_cfg, mock_env_cfg
):
    """The issue's repro: engine returns [1, 10, 12, eos] with logprobs
    [-0.1, -0.2, -0.3, -2.5]; the final EOS must keep -2.5, not 0.0."""
    mock_make.return_value = mock_env
    set_engine_output(mock_llm, [([1, 10, 12, EOS], [-0.1, -0.2, -0.3, -2.5])])
    generator = make_generator(generator_cfg, mock_env_cfg, mock_llm, mock_tokenizer)

    output = await run_agent_loop(generator, mock_env_cfg)

    assert output.response_ids == [1, 10, 12, EOS]
    assert output.loss_mask == [1, 1, 1, 1]
    assert output.rollout_logprobs == [-0.1, -0.2, -0.3, -2.5]
    # The step reward lands on the final (EOS) token.
    assert isinstance(output.reward, list)
    assert output.reward[-1] == 1.0
    assert sum(output.reward) == 1.0


@pytest.mark.asyncio
@patch("skyrl_gym.make")
async def test_single_turn_eos_only_response_keeps_engine_logprob(
    mock_make, mock_tokenizer, mock_llm, mock_env, generator_cfg, mock_env_cfg
):
    """An EOS-only final turn is a one-token response carrying its logprob.
    Before the fix the EOS was sliced off, the response came back empty, and
    placing the step reward raised an IndexError."""
    mock_make.return_value = mock_env
    set_engine_output(mock_llm, [([EOS], [-2.5])])
    generator = make_generator(generator_cfg, mock_env_cfg, mock_llm, mock_tokenizer)

    output = await run_agent_loop(generator, mock_env_cfg)

    assert output.response_ids == [EOS]
    assert output.loss_mask == [1]
    assert output.rollout_logprobs == [-2.5]


@pytest.mark.asyncio
@patch("skyrl_gym.make")
async def test_single_turn_intermediate_eos_still_removed(
    mock_make, mock_tokenizer, mock_llm, mock_env, generator_cfg, mock_env_cfg
):
    """An EOS sampled on a non-final turn is still removed so the single
    assistant message continues; only the final turn's EOS is kept."""
    generator_cfg.max_turns = 2
    mock_make.return_value = mock_env
    mock_env.step.side_effect = [
        BaseTextEnvStepOutput(observations=[{"role": "user", "content": "next"}], reward=0.0, done=False, metadata={}),
        BaseTextEnvStepOutput(observations=[], reward=1.0, done=True, metadata={}),
    ]
    set_engine_output(
        mock_llm,
        [
            ([10, EOS], [-0.5, -0.7]),
            ([11, EOS], [-0.6, -2.5]),
        ],
    )
    generator = make_generator(generator_cfg, mock_env_cfg, mock_llm, mock_tokenizer)

    output = await run_agent_loop(generator, mock_env_cfg)

    # Turn 1 contributes [10] plus the encoded observation; its EOS is gone.
    # Turn 2 contributes [11, EOS] with the EOS logprob intact.
    assert output.response_ids == [10] + MOCK_TOKENIZER_ENCODED_IDS + [11, EOS]
    assert output.loss_mask == [1] + [0] * len(MOCK_TOKENIZER_ENCODED_IDS) + [1, 1]
    assert output.rollout_logprobs == [-0.5] + [0.0] * len(MOCK_TOKENIZER_ENCODED_IDS) + [-0.6, -2.5]


@pytest.mark.asyncio
@patch("skyrl_gym.make")
async def test_multi_turn_sampled_eos_keeps_engine_logprob(
    mock_make, mock_tokenizer, mock_llm, mock_env, generator_cfg, mock_env_cfg
):
    """Control: the conversation multi-turn path already preserved the sampled
    EOS logprob and is unchanged."""
    generator_cfg.use_conversation_multi_turn = True
    mock_make.return_value = mock_env
    set_engine_output(mock_llm, [([1, 10, 12, EOS], [-0.1, -0.2, -0.3, -2.5])])
    generator = make_generator(generator_cfg, mock_env_cfg, mock_llm, mock_tokenizer)

    output = await run_agent_loop(generator, mock_env_cfg)

    assert output.response_ids == [1, 10, 12, EOS]
    assert output.loss_mask == [1, 1, 1, 1]
    assert output.rollout_logprobs == [-0.1, -0.2, -0.3, -2.5]


@pytest.mark.asyncio
@patch("skyrl_gym.make")
async def test_single_turn_appended_eos_after_stop_string_unchanged(
    mock_make, mock_tokenizer, mock_llm, mock_env, generator_cfg, mock_env_cfg
):
    """Control: when no EOS was sampled (the turn ended on a stop string),
    finalization still appends an EOS with logprob 0.0 and an active loss
    mask. Masking that synthetic EOS out of the loss is a separate change
    (see #1539) and is deliberately not made here."""
    mock_make.return_value = mock_env
    set_engine_output(mock_llm, [([1, 10, 12], [-0.1, -0.2, -0.3])])
    generator = make_generator(generator_cfg, mock_env_cfg, mock_llm, mock_tokenizer)

    output = await run_agent_loop(generator, mock_env_cfg)

    assert output.response_ids == [1, 10, 12, EOS]
    assert output.loss_mask == [1, 1, 1, 1]
    assert output.rollout_logprobs == [-0.1, -0.2, -0.3, 0.0]
