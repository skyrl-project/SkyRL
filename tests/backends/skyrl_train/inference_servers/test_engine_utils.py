"""``get_vllm_sampling_params``."""


def test_min_tokens_can_be_overridden_for_vllm():
    from skyrl.backends.skyrl_train.inference_servers.engine_utils import (
        get_vllm_sampling_params,
    )
    from skyrl.train.config import SkyRLTrainConfig

    params = SkyRLTrainConfig().generator.sampling_params
    assert get_vllm_sampling_params(params)["min_tokens"] == 1
    params.additional_kwargs = {"min_tokens": 0, "temperature": 0.123}
    out = get_vllm_sampling_params(params)
    assert out["min_tokens"] == 0
    assert out["temperature"] == params.temperature  # other typed keys still win over additional_kwargs
