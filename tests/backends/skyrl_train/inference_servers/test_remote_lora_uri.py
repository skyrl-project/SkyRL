"""Generation through an external OpenAI completions service, with the LoRA adapter named by URI."""

from types import SimpleNamespace
from typing import List

import pytest

from skyrl.backends.skyrl_train.inference_servers import remote_inference_client
from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    SKYRL_LORA_ADAPTER_NAME,
    InferenceServerHTTPError,
    RemoteGenerateClient,
    RemoteInferenceClient,
)
from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch

LORA_FIELD = "provider.options.anyscale.lora"


def _completion(token_ids, token_logprobs, finish_reason="length"):
    return {
        "choices": [
            {
                "token_ids": token_ids,
                "logprobs": {"token_logprobs": token_logprobs},
                "finish_reason": finish_reason,
            }
        ]
    }


async def _fake_detokenize(token_id_lists: List[List[int]]) -> List[str]:
    return ["text"] * len(token_id_lists)


@pytest.mark.asyncio
async def test_completions_request_carries_token_prompt_sampling_params_and_adapter(monkeypatch):
    client = RemoteGenerateClient(
        proxy_url="https://service.example",
        generate_api="completions",
        extra_body={"provider": {"only": ["anyscale"]}},
        lora_uri_field=LORA_FIELD,
    )
    captured = {}

    async def fake_post(url, json, headers=None, **kwargs):
        captured.update(url=url, json=json, headers=headers)
        return _completion([7, 8], [-0.5, -0.25], finish_reason="stop")

    monkeypatch.setattr(client, "_post", fake_post)
    result = await client.generate(
        prompt_token_ids=[1, 2, 3],
        sampling_params={"max_tokens": 4, "temperature": 1.0, "logprobs": 0, "min_tokens": 0},
        session_id="s-1",
        model="base-model",
        lora_uri="s3://bucket/run/v3",
    )

    assert captured["url"] == "https://service.example/v1/completions"
    body = captured["json"]
    assert body["prompt"] == [1, 2, 3]
    assert body["model"] == "base-model"
    assert body["return_token_ids"] is True
    assert body["return_tokens_as_token_ids"] is True
    # logprobs=0 goes out as 1: the OpenAI API counts top alternatives from 1.
    assert (body["max_tokens"], body["temperature"], body["logprobs"], body["min_tokens"]) == (4, 1.0, 1, 0)
    # The adapter field merges into extra_body's "provider" without dropping its other keys.
    assert body["provider"] == {"only": ["anyscale"], "options": {"anyscale": {"lora": "s3://bucket/run/v3"}}}
    assert captured["headers"] == {"X-Session-ID": "s-1"}
    assert result.response_ids == [7, 8]
    assert result.response_logprobs == [-0.5, -0.25]
    assert result.stop_reason == "stop"


@pytest.mark.asyncio
async def test_completions_rejects_logprobs_that_do_not_cover_every_token(monkeypatch):
    client = RemoteGenerateClient(proxy_url="https://service.example", generate_api="completions")

    async def fake_post(url, json, headers=None, **kwargs):
        return _completion([7, 8], [-0.5])

    monkeypatch.setattr(client, "_post", fake_post)
    with pytest.raises(ValueError, match="1 logprobs for 2 tokens"):
        await client.generate(prompt_token_ids=[1], sampling_params={"logprobs": 0}, session_id=None, model="m")


@pytest.mark.asyncio
async def test_completions_reads_token_ids_from_token_strings_when_token_ids_is_missing(monkeypatch):
    client = RemoteGenerateClient(proxy_url="https://openrouter.example/api", generate_api="completions")

    async def fake_post(url, json, headers=None, **kwargs):
        return {
            "choices": [
                {
                    "logprobs": {"tokens": ["token_id:7", "token_id:8"], "token_logprobs": [-0.5, -0.25]},
                    "finish_reason": "length",
                }
            ]
        }

    monkeypatch.setattr(client, "_post", fake_post)
    result = await client.generate(prompt_token_ids=[1], sampling_params={"logprobs": 1}, session_id=None, model="m")
    assert result.response_ids == [7, 8]
    assert result.response_logprobs == [-0.5, -0.25]


@pytest.mark.asyncio
async def test_completions_rejects_a_response_without_token_ids(monkeypatch):
    client = RemoteGenerateClient(proxy_url="https://service.example", generate_api="completions")

    async def fake_post(url, json, headers=None, **kwargs):
        return {"choices": [{"text": "x", "logprobs": None, "finish_reason": "stop"}]}

    monkeypatch.setattr(client, "_post", fake_post)
    with pytest.raises(ValueError, match="returned no token ids"):
        await client.generate(prompt_token_ids=[1], sampling_params={}, session_id=None, model="m")


@pytest.mark.asyncio
async def test_completions_rejects_side_channels():
    client = RemoteGenerateClient(proxy_url="https://service.example", generate_api="completions")
    with pytest.raises(ValueError, match="does not return routed experts"):
        await client.generate(
            prompt_token_ids=[1], sampling_params={}, session_id=None, model="m", return_routed_experts=True
        )


@pytest.mark.asyncio
async def test_skyrl_api_rejects_a_lora_uri():
    client = RemoteGenerateClient(proxy_url="http://router")
    with pytest.raises(ValueError, match="lora_uri requires generate_api='completions'"):
        await client.generate(prompt_token_ids=[1], sampling_params={}, session_id=None, model="m", lora_uri="s3://x")


def test_auth_header_reads_the_token_from_the_named_environment_variable(monkeypatch):
    client = RemoteGenerateClient(proxy_url="https://service.example", api_key_env="TEST_INFERENCE_KEY")
    monkeypatch.setenv("TEST_INFERENCE_KEY", "secret-value")
    assert client._auth_headers() == {"Authorization": "Bearer secret-value"}
    monkeypatch.delenv("TEST_INFERENCE_KEY")
    with pytest.raises(RuntimeError, match="TEST_INFERENCE_KEY"):
        client._auth_headers()
    assert RemoteGenerateClient(proxy_url="http://router")._auth_headers() == {}


@pytest.mark.asyncio
async def test_inference_client_names_the_published_adapter_and_the_base_model(monkeypatch):
    client = RemoteInferenceClient(
        proxy_url="https://service.example",
        server_urls=["https://service.example"],
        data_parallel_size=1,
        model_name="base-model",
        uses_lora_weight_sync=True,
        generate_api="completions",
        lora_uri_field=LORA_FIELD,
    )
    bodies = []

    async def fake_post(url, json, headers=None, **kwargs):
        bodies.append(json)
        return _completion([5], [-0.1])

    monkeypatch.setattr(client._get_generate_client(), "_post", fake_post)
    monkeypatch.setattr(client, "detokenize", _fake_detokenize)
    batch = {"prompt_token_ids": [[1, 2]], "sampling_params": {"logprobs": 0}}

    # Before the first sync no adapter exists: the request samples the base model.
    result = await client.generate(batch, model=SKYRL_LORA_ADAPTER_NAME)
    assert bodies[-1]["model"] == "base-model"
    assert "provider" not in bodies[-1]
    assert result["response_ids"] == [[5]]
    assert result["response_logprobs"] == [[-0.1]]

    client.set_lora_uri("s3://bucket/run/v1")
    await client.generate(batch, model=SKYRL_LORA_ADAPTER_NAME)
    assert bodies[-1]["model"] == "base-model"
    assert bodies[-1]["provider"]["options"]["anyscale"]["lora"] == "s3://bucket/run/v1"
    assert client.lora_uri == "s3://bucket/run/v1"


def test_set_lora_uri_requires_a_lora_uri_field():
    client = RemoteInferenceClient(proxy_url="http://router", server_urls=["http://server"], data_parallel_size=1)
    with pytest.raises(ValueError, match="requires lora_uri_field"):
        client.set_lora_uri("s3://bucket/run/v1")


def _http_error(status):
    return InferenceServerHTTPError(
        "POST", "https://service.example/v1/completions", status, "the LoRA adapter failed to load"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failures, attempts, loads",
    [([], 1, True), ([500], 2, True), ([500, 500, 500], 3, False), ([404], 1, False)],
    ids=["first_try", "retry_after_500", "gives_up", "no_retry_after_404"],
)
async def test_new_adapter_is_loaded_by_one_request_before_others_name_it(monkeypatch, failures, attempts, loads):
    monkeypatch.setattr(remote_inference_client, "_COMPLETIONS_RETRY_SECONDS", 0)
    client = RemoteInferenceClient(
        proxy_url="https://service.example",
        server_urls=["https://service.example"],
        data_parallel_size=1,
        model_name="base-model",
        generate_api="completions",
        lora_uri_field=LORA_FIELD,
    )
    client.set_lora_uri("s3://bucket/run/v1")
    bodies, pending = [], list(failures)

    async def fake_post(url, json, headers=None, **kwargs):
        # Other requests keep the previous adapter until the new one is loaded.
        assert client.lora_uri == "s3://bucket/run/v1"
        bodies.append(json)
        if pending:
            raise _http_error(pending.pop(0))
        return _completion([5], None)

    monkeypatch.setattr(client._get_generate_client(), "_post", fake_post)
    if loads:
        await client.load_and_set_lora_uri("s3://bucket/run/v2")
    else:
        with pytest.raises(InferenceServerHTTPError):
            await client.load_and_set_lora_uri("s3://bucket/run/v2")

    assert client.lora_uri == ("s3://bucket/run/v2" if loads else "s3://bucket/run/v1")
    assert len(bodies) == attempts
    for body in bodies:
        assert body["max_tokens"] == 1
        assert body["provider"]["options"]["anyscale"]["lora"] == "s3://bucket/run/v2"


@pytest.mark.asyncio
async def test_rollout_request_survives_one_failed_adapter_load_and_logs_the_request_id(monkeypatch, caplog):
    monkeypatch.setattr(remote_inference_client, "_COMPLETIONS_RETRY_SECONDS", 0)
    client = RemoteGenerateClient(
        proxy_url="https://service.example", generate_api="completions", lora_uri_field=LORA_FIELD
    )
    bodies = []

    async def fake_post(url, json, headers=None, **kwargs):
        bodies.append(json)
        if len(bodies) == 1:
            raise InferenceServerHTTPError("POST", url, 500, "load failed", [("X-Request-ID", "req-1")])
        return _completion([5], [-0.1])

    monkeypatch.setattr(client, "_post", fake_post)
    monkeypatch.setattr(remote_inference_client.logger, "propagate", True)
    with caplog.at_level("WARNING", logger=remote_inference_client.logger.name):
        result = await client.generate(
            prompt_token_ids=[1], sampling_params={"logprobs": 0}, session_id=None, model="m", lora_uri="s3://x/v1"
        )
    assert result.response_ids == [5]
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "request_id=req-1" in caplog.text


def _dispatch_stub(sync_mode="uri", weight_version=0):
    lora = SimpleNamespace(sync_mode=sync_mode, publish_uri="s3://bucket/adapters/")
    cfg = SimpleNamespace(trainer=SimpleNamespace(policy=SimpleNamespace(model=SimpleNamespace(lora=lora))))
    return SimpleNamespace(cfg=cfg, _inference_engine_client=SimpleNamespace(weight_version=weight_version))


def test_publish_uri_is_one_run_directory_with_one_directory_per_weight_version():
    dispatch = _dispatch_stub()
    first = WorkerDispatch._next_lora_publish_uri(dispatch, None)
    dispatch._inference_engine_client.weight_version = 1
    second = WorkerDispatch._next_lora_publish_uri(dispatch, None)

    assert first.startswith("s3://bucket/adapters/") and first.endswith("/v1")
    assert second == first[: -len("v1")] + "v2"
    # A new run (a new dispatch) never reuses the directory of another run.
    assert WorkerDispatch._next_lora_publish_uri(_dispatch_stub(), None) != first


def test_publish_uri_is_none_outside_uri_mode_and_rejects_tenants():
    assert WorkerDispatch._next_lora_publish_uri(_dispatch_stub(sync_mode="disk"), None) is None
    with pytest.raises(ValueError, match="one adapter only"):
        WorkerDispatch._next_lora_publish_uri(_dispatch_stub(), "tenant-a")
