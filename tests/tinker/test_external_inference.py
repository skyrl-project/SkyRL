"""Payload tests for the external vLLM sampling client."""

import json
from types import SimpleNamespace

import httpx
import pytest

from skyrl.tinker import api
from skyrl.tinker.extra.external_inference import ExternalInferenceClient


async def _forwarded_payload(tmp_path, **sampling_params) -> dict:
    """Forward one base-model sample request and return the JSON body vLLM receives."""
    payloads = []

    def respond(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        choice = {"token_ids": [7], "logprobs": {"token_logprobs": [-0.1]}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    config = SimpleNamespace(
        external_inference_url="http://vllm",
        external_inference_api_key="EMPTY",
        checkpoints_base=tmp_path,
        external_inference_lora_base=tmp_path,
    )
    client = ExternalInferenceClient(config, None)
    request = api.SampleRequest(
        base_model="base",
        prompt={"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]},
        sampling_params={"max_tokens": 8, "seed": 0, **sampling_params},
    )
    async with httpx.AsyncClient(base_url="http://vllm/v1", transport=httpx.MockTransport(respond)) as http_client:
        await client._forward_to_engine(request, "", "", http_client, base_model="base")
    (payload,) = payloads
    return payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sampling_params", "expected"),
    [
        ({"stop": ["</answer>", "\n\n"]}, {"stop": ["</answer>", "\n\n"]}),
        ({"stop": [151643, 151645]}, {"stop_token_ids": [151643, 151645]}),
        ({"stop": []}, {}),
        ({}, {}),
    ],
    ids=["strings", "token_ids", "empty", "unset"],
)
async def test_forwards_stop_to_vllm(tmp_path, sampling_params, expected):
    payload = await _forwarded_payload(tmp_path, **sampling_params)
    assert {k: v for k, v in payload.items() if k in ("stop", "stop_token_ids")} == expected
