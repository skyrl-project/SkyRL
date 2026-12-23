"""skycap in front of an external ``/v1/completions`` service: the request, the retries, and the adapter per batch."""

from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

pytest.importorskip("harbor")

from examples.train_integrations.harbor_skycap.entrypoints import (  # noqa: E402
    main_harbor_skycap,
)
from skycap import CaptureService  # noqa: E402
from skyrl.backends.skyrl_train.utils import external_completions_utils  # noqa: E402
from skyrl.integration.harbor_skycap.engine import CompletionsEngine  # noqa: E402
from skyrl.integration.harbor_skycap.harbor_generator import (  # noqa: E402
    HarborSkycapGenerator,
)

from .fakes import END, FakeRenderer, encode  # noqa: E402

LORA_FIELD = "provider.options.anyscale.lora"


class Service:
    """An OpenAI completions service. ``failures`` are the HTTP statuses of its first answers."""

    def __init__(self) -> None:
        self.url, self.failures, self.requests, self.headers = "", [], [], []

    async def completions(self, request: web.Request) -> web.Response:
        self.requests.append(await request.json())
        self.headers.append(request.headers)
        if self.failures:
            return web.json_response({"error": {"message": "no"}}, status=self.failures.pop(0))
        tokens = [*encode("ok"), END]
        choice = {"token_ids": tokens, "logprobs": {"token_logprobs": [-0.5] * len(tokens)}, "finish_reason": "stop"}
        return web.json_response({"choices": [choice]})


@pytest_asyncio.fixture
async def service(monkeypatch):
    monkeypatch.setattr(external_completions_utils, "BACKOFF_BASE_S", 0.01)
    fake = Service()
    app = web.Application()
    app.router.add_post("/v1/completions", fake.completions)
    server = TestServer(app)
    await server.start_server()
    fake.url = str(server.make_url("")).rstrip("/")
    yield fake
    await server.close()


@pytest.fixture
def capture(service, tmp_path):
    engine = CompletionsEngine(extra_body={"provider": {"only": ["anyscale"]}}, lora_uri_field=LORA_FIELD)
    server = CaptureService(
        service.url,
        mode="tokens",
        renderer=FakeRenderer(),
        engine=engine,
        model="org/base",
        api_key="service-key",
        record_dir=str(tmp_path),
        host="127.0.0.1",
    )
    server.start()
    yield server, engine
    server.stop()


async def chat(url: str) -> tuple[int, dict]:
    async with aiohttp.ClientSession() as session:
        async with session.post(f"{url}/trajectories", json={}) as created:
            base_url = (await created.json())["base_url"]
        body = {"model": "policy", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        async with session.post(f"{base_url}/chat/completions", json=body) as reply:
            return reply.status, await reply.json()


@pytest.mark.asyncio
async def test_a_turn_names_the_adapter_and_retries_a_failed_answer(service, capture) -> None:
    server, engine = capture
    status, reply = await chat(server.url)
    assert status == 200 and reply["choices"][0]["message"]["content"] == "ok"
    first = service.requests[0]
    assert first["model"] == "org/base" and first["logprobs"] == 1 and first["max_tokens"] == 8
    assert all(isinstance(token, int) for token in first["prompt"])
    assert first["provider"] == {"only": ["anyscale"]}  # no adapter before the first weight sync
    assert service.headers[0]["Authorization"] == "Bearer service-key"

    engine.lora_uri = "s3://bucket/run/v1"
    service.failures = [503, 429]
    assert (await chat(server.url))[0] == 200
    assert len(service.requests) == 4
    assert service.requests[-1]["provider"] == {
        "only": ["anyscale"],
        "options": {"anyscale": {"lora": "s3://bucket/run/v1"}},
    }


@pytest.mark.asyncio
async def test_a_rejected_request_is_not_sent_again(service, capture) -> None:
    service.failures = [400]
    assert (await chat(capture[0].url))[0] == 502  # skycap's status for an engine's 4xx
    assert len(service.requests) == 1


def test_the_engine_refuses_what_the_api_cannot_return() -> None:
    kwargs = dict(prompt_ids=[1], sampling={}, model="m", cache_salt=None)
    with pytest.raises(ValueError, match="sampler support"):
        CompletionsEngine().request(sampling_mask=True, **kwargs)
    with pytest.raises(ValueError, match="image"):
        CompletionsEngine().request(sampling_mask=False, features={"image": []}, **kwargs)


@pytest.mark.asyncio
async def test_each_new_adapter_reaches_the_servers_once() -> None:
    client, sent = SimpleNamespace(lora_uri=None), []

    async def set_lora_uri(uri: str) -> None:
        sent.append(uri)

    generator = HarborSkycapGenerator.__new__(HarborSkycapGenerator)
    generator.inference_engine_client, generator._set_lora_uri, generator._lora_uri = client, set_lora_uri, None
    for uri in (None, "s3://b/v1", "s3://b/v1", "s3://b/v2"):
        client.lora_uri = uri
        await generator._sync_lora_uri()
    assert sent == ["s3://b/v1", "s3://b/v2"]


def _started(monkeypatch, cfg) -> tuple[dict, object]:
    calls = []
    monkeypatch.setattr(main_harbor_skycap, "start_servers", lambda settings, **kw: calls.append((settings, kw)))
    cfg.trainer.algorithm.max_seq_len = 1024
    main_harbor_skycap.start_skycap(cfg, "http://engine")
    settings, kwargs = calls[0]
    return settings, kwargs["external"]


def test_the_servers_name_the_policy_as_the_engine_knows_it(monkeypatch) -> None:
    """The adapter's name on local engines with per-request LoRA, the base model plus a URI on an external service."""
    cfg = main_harbor_skycap.HarborSkycapConfig()
    cfg.generator.inference_engine.served_model_name = "base"
    settings, external = _started(monkeypatch, cfg)
    assert settings["model"] == "base" and external is None

    cfg.trainer.strategy = "megatron"
    cfg.trainer.policy.model.lora.rank = 16
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = False
    assert _started(monkeypatch, cfg)[0]["model"] == "skyrl-lora"

    engine = cfg.generator.inference_engine
    engine.served_model_name, engine.external_generate_api = "org/base", "completions"
    engine.external_api_key_env, cfg.trainer.policy.model.lora.sync_mode = "SOME_KEY", "uri"
    settings, external = _started(monkeypatch, cfg)
    assert settings["model"] == "org/base" and "api_key" not in settings
    assert (external.api_key_env, external.lora_uri_field) == ("SOME_KEY", LORA_FIELD)
