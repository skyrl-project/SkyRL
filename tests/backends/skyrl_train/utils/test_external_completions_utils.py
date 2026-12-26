"""Failures of an external ``/v1/completions`` service, against a local HTTP server."""

import asyncio
import email.utils
import pickle
import time

import pytest
import pytest_asyncio
from aiohttp import web

from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    InferenceServerHTTPError,
    RemoteGenerateClient,
)
from skyrl.backends.skyrl_train.utils import external_completions_utils
from skyrl.backends.skyrl_train.utils.external_completions_utils import (
    ExternalCompletionsError,
)


def _choice(token_ids=(7, 8), logprobs=(-0.5, -0.25), finish_reason="stop", **extra):
    return {
        "token_ids": token_ids,
        "logprobs": {"token_logprobs": logprobs},
        "finish_reason": finish_reason,
        **extra,
    }


GOOD = {"choices": [_choice()]}
PARTIAL = {"token_ids": [1], "logprobs": [-9.0]}


def _json(body, status=200, headers=None):
    return lambda: web.json_response(body, status=status, headers=headers)


def _text(text, status):
    return lambda: web.Response(text=text, status=status)


class _Service:
    """Gives the listed answers in order. The last one repeats."""

    def __init__(self):
        self.answers, self.requests = [], []

    async def handle(self, request):
        self.requests.append((await request.read(), dict(request.headers)))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if answer == "disconnect":
            request.transport.close()
            return web.Response()
        if answer == "hang":
            await asyncio.sleep(5)
        return answer() if callable(answer) else web.Response()


@pytest_asyncio.fixture
async def service(monkeypatch):
    monkeypatch.setattr(external_completions_utils, "BACKOFF_BASE_S", 0)
    monkeypatch.setenv("TEST_INFERENCE_KEY", "secret-value")
    service = _Service()
    app = web.Application()
    app.router.add_post("/v1/completions", service.handle)
    runner = web.AppRunner(app, shutdown_timeout=0)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    service.client = RemoteGenerateClient(
        proxy_url=f"http://127.0.0.1:{port}", generate_api="completions", api_key_env="TEST_INFERENCE_KEY"
    )
    yield service
    await service.client.aclose()
    await runner.cleanup()


async def _generate(service):
    return await service.client.generate(
        prompt_token_ids=[1], sampling_params={"logprobs": 0}, session_id=None, model="m"
    )


RETRIED = {
    "408": _json({"error": {"message": "x"}}, 408),
    "429": _json({"error": {"message": "x"}}, 429),
    "500": _json({"error": {"message": "x"}}, 500),
    "503_html": _text("<html>upgrading</html>", 503),
    "disconnect": "disconnect",
    "200_not_json": _text("<html>", 200),
    "200_only_error": _json({"error": {"code": 502, "message": "provider failed"}}),
    "200_error_429": _json({"error": {"code": "429", "message": "x"}}),
    "200_error_without_code": _json({"error": {"message": "x"}}),
    "200_error_as_text": _json({"error": "x"}),
    "200_choice_error": _json({"choices": [_choice(**PARTIAL, error={"code": 502, "message": "x"})]}),
    "200_finish_error": _json({"choices": [_choice(**PARTIAL, finish_reason="error")]}),
    "200_finish_abort": _json({"choices": [_choice(**PARTIAL, finish_reason="abort")]}),
    "200_no_choices": _json({"choices": []}),
    "200_no_tokens": _json({"choices": [_choice([], [])]}),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", RETRIED.values(), ids=RETRIED.keys())
async def test_retries_and_does_not_return_the_failed_output(service, failure):
    service.answers = [failure, _json(GOOD)]
    result = await _generate(service)
    assert (result.response_ids, result.response_logprobs, result.stop_reason) == ([7, 8], [-0.5, -0.25], "stop")
    assert len(service.requests) == 2
    assert service.requests[0][0] == service.requests[1][0]


@pytest.mark.asyncio
async def test_retries_after_a_timeout(service, monkeypatch):
    monkeypatch.setattr(
        external_completions_utils, "ATTEMPT_TIMEOUT", external_completions_utils.aiohttp.ClientTimeout(total=0.2)
    )
    service.answers = ["hang", _json(GOOD)]
    assert (await _generate(service)).response_ids == [7, 8]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
@pytest.mark.parametrize("in_body", [False, True])
async def test_a_rejected_request_is_not_retried(service, status, in_body):
    error = {"error": {"code": status, "message": "no such adapter"}}
    service.answers = [_json(error, 200 if in_body else status)]
    with pytest.raises(InferenceServerHTTPError, match="no such adapter") as exc_info:
        await _generate(service)
    assert exc_info.value.status == status
    assert len(service.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice, match",
    [
        ({"text": "x", "finish_reason": "stop"}, "returned no token ids"),
        (_choice([7, 8], [-0.5]), "1 logprobs for 2 tokens"),
        (_choice([7, 8], [-0.5, None]), "1 logprobs for 2 tokens"),
        (_choice([7, 8], None), "0 logprobs for 2 tokens"),
    ],
    ids=["no_token_ids", "too_few_logprobs", "null_logprob", "no_logprobs"],
)
async def test_an_answer_without_the_training_fields_is_not_retried(service, choice, match):
    service.answers = [_json({"choices": [choice]})]
    with pytest.raises(ValueError, match=match):
        await _generate(service)
    assert len(service.requests) == 1


@pytest.mark.asyncio
async def test_empty_answers_end_the_retries_early(service):
    service.answers = [_json({"choices": [_choice([], [])]})]
    with pytest.raises(ExternalCompletionsError, match="failed 3 times.*no tokens"):
        await _generate(service)
    assert len(service.requests) == 3


@pytest.mark.asyncio
async def test_gives_up_after_the_attempts_with_the_last_failure(service, monkeypatch, caplog):
    monkeypatch.setattr(external_completions_utils, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(external_completions_utils.logger, "propagate", True)
    service.answers = [_json({"error": {"message": "load failed"}}, 500, {"X-Request-ID": "req-1"})]
    with caplog.at_level("WARNING", logger=external_completions_utils.logger.name):
        with pytest.raises(ExternalCompletionsError, match="3 times.*status=500 request_id=req-1.*load failed") as info:
            await _generate(service)
    assert len(service.requests) == 3
    assert "request_id=req-1" in caplog.text
    # The key goes to the service, but not to the log or the error.
    assert service.requests[0][1]["Authorization"] == "Bearer secret-value"
    assert "secret-value" not in caplog.text + str(info.value)
    # Ray pickles the error to send it to the driver.
    assert str(pickle.loads(pickle.dumps(info.value))) == str(info.value)


@pytest.mark.asyncio
async def test_waits_as_retry_after_says_and_stops_at_the_time_budget(service, monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(external_completions_utils.asyncio, "sleep", sleep)
    service.answers = [_json({}, 429, {"Retry-After": "7"}), _json(GOOD)]
    await _generate(service)
    assert waits == [7]

    monkeypatch.setattr(external_completions_utils, "RETRY_BUDGET_S", 5)
    service.answers = [_json({}, 429, {"Retry-After": "7"})]
    with pytest.raises(ExternalCompletionsError, match="failed 1 times"):
        await _generate(service)


def test_retry_after_forms():
    seconds = external_completions_utils._retry_after_seconds
    assert seconds({}) is None
    assert seconds({"Retry-After": "soon"}) is None
    assert seconds({"Retry-After": "100000"}) == external_completions_utils.RETRY_AFTER_MAX_S
    assert 25 < seconds({"Retry-After": email.utils.formatdate(time.time() + 30, usegmt=True)}) <= 30


def test_backoff_grows_to_its_maximum():
    for attempt, longest in [(1, 2), (2, 4), (5, 32), (20, 60)]:
        assert longest / 2 <= external_completions_utils._wait_seconds(attempt, {}) <= longest
