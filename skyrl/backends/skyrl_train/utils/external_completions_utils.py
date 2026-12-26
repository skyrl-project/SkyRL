"""One ``/v1/completions`` request to an external service: send it, check the answer, and retry what can recover.

The service can be reached through a proxy such as OpenRouter. A failure is then not always an HTTP error: OpenRouter
sends the 200 when the provider accepts the request, and reports a later failure only in the body, possibly next to
partial output (https://openrouter.ai/docs/api-reference/errors). So every answer is checked here, and only a complete
one is returned. The output of a failed attempt is dropped.
"""

import asyncio
import email.utils
import logging
import random
import time
from dataclasses import dataclass
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import aiohttp
import orjson

logger = logging.getLogger(__name__)

RETRY_BUDGET_S = 900.0
"""Time after the first failure during which a request is sent again. A rolling upgrade of a service takes minutes."""
MAX_ATTEMPTS = 30
MAX_EMPTY_ANSWERS = 3
"""Attempts that may end with no tokens. A normal answer has at least the end-of-sequence token."""
BACKOFF_BASE_S = 2.0
BACKOFF_MAX_S = 60.0
RETRY_AFTER_MAX_S = 120.0
ATTEMPT_TIMEOUT = aiohttp.ClientTimeout(total=3600, sock_connect=30)
"""One attempt covers a whole generation, because the answer is not streamed."""

# (HTTP status, response headers, raw body)
RawAnswer = Tuple[int, Mapping[str, str], bytes]


@dataclass
class Completion:
    """A complete answer. ``logprobs`` is None if the request did not ask for them."""

    token_ids: List[int]
    logprobs: Optional[List[float]]
    finish_reason: str
    raw_response: Dict[str, Any]


class RequestRejected(Exception):
    """The service refuses the request itself (a 4xx, also inside a 200 body). The same request fails again."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(status, message)
        self.status = status
        self.message = message


class ExternalCompletionsError(RuntimeError):
    """A request still failed when its retries were used up."""


class _AttemptFailed(Exception):
    """This attempt failed in a way that another attempt can fix."""

    def __init__(self, reason: str, *, status: Optional[int] = None, empty: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.empty = empty


def _is_retryable(code: Optional[int]) -> bool:
    return code is None or code in (408, 429) or not 400 <= code < 500


def _error_code_and_message(error: Any) -> Tuple[Optional[int], str]:
    """The numeric code (None if absent or not a number) and the message of a body's ``error`` value."""
    if not isinstance(error, dict):
        return None, str(error)
    try:
        code = int(error.get("code"))
    except (TypeError, ValueError):
        code = None
    return code, str(error.get("message") or error)


def _raise_error(code: Optional[int], message: str, status: int) -> None:
    if _is_retryable(code):
        raise _AttemptFailed(f"error code={code} message={message[:500]!r}", status=status)
    raise RequestRejected(code, message)


def _token_id_from_string(token: Any) -> int:
    """The id in a ``"token_id:<id>"`` token string (vLLM ``return_tokens_as_token_ids``)."""
    if not isinstance(token, str) or not token.startswith("token_id:"):
        raise ValueError(f"Expected a 'token_id:<id>' token string, got {token!r}")
    return int(token[len("token_id:") :])


def read_completion(status: int, raw: bytes, *, logprobs_requested: bool) -> Completion:
    """The completion in an answer, or the reason why there is none.

    Raises ``_AttemptFailed`` for a failure that a retry can fix, ``RequestRejected`` for one that it cannot, and
    ``ValueError`` if the service does not return the token ids and logprobs that training needs.
    """
    try:
        body = orjson.loads(raw)
    except orjson.JSONDecodeError:
        body = None
    if status != 200:
        error = body.get("error", body) if isinstance(body, dict) else raw[:500].decode(errors="replace")
        # The HTTP status decides, not a code in the body.
        _raise_error(status, _error_code_and_message(error)[1], status)
    if not isinstance(body, dict):
        raise _AttemptFailed(f"the body is not a JSON object: {raw[:500]!r}", status=status)

    choices = body.get("choices") or []
    choice = choices[0] if choices else {}
    error = body.get("error") or choice.get("error")
    if error:
        _raise_error(*_error_code_and_message(error), status)
    if not choice:
        raise _AttemptFailed("the answer has no choices", status=status)
    finish_reason = choice.get("finish_reason")
    if finish_reason not in ("stop", "length"):
        # "error" and "abort" mean that the output is partial.
        raise _AttemptFailed(f"finish_reason={finish_reason!r}", status=status)

    logprobs = choice.get("logprobs") or {}
    token_ids = choice.get("token_ids")
    if token_ids is None and logprobs.get("tokens") is not None:
        token_ids = [_token_id_from_string(token) for token in logprobs["tokens"]]
    if token_ids is None and choice.get("text"):
        raise ValueError(
            "/v1/completions returned no token ids: the response needs choices[0].token_ids, "
            "or 'token_id:<id>' strings in logprobs.tokens"
        )
    if not token_ids:
        raise _AttemptFailed(f"no tokens with finish_reason={finish_reason!r}", status=status, empty=True)

    token_logprobs = logprobs.get("token_logprobs")
    if logprobs_requested:
        num_logprobs = sum(value is not None for value in token_logprobs or [])
        if num_logprobs != len(token_ids) or len(token_logprobs) != len(token_ids):
            raise ValueError(f"/v1/completions returned {num_logprobs} logprobs for {len(token_ids)} tokens")
    return Completion(
        token_ids=list(token_ids),
        logprobs=list(token_logprobs) if logprobs_requested else None,
        finish_reason=finish_reason,
        raw_response=body,
    )


def _retry_after_seconds(headers: Mapping[str, str]) -> Optional[float]:
    """The ``Retry-After`` header (seconds or an HTTP date) as seconds from now, capped."""
    value = headers.get("Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError):
            return None
    return min(max(seconds, 0.0), RETRY_AFTER_MAX_S)


def _wait_seconds(attempt: int, headers: Mapping[str, str]) -> float:
    """Exponential backoff with jitter, so that concurrent requests do not come back together."""
    backoff = min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** (attempt - 1)) * random.uniform(0.5, 1.0)
    retry_after = _retry_after_seconds(headers)
    return backoff if retry_after is None else retry_after + random.uniform(0.0, BACKOFF_BASE_S)


def _merge_body(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``base`` with ``extra`` merged in; nested dictionaries merge key by key."""
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_body(merged[key], value)
        else:
            merged[key] = value
    return merged


def _set_dotted(body: Dict[str, Any], dotted_path: str, value: Any) -> None:
    """Set ``body[a][b][c] = value`` for ``dotted_path="a.b.c"``, creating the dictionaries on the way."""
    *parents, leaf = dotted_path.split(".")
    node = body
    for key in parents:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[leaf] = value


def completions_payload(
    *,
    prompt_token_ids: Sequence[int],
    sampling_params: Mapping[str, Any],
    model: Optional[str],
    cache_salt: Optional[str] = None,
    extra_body: Optional[Mapping[str, Any]] = None,
    lora_uri: Optional[str] = None,
    lora_uri_field: Optional[str] = None,
) -> Dict[str, Any]:
    """The ``/v1/completions`` body for a token-id prompt, with token ids and logprobs asked for in the answer.

    vLLM's completions request takes the sampling parameters as top-level fields, so they are copied into the body as
    they are. A ``logprobs`` request is sent as at least 1: the OpenAI API (and OpenRouter) counts top alternatives
    from 1, and ``token_logprobs`` holds the sampled token's logprob for any value. ``extra_body`` is merged in, and
    ``lora_uri`` goes to the dotted body path ``lora_uri_field``.
    """
    payload: Dict[str, Any] = {
        **sampling_params,
        "prompt": list(prompt_token_ids),
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    if model is not None:
        payload["model"] = model
    if payload.get("logprobs") is not None:
        payload["logprobs"] = max(1, int(payload["logprobs"]))
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    payload = _merge_body(payload, dict(extra_body or {}))
    if lora_uri is not None:
        if not lora_uri_field:
            raise ValueError("lora_uri needs lora_uri_field")
        _set_dotted(payload, lora_uri_field, lora_uri)
    return payload


async def request_completion(send: Callable[[], Awaitable[RawAnswer]], *, logprobs_requested: bool) -> Completion:
    """Call ``send`` until it gives a complete answer.

    Raises :class:`RequestRejected` or ``ValueError`` at once for a failure that a retry cannot fix, and
    :class:`ExternalCompletionsError` when the attempts or the time are used up.
    """
    first_failure = None
    num_empty = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        headers: Mapping[str, str] = {}
        try:
            status, headers, raw = await send()
            return read_completion(status, raw, logprobs_requested=logprobs_requested)
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as exc:
            failure, cause = _AttemptFailed(f"{type(exc).__name__}: {exc}"), exc
        except _AttemptFailed as exc:
            failure = cause = exc

        now = time.monotonic()
        first_failure = now if first_failure is None else first_failure
        num_empty += failure.empty
        wait = _wait_seconds(attempt, headers)
        give_up = (
            attempt == MAX_ATTEMPTS or num_empty == MAX_EMPTY_ANSWERS or now - first_failure + wait > RETRY_BUDGET_S
        )
        details = f"status={failure.status} request_id={headers.get('X-Request-ID')} {failure.reason}"
        if give_up:
            raise ExternalCompletionsError(
                f"/v1/completions failed {attempt} times in {now - first_failure:.0f}s, last failure: {details}"
            ) from cause
        logger.warning(f"/v1/completions attempt {attempt} failed, next in {wait:.1f}s: {details}")
        await asyncio.sleep(wait)
    raise AssertionError("unreachable")
