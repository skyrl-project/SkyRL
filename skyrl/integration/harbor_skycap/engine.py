"""SkyRL's ``/skyrl/v1/generate``, as a skycap token-in/token-out engine.

It is vLLM's generate wire with three differences, all SkyRL's:

- the path, and a router that keeps per-session state, released at
  ``/finish_session`` when a trajectory ends;
- routed experts and sampler support come back as packed
  ``{data, shape, dtype}`` envelopes, decoded with the same functions
  ``RemoteInferenceClient`` uses, so the two readers can't drift;
- sampler support is asked for with ``return_sample_support`` and comes back
  as CSR rows of at most ``top_k`` IDs; with ``sample_support_logprobs``
  (score centering), each ID also carries the sampler's logprob.

skycap sends the trajectory id as ``X-Session-ID``, so the router's session and
the trajectory are the same one.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import aiohttp
import orjson

from skycap.tokens.engine import EngineError, EngineOutput, VLLMEngine
from skyrl.backends.skyrl_train.inference_servers.generate_wire import (
    PackedField,
    decode_packed_routed_experts,
    decode_packed_sample_support,
)
from skyrl.backends.skyrl_train.utils import external_completions_utils


class SkyRLEngine(VLLMEngine):
    name = "skyrl"
    generate_path = "/skyrl/v1/generate"
    release_path = "/finish_session"

    def __init__(self, *, sample_support_logprobs: bool = False) -> None:
        self.sample_support_logprobs = sample_support_logprobs

    def request(self, *, sampling_mask: bool, **kwargs: Any) -> dict[str, Any]:
        body = super().request(sampling_mask=sampling_mask, **kwargs)
        if sampling_mask:
            body["return_sample_support"] = True
            if self.sample_support_logprobs:
                body["return_sample_support_logprobs"] = True
        return body

    def _side_channels(self, choice: Mapping[str, Any], output: EngineOutput) -> None:
        routed = choice.get(PackedField.ROUTED_EXPERTS)
        support = choice.get(PackedField.ROLLOUT_SAMPLE_SUPPORT)
        support_logprobs = choice.get(PackedField.ROLLOUT_SAMPLE_SUPPORT_LOGPROBS)
        try:
            if routed is not None:
                output.routed_experts = decode_packed_routed_experts(routed)
            rows = decode_packed_sample_support(support, support_logprobs) if support is not None else None
        except (TypeError, ValueError) as error:
            raise EngineError(f"unreadable side channel: {error}") from error
        if rows is not None:
            if len(rows) != len(output.completion_ids):
                raise EngineError(f"{len(rows)} sample-support rows for {len(output.completion_ids)} tokens")
            if self.sample_support_logprobs and rows.logprobs is None:
                raise EngineError("sample support came back without the sampler's member logprobs")
            spans = list(zip(rows.offsets[:-1], rows.offsets[1:]))
            output.sampling_mask = [rows.token_ids[a:b].tolist() for a, b in spans]
            if rows.logprobs is not None:
                output.sampling_mask_logprobs = [rows.logprobs[a:b].tolist() for a, b in spans]


class CompletionsEngine(VLLMEngine):
    """An external service's OpenAI ``/v1/completions``, with token-id prompts.

    It is what ``RemoteGenerateClient`` does with ``external_generate_api=completions``: the same request body, answer
    checks and retries. ``lora_uri`` is the adapter that requests name from now on; None samples the base model.
    """

    name = "completions"
    generate_path = "/v1/completions"
    release_path = None
    routes_from_supported = False

    def __init__(self, *, extra_body: Mapping[str, Any] | None = None, lora_uri_field: str | None = None) -> None:
        self.extra_body = dict(extra_body or {})
        self.lora_uri_field = lora_uri_field
        self.lora_uri: str | None = None

    def request(
        self,
        *,
        prompt_ids: Sequence[int],
        sampling: Mapping[str, Any],
        model: str | None,
        cache_salt: str | None,
        sampling_mask: bool,
        routes_from: int = 0,
        features: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if sampling_mask or features:
            raise ValueError("/v1/completions returns no sampler support and takes no image features")
        return external_completions_utils.completions_payload(
            prompt_token_ids=prompt_ids,
            sampling_params={
                **{key: value for key, value in sampling.items() if key in self.sampling_keys},
                "logprobs": 1,
            },
            model=model,
            cache_salt=cache_salt,
            extra_body=self.extra_body,
            lora_uri=self.lora_uri,
            lora_uri_field=self.lora_uri_field,
        )

    async def send(
        self, session: aiohttp.ClientSession, url: str, *, body: Mapping[str, Any], headers: Mapping[str, str]
    ) -> tuple[int, bytes]:
        data = orjson.dumps(body)
        answer = b""

        async def attempt() -> external_completions_utils.RawAnswer:
            nonlocal answer
            async with session.post(
                url, data=data, headers=headers, timeout=external_completions_utils.ATTEMPT_TIMEOUT
            ) as up:
                answer = await up.read()
                return up.status, up.headers, answer

        try:
            await external_completions_utils.request_completion(attempt, logprobs_requested=True)
        except external_completions_utils.RequestRejected as error:
            return error.status, error.message.encode()
        except (external_completions_utils.ExternalCompletionsError, ValueError) as error:
            raise EngineError(str(error)) from error
        return 200, answer

    def parse(self, body: Any, *, routes_from: int = 0) -> EngineOutput:
        # `send` returned a complete answer, so this only reads it.
        completion = external_completions_utils.read_completion(200, orjson.dumps(body), logprobs_requested=True)
        return EngineOutput(
            completion_ids=[int(token) for token in completion.token_ids],
            logprobs=[float(value) for value in completion.logprobs or ()],
            finish_reason=completion.finish_reason,
        )
