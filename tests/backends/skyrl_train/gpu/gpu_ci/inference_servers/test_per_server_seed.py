"""
Two vLLM engines given the same prompts in the same order must not return the same samples.

vLLM seeds each engine's sampler from ``--seed``. Requests without a per-request seed take their
randomness from that sampler: on the GPU model runner (vLLM 0.35, ``vllm/v1/worker/gpu/sample/
states.py``) each request draws its seed from the worker's ``np.random``, which is seeded from
``--seed``, and the Gumbel noise depends only on that seed, the position and the token. Engines
started with the same seed therefore return identical samples for the k-th identical request.
SkyRL's rollouts carry no per-request seed, so every server must start with its own.

This test sends the same prompts to each engine's server directly (not through the router, so
each engine sees the same request order) and checks that the k-th samples differ.

Run (2 GPUs):
uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/inference_servers/test_per_server_seed.py -m vllm -v -s
"""

from http import HTTPStatus

import pytest
import requests

from skyrl.train.config import SkyRLTrainConfig
from tests.backends.skyrl_train.gpu.utils import InferenceEngineState

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NUM_ENGINES = 2
NUM_REQUESTS = 4
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."


@pytest.mark.vllm
def test_engines_sample_differently_for_the_same_prompt(ray_init_fixture):
    cfg = SkyRLTrainConfig()
    cfg.trainer.seed = 42  # shared by every server before the fix
    cfg.trainer.policy.model.path = MODEL
    cfg.trainer.critic.model.path = ""
    cfg.trainer.placement.colocate_all = False
    cfg.generator.inference_engine.num_engines = NUM_ENGINES
    cfg.generator.inference_engine.tensor_parallel_size = 1
    cfg.generator.inference_engine.run_engines_locally = True

    with InferenceEngineState.create(
        cfg=cfg,
        use_local=True,
        backend="vllm",
        model=MODEL,
        gpu_memory_utilization=0.5,
        engine_init_kwargs={"max_model_len": 1024, "enforce_eager": True},
    ) as engines:
        assert len(engines.client.server_urls) == NUM_ENGINES
        samples = {url: [] for url in engines.client.server_urls}
        # Sequential, alternating requests: the k-th request is the same on every engine.
        for _ in range(NUM_REQUESTS):
            for url in engines.client.server_urls:
                response = requests.post(
                    f"{url}/v1/completions",
                    json={"model": MODEL, "prompt": PROMPT, "max_tokens": 48, "temperature": 1.0, "top_p": 1.0},
                    timeout=120,
                )
                assert response.status_code == HTTPStatus.OK, response.text
                samples[url].append(response.json()["choices"][0]["text"])

    first, second = samples.values()
    for url, texts in samples.items():
        print(f"{url}: {texts}")
    assert len(set(first)) > 1, "one engine returned the same sample every time; sampling is not random"
    identical = [k for k, (a, b) in enumerate(zip(first, second)) if a == b]
    assert not identical, f"requests {identical} returned the same sample on both engines"
