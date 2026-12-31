#!/usr/bin/env bash
set -xeuo pipefail

export CI=true
# Prepare datasets used in tests.
uv run --isolated --extra megatron examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k"

test_root=tests/backends/skyrl_train/gpu/gpu_ci
case "${1:-all}" in
    megatron_worker)
        # The slowest file of megatron/ and the fused log-prob tests: about half of the run time of that directory.
        # The fused log-prob tests compile many Triton kernels in the pytest process. The kernels stay on GPU 0 until the
        # process exits, and other tests need that memory. So these tests get their own process.
        # Run both parts even if the first one fails.
        status=0
        uv run --isolated --extra dev --extra megatron pytest -s -m megatron \
            "$test_root"/megatron/test_fused_linear_logprob*.py || status=$?
        uv run --isolated --extra dev --extra megatron pytest -s -m megatron \
            "$test_root/megatron/test_megatron_worker.py" || status=$?
        exit "$status"
        ;;
    megatron_dir)
        # The rest of megatron/. A new test file there goes to this shard by default.
        uv run --isolated --extra dev --extra megatron pytest -s "$test_root/megatron" -m megatron \
            --ignore-glob="*/test_fused_linear_logprob*.py" --ignore="$test_root/megatron/test_megatron_worker.py"
        ;;
    other)
        uv run --isolated --extra dev --extra megatron pytest -s "$test_root" -m megatron --ignore="$test_root/megatron"
        ;;
    all)
        uv run --isolated --extra dev --extra megatron pytest -s "$test_root" -m megatron
        ;;
    *)
        echo "Unknown Megatron CI shard: $1" >&2
        exit 2
        ;;
esac
