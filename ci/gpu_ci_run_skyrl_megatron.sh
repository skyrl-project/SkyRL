#!/usr/bin/env bash
set -xeuo pipefail

export CI=true
# Prepare datasets used in tests.
uv run --isolated --extra megatron examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k"

test_root=tests/backends/skyrl_train/gpu/gpu_ci
case "${1:-all}" in
    megatron_dir)
        # The fused log-prob tests compile many Triton kernels in the pytest process. The kernels stay on GPU 0 until the
        # process exits, and test_megatron_vlm_init.py needs that memory. So these tests get their own process.
        # Run both parts even if the first one fails.
        status=0
        uv run --isolated --extra dev --extra megatron pytest -s -m megatron \
            "$test_root"/megatron/test_fused_linear_logprob*.py || status=$?
        uv run --isolated --extra dev --extra megatron pytest -s "$test_root/megatron" -m megatron \
            --ignore-glob="*/test_fused_linear_logprob*.py" || status=$?
        exit "$status"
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
