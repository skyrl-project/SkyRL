#!/usr/bin/env bash
# Nightly Megatron model-parity tests (the `megatron_models_nightly` marker), split by hardware:
#   l4   -- rows without the h100 marker, on the l4_ci shape
#   h100 -- rows with the h100 marker, on 4xH100
set -xeuo pipefail

SHARD="${1:?usage: $0 <l4|h100>}"
case "$SHARD" in
    l4) MARKS="megatron_models_nightly and not h100" ;;
    h100) MARKS="megatron_models_nightly and h100" ;;
    *) echo "unknown shard: $SHARD (expected l4 or h100)" >&2; exit 2 ;;
esac

export CI=true
# Prepare datasets used in tests.
uv run --isolated --extra megatron examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k"
uv run --directory . --isolated --extra dev --extra megatron pytest -s tests/backends/skyrl_train/gpu/gpu_ci -m "$MARKS"
