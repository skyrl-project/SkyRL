#!/usr/bin/env bash
set -xuo pipefail

export CI=true

# Usage: ci/gpu_ci_run_h100.sh [models|logprobs|other|all]
#
# The full H100 suite takes ~8 h on one 4xH100 node, longer than the 4.5 h run timeout in
# .github/workflows/gpu_ci_h100.yaml, so the workflow runs three shards as separate jobs, one
# after the other:
#   models   -- test_megatron_models.py (~3.5 h)
#   logprobs -- router replay, LoRA, VLM and long-context log-prob files (~2.75 h)
#   other    -- FSDP + the remaining Megatron files (~2 h)
# `all` (the default) runs the three, in order, in one job. Add a new test file to `other`. When
# a shard gets near 4 h, move files to another shard.
shard="${1:-all}"
case "$shard" in
    models | logprobs | other | all) ;;
    *)
        echo "Unknown H100 CI shard: $shard" >&2
        exit 2
        ;;
esac

# Prepare datasets used in tests (Megatron test uses gsm8k env_class).
uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k || exit $?

test_root=tests/backends/skyrl_train/gpu/gpu_ci

# Run every suite in the shard even if an earlier one fails, so one failure doesn't hide
# the rest of the shard's results; exit non-zero if any of them failed.
status=0
run() {
    "$@" || status=$?
}

if [[ "$shard" == models || "$shard" == all ]]; then
    run uv run --directory . --isolated --extra dev --extra megatron pytest -s -vvv -m h100 \
        "$test_root/megatron/test_megatron_models.py"
fi

if [[ "$shard" == logprobs || "$shard" == all ]]; then
    run uv run --directory . --isolated --extra dev --extra megatron pytest -s -vvv -m h100 \
        "$test_root/megatron/test_router_replay.py" \
        "$test_root/megatron/test_kimi_k25_bridge.py" \
        "$test_root/megatron/test_megatron_lora_models.py" \
        "$test_root/megatron/test_megatron_vlm_init.py" \
        "$test_root/megatron/test_qwen38_qsa_long_context.py"
fi

if [[ "$shard" == other || "$shard" == all ]]; then
    # FSDP h100 tests.
    run uv run --directory . --isolated --extra dev --extra fsdp pytest -s -vvv -m h100 \
        "$test_root/test_policy_local_engines_e2e.py"
    # Remaining Megatron h100 tests.
    run uv run --directory . --isolated --extra dev --extra megatron pytest -s -vvv -m h100 \
        "$test_root/megatron/test_mtp_draft_loss_tp_pp_cp.py" \
        "$test_root/megatron/test_mtp_first_depth_kv.py" \
        "$test_root/megatron/test_mtp_train_depths.py" \
        "$test_root/megatron/test_mhc_full_recompute_parallel.py" \
        "$test_root/patches/megatron/test_triton_kernels_int64_offsets.py" \
        "$test_root/patches/megatron/test_dsa_cudnn_causal_offsets.py" \
        "$test_root/patches/megatron/mcore_ext/test_mhc_full_recompute.py"
    # The MTP weight-sync case of test_megatron_worker.py (the file's only h100 test). Its sharded_rdt sync needs
    # libfabric >= 2.6.0amzn1.0 in the CI image (issue 2850).
    run uv run --directory . --isolated --extra dev --extra megatron pytest -s -vvv \
        -m h100 "$test_root/megatron/test_megatron_worker.py"
fi

exit "$status"
