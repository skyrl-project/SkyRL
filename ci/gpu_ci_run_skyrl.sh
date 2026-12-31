#!/usr/bin/env bash
set -xeuo pipefail

export CI=true
# Prepare datasets used in tests.
uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
uv run examples/train/search/searchr1_dataset.py --local_dir $HOME/data/searchR1 --split test

# CI runs the `engines` and `other` shards as separate jobs. Together they cover the same tests as `all`. A new test
# file at the top level of gpu_ci/ goes to `other` by default. Keep the two shards at a similar run time.
test_root=tests/backends/skyrl_train/gpu/gpu_ci
engine_tests=(
    "$test_root/inference_servers"
    "$test_root/integrations"
    "$test_root/patches"
    "$test_root/test_policy_local_engines_e2e.py"
    "$test_root/test_skyrl_gym_generator.py"
)

# Run all non-megatron tests
run_tests() {
    uv run --directory . --isolated --extra dev --extra fsdp pytest -s "$@" -m "not (integrations or megatron or mooncake)" --ignore="$test_root/megatron" --ignore="$test_root/patches/megatron"
}

# Mooncake-backed tests need the `mooncake` extra (mooncake-transfer-engine), which is
# not part of the default env above, so they run as a separate invocation.
run_mooncake_tests() {
    uv run --directory . --isolated --extra dev --extra fsdp --extra mooncake pytest -s "$test_root" -m "mooncake" --ignore="$test_root/megatron" --ignore="$test_root/patches/megatron"
}

case "${1:-all}" in
    engines)
        run_tests "${engine_tests[@]}"
        ;;
    other)
        run_tests "$test_root" "${engine_tests[@]/#/--ignore=}"
        run_mooncake_tests
        ;;
    all)
        run_tests "$test_root"
        run_mooncake_tests
        ;;
    *)
        echo "Unknown SkyRL GPU CI shard: $1" >&2
        exit 2
        ;;
esac

## TODO: enable integrations
# # Run tests for "integrations" folder
# if add_integrations=$(uv add --active wordle --index https://hub.primeintellect.ai/will/simple/ 2>&1); then
#     echo "Running integration tests"
#     uv run --isolated --with verifiers@git+https://github.com/PrimeIntellect-ai/verifiers.git@15f68 -- python integrations/verifiers/prepare_dataset.py --env_id will/wordle
#     uv run --directory . --isolated --extra dev --extra vllm --with verifiers@git+https://github.com/PrimeIntellect-ai/verifiers.git@15f68 pytest -s tests/gpu/gpu_ci/ -m "integrations"
# else 
#     echo "Skipping integrations tests. Failed to execute uv add command"
#     echo "$add_integrations"
# fi
