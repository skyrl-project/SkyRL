#!/usr/bin/env bash
# Colocated FIPO training and generation for Qwen2.5-1.5B-Instruct on GSM8K.

# uv run --isolated examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k"
# LOGGER=console bash examples/train/algorithms/fipo/run_fipo_gsm8k.sh

bash examples/train/gsm8k/run_gsm8k.sh \
  trainer.algorithm.policy_loss_type="fipo" \
  trainer.run_name="fipo_gsm8k" \
  "$@"
