# FIPO on GSM8K

Train Qwen2.5-1.5B-Instruct with the [FIPO](https://arxiv.org/abs/2603.19835) policy loss. The [shared GSM8K launcher](../../gsm8k/run_gsm8k.sh) uses FSDP with four colocated GPUs and GRPO advantages. SkyRL defaults to `prompt_mean` reduction and leaves group standard deviation normalization off.

## Quick Start

From the repository root, prepare the data and launch training with console logging.

```bash
uv run --isolated examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k"
LOGGER=console bash examples/train/algorithms/fipo/run_fipo_gsm8k.sh
```

For Weights & Biases, export `WANDB_API_KEY` and omit `LOGGER=console`. The default half-life is 32 tokens and the influence weights are clipped to [1.0, 1.2] before the safety clamp. Pass overrides at the end of the command to change the half-life or other [FIPO options](../../../../docs/content/docs/algorithms/fipo.mdx).

```bash
LOGGER=console bash examples/train/algorithms/fipo/run_fipo_gsm8k.sh trainer.algorithm.fipo.decay_rate=16
```
