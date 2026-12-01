"""Online pre-optimizer-step mismatch/health monitor and atomic STOP file handler.

Evaluates token-weighted trainer-vs-rollout logprob consistency BEFORE ``optimizer.step()``:
1. Single-step hard stop if ``logprob_mae > hard_stop_logprob_mae`` (default ``0.04``).
2. Single-step hard stop if ``clip_outlier_token_fraction > clip_outlier_token_fraction_max``
   (default ``0.05``, where clip window defaults to ``[log(0.80), log(1.28)]``).
3. Trend stop if 10-step window mean tail-KL contribution (over valid response tokens
   with ``|delta_logprob| > 1.0``) rises ``> 30%`` relative to the steps ``1..10``
   baseline for 2 consecutive 10-step windows.
4. Atomic ``STOP`` file clean exit checked after checkpoint/eval/mirror completion.
5. Token-weighted additive sums (``health/*_sum``) + exact max (``health/logprob_max_abs_max``)
   so microbatch & DP-rank reductions reconstruct exact global token-weighted rates.

Strictly model-agnostic and CPU unit-testable.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class MismatchHealthMonitorConfig:
    """Thresholds for online pre-optimizer-step mismatch & trend stopping."""

    enabled: bool = True
    target_logprob_mae: float = 0.02
    hard_stop_logprob_mae: float = 0.04
    clip_window_low: float = math.log(0.80)   # -0.22314355
    clip_window_high: float = math.log(1.28)  # +0.24686008
    clip_outlier_token_fraction_max: float = 0.05
    tail_kl_delta_threshold: float = 1.0
    tail_kl_window_size: int = 10
    tail_kl_relative_rise_limit: float = 0.30
    tail_kl_consecutive_windows: int = 2
    stop_file_path: Optional[str] = None
    diagnostic_dump_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if self.hard_stop_logprob_mae <= 0:
            raise ValueError(f"hard_stop_logprob_mae must be > 0, got {self.hard_stop_logprob_mae}")
        if not (0.0 < self.clip_outlier_token_fraction_max <= 1.0):
            raise ValueError(
                f"clip_outlier_token_fraction_max must be in (0, 1], got {self.clip_outlier_token_fraction_max}"
            )
        if self.tail_kl_window_size < 1:
            raise ValueError(f"tail_kl_window_size must be >= 1, got {self.tail_kl_window_size}")
        if self.tail_kl_consecutive_windows < 1:
            raise ValueError(
                f"tail_kl_consecutive_windows must be >= 1, got {self.tail_kl_consecutive_windows}"
            )


@dataclass
class HealthDecision:
    """Result of one pre-optimizer-step health evaluation."""

    step: int
    should_halt: bool
    reason: Optional[str] = None
    warning: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def compute_online_mismatch_metrics(
    old_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_window_low: float = math.log(0.80),
    clip_window_high: float = math.log(1.28),
    tail_kl_delta_threshold: float = 1.0,
) -> Dict[str, float]:
    """Compute signed/absolute logprob mismatch, clip-outlier fraction, tail-KL, and additive sums.

    Emits both per-microbatch rates AND additive token-weighted sums (``health/*_sum``)
    plus exact max (``health/logprob_max_abs_max``) so downstream microbatch/DP
    reductions reconstruct exact global token-weighted rates via
    :func:`reconstruct_token_weighted_health_metrics`.
    """
    valid = loss_mask.to(dtype=torch.bool)
    num_valid = int(valid.sum().item())
    if num_valid == 0:
        return {
            "health/abs_diff_sum": 0.0,
            "health/clip_outlier_count_sum": 0.0,
            "health/tail_kl_sum": 0.0,
            "health/tail_token_count_sum": 0.0,
            "health/valid_tokens_sum": 0.0,
            "health/logprob_max_abs_max": 0.0,
            "health/logprob_mae": 0.0,
            "health/logprob_p99_abs": 0.0,
            "health/logprob_max_abs": 0.0,
            "health/logprob_argmax_flat_idx": -1.0,
            "health/clip_outlier_token_fraction": 0.0,
            "health/tail_kl_contribution": 0.0,
            "health/tail_token_fraction": 0.0,
            "health/num_valid_tokens": 0.0,
        }

    diff_full = old_log_probs.float() - rollout_log_probs.float()
    abs_full = diff_full.abs()
    masked_abs_for_argmax = abs_full.masked_fill(~valid, -1.0)
    argmax_idx = int(masked_abs_for_argmax.reshape(-1).argmax().item())

    diff = diff_full[valid]
    abs_diff = diff.abs()

    abs_diff_sum = float(abs_diff.sum().item())
    logprob_mae = abs_diff_sum / float(num_valid)
    logprob_max_abs = float(abs_diff.max().item())
    logprob_p99_abs = float(torch.quantile(abs_diff, 0.99).item()) if num_valid > 1 else logprob_max_abs

    outlier_mask = (diff < clip_window_low) | (diff > clip_window_high)
    clip_outlier_count = float(outlier_mask.float().sum().item())
    clip_outlier_fraction = clip_outlier_count / float(num_valid)

    # Non-negative per-token KL estimator (expm1(d) - d >= 0 for all real d).
    clamped = diff.clamp(min=-20.0, max=20.0)
    token_kl = torch.expm1(clamped) - clamped
    tail_mask = abs_diff > tail_kl_delta_threshold
    tail_kl_sum = float((token_kl * tail_mask.float()).sum().item())
    tail_token_count = float(tail_mask.float().sum().item())
    tail_kl_contribution = tail_kl_sum / float(num_valid)
    tail_token_fraction = tail_token_count / float(num_valid)

    return {
        "health/abs_diff_sum": abs_diff_sum,
        "health/clip_outlier_count_sum": clip_outlier_count,
        "health/tail_kl_sum": tail_kl_sum,
        "health/tail_token_count_sum": tail_token_count,
        "health/valid_tokens_sum": float(num_valid),
        "health/logprob_max_abs_max": logprob_max_abs,
        "health/logprob_mae": logprob_mae,
        "health/logprob_p99_abs": logprob_p99_abs,
        "health/logprob_max_abs": logprob_max_abs,
        "health/logprob_argmax_flat_idx": float(argmax_idx),
        "health/clip_outlier_token_fraction": clip_outlier_fraction,
        "health/tail_kl_contribution": tail_kl_contribution,
        "health/tail_token_fraction": tail_token_fraction,
        "health/num_valid_tokens": float(num_valid),
    }


def reconstruct_token_weighted_health_metrics(metrics: Mapping[str, float]) -> Dict[str, float]:
    """Reconstruct exact token-weighted rates from summed microbatch/DP counters."""
    out = dict(metrics)
    valid_sum = out.get("health/valid_tokens_sum")
    if valid_sum is not None and valid_sum > 0.0:
        if "health/abs_diff_sum" in out:
            out["health/logprob_mae"] = float(out["health/abs_diff_sum"]) / float(valid_sum)
        if "health/clip_outlier_count_sum" in out:
            out["health/clip_outlier_token_fraction"] = (
                float(out["health/clip_outlier_count_sum"]) / float(valid_sum)
            )
        if "health/tail_kl_sum" in out:
            out["health/tail_kl_contribution"] = float(out["health/tail_kl_sum"]) / float(valid_sum)
        if "health/tail_token_count_sum" in out:
            out["health/tail_token_fraction"] = (
                float(out["health/tail_token_count_sum"]) / float(valid_sum)
            )
        out["health/num_valid_tokens"] = float(valid_sum)
    if "health/logprob_max_abs_max" in out:
        out["health/logprob_max_abs"] = float(out["health/logprob_max_abs_max"])
    return out


def write_atomic_stop_file(stop_file_path: str, *, stop_after_step: Optional[int] = None, reason: str = "") -> str:
    """Atomically create a ``STOP`` sentinel file via temp-file + ``os.replace``."""
    parent = os.path.dirname(os.path.abspath(stop_file_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{stop_file_path}.tmp.{os.getpid()}"
    payload: Dict[str, Any] = {}
    if stop_after_step is not None:
        payload["stop_after_step"] = int(stop_after_step)
    if reason:
        payload["reason"] = reason
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, stop_file_path)
    return stop_file_path


class OnlineMismatchHealthMonitor:
    """Stateful pre-optimizer-step health monitor and atomic STOP file watcher."""

    def __init__(self, config: Optional[MismatchHealthMonitorConfig] = None) -> None:
        self.config = config or MismatchHealthMonitorConfig()
        self._tail_kl_history: List[float] = []
        self._recorded_steps: set[int] = set()
        self._baseline_tail_kl_mean: Optional[float] = None
        self._consecutive_tail_kl_breaches: int = 0
        self._window_summaries: List[Dict[str, float]] = []

    @property
    def baseline_tail_kl_mean(self) -> Optional[float]:
        return self._baseline_tail_kl_mean

    @property
    def consecutive_tail_kl_breaches(self) -> int:
        return self._consecutive_tail_kl_breaches

    def evaluate_pre_optimizer_step(
        self,
        step: int,
        metrics: Mapping[str, float],
    ) -> HealthDecision:
        """Evaluate exact token-weighted online mismatch metrics BEFORE ``optimizer.step()``."""
        if not self.config.enabled:
            return HealthDecision(step=step, should_halt=False, metrics=dict(metrics))

        out_metrics = reconstruct_token_weighted_health_metrics(metrics)
        has_mae = ("health/logprob_mae" in out_metrics) or ("logprob_mae" in out_metrics)
        if not has_mae:
            reason = (
                f"Health monitor enabled at step {step} but required logprob mismatch metrics "
                "('health/logprob_mae' / 'health/abs_diff_sum') are missing"
            )
            logger.error(reason)
            return HealthDecision(step=step, should_halt=True, reason=reason, metrics=out_metrics)

        mae = float(out_metrics.get("health/logprob_mae", out_metrics.get("logprob_mae", 0.0)))
        outlier_frac = float(
            out_metrics.get(
                "health/clip_outlier_token_fraction",
                out_metrics.get("clip_outlier_token_fraction", 0.0),
            )
        )
        tail_kl = float(
            out_metrics.get(
                "health/tail_kl_contribution",
                out_metrics.get("tail_kl_contribution", 0.0),
            )
        )
        out_metrics["health/consecutive_tail_kl_breaches"] = float(self._consecutive_tail_kl_breaches)

        # 1. Single-step logprob_mae hard stop BEFORE optimizer.step().
        if math.isnan(mae) or math.isinf(mae) or mae > self.config.hard_stop_logprob_mae:
            reason = (
                f"Single-step hard stop before optimizer.step() at step {step}: "
                f"logprob_mae={mae:.6f} > {self.config.hard_stop_logprob_mae:.6f}"
            )
            logger.error(reason)
            return HealthDecision(step=step, should_halt=True, reason=reason, metrics=out_metrics)

        # 2. Single-step clip-outlier token fraction hard stop BEFORE optimizer.step().
        if (
            math.isnan(outlier_frac)
            or math.isinf(outlier_frac)
            or outlier_frac > self.config.clip_outlier_token_fraction_max
        ):
            reason = (
                f"Single-step hard stop before optimizer.step() at step {step}: "
                f"clip_outlier_token_fraction={outlier_frac:.6f} > "
                f"{self.config.clip_outlier_token_fraction_max:.6f}"
            )
            logger.error(reason)
            return HealthDecision(step=step, should_halt=True, reason=reason, metrics=out_metrics)

        # 3. 10-step window tail-KL trend stop (record once per logical step).
        if step not in self._recorded_steps:
            self._recorded_steps.add(step)
            self._tail_kl_history.append(tail_kl)
            w = self.config.tail_kl_window_size
            if len(self._tail_kl_history) % w == 0:
                window_mean = sum(self._tail_kl_history[-w:]) / float(w)
                window_idx = len(self._tail_kl_history) // w
                if self._baseline_tail_kl_mean is None:
                    self._baseline_tail_kl_mean = window_mean
                    self._window_summaries.append(
                        {"window_idx": float(window_idx), "mean_tail_kl": window_mean, "relative_rise": 0.0}
                    )
                else:
                    denom = max(self._baseline_tail_kl_mean, 1e-12)
                    rel_rise = (window_mean - self._baseline_tail_kl_mean) / denom
                    self._window_summaries.append(
                        {
                            "window_idx": float(window_idx),
                            "mean_tail_kl": window_mean,
                            "relative_rise": rel_rise,
                        }
                    )
                    out_metrics["health/tail_kl_window_mean"] = window_mean
                    out_metrics["health/tail_kl_relative_rise"] = rel_rise
                    if window_mean > self._baseline_tail_kl_mean * (1.0 + self.config.tail_kl_relative_rise_limit):
                        self._consecutive_tail_kl_breaches += 1
                    else:
                        self._consecutive_tail_kl_breaches = 0
                    out_metrics["health/consecutive_tail_kl_breaches"] = float(
                        self._consecutive_tail_kl_breaches
                    )
                    if self._consecutive_tail_kl_breaches >= self.config.tail_kl_consecutive_windows:
                        reason = (
                            f"Tail-KL trend stop before optimizer.step() at step {step}: "
                            f"10-step window mean {window_mean:.6f} rose > "
                            f"{self.config.tail_kl_relative_rise_limit * 100:.1f}% above baseline "
                            f"{self._baseline_tail_kl_mean:.6f} for "
                            f"{self._consecutive_tail_kl_breaches} consecutive windows"
                        )
                        logger.error(reason)
                        return HealthDecision(step=step, should_halt=True, reason=reason, metrics=out_metrics)

        warning = None
        if mae > self.config.target_logprob_mae:
            warning = (
                f"Step {step}: logprob_mae={mae:.6f} exceeds target {self.config.target_logprob_mae:.6f} "
                f"(below hard stop {self.config.hard_stop_logprob_mae:.6f})"
            )
            logger.warning(warning)

        return HealthDecision(step=step, should_halt=False, warning=warning, metrics=out_metrics)

    def check_atomic_stop_file(self, current_step: int) -> Optional[str]:
        """Return a stop reason if the atomic ``STOP`` sentinel requests exit at ``current_step``."""
        path = self.config.stop_file_path
        if not path or not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
        except OSError:
            return None

        if not raw:
            return f"Atomic STOP file present at {path} (step {current_step})"

        try:
            data = json.loads(raw)
        except ValueError:
            return f"Atomic STOP file present at {path}: {raw[:200]}"

        if isinstance(data, dict) and "stop_after_step" in data:
            target = int(data["stop_after_step"])
            if current_step < target:
                return None
            reason = data.get("reason") or f"reached stop_after_step={target}"
            return f"Atomic STOP file triggered at step {current_step}: {reason}"

        return f"Atomic STOP file present at {path} (step {current_step})"

    def save_diagnostic_scene(
        self,
        decision: HealthDecision,
        *,
        output_dir: Optional[str] = None,
        rollout_samples: Optional[Any] = None,
        old_log_probs: Optional[torch.Tensor] = None,
        rollout_log_probs: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        adapter_state: Optional[Mapping[str, Any]] = None,
        manifests: Optional[Mapping[str, Any]] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Optional[str]:
        """Persist complete diagnostic scene (JSON metadata + tensors/samples/adapter) on halt."""
        target_dir = output_dir or self.config.diagnostic_dump_dir
        if not target_dir:
            return None
        os.makedirs(target_dir, exist_ok=True)
        path = os.path.join(target_dir, f"health_halt_step_{decision.step}.json")
        bundle_path: Optional[str] = None

        bundle: Dict[str, Any] = {}
        if rollout_samples is not None:
            bundle["rollout_samples"] = rollout_samples
        if old_log_probs is not None:
            bundle["old_log_probs"] = old_log_probs.detach().cpu()
        if rollout_log_probs is not None:
            bundle["rollout_log_probs"] = rollout_log_probs.detach().cpu()
        if loss_mask is not None:
            bundle["loss_mask"] = loss_mask.detach().cpu()
        if adapter_state is not None:
            bundle["adapter_state"] = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in adapter_state.items()
            }
        if manifests is not None:
            bundle["manifests"] = dict(manifests)

        if bundle:
            bundle_path = os.path.join(target_dir, f"health_halt_step_{decision.step}_artifacts.pt")
            tmp_bundle = f"{bundle_path}.tmp.{os.getpid()}"
            torch.save(bundle, tmp_bundle)
            os.replace(tmp_bundle, bundle_path)

        tmp_path = f"{path}.tmp.{os.getpid()}"
        payload: Dict[str, Any] = {
            "decision": asdict(decision),
            "config": asdict(self.config),
            "baseline_tail_kl_mean": self._baseline_tail_kl_mean,
            "window_summaries": self._window_summaries,
            "artifact_bundle_path": bundle_path,
            "artifact_keys": sorted(bundle.keys()),
        }
        if manifests is not None:
            payload["manifests"] = dict(manifests)
        if extra:
            payload["extra"] = dict(extra)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        return path
