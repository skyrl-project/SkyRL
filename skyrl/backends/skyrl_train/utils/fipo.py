"""Discounted future log ratios and detached FIPO weights (https://arxiv.org/abs/2603.19835)."""

import math
from numbers import Real

import torch

from skyrl.train.config import FIPOConfig


def _validate_shapes(name: str, tensor: torch.Tensor, **others: torch.Tensor | None) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D (batch, sequence), got shape {tensor.shape}")
    for key, other in others.items():
        if other is not None and other.shape != tensor.shape:
            raise ValueError(f"{key} shape {other.shape} must match {name} shape {tensor.shape}")


def validate_clip_ratio_c(clip_ratio_c: float) -> None:
    """Dual clipping and the participation mask both require a finite ratio above one."""
    if (
        isinstance(clip_ratio_c, bool)
        or not isinstance(clip_ratio_c, Real)
        or not math.isfinite(clip_ratio_c)
        or clip_ratio_c <= 1
    ):
        raise ValueError(f"clip_ratio_c must be finite and > 1, got {clip_ratio_c!r}")


def compute_discounted_future_kl(
    log_ratio: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    participation_mask: torch.Tensor | None = None,
    *,
    decay_rate: float = 32.0,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute F[t] = x[t] + 2**(-1 / decay_rate) * F[t+1] for each batch row.

    Positive loss-mask values scale the participating log ratios. Excluded tokens
    contribute zero but still count toward the distance between two tokens.
    All inputs have shape (batch, sequence). The scan uses fp64 for fp64 input
    and fp32 otherwise, with O(B L C) work and O(B L + C²) memory for block size C.
    """
    _validate_shapes("log_ratio", log_ratio, loss_mask=loss_mask, participation_mask=participation_mask)
    FIPOConfig.validate_scan_parameters(decay_rate, chunk_size)
    dtype = torch.float64 if log_ratio.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=log_ratio.device.type, enabled=False):
        x = log_ratio.to(dtype)
        if x.numel() == 0:
            return x
        if loss_mask is not None:
            valid = loss_mask > 0
            if participation_mask is not None:
                valid = valid & participation_mask.bool()
            x = torch.where(valid, x, 0.0) * torch.where(valid, loss_mask.to(dtype), 0.0)
        elif participation_mask is not None:
            x = torch.where(participation_mask.bool(), x, 0.0)

        batch_size, length = x.shape
        size = min(int(chunk_size), length)
        positions = torch.arange(size, device=x.device)
        # Tabulate gamma**d once for distances 0 through C, including the next block's first token.
        distances = torch.arange(size + 1, device=x.device, dtype=dtype)
        # Keep distance zero at unit weight even when the half-life underflows in the scan dtype.
        discounts = torch.exp2(-distances / max(float(decay_rate), torch.finfo(dtype).tiny))
        offsets = (positions[None, :] - positions[:, None]).clamp(min=0)
        intra = discounts[offsets].triu()
        tail = discounts[1:].flip(0)

        out = torch.empty_like(x)
        carry = x.new_zeros((batch_size, 1))
        for start in range((length - 1) // size * size, -1, -size):
            end = min(length, start + size)
            k = end - start
            # The incoming carry is F[end], at distances k, k-1, ..., 1 from this block.
            block = x[:, start:end] @ intra[:k, :k].T + carry * tail[size - k :]
            out[:, start:end] = block
            carry = block[:, :1]
        return out


@torch.no_grad()
def compute_fipo_influence(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    fipo_config: FIPOConfig,
    *,
    loss_mask: torch.Tensor | None = None,
    clip_ratio_c: float = 3.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return detached token weights and diagnostics over active tokens.

    The participation mask affects contributions to the scan only. The safety
    clamp applies after influence clipping, independently of participation.
    """
    _validate_shapes("log_probs", log_probs, old_log_probs=old_log_probs, advantages=advantages, loss_mask=loss_mask)
    if fipo_config.dual_clip_participation_mask:
        validate_clip_ratio_c(clip_ratio_c)

    dtype = torch.float64 if log_probs.dtype == torch.float64 else torch.float32
    out_dtype = log_probs.dtype if log_probs.is_floating_point() else torch.float32
    with torch.autocast(device_type=log_probs.device.type, enabled=False):
        valid = loss_mask > 0 if loss_mask is not None else torch.ones_like(log_probs, dtype=torch.bool)
        safe_log_probs = torch.where(valid, log_probs.to(dtype), 0.0)
        safe_old_log_probs = torch.where(valid, old_log_probs.to(dtype), 0.0)
        safe_advantages = torch.where(valid, advantages.to(dtype), 0.0)
        log_ratio = (safe_log_probs - safe_old_log_probs).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        participation = log_ratio <= math.log(clip_ratio_c) if fipo_config.dual_clip_participation_mask else None
        future_kl = compute_discounted_future_kl(
            log_ratio,
            loss_mask,
            participation,
            decay_rate=fipo_config.decay_rate,
            chunk_size=fipo_config.chunk_size,
        )

        # Reserve half the log range for multiplication by the ratio and advantage.
        target_max = min(torch.finfo(dtype).max, torch.finfo(out_dtype).max)
        limit = min(float(fipo_config.max_future_kl), 0.5 * math.log(target_max))
        raw_weight = future_kl.clamp(-limit, limit).exp()
        if fipo_config.clip_range is not None:
            lower = 1.0 if fipo_config.clip_high_only else max(0.0, 1.0 - fipo_config.clip_range)
            upper = min(1.0 + fipo_config.clip_range, target_max)
            weight = raw_weight.clamp(lower, upper)
            was_clipped = (raw_weight < lower) | (raw_weight > upper)
        else:
            weight = raw_weight
            was_clipped = torch.zeros_like(valid)

        if fipo_config.safety_threshold is not None:
            neg_high_is = (safe_advantages < 0) & (ratio > fipo_config.safety_threshold)
            weight = torch.where(neg_high_is, weight.clamp(fipo_config.safety_min_weight, 1.0), weight)
        else:
            neg_high_is = torch.zeros_like(valid)
        weight = torch.where(valid, weight, 1.0)

        # Transfer all four metrics together. An empty batch has zero safety interventions.
        totals = torch.stack(
            [
                torch.where(valid, future_kl, 0.0).sum(),
                torch.where(valid, weight, 0.0).sum(),
                (valid & ~neg_high_is).sum(),
                (valid & was_clipped).sum(),
                valid.sum(),
            ]
        )
        kl_sum, weight_sum, kept, clipped, count = totals.tolist()
        metrics = {
            "fipo_future_kl_mean": kl_sum / count if count else 0.0,
            "fipo_influence_weight_mean": weight_sum / count if count else 0.0,
            "fipo_safety_keep_ratio": kept / count if count else 1.0,
            "fipo_clipfrac": clipped / count if count else 0.0,
        }
        return weight.to(out_dtype).detach(), metrics
