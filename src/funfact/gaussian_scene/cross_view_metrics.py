"""Metrics for camera-conditioned semantic consistency in Gaussian space."""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch


def paired_gaussian_metrics(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    visible_a: torch.Tensor,
    visible_b: torch.Tensor,
    *,
    channels: Iterable[int],
    top_fractions: Iterable[float],
    minimum_common: int = 128,
    epsilon: float = 1e-8,
) -> dict[str, Any] | None:
    """Compute GV-IoU and Pearson agreement on jointly visible Gaussians.

    The CaRF paper defines foreground sets through an unspecified ``top-k``.
    This implementation makes the choice explicit: for each requested fraction,
    ``k = ceil(fraction * number_of_jointly_visible_gaussians)``.  Both views
    therefore rank exactly the same candidate Gaussian universe.
    """
    if logits_a.shape != logits_b.shape or logits_a.ndim != 2:
        raise ValueError("logits_a and logits_b must have the same [N, C] shape")
    if visible_a.shape != (logits_a.shape[0],) or visible_b.shape != visible_a.shape:
        raise ValueError("visibility vectors must have shape [N]")
    if minimum_common < 1:
        raise ValueError("minimum_common must be positive")

    selected_channels = [int(channel) for channel in channels]
    if not selected_channels:
        return None
    if min(selected_channels) < 0 or max(selected_channels) >= logits_a.shape[1]:
        raise ValueError("channel index is outside the logit tensor")
    fractions = sorted({float(value) for value in top_fractions})
    if not fractions or any(value <= 0.0 or value > 1.0 for value in fractions):
        raise ValueError("top fractions must be in (0, 1]")

    common = visible_a.bool() & visible_b.bool()
    common_count = int(common.sum())
    if common_count < minimum_common:
        return None

    left = logits_a[common][:, selected_channels].float()
    right = logits_b[common][:, selected_channels].float()
    count = float(common_count)
    left_sum = left.sum(dim=0)
    right_sum = right.sum(dim=0)
    covariance = (left * right).sum(dim=0) - left_sum * right_sum / count
    left_variance = left.square().sum(dim=0) - left_sum.square() / count
    right_variance = right.square().sum(dim=0) - right_sum.square() / count
    denominator = (left_variance.clamp_min(0.0) * right_variance.clamp_min(0.0)).sqrt()
    rho_valid = denominator > float(epsilon)
    rho = torch.zeros_like(denominator)
    rho[rho_valid] = (covariance[rho_valid] / denominator[rho_valid]).clamp(-1.0, 1.0)

    gv_iou: dict[str, torch.Tensor] = {}
    top_k: dict[str, int] = {}
    channel_count = len(selected_channels)
    for fraction in fractions:
        key = f"{fraction:g}"
        k = min(common_count, max(1, int(math.ceil(fraction * common_count))))
        top_k[key] = k
        top_left = torch.topk(left, k=k, dim=0, largest=True, sorted=False).indices
        top_right = torch.topk(right, k=k, dim=0, largest=True, sorted=False).indices
        left_mask = torch.zeros((common_count, channel_count), dtype=torch.bool, device=left.device)
        right_mask = torch.zeros_like(left_mask)
        left_mask.scatter_(0, top_left, True)
        right_mask.scatter_(0, top_right, True)
        intersection = (left_mask & right_mask).sum(dim=0).float()
        union = float(2 * k) - intersection
        gv_iou[key] = intersection / union.clamp_min(1.0)

    return {
        "common_visible": common_count,
        "channels": selected_channels,
        "rho": rho,
        "rho_valid": rho_valid,
        "gv_iou": gv_iou,
        "top_k": top_k,
    }
