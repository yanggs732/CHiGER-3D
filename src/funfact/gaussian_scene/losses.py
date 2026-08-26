"""Mask, multi-view alignment, and CLIP losses for the referring field."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .rasterizer import Projection


def multilabel_mask_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    alpha: torch.Tensor | None = None,
    dice_weight: float = 0.5,
    focal_gamma: float = 0.0,
    background_weight: float = 0.0,
    channel_weights: torch.Tensor | None = None,
    max_positive_weight: float = 1.0,
) -> torch.Tensor:
    """Independent BCE/Dice supervision for overlapping object/part channels.

    ``valid_mask`` identifies pixels with a positive semantic annotation.  A
    small ``background_weight`` keeps the unlabelled part of the image from
    becoming an unconstrained source of false positives.  ``channel_weights``
    is useful when the loss also contains global channels that are absent from
    the current view: those channels receive negative-only supervision at a
    lower weight while object and part channels keep full supervision.
    """
    if logits.shape != target.shape:
        raise ValueError(f"logits {logits.shape} and target {target.shape} must match")
    if logits.shape[0] == 0:
        return logits.sum() * 0.0
    if alpha is not None and alpha.shape != logits.shape[-2:]:
        raise ValueError("alpha must have shape [H, W]")
    valid = valid_mask.to(logits)
    if background_weight < 0:
        raise ValueError("background_weight must be non-negative")
    if max_positive_weight < 1.0:
        raise ValueError("max_positive_weight must be at least one")
    pixel_weights = valid.unsqueeze(0)
    if background_weight:
        pixel_weights = pixel_weights + (1.0 - valid).unsqueeze(0) * float(background_weight)
    if channel_weights is None:
        channel_weights = torch.ones(logits.shape[0], device=logits.device, dtype=logits.dtype)
    else:
        channel_weights = channel_weights.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        if channel_weights.shape[0] != logits.shape[0]:
            raise ValueError("channel_weights must contain one value per logit channel")
    weights = pixel_weights.expand_as(logits) * channel_weights[:, None, None]
    target = target.to(logits)
    positive_weight = torch.ones(logits.shape[0], device=logits.device, dtype=logits.dtype)
    if max_positive_weight > 1.0:
        positive_mass = (weights * target).flatten(1).sum(dim=1)
        negative_mass = (weights * (1.0 - target)).flatten(1).sum(dim=1)
        positive_weight = (negative_mass / positive_mass.clamp_min(1.0)).sqrt().clamp(
            min=1.0, max=float(max_positive_weight)
        )
    probability = logits.sigmoid()
    if alpha is not None:
        # Match query rendering: transparent pixels must not become
        # sigmoid(0)=0.5 merely because no Gaussian reaches them.
        probability = probability * alpha.to(logits).clamp(0.0, 1.0).unsqueeze(0)
        epsilon = torch.finfo(logits.dtype).eps
        per_pixel = (
            -positive_weight[:, None, None] * target * probability.clamp_min(epsilon).log()
            - (1.0 - target) * (1.0 - probability).clamp_min(epsilon).log()
        )
    else:
        per_pixel = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=positive_weight[:, None, None],
            reduction="none",
        )
    if focal_gamma > 0:
        pt = probability * target + (1.0 - probability) * (1.0 - target)
        per_pixel = per_pixel * (1.0 - pt).pow(focal_gamma)
    bce = (per_pixel * weights).sum() / weights.sum().clamp_min(1.0)
    intersection = (probability * target * weights).flatten(1).sum(dim=1)
    denominator = ((probability + target) * weights).flatten(1).sum(dim=1)
    per_channel_dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    dice = 1.0 - (per_channel_dice * channel_weights).sum() / channel_weights.sum().clamp_min(1e-6)
    return (1.0 - dice_weight) * bce + dice_weight * dice


def sample_image_at_projection(image: torch.Tensor, projection: Projection) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``[C,H,W]`` at Gaussian centers and return values/validity."""
    if image.ndim == 2:
        image = image.unsqueeze(0)
    _, height, width = image.shape
    uv = projection.uv
    grid = torch.stack(
        [uv[:, 0] / max(width - 1, 1) * 2.0 - 1.0, uv[:, 1] / max(height - 1, 1) * 2.0 - 1.0],
        dim=-1,
    ).view(1, -1, 1, 2)
    sampled = F.grid_sample(image.unsqueeze(0), grid, mode="bilinear", align_corners=True)
    sampled = sampled.squeeze(0).squeeze(-1).transpose(0, 1)
    valid = (
        projection.valid
        & (uv[:, 0] >= 0)
        & (uv[:, 0] <= width - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] <= height - 1)
    )
    return sampled, valid


def explicit_alignment_loss(
    probability_a: torch.Tensor,
    probability_b: torch.Tensor,
    projection_a: Projection,
    projection_b: Projection,
    per_weight_a: torch.Tensor,
    per_weight_b: torch.Tensor,
    pseudo_confidence_a: torch.Tensor,
    pseudo_confidence_b: torch.Tensor,
) -> torch.Tensor:
    """Implement the screenshot's weighted ``L_align`` formula.

    The weight is
    ``sqrt(alpha_a alpha_b) * visibility_a visibility_b *
    sqrt(area_a area_b) * sqrt(q_a q_b)`` and is stop-gradient normalized.
    ``probability_*`` are the two views' per-Gaussian predicted mask values.
    """
    shared = projection_a.valid & projection_b.valid
    shared = shared & (per_weight_a > 1e-7) & (per_weight_b > 1e-7)
    if not torch.any(shared):
        return probability_a.sum() * 0.0
    alpha_a = per_weight_a / per_weight_a.detach().amax().clamp_min(1e-6)
    alpha_b = per_weight_b / per_weight_b.detach().amax().clamp_min(1e-6)
    area_a = projection_a.radius.square()
    area_b = projection_b.radius.square()
    q_a = pseudo_confidence_a.clamp(0.0, 1.0)
    q_b = pseudo_confidence_b.clamp(0.0, 1.0)
    weights = torch.sqrt(alpha_a.clamp_min(0.0) * alpha_b.clamp_min(0.0))
    weights = weights * torch.sqrt(area_a.clamp_min(0.0) * area_b.clamp_min(0.0))
    weights = weights * torch.sqrt(q_a * q_b)
    weights = weights.detach().clamp_min(0.0)
    weights = weights * shared.float()
    weights = weights / weights.sum().clamp_min(1e-6)
    difference = (probability_a - probability_b).abs()
    return (weights * difference).sum()


def clip_pool_loss(
    gaussian_clip: torch.Tensor,
    per_gaussian_weight: torch.Tensor,
    projected_confidence: torch.Tensor,
    target_clip: torch.Tensor,
) -> torch.Tensor:
    """Pool per-Gaussian CLIP predictions over an instance crop."""
    weights = (per_gaussian_weight * projected_confidence.clamp_min(0.0)).detach()
    if weights.sum() <= 1e-6:
        return gaussian_clip.sum() * 0.0
    pooled = F.normalize((weights[:, None] * gaussian_clip).sum(dim=0, keepdim=True) / weights.sum(), dim=-1)
    target_clip = F.normalize(target_clip.reshape(1, -1).to(pooled), dim=-1)
    return 1.0 - (pooled * target_clip).sum()


def clip_point_loss(
    gaussian_clip: torch.Tensor,
    per_gaussian_weight: torch.Tensor,
    projected_confidence: torch.Tensor,
    target_clip: torch.Tensor,
) -> torch.Tensor:
    """Directly supervise CLIP features at Gaussians covered by one crop.

    The pooled CLIP loss alone can be satisfied by a nearly scene-wide feature
    bias.  This local term makes every visible Gaussian covered by a raw
    instance mask align with that instance-view crop while keeping the
    visibility and mask weights detached from the feature gradients.
    """
    weights = (per_gaussian_weight * projected_confidence.clamp_min(0.0)).detach()
    if weights.sum() <= 1e-6:
        return gaussian_clip.sum() * 0.0
    gaussian_clip = F.normalize(gaussian_clip, dim=-1)
    target_clip = F.normalize(target_clip.reshape(1, -1).to(gaussian_clip), dim=-1)
    cosine = (gaussian_clip * target_clip).sum(dim=-1)
    return ((1.0 - cosine) * weights).sum() / weights.sum().clamp_min(1e-6)


def per_gaussian_mask_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    visibility_weight: torch.Tensor,
    valid: torch.Tensor,
    *,
    channel_weights: torch.Tensor | None = None,
    max_positive_weight: float = 1.0,
) -> torch.Tensor:
    """Supervise instance logits directly at visible Gaussian centers.

    Pixel splatting can explain a mask with broad footprints whose centers are
    actually outside the object.  This loss ties the learned 3D attribute to
    the raw mask at each visible Gaussian center and is therefore useful for
    clean 3D instance exports.
    """
    if logits.shape != target.shape or logits.ndim != 2:
        raise ValueError("logits and target must have shape [N, C]")
    if visibility_weight.ndim != 1 or visibility_weight.shape[0] != logits.shape[0]:
        raise ValueError("visibility_weight must have shape [N]")
    if valid.ndim != 1 or valid.shape[0] != logits.shape[0]:
        raise ValueError("valid must have shape [N]")
    if channel_weights is None:
        channel_weights = torch.ones(logits.shape[1], device=logits.device, dtype=logits.dtype)
    else:
        channel_weights = channel_weights.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        if channel_weights.shape[0] != logits.shape[1]:
            raise ValueError("channel_weights must contain one value per logit channel")
    target = target.to(logits)
    weights = visibility_weight.to(logits).detach().clamp_min(0.0) * valid.to(logits)
    weights = weights[:, None] * channel_weights[None, :]
    if weights.sum() <= 1e-6:
        return logits.sum() * 0.0
    positive_weight = torch.ones(logits.shape[1], device=logits.device, dtype=logits.dtype)
    if max_positive_weight > 1.0:
        positive_mass = (weights * target).sum(dim=0)
        negative_mass = (weights * (1.0 - target)).sum(dim=0)
        positive_weight = (negative_mass / positive_mass.clamp_min(1.0)).sqrt().clamp(
            min=1.0, max=float(max_positive_weight)
        )
    per_point = F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=positive_weight[None, :],
        reduction="none",
    )
    return (per_point * weights).sum() / weights.sum().clamp_min(1e-6)


def clip_infonce(
    anchor_features: torch.Tensor,
    anchor_ids: list[str],
    candidate_features: torch.Tensor,
    candidate_ids: list[str],
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Cross-view InfoNCE with same global instance IDs as positives."""
    if anchor_features.shape[0] == 0 or candidate_features.shape[0] == 0:
        return anchor_features.sum() * 0.0
    anchor_features = F.normalize(anchor_features, dim=-1)
    candidate_features = F.normalize(candidate_features, dim=-1)
    logits = anchor_features @ candidate_features.transpose(0, 1) / temperature
    positive = torch.tensor(
        [candidate_ids.index(identifier) if identifier in candidate_ids else -1 for identifier in anchor_ids],
        device=logits.device,
    )
    valid = positive >= 0
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], positive[valid])
