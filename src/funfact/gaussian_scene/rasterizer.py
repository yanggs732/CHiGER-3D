"""Differentiable Gaussian splatting with a CUDA-optional PyTorch backend.

The project can use the standard GraphDECO-style CUDA extension when it is
installed, but semantic channels are scene-dependent and cannot be hard-coded
to the extension's compile-time channel count.  The fallback below is therefore
the reference implementation for the camera-conditioned field: it performs
projected Gaussian splatting with chunked ``index_add`` operations and keeps all
operations differentiable.  RGB and up to 20 semantic channels can use the
optional native backend without changing the checkpoint or training interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .camera import CameraView

_NATIVE_SEMANTIC_CHANNELS = 20


@dataclass
class Projection:
    uv: torch.Tensor
    depth: torch.Tensor
    valid: torch.Tensor
    radius: torch.Tensor


@dataclass
class RasterResult:
    image: torch.Tensor
    alpha: torch.Tensor
    depth: torch.Tensor
    projection: Projection
    per_gaussian_weight: torch.Tensor


def project_gaussians(
    xyz: torch.Tensor,
    log_scales: torch.Tensor,
    camera: CameraView,
    *,
    max_radius: int = 16,
) -> Projection:
    """Project Gaussian centers and approximate their screen-space radius."""
    world_to_camera = camera.world_to_camera
    homogeneous = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
    camera_points = homogeneous @ world_to_camera.transpose(0, 1)
    depth = camera_points[:, 2]
    K = camera.intrinsics
    safe_depth = depth.clamp_min(1e-4)
    u = K[0, 0] * camera_points[:, 0] / safe_depth + K[0, 2]
    v = K[1, 1] * camera_points[:, 1] / safe_depth + K[1, 2]
    world_scale = log_scales.exp().mean(dim=1).clamp_min(1e-4)
    focal = (K[0, 0] + K[1, 1]) * 0.5
    radius = (world_scale * focal / safe_depth).clamp(0.5, float(max_radius))
    valid = (
        (depth > 1e-4)
        & (u >= -radius)
        & (u < camera.width + radius)
        & (v >= -radius)
        & (v < camera.height + radius)
    )
    return Projection(torch.stack((u, v), dim=1), depth, valid, radius)


def rasterize_gaussians(
    xyz: torch.Tensor,
    log_scales: torch.Tensor,
    opacity_logits: torch.Tensor,
    camera: CameraView,
    *,
    features: torch.Tensor | None = None,
    rotations: torch.Tensor | None = None,
    background: torch.Tensor | None = None,
    max_radius: int = 16,
    point_chunk: int = 512,
    feature_chunk: int = 16,
    backend: str = "auto",
    feature_kind: str = "semantic",
) -> RasterResult:
    """Splat RGB or arbitrary semantic features into an image.

    ``features`` is ``[N, C]``.  The returned image is ``[C, H, W]`` (or a
    single zero channel when features are omitted), alpha is ``[H, W]`` and
    ``per_gaussian_weight`` supplies a differentiable visibility/transparency
    proxy for the explicit multi-view alignment loss.
    """
    if features is not None and features.ndim != 2:
        raise ValueError("features must have shape [N, C]")
    if features is not None and features.shape[0] != xyz.shape[0]:
        raise ValueError("features and xyz must contain the same number of Gaussians")
    if backend not in {"auto", "torch", "native"}:
        raise ValueError("backend must be auto, torch, or native")
    if feature_kind not in {"rgb", "semantic"}:
        raise ValueError("feature_kind must be rgb or semantic")
    if features is not None and backend != "torch":
        try:
            from .native import available, rasterize_native

            if available():
                if features.shape[1] <= _NATIVE_SEMANTIC_CHANNELS:
                    return rasterize_native(
                        xyz,
                        log_scales,
                        opacity_logits,
                        camera,
                        features,
                        rotations=rotations,
                        background=background,
                        feature_kind=feature_kind,
                    )
                if feature_kind == "semantic":
                    # The CUDA extension has a fixed 20-channel ABI. Render
                    # semantic heads in chunks so training with a global
                    # instance catalog uses the same depth-aware compositor as
                    # single-instance query rendering.
                    chunk_results = []
                    for start in range(0, features.shape[1], _NATIVE_SEMANTIC_CHANNELS):
                        chunk_results.append(
                            rasterize_native(
                                xyz,
                                log_scales,
                                opacity_logits,
                                camera,
                                features[:, start : start + _NATIVE_SEMANTIC_CHANNELS],
                                rotations=rotations,
                                background=background,
                                feature_kind=feature_kind,
                            )
                        )
                    first = chunk_results[0]
                    return RasterResult(
                        image=torch.cat([result.image for result in chunk_results], dim=0),
                        alpha=first.alpha,
                        depth=first.depth,
                        projection=first.projection,
                        per_gaussian_weight=first.per_gaussian_weight,
                    )
        except (ImportError, RuntimeError, ValueError):
            if backend == "native":
                raise
    device = xyz.device
    dtype = xyz.dtype
    projection = project_gaussians(xyz, log_scales, camera, max_radius=max_radius)
    height, width = camera.height, camera.width
    n_points = xyz.shape[0]
    channels = int(features.shape[1]) if features is not None else 1
    flat_weight = torch.zeros(height * width, device=device, dtype=dtype)
    flat_depth = torch.zeros(height * width, device=device, dtype=dtype)
    flat_features = torch.zeros(channels, height * width, device=device, dtype=dtype)
    per_gaussian_weight = torch.zeros(n_points, device=device, dtype=dtype)
    opacity = opacity_logits.sigmoid().reshape(-1)

    offsets = torch.arange(-max_radius, max_radius + 1, device=device, dtype=torch.long)
    grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")
    offset_x = grid_x.reshape(1, -1)
    offset_y = grid_y.reshape(1, -1)
    for start in range(0, n_points, point_chunk):
        end = min(start + point_chunk, n_points)
        valid = projection.valid[start:end]
        if not torch.any(valid):
            continue
        local_indices = torch.nonzero(valid, as_tuple=False).reshape(-1)
        uv = projection.uv[start:end][local_indices]
        radii = projection.radius[start:end][local_indices]
        local_opacity = opacity[start:end][local_indices]
        centers_x = uv[:, 0:1]
        centers_y = uv[:, 1:2]
        pixel_x = centers_x + offset_x
        pixel_y = centers_y + offset_y
        local_radius = radii[:, None]
        patch_valid = (
            (offset_x.abs() <= local_radius)
            & (pixel_x >= 0)
            & (pixel_x < width)
            & (pixel_y >= 0)
            & (pixel_y < height)
        )
        pixel_x_long = pixel_x.clamp(0, width - 1).long()
        pixel_y_long = pixel_y.clamp(0, height - 1).long()
        flat_indices = (pixel_y_long * width + pixel_x_long).reshape(-1)
        sigma = (radii[:, None] * 0.55).clamp_min(0.5)
        squared_distance = (offset_x - (centers_x - centers_x.detach().round())).pow(2)
        squared_distance = squared_distance + (offset_y - (centers_y - centers_y.detach().round())).pow(2)
        weights = local_opacity[:, None] * torch.exp(-0.5 * squared_distance / sigma.pow(2))
        weights = weights * patch_valid.to(dtype)

        flat_weight = flat_weight.index_add(0, flat_indices, weights.reshape(-1))
        depths = projection.depth[start:end][local_indices, None].expand_as(weights)
        flat_depth = flat_depth.index_add(0, flat_indices, (weights * depths).reshape(-1))
        per_gaussian_weight[start:end] = per_gaussian_weight[start:end].index_add(
            0, local_indices, weights.sum(dim=1)
        )

        if features is not None:
            local_features = features[start:end][local_indices]
            for channel_start in range(0, channels, feature_chunk):
                channel_end = min(channel_start + feature_chunk, channels)
                feature_values = local_features[:, channel_start:channel_end].transpose(0, 1)
                feature_values = feature_values[:, :, None] * weights[None, :, :]
                flat_features[channel_start:channel_end] = flat_features[channel_start:channel_end].index_add(
                    1, flat_indices, feature_values.reshape(channel_end - channel_start, -1)
                )

    safe_weight = flat_weight.clamp_min(1e-6)
    alpha = (1.0 - torch.exp(-flat_weight)).reshape(height, width)
    depth = (flat_depth / safe_weight).reshape(height, width)
    image = (flat_features / safe_weight[None, :]).reshape(channels, height, width)
    if background is not None:
        background = background.to(device=device, dtype=dtype).reshape(-1)
        if background.numel() == 1:
            background = background.expand(channels)
        if background.numel() != channels:
            raise ValueError("background channel count must match features")
        image = image * alpha.unsqueeze(0) + background[:, None, None] * (1.0 - alpha.unsqueeze(0))
    return RasterResult(image, alpha, depth, projection, per_gaussian_weight)
