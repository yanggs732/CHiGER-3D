"""RGB-D point initialization and semantic pseudo-label bootstrapping."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import torch

from .camera import CameraView
from .model import ReferringField
from .rasterizer import project_gaussians


def _frame_points(frame: dict[str, np.ndarray], stride: int, max_depth: float) -> tuple[np.ndarray, np.ndarray]:
    color = frame["color"]
    depth = frame["depth"]
    K = frame["intrinsics"]
    pose = frame["pose"]
    ys, xs = np.mgrid[0 : color.shape[0] : stride, 0 : color.shape[1] : stride]
    z = depth[ys, xs]
    valid = np.isfinite(z) & (z > 1e-4) & (z < max_depth)
    xs, ys, z = xs[valid].astype(np.float32), ys[valid].astype(np.float32), z[valid].astype(np.float32)
    if len(z) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    camera_points = np.stack(
        [(xs - K[0, 2]) * z / max(float(K[0, 0]), 1e-6),
         (ys - K[1, 2]) * z / max(float(K[1, 1]), 1e-6),
         z],
        axis=1,
    )
    world_points = camera_points @ pose[:3, :3].T + pose[:3, 3]
    colors = color[ys.astype(np.int64), xs.astype(np.int64), :3].astype(np.float32) / 255.0
    return world_points.astype(np.float32), colors


def initialize_from_rgbd(
    frames: Iterable[dict[str, np.ndarray]],
    *,
    stride: int = 4,
    max_depth: float = 20.0,
    voxel_size: float = 0.02,
    max_points: int = 100_000,
    balance_frames: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Back-project RGB-D frames and voxel-deduplicate the point cloud.

    When ``balance_frames`` is enabled, each frame receives an equal point
    quota before global voxel deduplication.  Without this quota, a scene can
    hit ``max_points`` on the first few views and silently omit later camera
    poses, leaving their surfaces unavailable to every downstream semantic
    field.
    """
    frame_list = list(frames)
    voxel_to_index: dict[tuple[int, int, int], int] = {}
    points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    frame_quota = max(1, int(np.ceil(max_points / max(len(frame_list), 1)))) if balance_frames else None
    for frame in frame_list:
        frame_points, frame_colors = _frame_points(frame, stride, max_depth)
        if frame_quota is not None and len(frame_points) > frame_quota:
            chosen = np.linspace(0, len(frame_points) - 1, frame_quota, dtype=np.int64)
            frame_points, frame_colors = frame_points[chosen], frame_colors[chosen]
        for point, color in zip(frame_points, frame_colors, strict=True):
            key = tuple(np.floor(point / max(voxel_size, 1e-5)).astype(np.int64))
            if key in voxel_to_index:
                index = voxel_to_index[key]
                colors[index] = 0.5 * (colors[index] + color)
                continue
            if len(points) >= max_points:
                continue
            voxel_to_index[key] = len(points)
            points.append(point)
            colors.append(color)
    if not points:
        raise ValueError("No valid RGB-D points were found for Gaussian initialization")
    xyz = torch.from_numpy(np.stack(points).astype(np.float32))
    rgb = torch.from_numpy(np.stack(colors).astype(np.float32)).clamp(0.0, 1.0)
    scales = torch.full((len(points),), max(voxel_size * 0.7, 1e-3), dtype=torch.float32)
    return xyz, rgb, scales


def scene_stats(xyz: torch.Tensor) -> tuple[torch.Tensor, float]:
    center = xyz.detach().mean(dim=0)
    scale = float((xyz.detach().amax(dim=0) - xyz.detach().amin(dim=0)).norm().clamp_min(1e-3))
    return center, scale


def _stable_vector(key: str, dimension: int, device: torch.device) -> torch.Tensor:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    vector = torch.randn(dimension, generator=generator)
    return torch.nn.functional.normalize(vector, dim=0).to(device)


@torch.no_grad()
def initialize_semantic_votes(
    field: ReferringField,
    xyz: torch.Tensor,
    frames: Iterable[dict[str, np.ndarray]],
    instance_to_index: dict[str, int],
    *,
    log_scales: torch.Tensor | None = None,
    scene_center: torch.Tensor,
    scene_scale: float,
    device: torch.device,
    confidence_floor: float = 0.05,
) -> None:
    """Initialize Gaussian semantic vectors from confidence-weighted views.

    Each instance receives a deterministic prototype.  A Gaussian accumulates
    prototypes of the labels observed at its projected center, weighted by
    depth validity, projected footprint and mask confidence.  The actual field
    remains trainable after this bootstrap.
    """
    num_instances = field.num_instances
    prototypes = torch.stack(
        [_stable_vector(f"instance:{index}", field.semantic_dim, device) for index in range(num_instances)]
    )
    votes = torch.zeros((xyz.shape[0], num_instances), device=device)
    cameras = []
    frame_list = list(frames)
    for frame in frame_list:
        cameras.append(CameraView.from_frame(frame, device=device))
    for frame, camera in zip(frame_list, cameras, strict=True):
        projection_scales = log_scales if log_scales is not None else torch.zeros_like(xyz)
        projection = project_gaussians(xyz, projection_scales, camera)
        uv = projection.uv.round().long()
        valid = (
            projection.valid
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < camera.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < camera.height)
        )
        if not torch.any(valid):
            continue
        # Center projection alone also labels Gaussians hidden behind the
        # visible surface. Keep the nearest projected Gaussian per pixel for
        # bootstrap votes; later training still uses soft Gaussian footprints.
        flat_pixels = uv[:, 1] * camera.width + uv[:, 0]
        flat_pixels = flat_pixels.clamp(0, camera.height * camera.width - 1)
        z_buffer = torch.full(
            (camera.height * camera.width,),
            float("inf"),
            dtype=projection.depth.dtype,
            device=projection.depth.device,
        )
        z_buffer.scatter_reduce_(
            0,
            flat_pixels[valid],
            projection.depth[valid],
            reduce="amin",
            include_self=True,
        )
        visible = valid & (projection.depth <= z_buffer[flat_pixels] + 1e-3)
        with np.load(frame["_path"], allow_pickle=False) if "_path" in frame else _null_context() as loaded:
            arrays = {key: loaded[key] for key in loaded.files} if loaded is not None else frame
        ids = arrays.get("global_instance_ids", np.asarray([], dtype=str))
        masks = arrays.get("masks", np.zeros((0, camera.height, camera.width), dtype=bool))
        selected_channels: list[int] = []
        selected_indices: list[int] = []
        for channel, instance_id in enumerate(ids.tolist()):
            if instance_id in instance_to_index:
                selected_channels.append(channel)
                selected_indices.append(instance_to_index[instance_id])
        if not selected_channels:
            continue

        # Sample all instance channels in one grid_sample call.  The previous
        # per-channel loop launched one GPU kernel for every object/part on
        # every view, making semantic bootstrap CPU/Python overhead dominate.
        target = torch.as_tensor(masks[selected_channels], dtype=torch.float32, device=device).unsqueeze(0)
        grid = torch.stack(
            [uv[:, 0].float() / max(camera.width - 1, 1) * 2 - 1,
             uv[:, 1].float() / max(camera.height - 1, 1) * 2 - 1],
            dim=-1,
        ).view(1, -1, 1, 2)
        values = torch.nn.functional.grid_sample(target, grid, mode="bilinear", align_corners=True)
        values = values.squeeze(0).squeeze(-1).transpose(0, 1)
        confidence = projection.radius / projection.radius.detach().amax().clamp_min(1.0)
        weighted_values = values * (confidence * visible.float()).unsqueeze(1)
        votes.index_add_(1, torch.as_tensor(selected_indices, dtype=torch.long, device=device), weighted_values)
    totals = votes.sum(dim=1, keepdim=True)
    normalized_votes = votes / totals.clamp_min(confidence_floor)
    initialized = normalized_votes @ prototypes
    initialized = torch.where(totals > confidence_floor, initialized, torch.zeros_like(initialized))
    field.semantic_features.copy_(torch.nn.functional.normalize(initialized, dim=-1))


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False
