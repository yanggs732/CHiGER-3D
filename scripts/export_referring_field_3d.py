#!/usr/bin/env python3
"""Export camera-conditioned Gaussian instance scores for a browser 3D viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from funfact.gaussian_scene import CameraView, GaussianScene, ReferringField
from funfact.gaussian_scene.initialization import scene_stats
from funfact.gaussian_scene.rasterizer import rasterize_gaussians
from funfact.semantic_dataset import SemanticSceneDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a 3D referring-field instance viewer asset.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rgb-checkpoint", type=Path, required=True)
    parser.add_argument("--field-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=55)
    parser.add_argument(
        "--view-mode",
        choices=("all", "current", "observed"),
        default="all",
        help="Aggregate depth-consistent scores from all views, the selected view, or views observing one instance.",
    )
    parser.add_argument(
        "--observed-instance-id",
        default=None,
        help="Instance ID used by --view-mode observed to select only views with that raw mask.",
    )
    parser.add_argument(
        "--render-width",
        type=int,
        default=None,
        help="Render width; defaults to the width stored in the field checkpoint.",
    )
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument(
        "--min-view-support",
        type=int,
        default=1,
        help="Minimum number of selected views in which an instance score must exceed --support-score.",
    )
    parser.add_argument(
        "--support-score",
        type=float,
        default=0.5,
        help="Per-view probability threshold counted toward multi-view support.",
    )
    parser.add_argument(
        "--depth-tolerance",
        type=float,
        default=0.04,
        help="Absolute depth tolerance in scene units for visible Gaussian export.",
    )
    parser.add_argument("--max-points-per-instance", type=int, default=9000)
    parser.add_argument("--max-background-points", type=int, default=24000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def flat_list(array: np.ndarray, digits: int = 5) -> list[float]:
    return np.round(np.asarray(array, dtype=np.float32).reshape(-1), digits).tolist()


def select_points(
    scores: np.ndarray,
    *,
    minimum: float,
    maximum: int,
    support: np.ndarray | None = None,
    minimum_support: int = 1,
) -> np.ndarray:
    valid = np.isfinite(scores) & (scores >= minimum)
    if support is not None:
        valid &= support >= minimum_support
    candidates = np.flatnonzero(valid)
    if len(candidates) > maximum:
        keep = np.argpartition(scores[candidates], -maximum)[-maximum:]
        candidates = candidates[keep]
    return candidates[np.argsort(scores[candidates])[::-1]]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset = SemanticSceneDataset(args.dataset, split="all")
    frame = dataset.frame(args.frame_index)
    base, _ = GaussianScene.load(args.rgb_checkpoint, device=device)
    field, field_metadata = ReferringField.load(args.field_checkpoint, device=device)
    base.eval()
    field.eval()

    with torch.inference_mode():
        render_width = args.render_width
        if render_width is None:
            render_width = int(field_metadata.get("render_width", 640))
        camera = CameraView.from_frame(frame, device=device, max_width=render_width)
        center, scale = scene_stats(base.xyz)
        if args.view_mode == "current":
            view_indices = [args.frame_index]
        elif args.view_mode == "all":
            view_indices = dataset.frame_indices
        else:
            if not args.observed_instance_id:
                raise ValueError("--view-mode observed requires --observed-instance-id")
            view_indices = [
                view_index
                for view_index in dataset.frame_indices
                if args.observed_instance_id
                in {str(value) for value in dataset.frame(view_index)["global_instance_ids"].tolist()}
            ]
            if not view_indices:
                raise ValueError(f"No views contain instance {args.observed_instance_id}")
        score_sum = torch.zeros(
            (base.num_gaussians, field.num_instances), device=device, dtype=base.xyz.dtype
        )
        score_count = torch.zeros(base.num_gaussians, device=device, dtype=base.xyz.dtype)
        support_count = torch.zeros(
            (base.num_gaussians, field.num_instances), device=device, dtype=base.xyz.dtype
        )
        visibility_features = torch.zeros((base.num_gaussians, 1), device=device)
        for view_index in view_indices:
            view_frame = dataset.frame(view_index)
            view_camera = CameraView.from_frame(view_frame, device=device, max_width=render_width)
            fused = field(view_camera, scene_center=center, scene_scale=scale)
            view_probabilities = field.mask_logits(fused).sigmoid()
            visibility = rasterize_gaussians(
                base.xyz,
                base.log_scales,
                base.opacity_logits,
                view_camera,
                features=visibility_features,
                max_radius=8,
            )
            projection = visibility.projection
            uv = projection.uv.round().long()
            in_bounds = (
                (uv[:, 0] >= 0)
                & (uv[:, 0] < view_camera.width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < view_camera.height)
            )
            depth = torch.as_tensor(view_frame["depth"], device=device, dtype=torch.float32)[None, None]
            depth = F.interpolate(depth, size=(view_camera.height, view_camera.width), mode="nearest")[0, 0]
            observed_depth = torch.zeros_like(projection.depth)
            observed_depth[in_bounds] = depth[uv[in_bounds, 1], uv[in_bounds, 0]]
            depth_consistent = (
                in_bounds
                & torch.isfinite(observed_depth)
                & (observed_depth > 1e-4)
                & (
                    (projection.depth - observed_depth).abs()
                    <= float(args.depth_tolerance) + 0.04 * observed_depth
                )
            )
            visible = (visibility.per_gaussian_weight.detach() > 1e-7) & depth_consistent
            score_sum[visible] += view_probabilities[visible]
            score_count[visible] += 1.0
            support_count[visible] += (view_probabilities[visible] >= float(args.support_score)).to(support_count)
        probabilities = (score_sum / score_count.clamp_min(1.0)[:, None]).cpu().numpy()
        support = support_count.cpu().numpy()
        xyz = base.xyz.detach().cpu().numpy()
        rgb = base.rgb.detach().cpu().numpy()
        scales = base.scales.detach().cpu().numpy()[:, 0]

    rng = np.random.default_rng(0)
    background_count = min(len(xyz), args.max_background_points)
    background_indices = np.sort(rng.choice(len(xyz), background_count, replace=False))
    manifest_instances = {
        str(item["global_instance_id"]): item for item in dataset.manifest.get("instances", [])
    }
    instance_ids = [str(value) for value in field_metadata.get("instance_ids", [])]
    if not instance_ids:
        instance_ids = list(manifest_instances)
    frame_parent = {
        str(instance_id): str(parent)
        for instance_id, parent in zip(
            frame["global_instance_ids"].tolist(), frame["parent_global_instance_ids"].tolist(), strict=True
        )
        if str(parent)
    }
    frame_ids = {str(value) for value in frame["global_instance_ids"].tolist()}
    instances = []
    for index, instance_id in enumerate(instance_ids):
        item = manifest_instances.get(instance_id, {})
        scores = probabilities[:, index]
        instance_support = support[:, index]
        selected = select_points(
            scores,
            minimum=max(0.0, args.min_score),
            maximum=max(1, args.max_points_per_instance),
            support=instance_support,
            minimum_support=max(1, args.min_view_support),
        )
        if len(selected):
            weighted_center = np.average(xyz[selected], axis=0, weights=np.maximum(scores[selected], 1e-4))
        else:
            weighted_center = np.zeros(3, dtype=np.float32)
        instances.append(
            {
                "id": instance_id,
                "name": str(item.get("name", instance_id)),
                "is_object": bool(item.get("is_object", True)),
                "parent_id": frame_parent.get(instance_id),
                "observed_in_frame": instance_id in frame_ids,
                "positions": flat_list(xyz[selected]),
                "scores": np.round(scores[selected].astype(np.float32), 5).tolist(),
                "view_support": np.round(instance_support[selected].astype(np.float32), 3).tolist(),
                "centroid": np.round(weighted_center.astype(np.float32), 5).tolist(),
                "mean_score": round(float(scores.mean()), 5),
                "num_points": int(len(selected)),
            }
        )

    payload = {
        "format_version": 1,
        "frame_index": int(args.frame_index),
        "camera": {"width": camera.width, "height": camera.height},
        "scene_center": np.round(center.detach().cpu().numpy(), 5).tolist(),
        "scene_scale": float(scale),
        "export_min_score": float(args.min_score),
        "visible_gaussians_only": True,
        "depth_consistent_only": True,
        "depth_tolerance": float(args.depth_tolerance),
        "view_mode": args.view_mode,
        "aggregated_views": len(view_indices),
        "observed_instance_id": args.observed_instance_id,
        "min_view_support": int(args.min_view_support),
        "support_score": float(args.support_score),
        "background": {
            "positions": flat_list(xyz[background_indices]),
            "colors": flat_list(rgb[background_indices], digits=4),
            "scales": np.round(scales[background_indices].astype(np.float32), 5).tolist(),
        },
        "instances": instances,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(instances)} instances and {background_count} background Gaussians to {args.output}")


if __name__ == "__main__":
    main()
