"""Train the current camera-conditioned semantic field on Ref-LERF.

Only official ``gt_mask`` pseudo masks from training views are read.  Manual
``mask`` annotations are reserved for ``evaluate_ref_lerf_field.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

from funfact.gaussian_scene.graphdeco import load_graphdeco_checkpoint
from funfact.gaussian_scene.losses import explicit_alignment_loss, multilabel_mask_loss, sample_image_at_projection
from funfact.gaussian_scene.model import ReferringField
from funfact.gaussian_scene.rasterizer import rasterize_gaussians
from funfact.ref_lerf import RefLERFScene, RefLERFView


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Ref-LERF camera-aware referring field")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--rgb-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-3)
    parser.add_argument("--semantic-dim", type=int, default=32)
    parser.add_argument("--render-width", type=int, default=320)
    parser.add_argument(
        "--no-camera-conditioning",
        action="store_true",
        help=(
            "Ablation: replace the encoded camera feature with zeros while "
            "retaining the same fusion network; cross-view training is controlled "
            "independently by --no-cross-view-training"
        ),
    )
    parser.add_argument(
        "--no-cross-view-training",
        action="store_true",
        help=(
            "Ablation: use one supervised view per update and disable both the "
            "paired-view mask term and explicit cross-view alignment loss"
        ),
    )
    parser.add_argument("--lambda-align", type=float, default=1.0)
    parser.add_argument(
        "--camera-residual-weight",
        type=float,
        default=1.0,
        help=(
            "Weight of the camera-conditioned residual over the zero-camera "
            "semantic base; 1 reproduces the original fusion"
        ),
    )
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--max-positive-weight", type=float, default=12.0)
    parser.add_argument(
        "--absent-channel-weight",
        type=float,
        default=0.05,
        help="Loss weight for an instance channel whose pseudo mask is empty in the sampled view",
    )
    parser.add_argument("--minimum-pair-overlap", type=float, default=0.3)
    parser.add_argument("--max-pair-neighbors", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--base-field-checkpoint",
        type=Path,
        help=(
            "Initialize from a trained no-camera field, enable the camera "
            "branch, and restart adapter optimization from iteration one"
        ),
    )
    parser.add_argument(
        "--freeze-semantic-base",
        action="store_true",
        help="Freeze semantic features, fusion, and mask head while training the camera encoder",
    )
    parser.add_argument(
        "--zero-init-camera-output",
        action="store_true",
        help="Zero the camera encoder output layer so the adapter initially matches the base field",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def camera_normalization(views: list[RefLERFView], device: torch.device) -> tuple[torch.Tensor, float]:
    centers = np.stack([view.camera_to_world[:3, 3] for view in views]).astype(np.float32)
    center = centers.mean(axis=0)
    scale = max(float(np.linalg.norm(centers - center, axis=1).max() * 1.1), 1e-3)
    return torch.as_tensor(center, dtype=torch.float32, device=device), scale


def main() -> None:
    args = parse_args()
    if args.resume and args.base_field_checkpoint:
        raise ValueError("--resume and --base-field-checkpoint are mutually exclusive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if not 0.0 <= args.absent_channel_weight <= 1.0:
        raise ValueError("--absent-channel-weight must be in [0, 1]")
    if not 0.0 <= args.camera_residual_weight <= 1.0:
        raise ValueError("--camera-residual-weight must be in [0, 1]")

    scene = RefLERFScene(args.scene)
    base, rgb_metadata = load_graphdeco_checkpoint(args.rgb_checkpoint, device=device)
    categories = scene.categories
    cameras = {
        view.frame_id: view.camera(device=str(device), max_width=args.render_width)
        for view in scene.train_views
    }
    targets = {
        view.frame_id: torch.from_numpy(
            view.target_masks(categories, width=cameras[view.frame_id].width, height=cameras[view.frame_id].height)
        ).to(torch.uint8)
        for view in scene.train_views
    }
    use_cross_view_training = not args.no_cross_view_training
    pairs = (
        scene.paired_views(
            minimum_overlap=args.minimum_pair_overlap,
            max_neighbors=args.max_pair_neighbors,
        )
        if use_cross_view_training
        else {}
    )
    pair_edges = sum(len(value) for value in pairs.values()) // 2
    scene_center, scene_scale = camera_normalization(scene.train_views, device)

    base_field_metadata: dict[str, object] = {}
    if args.resume:
        field, resume_metadata = ReferringField.load(args.resume, device=device)
        if field.num_instances != len(categories):
            raise ValueError("Resume checkpoint category count does not match this scene")
        if list(resume_metadata.get("categories", [])) != categories:
            raise ValueError("Resume checkpoint category order does not match this scene")
        requested_camera_conditioning = not args.no_camera_conditioning
        if field.use_camera_conditioning != requested_camera_conditioning:
            raise ValueError(
                "Resume checkpoint camera-conditioning setting does not match the requested ablation"
            )
        if field.camera_residual_weight != args.camera_residual_weight:
            raise ValueError(
                "Resume checkpoint camera residual weight does not match the requested setting"
            )
        start_iteration = int(resume_metadata.get("iteration", 0)) + 1
    elif args.base_field_checkpoint:
        field, base_field_metadata = ReferringField.load(args.base_field_checkpoint, device=device)
        if field.num_instances != len(categories):
            raise ValueError("Base checkpoint category count does not match this scene")
        if list(base_field_metadata.get("categories", [])) != categories:
            raise ValueError("Base checkpoint category order does not match this scene")
        if field.use_camera_conditioning:
            raise ValueError("--base-field-checkpoint must be a no-camera checkpoint")
        if args.no_camera_conditioning:
            raise ValueError("Camera adapter initialization cannot be combined with --no-camera-conditioning")
        field.use_camera_conditioning = True
        field.camera_residual_weight = args.camera_residual_weight
        if args.zero_init_camera_output:
            output_layer = field.camera_encoder.network[-1]
            with torch.no_grad():
                output_layer.weight.zero_()
                output_layer.bias.zero_()
        start_iteration = 1
    else:
        field = ReferringField(
            base.num_gaussians,
            len(categories),
            semantic_dim=args.semantic_dim,
            clip_dim=512,
            use_camera_conditioning=not args.no_camera_conditioning,
            camera_residual_weight=args.camera_residual_weight,
        ).to(device)
        start_iteration = 1

    # This experiment uses CLIP only as a frozen text router during evaluation.
    # Excluding the unused dense CLIP head avoids allocating optimizer state for it.
    for parameter in field.clip_head.parameters():
        parameter.requires_grad_(False)
    if args.freeze_semantic_base:
        field.semantic_features.requires_grad_(False)
        for module in (field.fusion, field.mask_head):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    trainable = [parameter for parameter in field.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters remain after applying freeze options")
    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)
    rng = random.Random(args.seed)
    base_xyz = base.xyz.detach()
    base_scales = base.log_scales.detach()
    base_opacity = base.opacity_logits.detach()
    base_rotations = base.rotation.detach()
    log_path = args.output.with_suffix(".jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    last_iteration = start_iteration - 1
    started_at = time.perf_counter()

    def save(iteration: int) -> None:
        field.save(
            args.output,
            metadata={
                "stage": "ref_lerf_camera_aware_field",
                "scene": scene.name,
                "scene_root": str(args.scene),
                "rgb_checkpoint": str(args.rgb_checkpoint),
                "rgb_metadata": rgb_metadata,
                "iteration": iteration,
                "categories": categories,
                "semantic_dim": field.semantic_dim,
                "use_camera_conditioning": field.use_camera_conditioning,
                "camera_residual_weight": field.camera_residual_weight,
                "render_width": args.render_width,
                "scene_center": scene_center.detach().cpu().tolist(),
                "scene_scale": scene_scale,
                "lambda_align": args.lambda_align if use_cross_view_training else 0.0,
                "configured_lambda_align": args.lambda_align,
                "use_cross_view_training": use_cross_view_training,
                "views_per_update": 2 if use_cross_view_training else 1,
                "dice_weight": args.dice_weight,
                "max_positive_weight": args.max_positive_weight,
                "absent_channel_weight": args.absent_channel_weight,
                "minimum_pair_overlap": args.minimum_pair_overlap,
                "max_pair_neighbors": args.max_pair_neighbors,
                "train_views": len(scene.train_views),
                "test_views_excluded": len(scene.test_views),
                "pair_edges": pair_edges,
                "seed": args.seed,
                "elapsed_seconds": time.perf_counter() - started_at,
                "uses_test_masks_for_training": False,
                "base_field_checkpoint": (
                    str(args.base_field_checkpoint) if args.base_field_checkpoint else None
                ),
                "freeze_semantic_base": args.freeze_semantic_base,
                "zero_init_camera_output": args.zero_init_camera_output,
                "base_field_metadata": base_field_metadata,
            },
        )

    def interrupt(signum: int, _frame: object) -> None:
        save(last_iteration)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    if start_iteration > args.iterations:
        print(f"Checkpoint already reached iteration {start_iteration - 1}")
        return

    print(
        json.dumps(
            {
                "scene": scene.name,
                "gaussians": base.num_gaussians,
                "categories": len(categories),
                "train_views": len(scene.train_views),
                "held_out_test_views": len(scene.test_views),
                "paired_edges": pair_edges,
                "iterations": args.iterations,
                "use_camera_conditioning": field.use_camera_conditioning,
                "use_cross_view_training": use_cross_view_training,
                "views_per_update": 2 if use_cross_view_training else 1,
                "camera_residual_weight": field.camera_residual_weight,
                "device": str(device),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    frame_order = [view.frame_id for view in scene.train_views]
    rolling_loss = 0.0
    for iteration in range(start_iteration, args.iterations + 1):
        frame_id = frame_order[(iteration - 1) % len(frame_order)]
        camera = cameras[frame_id]
        target_a = targets[frame_id].to(device=device, dtype=torch.float32, non_blocking=True)
        fused_a = field(camera, scene_center=scene_center, scene_scale=scene_scale)
        logits_a = field.mask_logits(fused_a)
        render_a = rasterize_gaussians(
            base_xyz,
            base_scales,
            base_opacity,
            camera,
            features=logits_a,
            rotations=base_rotations,
            backend="native",
        )
        valid_a = torch.ones((camera.height, camera.width), dtype=torch.bool, device=device)
        present_a = target_a.flatten(1).any(dim=1)
        channel_weights_a = torch.where(
            present_a,
            torch.ones_like(present_a, dtype=torch.float32),
            torch.full_like(present_a, args.absent_channel_weight, dtype=torch.float32),
        )
        mask_loss_a = multilabel_mask_loss(
            render_a.image,
            target_a,
            valid_a,
            alpha=render_a.alpha,
            dice_weight=args.dice_weight,
            background_weight=0.0,
            channel_weights=channel_weights_a,
            max_positive_weight=args.max_positive_weight,
        )

        mask_loss_b = mask_loss_a.new_zeros(())
        align_loss = mask_loss_a.new_zeros(())
        neighbors = pairs.get(frame_id, []) if use_cross_view_training else []
        pair_id = rng.choice(neighbors) if neighbors else None
        if pair_id is not None:
            pair_camera = cameras[pair_id]
            target_b = targets[pair_id].to(device=device, dtype=torch.float32, non_blocking=True)
            fused_b = field(pair_camera, scene_center=scene_center, scene_scale=scene_scale)
            logits_b = field.mask_logits(fused_b)
            render_b = rasterize_gaussians(
                base_xyz,
                base_scales,
                base_opacity,
                pair_camera,
                features=logits_b,
                rotations=base_rotations,
                backend="native",
            )
            valid_b = torch.ones((pair_camera.height, pair_camera.width), dtype=torch.bool, device=device)
            present_b = target_b.flatten(1).any(dim=1)
            channel_weights_b = torch.where(
                present_b,
                torch.ones_like(present_b, dtype=torch.float32),
                torch.full_like(present_b, args.absent_channel_weight, dtype=torch.float32),
            )
            mask_loss_b = multilabel_mask_loss(
                render_b.image,
                target_b,
                valid_b,
                alpha=render_b.alpha,
                dice_weight=args.dice_weight,
                background_weight=0.0,
                channel_weights=channel_weights_b,
                max_positive_weight=args.max_positive_weight,
            )
            alignment_terms: list[torch.Tensor] = []
            for channel in range(len(categories)):
                confidence_a = sample_image_at_projection(target_a[channel], render_a.projection)[0].squeeze(1)
                confidence_b = sample_image_at_projection(target_b[channel], render_b.projection)[0].squeeze(1)
                if confidence_a.max() <= 0 or confidence_b.max() <= 0:
                    continue
                alignment_terms.append(
                    explicit_alignment_loss(
                        logits_a[:, channel].sigmoid(),
                        logits_b[:, channel].sigmoid(),
                        render_a.projection,
                        render_b.projection,
                        render_a.per_gaussian_weight,
                        render_b.per_gaussian_weight,
                        confidence_a,
                        confidence_b,
                    )
                )
            if alignment_terms:
                align_loss = torch.stack(alignment_terms).mean()

        effective_lambda_align = args.lambda_align if use_cross_view_training else 0.0
        loss = mask_loss_a + mask_loss_b + effective_lambda_align * align_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        last_iteration = iteration
        rolling_loss = 0.9 * rolling_loss + 0.1 * float(loss.detach()) if iteration > start_iteration else float(loss.detach())

        if iteration % args.log_every == 0 or iteration == start_iteration:
            record = {
                "iteration": iteration,
                "loss": float(loss.detach()),
                "rolling_loss": rolling_loss,
                "mask_a": float(mask_loss_a.detach()),
                "mask_b": float(mask_loss_b.detach()),
                "align": float(align_loss.detach()),
                "frame": frame_id,
                "pair": pair_id,
                "elapsed_seconds": time.perf_counter() - started_at,
                "gpu_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if args.save_every > 0 and iteration % args.save_every == 0:
            save(iteration)

    save(args.iterations)
    print(f"Saved Ref-LERF field to {args.output}", flush=True)


if __name__ == "__main__":
    main()
