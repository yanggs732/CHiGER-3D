"""Train the RGB Gaussian scene from an exported RGB-D semantic dataset.

Example:
  python scripts/train_rgb_gs.py --dataset output/.../semantic_dataset \
      --output output/.../rgb_gs.pth --iterations 30000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from funfact.gaussian_scene import CameraView, GaussianScene
from funfact.gaussian_scene.initialization import initialize_from_rgbd, scene_stats
from funfact.semantic_dataset import SemanticSceneDataset


def resized_color(frame: dict, width: int) -> torch.Tensor:
    color = frame["color"]
    if color.shape[1] > width:
        scale = width / color.shape[1]
        color = cv2.resize(color, (int(round(color.shape[1] * scale)), int(round(color.shape[0] * scale))))
    return torch.from_numpy(color).float().permute(2, 0, 1) / 255.0


def image_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    l1 = (predicted - target).abs().mean()
    predicted_mean = F.avg_pool2d(predicted, kernel_size=5, stride=1, padding=2)
    target_mean = F.avg_pool2d(target, kernel_size=5, stride=1, padding=2)
    contrast = (predicted - predicted_mean) * (target - target_mean)
    structure = 1.0 - contrast.mean().clamp(-1.0, 1.0)
    return 0.85 * l1 + 0.15 * structure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RGB Gaussian scene from RGB-D frames.")
    parser.add_argument("--dataset", type=Path, required=True, help="Semantic dataset directory.")
    parser.add_argument("--output", type=Path, required=True, help="RGB Gaussian checkpoint (.pth).")
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--point-stride", type=int, default=4)
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--max-points", type=int, default=50_000)
    parser.add_argument(
        "--balance-frames",
        action="store_true",
        help="Allocate an equal RGB-D point quota to every frame before voxel deduplication.",
    )
    parser.add_argument("--max-depth", type=float, default=20.0)
    parser.add_argument("--render-width", type=int, default=320)
    parser.add_argument("--max-radius", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = SemanticSceneDataset(args.dataset, split="all")
    frames = [dataset[index] for index in range(len(dataset))]
    xyz, rgb, scales = initialize_from_rgbd(
        frames,
        stride=args.point_stride,
        max_depth=args.max_depth,
        voxel_size=args.voxel_size,
        max_points=args.max_points,
        balance_frames=args.balance_frames,
    )
    scene = GaussianScene(xyz.to(device), rgb.to(device), scales.to(device)).to(device)
    center, scale = scene_stats(scene.xyz)
    optimizer = torch.optim.Adam(scene.parameters(), lr=args.learning_rate)
    frame_order = list(range(len(frames)))
    if not frame_order:
        raise RuntimeError("The exported dataset contains no frames")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for iteration in range(1, args.iterations + 1):
        frame_index = frame_order[(iteration - 1) % len(frame_order)]
        frame = frames[frame_index]
        camera = CameraView.from_frame(frame, device=device, max_width=args.render_width)
        target = resized_color(frame, args.render_width).to(device)
        result = scene.render(
            camera,
            background=torch.zeros(3, device=device),
            max_radius=args.max_radius,
        )
        predicted = result.image.unsqueeze(0)
        loss = image_loss(predicted, target.unsqueeze(0))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if iteration == 1 or iteration % 100 == 0:
            print(f"[RGB-GS] iter={iteration:06d} loss={loss.item():.6f} points={scene.num_gaussians}")
        if args.save_every and iteration % args.save_every == 0:
            scene.save(
                args.output,
                metadata={
                    "stage": "rgb",
                    "iteration": iteration,
                    "dataset": str(args.dataset),
                    "scene_center": center.detach().cpu().tolist(),
                    "scene_scale": scale,
                    "render_width": args.render_width,
                    "point_stride": args.point_stride,
                    "voxel_size": args.voxel_size,
                    "balance_frames": args.balance_frames,
                },
            )
    scene.save(
        args.output,
        metadata={
            "stage": "rgb",
            "iteration": args.iterations,
            "dataset": str(args.dataset),
            "scene_center": center.detach().cpu().tolist(),
            "scene_scale": scale,
            "render_width": args.render_width,
            "point_stride": args.point_stride,
            "voxel_size": args.voxel_size,
            "balance_frames": args.balance_frames,
        },
    )
    print(json.dumps({"checkpoint": str(args.output), "points": scene.num_gaussians}, ensure_ascii=False))


if __name__ == "__main__":
    main()
