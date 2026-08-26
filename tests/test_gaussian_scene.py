from __future__ import annotations

import numpy as np
import open3d as o3d
import torch

from funfact.gaussian_scene import CameraView, ReferringField
from funfact.gaussian_scene.losses import multilabel_mask_loss
from funfact.gaussian_scene.rasterizer import rasterize_gaussians
from funfact.semantic_dataset import SemanticDatasetExporter, SemanticSceneDataset


class _Detections:
    def __init__(self, masks, boxes, names, vlm_ids):
        self.mask = np.asarray(masks, dtype=bool)
        self.xyxy = np.asarray(boxes, dtype=np.float32)
        self.data = {"obj_name": np.asarray(names), "vlm_object_id": np.asarray(vlm_ids)}

    def __len__(self):
        return len(self.mask)


def _pcd(points: np.ndarray) -> o3d.geometry.PointCloud:
    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(points)
    result.colors = o3d.utility.Vector3dVector(np.ones_like(points))
    return result


def test_raw_object_and_part_masks_are_overlapping(tmp_path):
    height = width = 8
    color = np.full((height, width, 3), 128, dtype=np.uint8)
    depth = np.ones((height, width), dtype=np.float32)
    K = np.array([[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    object_mask = np.zeros((height, width), dtype=bool)
    object_mask[1:7, 1:7] = True
    part_mask = np.zeros((height, width), dtype=bool)
    part_mask[3:5, 3:5] = True
    exporter = SemanticDatasetExporter(tmp_path / "semantic", validation_ratio=0.2)
    exporter.add_frame(
        0,
        color,
        depth,
        K,
        pose,
        _Detections([object_mask], [[1, 1, 7, 7]], ["box"], [0]),
        _Detections([part_mask], [[3, 3, 5, 5]], ["handle"], [0]),
    )
    object_points = np.array([[0.0, 0.0, 1.0], [0.1, 0.1, 1.0]], dtype=np.float32)
    part_points = np.array([[0.0, 0.0, 1.0], [0.02, 0.02, 1.0]], dtype=np.float32)
    exporter.finalize(
        [
            {"pcd": _pcd(object_points), "is_object": 1, "name": "box", "all_names": ["box"]},
            {"pcd": _pcd(part_points), "is_object": 0, "name": "handle", "all_names": ["handle"]},
        ]
    )
    dataset = SemanticSceneDataset(tmp_path / "semantic", split="all")
    frame = dataset[0]
    assert frame["masks"].shape == (2, height, width)
    assert np.any(frame["masks"][0] & frame["masks"][1])
    assert frame["global_instance_ids"].tolist()[0]
    assert frame["parent_global_instance_ids"].tolist()[1] == frame["global_instance_ids"].tolist()[0]


def test_gaussian_rasterizer_and_multilabel_loss_have_gradients():
    device = torch.device("cpu")
    frame = {
        "color": np.zeros((12, 12, 3), dtype=np.uint8),
        "intrinsics": np.array([[8.0, 0.0, 5.5], [0.0, 8.0, 5.5], [0.0, 0.0, 1.0]], dtype=np.float32),
        "pose": np.eye(4, dtype=np.float32),
    }
    camera = CameraView.from_frame(frame, device=device)
    xyz = torch.tensor([[0.0, 0.0, 1.0], [0.2, 0.0, 1.0]], requires_grad=True)
    log_scales = torch.full((2, 3), -3.5, requires_grad=True)
    opacity = torch.zeros((2, 1), requires_grad=True)
    features = torch.randn((2, 3), requires_grad=True)
    result = rasterize_gaussians(xyz, log_scales, opacity, camera, features=features, max_radius=4)
    assert result.image.shape == (3, 12, 12)
    loss = result.image.square().mean()
    loss.backward()
    assert features.grad is not None
    assert xyz.grad is not None
    logits = torch.zeros((2, 12, 12), requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 5, 5] = 1.0
    target[1, 5, 5] = 1.0
    mask_loss = multilabel_mask_loss(logits, target, target.any(dim=0))
    mask_loss.backward()
    assert logits.grad is not None


def test_camera_conditioned_field_shape():
    frame = {
        "color": np.zeros((8, 8, 3), dtype=np.uint8),
        "intrinsics": np.array([[6.0, 0.0, 3.5], [0.0, 6.0, 3.5], [0.0, 0.0, 1.0]], dtype=np.float32),
        "pose": np.eye(4, dtype=np.float32),
    }
    camera = CameraView.from_frame(frame, device="cpu")
    field = ReferringField(4, 3, semantic_dim=16)
    fused = field(camera, scene_center=torch.zeros(3), scene_scale=1.0)
    assert fused.shape == (4, 16)
    assert field.mask_logits(fused, [0, 2]).shape == (4, 2)
    assert field.clip_embeddings(fused).shape == (4, 512)


def test_no_camera_conditioning_is_invariant_to_camera_pose():
    field = ReferringField(
        num_gaussians=3,
        num_instances=2,
        semantic_dim=8,
        use_camera_conditioning=False,
    )
    first_frame = {
        "color": np.zeros((8, 8, 3), dtype=np.uint8),
        "intrinsics": np.array(
            [[6.0, 0.0, 3.5], [0.0, 6.0, 3.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "pose": np.eye(4, dtype=np.float32),
    }
    second_frame = dict(first_frame)
    second_pose = np.eye(4, dtype=np.float32)
    second_pose[:3, 3] = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    second_frame["pose"] = second_pose
    first_camera = CameraView.from_frame(first_frame, device="cpu")
    second_camera = CameraView.from_frame(second_frame, device="cpu")

    first = field(first_camera, scene_center=torch.zeros(3), scene_scale=1.0)
    second = field(second_camera, scene_center=torch.zeros(3), scene_scale=1.0)

    assert torch.equal(first, second)


def test_zero_camera_scale_is_invariant_to_camera_pose():
    field = ReferringField(
        num_gaussians=3,
        num_instances=2,
        semantic_dim=8,
        use_camera_conditioning=True,
    )
    frame = {
        "color": np.zeros((8, 8, 3), dtype=np.uint8),
        "intrinsics": np.array(
            [[6.0, 0.0, 3.5], [0.0, 6.0, 3.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "pose": np.eye(4, dtype=np.float32),
    }
    moved_frame = dict(frame)
    moved_pose = np.eye(4, dtype=np.float32)
    moved_pose[:3, 3] = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    moved_frame["pose"] = moved_pose
    first_camera = CameraView.from_frame(frame, device="cpu")
    second_camera = CameraView.from_frame(moved_frame, device="cpu")

    first = field(
        first_camera,
        scene_center=torch.zeros(3),
        scene_scale=1.0,
        camera_conditioning_scale=0.0,
    )
    second = field(
        second_camera,
        scene_center=torch.zeros(3),
        scene_scale=1.0,
        camera_conditioning_scale=0.0,
    )

    assert torch.equal(first, second)


def test_camera_residual_weight_zero_is_invariant_to_camera_pose():
    field = ReferringField(
        num_gaussians=3,
        num_instances=2,
        semantic_dim=8,
        use_camera_conditioning=True,
        camera_residual_weight=0.0,
    )
    frame = {
        "color": np.zeros((8, 8, 3), dtype=np.uint8),
        "intrinsics": np.array(
            [[6.0, 0.0, 3.5], [0.0, 6.0, 3.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "pose": np.eye(4, dtype=np.float32),
    }
    moved_frame = dict(frame)
    moved_pose = np.eye(4, dtype=np.float32)
    moved_pose[:3, 3] = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    moved_frame["pose"] = moved_pose
    first_camera = CameraView.from_frame(frame, device="cpu")
    second_camera = CameraView.from_frame(moved_frame, device="cpu")

    first = field(first_camera, scene_center=torch.zeros(3), scene_scale=1.0)
    second = field(second_camera, scene_center=torch.zeros(3), scene_scale=1.0)

    assert torch.equal(first, second)
