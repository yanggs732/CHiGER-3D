"""Ref-LERF data adapter used by the camera-aware referring experiment.

The official benchmark stores RGB images and COLMAP cameras, training pseudo
masks under ``gt_mask`` and held-out manual masks under ``mask``.  This module
keeps that split explicit so evaluation masks can never be selected as
training supervision by accident.
"""

from __future__ import annotations

import json
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .gaussian_scene.camera import CameraView


_CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def _read(fid: object, count: int, fmt: str) -> tuple[object, ...]:
    data = fid.read(count)  # type: ignore[attr-defined]
    if len(data) != count:
        raise ValueError("Unexpected end of COLMAP binary file")
    return struct.unpack("<" + fmt, data)


def quaternion_to_rotation(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP's ``[qw, qx, qy, qz]`` quaternion to a rotation."""
    qw, qx, qy, qz = [float(value) for value in qvec]
    return np.asarray(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz, 2 * qz * qx + 2 * qw * qy],
            [2 * qx * qy + 2 * qw * qz, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
            [2 * qz * qx - 2 * qw * qy, 2 * qy * qz + 2 * qw * qx, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    parameters: np.ndarray

    def intrinsics(self) -> np.ndarray:
        if self.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            focal, cx, cy = self.parameters[:3]
            fx = fy = focal
        elif self.model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"}:
            fx, fy, cx, cy = self.parameters[:4]
        else:
            raise ValueError(f"Unsupported Ref-LERF COLMAP camera model: {self.model}")
        return np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    camera_id: int
    name: str
    world_to_camera: np.ndarray
    point3d_ids: np.ndarray

    @property
    def camera_to_world(self) -> np.ndarray:
        return np.linalg.inv(self.world_to_camera).astype(np.float32)


def read_colmap_cameras(path: str | Path) -> dict[int, ColmapCamera]:
    cameras: dict[int, ColmapCamera] = {}
    with Path(path).open("rb") as fid:
        (count,) = _read(fid, 8, "Q")
        for _ in range(int(count)):
            camera_id, model_id, width, height = _read(fid, 24, "iiQQ")
            if int(model_id) not in _CAMERA_MODELS:
                raise ValueError(f"Unknown COLMAP camera model id {model_id}")
            model, parameter_count = _CAMERA_MODELS[int(model_id)]
            parameters = np.asarray(_read(fid, 8 * parameter_count, "d" * parameter_count), dtype=np.float64)
            cameras[int(camera_id)] = ColmapCamera(
                int(camera_id), model, int(width), int(height), parameters
            )
    return cameras


def read_colmap_images(path: str | Path) -> dict[int, ColmapImage]:
    images: dict[int, ColmapImage] = {}
    with Path(path).open("rb") as fid:
        (count,) = _read(fid, 8, "Q")
        for _ in range(int(count)):
            values = _read(fid, 64, "idddddddi")
            image_id = int(values[0])
            qvec = np.asarray(values[1:5], dtype=np.float64)
            tvec = np.asarray(values[5:8], dtype=np.float64)
            camera_id = int(values[8])
            name_bytes = bytearray()
            while True:
                (character,) = _read(fid, 1, "c")
                if character == b"\x00":
                    break
                name_bytes.extend(character)
            (point_count,) = _read(fid, 8, "Q")
            observations = _read(fid, 24 * int(point_count), "ddq" * int(point_count))
            point3d_ids = np.asarray(observations[2::3], dtype=np.int64)
            world_to_camera = np.eye(4, dtype=np.float32)
            world_to_camera[:3, :3] = quaternion_to_rotation(qvec)
            world_to_camera[:3, 3] = tvec.astype(np.float32)
            images[image_id] = ColmapImage(
                image_id=image_id,
                camera_id=camera_id,
                name=name_bytes.decode("utf-8"),
                world_to_camera=world_to_camera,
                point3d_ids=point3d_ids,
            )
    return images


@dataclass(frozen=True)
class RefLERFObject:
    category: str
    segmentation: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class RefLERFView:
    frame_id: str
    split: str
    image_path: Path
    json_path: Path
    mask_root: Path
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    width: int
    height: int
    objects: tuple[RefLERFObject, ...]
    visible_point_ids: frozenset[int]

    def camera(self, *, device: str, max_width: int | None = None) -> CameraView:
        width, height = self.width, self.height
        intrinsics = self.intrinsics.copy()
        if max_width is not None and width > max_width:
            scale = float(max_width) / float(width)
            width = int(round(width * scale))
            height = int(round(height * scale))
            intrinsics[0, :] *= scale
            intrinsics[1, :] *= scale
        import torch

        return CameraView(
            intrinsics=torch.as_tensor(intrinsics, dtype=torch.float32, device=device),
            camera_to_world=torch.as_tensor(self.camera_to_world, dtype=torch.float32, device=device),
            width=width,
            height=height,
        )

    def target_masks(self, categories: list[str], *, width: int, height: int) -> np.ndarray:
        by_category = {item.category: item for item in self.objects}
        masks: list[np.ndarray] = []
        for category in categories:
            item = by_category.get(category)
            if item is None:
                masks.append(np.zeros((height, width), dtype=np.float32))
                continue
            path = self.mask_root / item.segmentation
            if not path.exists():
                masks.append(np.zeros((height, width), dtype=np.float32))
                continue
            mask = Image.open(path).convert("L")
            if mask.size != (width, height):
                mask = mask.resize((width, height), resample=Image.Resampling.NEAREST)
            masks.append((np.asarray(mask) > 0).astype(np.float32))
        return np.stack(masks, axis=0)


def _load_objects(path: Path) -> tuple[RefLERFObject, ...]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(
        RefLERFObject(
            category=str(item["category"]).strip(),
            segmentation=str(item["segmentation"]),
            sentences=tuple(str(sentence).strip() for sentence in item.get("sentence", []) if str(sentence).strip()),
        )
        for item in payload.get("object", [])
    )


class RefLERFScene:
    """Official Ref-LERF scene with an immutable train/test split."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        sparse = self.root / "sparse" / "0"
        cameras = read_colmap_cameras(sparse / "cameras.bin")
        images = read_colmap_images(sparse / "images.bin")
        views: list[RefLERFView] = []
        for image in sorted(images.values(), key=lambda item: item.name):
            frame_id = Path(image.name).stem
            train_json = self.root / "json" / "train_json" / f"{frame_id}.json"
            test_json = self.root / "json" / "test_json" / f"{frame_id}.json"
            if train_json.exists():
                split, annotation, mask_root = "train", train_json, self.root / "gt_mask"
            elif test_json.exists():
                split, annotation, mask_root = "test", test_json, self.root / "mask"
            else:
                continue
            camera = cameras[image.camera_id]
            image_path = self.root / "images" / image.name
            if not image_path.exists():
                raise FileNotFoundError(image_path)
            valid_points = frozenset(int(value) for value in image.point3d_ids if int(value) >= 0)
            views.append(
                RefLERFView(
                    frame_id=frame_id,
                    split=split,
                    image_path=image_path,
                    json_path=annotation,
                    mask_root=mask_root,
                    intrinsics=camera.intrinsics(),
                    camera_to_world=image.camera_to_world,
                    width=camera.width,
                    height=camera.height,
                    objects=_load_objects(annotation),
                    visible_point_ids=valid_points,
                )
            )
        self.train_views = [view for view in views if view.split == "train"]
        self.test_views = [view for view in views if view.split == "test"]
        self.categories = sorted({item.category for view in self.train_views for item in view.objects})
        if not self.train_views or not self.test_views or not self.categories:
            raise ValueError(f"Incomplete Ref-LERF scene at {self.root}")

    @property
    def name(self) -> str:
        return self.root.name

    def sentence_prototypes(self) -> dict[str, list[str]]:
        prototypes: dict[str, list[str]] = defaultdict(list)
        for view in self.train_views:
            for item in view.objects:
                prototypes[item.category].extend(item.sentences)
        return dict(prototypes)

    def paired_views(self, *, minimum_overlap: float = 0.3, max_neighbors: int = 8) -> dict[str, list[str]]:
        """Return train pairs sharing at least ``minimum_overlap`` COLMAP tracks."""
        result: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for index, left in enumerate(self.train_views):
            for right in self.train_views[index + 1 :]:
                denominator = min(len(left.visible_point_ids), len(right.visible_point_ids))
                if denominator == 0:
                    continue
                overlap = len(left.visible_point_ids & right.visible_point_ids) / denominator
                if overlap < minimum_overlap:
                    continue
                result[left.frame_id].append((right.frame_id, overlap))
                result[right.frame_id].append((left.frame_id, overlap))
        return {
            frame_id: [other for other, _ in sorted(neighbors, key=lambda item: item[1], reverse=True)[:max_neighbors]]
            for frame_id, neighbors in result.items()
        }

    def iter_test_queries(self) -> Iterable[tuple[RefLERFView, RefLERFObject, str]]:
        for view in self.test_views:
            for item in view.objects:
                for sentence in item.sentences:
                    yield view, item, sentence
