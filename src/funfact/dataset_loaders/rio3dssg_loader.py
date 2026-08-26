"""RGB-D loader for the 3RScan sequences used by ReLaGS' RIO10 split.

The released 3RScan frames are stored with the RGB image rotated clockwise and
with a low-resolution depth stream. This loader rotates both streams into the
same image convention, registers depth into the RGB camera, and exposes the
standard FunFact DatasetLoader interface.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _read_info_matrix(info_text: str, key: str) -> np.ndarray:
    """Read one 4x4 matrix stored as a flat value list in _info.txt."""
    line = next(line for line in info_text.splitlines() if line.startswith(key))
    values = [float(value) for value in re.split(r"\s+", line.split("=", 1)[1].strip()) if value]
    if len(values) != 16:
        raise ValueError(f"Expected 16 values for {key}, got {len(values)}")
    return np.asarray(values, dtype=np.float64).reshape(4, 4)


def _rotate_intrinsics_clockwise(K: np.ndarray, width: int, height: int) -> np.ndarray:
    """Transform intrinsics after a clockwise 90-degree image rotation."""
    return np.asarray(
        [
            [K[1, 1], 0.0, height - 1.0 - K[1, 2]],
            [0.0, K[0, 0], K[0, 2]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


class Rio3DSSGDatasetLoader:
    """Load one RIO10/3DSSG 3RScan RGB-D sequence for FunFact."""

    dataset_type = "rio3dssg"

    def __init__(
        self,
        dataset_path: str | Path,
        scene_name: str,
        desired_height: int = 960,
        desired_width: int = 540,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.scene_name = scene_name
        self.sequence_dir = self.dataset_path / scene_name / "sequence"
        if not self.sequence_dir.is_dir():
            raise ValueError(f"3RScan sequence directory does not exist: {self.sequence_dir}")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        info_path = self.sequence_dir / "_info.txt"
        info_text = info_path.read_text(encoding="utf-8")
        self.depth_shift = float(
            next(line for line in info_text.splitlines() if line.startswith("m_depthShift")).split("=", 1)[1]
        )
        self.color_intrinsics = _read_info_matrix(info_text, "m_calibrationColorIntrinsic")[:3, :3]
        self.depth_intrinsics = _read_info_matrix(info_text, "m_calibrationDepthIntrinsic")[:3, :3]

        self.desired_height = int(desired_height)
        self.desired_width = int(desired_width)
        self.stride = int(stride)

        color_by_stem = {
            path.name.split(".color.", 1)[0]: path
            for path in self.sequence_dir.glob("*.color.jpg")
        }
        depth_by_stem = {
            path.name.split(".depth.", 1)[0]: path
            for path in self.sequence_dir.glob("*.depth.pgm")
        }
        stems = sorted(color_by_stem)
        if not stems:
            raise ValueError(f"No 3RScan color frames found in {self.sequence_dir}")

        with Image.open(color_by_stem[stems[0]]) as sample_color:
            self._native_color_width, self._native_color_height = sample_color.size

        self.frames: list[tuple[Path, Path, Path]] = []
        for stem in stems[:: self.stride]:
            color_path = color_by_stem[stem]
            depth_path = depth_by_stem.get(stem)
            pose_path = self.sequence_dir / f"{stem}.pose.txt"
            if depth_path is None or not pose_path.exists():
                continue
            self.frames.append((color_path, depth_path, pose_path))
            if max_frames is not None and len(self.frames) >= max_frames:
                break
        if not self.frames:
            raise ValueError(f"No complete RGB-D-pose frames found in {self.sequence_dir}")

    def __len__(self) -> int:
        return len(self.frames)

    def get_scene_metadata(self) -> dict[str, str]:
        return {
            "dataset_type": self.dataset_type,
            "root_path": str(self.dataset_path),
            "scene": self.scene_name,
            "video": "sequence",
        }

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        color_path, depth_path, pose_path = self.frames[idx]

        # 3RScan stores the RGB stream rotated clockwise. Match the convention
        # used by ReLaGS' r3scan OpenSeg preprocessing.
        color_image = Image.open(color_path).convert("RGB").rotate(-90, expand=True)
        color = np.asarray(color_image, dtype=np.uint8)
        native_height, native_width = color.shape[:2]
        color_K = _rotate_intrinsics_clockwise(
            self.color_intrinsics,
            self._native_color_width,
            self._native_color_height,
        )

        raw_depth = np.asarray(Image.open(depth_path), dtype=np.float32) / self.depth_shift
        depth = np.rot90(raw_depth, k=-1)
        depth_K = _rotate_intrinsics_clockwise(
            self.depth_intrinsics,
            raw_depth.shape[1],
            raw_depth.shape[0],
        )
        registered_depth = self._register_depth(
            depth,
            depth_K,
            color_K,
            native_height,
            native_width,
        )

        pose = np.loadtxt(pose_path, dtype=np.float64).reshape(4, 4)
        # A clockwise image rotation changes the camera ray basis by +90 deg;
        # undo that basis change before applying the original c2w pose.
        z_minus_90 = np.asarray(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        pose = pose.copy()
        pose[:3, :3] = pose[:3, :3] @ z_minus_90

        if (native_width, native_height) != (self.desired_width, self.desired_height):
            color = np.asarray(
                Image.fromarray(color).resize(
                    (self.desired_width, self.desired_height), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            registered_depth = cv2.resize(
                registered_depth,
                (self.desired_width, self.desired_height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.float32)
            color_K = color_K.copy()
            color_K[0, :] *= self.desired_width / native_width
            color_K[1, :] *= self.desired_height / native_height

        return {
            "color": color,
            "depth": registered_depth.astype(np.float32),
            "intrinsics": color_K.astype(np.float32),
            "pose": pose.astype(np.float32),
        }

    @staticmethod
    def _register_depth(
        depth: np.ndarray,
        depth_K: np.ndarray,
        color_K: np.ndarray,
        color_height: int,
        color_width: int,
    ) -> np.ndarray:
        """Project depth-camera samples into the rotated RGB image with z-buffering."""
        valid = np.isfinite(depth) & (depth > 0)
        v, u = np.nonzero(valid)
        z = depth[v, u].astype(np.float32)
        x = (u.astype(np.float32) - depth_K[0, 2]) * z / depth_K[0, 0]
        y = (v.astype(np.float32) - depth_K[1, 2]) * z / depth_K[1, 1]
        u_color = np.rint(color_K[0, 0] * x / z + color_K[0, 2]).astype(np.int32)
        v_color = np.rint(color_K[1, 1] * y / z + color_K[1, 2]).astype(np.int32)
        inside = (
            (u_color >= 0)
            & (u_color < color_width)
            & (v_color >= 0)
            & (v_color < color_height)
        )
        flat = v_color[inside] * color_width + u_color[inside]
        values = z[inside]
        registered = np.full(color_height * color_width, np.inf, dtype=np.float32)
        np.minimum.at(registered, flat, values)
        registered[~np.isfinite(registered)] = 0.0
        return registered.reshape(color_height, color_width)
