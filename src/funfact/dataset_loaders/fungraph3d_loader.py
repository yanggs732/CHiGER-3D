"""
FunGraph3D dataset loader.

Modified from OpenFunGraph's dataset loader:
https://github.com/ZhangCYG/OpenFunGraph/blob/main/openfungraph/dataset/datasets_common.py
"""

import glob
import os

import cv2
import numpy as np
import torch
from natsort import natsorted
from PIL import Image

from .colmap import read_model


def as_intrinsics_matrix(intrinsics):
    """
    Get matrix representation of intrinsics.

    """
    K = np.eye(3)
    K[0, 0] = intrinsics[0]
    K[1, 1] = intrinsics[1]
    K[0, 2] = intrinsics[2]
    K[1, 2] = intrinsics[3]
    return K


class FunGraph3DDatasetLoader:
    dataset_type = "fungraph3d"

    def __init__(
        self,
        dataset_path: str,
        scene_name: str,
        video_name: str,
        desired_height: int = 680,
        desired_width: int = 1200,
        stride: int = 1,
    ):
        """
        Initialize FunGraph dataset loader.

        Args:
            dataset_path: Path to the dataset root directory
            scene_name: Name of the scene subfolder
            video_name: Name of the video sequence under the scene subfolder
            desired_height: Target height for image resizing
            desired_width: Target width for image resizing
            stride: Frame sampling stride (1 = every frame, 2 = every other frame, etc.)
        """
        # Set up paths
        self.dataset_path = dataset_path
        self.scene_name = scene_name
        self.video_name = video_name
        self.sequence_dir = os.path.join(dataset_path, scene_name, video_name)

        if not os.path.exists(self.sequence_dir):
            raise ValueError(f"Sequence directory does not exist: {self.sequence_dir}")

        # Store parameters
        self.desired_height = desired_height
        self.desired_width = desired_width
        self.png_depth_scale = 1000.0
        self.stride = stride

        # Load file paths
        self.color_paths, self.depth_paths = self._get_filepaths()

        # Calculate downsample ratios (assuming original size from first image)
        first_color = np.array(Image.open(self.color_paths[0]))
        self.orig_height, self.orig_width = first_color.shape[:2]
        self.height_downsample_ratio = float(self.desired_height) / self.orig_height
        self.width_downsample_ratio = float(self.desired_width) / self.orig_width

        # Read the COLMAP model
        self.cameras, self.images = read_model(self.sequence_dir, ".txt")

        # Load camera poses and intrinsics
        self.poses = self._load_poses()
        self.intrinsics = self._load_intrinsics()

    def get_scene_metadata(self) -> dict:
        """Return the info needed to locate this scene's ground truth."""
        return {
            "dataset_type": self.dataset_type,
            "root_path": str(self.dataset_path),
            "scene": self.scene_name,
            "video": self.video_name,
        }

    def __len__(self) -> int:
        """Return the number of frames in the sequence."""
        return len(self.color_paths)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        """
        Get item at given index as numpy arrays.

        Args:
            idx: Frame index

        Returns:
            Dictionary containing:
                - 'color': RGB image (H, W, 3) uint8
                - 'depth': Depth image (H, W) float32 in meters
                - 'intrinsics': Camera intrinsics (3, 3) float32
                - 'pose': Camera pose (4, 4) float32 (camera-to-world transform)
        """
        # Load color image
        color_path = self.color_paths[idx]
        color = np.asarray(Image.open(color_path), dtype=np.float32)
        color = self._preprocess_color(color).astype(np.uint8)

        # Load depth image
        depth_path = self.depth_paths[idx]
        if depth_path.endswith(".png"):
            depth = np.asarray(Image.open(depth_path), dtype=np.float32)
        elif depth_path.endswith(".npy"):
            depth = np.load(depth_path).astype(np.float32)
        else:
            raise ValueError(f"Unsupported depth file format: {depth_path}")

        depth = self._preprocess_depth(depth)

        # Get camera intrinsics and pose as numpy arrays
        intrinsics = self.intrinsics.numpy()
        pose = self.poses[idx].numpy()

        return {"color": color, "depth": depth, "intrinsics": intrinsics, "pose": pose}

    def _get_filepaths(self) -> tuple[list, list]:
        """Get color/depth paths paired by frame stem and stride-sampled.

        Color and depth frames are matched by their filename stem (e.g. ``frame_00000``).
        """
        # Look for RGB images
        rgb_dir = os.path.join(self.sequence_dir, "rgb")
        if not os.path.exists(rgb_dir):
            raise ValueError(f"RGB directory does not exist: {rgb_dir}")

        color_patterns = ["*.jpg", "*.jpeg", "*.png"]
        color_files = []
        for pattern in color_patterns:
            color_files.extend(glob.glob(os.path.join(rgb_dir, pattern)))

        # Look for depth images
        depth_dir = os.path.join(self.sequence_dir, "depth")
        if not os.path.exists(depth_dir):
            raise ValueError(f"Depth directory does not exist: {depth_dir}")

        depth_patterns = ["*.png", "*.npy"]
        depth_files = []
        for pattern in depth_patterns:
            depth_files.extend(glob.glob(os.path.join(depth_dir, pattern)))

        if not color_files:
            raise ValueError(f"No color images found in {self.sequence_dir}")
        if not depth_files:
            raise ValueError(f"No depth images found in {self.sequence_dir}")

        # Pair by frame stem so color/depth stay aligned even if one side is missing frames.
        depth_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in depth_files}
        color_paths, depth_paths = [], []
        for color_path in natsorted(color_files):
            stem = os.path.splitext(os.path.basename(color_path))[0]
            depth_path = depth_by_stem.get(stem)
            if depth_path is None:
                raise ValueError(f"No depth image found for color frame '{stem}' in {depth_dir}")
            color_paths.append(color_path)
            depth_paths.append(depth_path)

        # Apply stride after pairing so color/depth remain aligned.
        return color_paths[:: self.stride], depth_paths[:: self.stride]

    def _load_poses(self) -> list[torch.Tensor]:
        """Load a camera-to-world pose per color frame, matched by exact filename basename."""
        pose_by_name = {
            os.path.basename(image.name): np.linalg.inv(image.world_to_camera) for image in self.images.values()
        }

        poses = []
        for color_path in self.color_paths:
            name = os.path.basename(color_path)
            c2w = pose_by_name.get(name)
            if c2w is None:
                raise ValueError(f"No COLMAP pose found for frame '{name}' in {self.sequence_dir}")
            poses.append(torch.from_numpy(c2w).float())
        return poses

    def _load_intrinsics(self) -> torch.Tensor:
        """Load camera intrinsics from COLMAP data."""
        # Get the first camera (assuming all images use the same camera)
        camera_id = list(self.cameras.keys())[0]
        camera = self.cameras[camera_id]

        # Extract intrinsics based on camera model
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model == "SIMPLE_PINHOLE":
            f, cx, cy = camera.params
            fx = fy = f
        else:
            raise ValueError(f"Unsupported camera model: {camera.model}")

        # Create intrinsics matrix and scale for desired resolution
        K = as_intrinsics_matrix([fx, fy, cx, cy])

        # Scale intrinsics for resized images
        K[0, 0] *= self.width_downsample_ratio  # fx
        K[1, 1] *= self.height_downsample_ratio  # fy
        K[0, 2] *= self.width_downsample_ratio  # cx
        K[1, 2] *= self.height_downsample_ratio  # cy

        return torch.from_numpy(K).float()

    def _preprocess_color(self, color: np.ndarray) -> np.ndarray:
        """Preprocess color image: resize and optionally normalize."""
        # Resize image
        color = cv2.resize(
            color,
            (self.desired_width, self.desired_height),
            interpolation=cv2.INTER_LINEAR,
        )

        return color

    def _preprocess_depth(self, depth: np.ndarray) -> np.ndarray:
        """Preprocess depth image: resize, scale to meters, and add channel dimension."""
        # Resize depth image
        depth = cv2.resize(
            depth.astype(np.float32),
            (self.desired_width, self.desired_height),
            interpolation=cv2.INTER_NEAREST,
        )

        # Convert to meters
        depth = depth / self.png_depth_scale

        return depth
