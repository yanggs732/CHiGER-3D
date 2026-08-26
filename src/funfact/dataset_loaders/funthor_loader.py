import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class FunThorDatasetLoader:
    dataset_type = "funthor"

    def __init__(self, dataset_path: str | os.PathLike, scene_name: str) -> None:
        """
        Initialize the dataset loader.

        Args:
            dataset_path: Path to the dataset root directory.
            scene_name: Name of the scene (e.g., FloorPlan5_physics).
        """
        self.dataset_path = Path(dataset_path)
        self.scene_name = scene_name
        self.scene_dir = self.dataset_path / scene_name
        self.data_dir = self.scene_dir / "dataset"

        self.color_dir = self.data_dir / "color"
        self.depth_dir = self.data_dir / "depth"
        self.pose_dir = self.data_dir / "pose"
        self.intrinsics_file = self.data_dir / "intrinsics.npy"

        # Validate directories exist
        self._validate_dataset()

        # Load intrinsics once (same for all images)
        self.intrinsics = self._load_intrinsics()

        # Get list of image files
        self.color_files = sorted(self.color_dir.glob("*.png"))
        self.n_images = len(self.color_files)

    def get_scene_metadata(self) -> dict[str, Any]:
        """Return the info needed to locate this scene's ground truth."""
        return {
            "dataset_type": self.dataset_type,
            "root_path": str(self.dataset_path),
            "scene": self.scene_name,
        }

    def _validate_dataset(self):
        """Validate that all required directories and files exist."""
        if not self.scene_dir.is_dir():
            raise FileNotFoundError(f"Scene directory not found: {self.scene_dir}")
        if not self.color_dir.is_dir():
            raise FileNotFoundError(f"Color directory not found: {self.color_dir}")
        if not self.depth_dir.is_dir():
            raise FileNotFoundError(f"Depth directory not found: {self.depth_dir}")
        if not self.pose_dir.is_dir():
            raise FileNotFoundError(f"Pose directory not found: {self.pose_dir}")
        if not self.intrinsics_file.is_file():
            raise FileNotFoundError(f"Intrinsics file not found: {self.intrinsics_file}")

    def _load_intrinsics(self) -> np.ndarray:
        """
        Load camera intrinsics matrix from file.

        Returns:
            3x3 intrinsics matrix as numpy array
        """
        intrinsics = np.load(self.intrinsics_file)
        return intrinsics

    def _load_color(self, idx: int) -> np.ndarray:
        """
        Load color image.

        Args:
            idx: Image index

        Returns:
            Color image as numpy array (H, W, 3) in range [0, 255]
        """
        filepath = self.color_dir / f"{idx:06d}.png"
        color = np.array(Image.open(filepath))
        return color

    def _load_depth(self, idx: int) -> np.ndarray:
        """
        Load depth image.

        Args:
            idx: Image index

        Returns:
            Depth image as numpy array (H, W) in meters
        """
        filepath = self.depth_dir / f"{idx:06d}.png"
        depth_img = Image.open(filepath)
        depth = np.array(depth_img).astype(np.float32)

        depth = depth / 1000.0

        return depth

    def _load_pose(self, idx: int) -> np.ndarray:
        """
        Load camera pose matrix.

        Args:
            idx: Image index

        Returns:
            4x4 camera pose matrix as numpy array (camera-to-world transform)
        """
        filepath = self.pose_dir / f"{idx:06d}.npy"
        pose = np.load(filepath)
        return pose

    def __len__(self) -> int:
        """Return the number of images in the dataset."""
        return self.n_images

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        """
        Get a single data sample.

        Args:
            idx: Image index

        Returns:
            Dictionary containing:
                - 'color': RGB image (H, W, 3) uint8
                - 'depth': Depth image (H, W) float32 in meters
                - 'intrinsics': Camera intrinsics (3, 3) float64
                - 'pose': Camera pose (4, 4) float64
        """
        if idx < 0 or idx >= self.n_images:
            raise IndexError(f"Index {idx} out of range [0, {self.n_images})")

        color = self._load_color(idx)
        depth = self._load_depth(idx)
        pose = self._load_pose(idx)

        return {"color": color, "depth": depth, "intrinsics": self.intrinsics, "pose": pose}
