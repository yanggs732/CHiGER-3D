"""
SceneFun3D dataset loader.

Modified from OpenFunGraph's dataset loader:
https://github.com/ZhangCYG/OpenFunGraph/blob/main/openfungraph/dataset/datasets_common.py
"""

import glob
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from natsort import natsorted
from PIL import Image


def as_intrinsics_matrix(intrinsics):
    """
    Get matrix representation of intrinsics.

    Args:
        intrinsics: List or array of [fx, fy, cx, cy]

    Returns:
        3x3 intrinsics matrix
    """
    K = np.eye(3)
    K[0, 0] = intrinsics[0]  # fx
    K[1, 1] = intrinsics[1]  # fy
    K[0, 2] = intrinsics[2]  # cx
    K[1, 2] = intrinsics[3]  # cy
    return K


def as_intrinsics_matrix_rotated(intrinsics, ori_height):
    """
    Get matrix representation of intrinsics for 90-degree clockwise rotated images.

    After rotating an image 90 degrees clockwise:
    - fx and fy are swapped
    - cx becomes (ori_height - cy)
    - cy becomes cx

    Args:
        intrinsics: List or array of [fx, fy, cx, cy]
        ori_height: Original image height before rotation

    Returns:
        3x3 intrinsics matrix for rotated image
    """
    K = np.eye(3)
    K[0, 0] = intrinsics[1]  # fx_rotated = fy
    K[1, 1] = intrinsics[0]  # fy_rotated = fx
    K[0, 2] = ori_height - intrinsics[3]  # cx_rotated = ori_height - cy
    K[1, 2] = intrinsics[2]  # cy_rotated = cx
    return K


def parse_pincam_intrinsics(pincam_path: str) -> np.ndarray:
    """
    Parse camera intrinsics from .pincam file.

    Format: width height fx fy cx cy

    Args:
        pincam_path: Path to .pincam file

    Returns:
        Intrinsics as [fx, fy, cx, cy]
    """
    with open(pincam_path, "r") as f:
        line = f.readline().strip()
        tokens = line.split()
        _, _, fx, fy, cx, cy = map(float, tokens)
        return np.array([fx, fy, cx, cy])


def parse_trajectory_file(traj_path: str) -> dict[str, np.ndarray]:
    """
    Parse camera poses from trajectory file.

    Format: timestamp rx ry rz tx ty tz (angle-axis rotation + translation)

    Args:
        traj_path: Path to .traj file

    Returns:
        Dictionary mapping timestamp strings to 4x4 camera-to-world pose matrices
    """
    poses_dict = {}

    with open(traj_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        tokens = line.strip().split()
        if len(tokens) != 7:
            continue

        timestamp = tokens[0]
        # Rotation in angle-axis representation
        angle_axis = np.array([float(tokens[1]), float(tokens[2]), float(tokens[3])])
        # Translation
        translation = np.array([float(tokens[4]), float(tokens[5]), float(tokens[6])])

        # Convert angle-axis to rotation matrix using Rodrigues formula
        rotation_matrix, _ = cv2.Rodrigues(angle_axis)

        # Build world-to-camera matrix
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = rotation_matrix
        world_to_camera[:3, 3] = translation

        # Invert to get camera-to-world
        camera_to_world = np.linalg.inv(world_to_camera)

        # Round timestamp to 3 decimal places for matching
        timestamp_key = f"{float(timestamp):.3f}"
        poses_dict[timestamp_key] = camera_to_world

    return poses_dict


def find_nearest_pose(
    timestamp: str, poses_dict: dict[str, np.ndarray], threshold: float = 0.2
) -> Optional[np.ndarray]:
    """
    Find the nearest pose for a given timestamp.

    Args:
        timestamp: Target timestamp as string
        poses_dict: Dictionary of poses
        threshold: Maximum time difference threshold

    Returns:
        4x4 pose matrix or None if no match within threshold
    """
    if not poses_dict:
        return None

    target_time = float(timestamp)

    # Find closest timestamp
    closest_key = None
    min_diff = float("inf")

    for key in poses_dict.keys():
        diff = abs(float(key) - target_time)
        if diff < min_diff:
            min_diff = diff
            closest_key = key

    if closest_key is None or min_diff > threshold:
        return None

    return poses_dict[closest_key]


class SceneFun3DDatasetLoader:
    """
    Dataloader for SceneFun3D dataset.
    """

    dataset_type = "scenefun3d"

    def __init__(
        self,
        dataset_root: str,
        scene_name: str,
        video_name: str,
        desired_height: int = 900,
        desired_width: int = 1200,
        stride: int = 1,
    ):
        """
        Initialize SceneFun3D dataset loader.

        Args:
            dataset_root: Root directory of SceneFun3D dataset (e.g., /path/to/SceneFun3D_Graph)
            scene_name: Scene name (e.g., 'dev/420683', 'test/421380')
            video_name: Video name (e.g., '42445135')
            desired_height: Target height for resizing images
            desired_width: Target width for resizing images
            stride: Frame sampling stride (1 = every frame, 2 = every other frame, etc.)
        """
        self.dataset_root = dataset_root
        self.scene_name = scene_name
        self.video_name = video_name
        self.desired_height = desired_height
        self.desired_width = desired_width
        self.stride = stride
        self.png_depth_scale = 1000.0

        # Load camera axis from metadata
        self.camera_axis = self._load_camera_axis()
        if self.camera_axis == "Down":
            raise NotImplementedError("Camera axis 'Down' is not supported yet.")

        # Construct paths
        self.sequence_dir = os.path.join(dataset_root, scene_name, video_name)
        self.rgb_dir = os.path.join(self.sequence_dir, "wide")
        self.depth_dir = os.path.join(self.sequence_dir, "highres_depth")
        self.intrinsics_dir = os.path.join(self.sequence_dir, "wide_intrinsics")
        self.traj_path = os.path.join(self.sequence_dir, "lowres_wide.traj")

        # Validate paths
        self._validate_paths()

        # Load data
        self.color_paths, self.depth_paths, self.intrinsics_paths = self._load_file_paths()
        self.poses_dict = parse_trajectory_file(self.traj_path)

        # Filter frames that have valid poses
        self._filter_frames_with_poses()

        # Apply stride
        # fmt: off
        self.color_paths = self.color_paths[::self.stride]
        self.depth_paths = self.depth_paths[::self.stride]
        self.intrinsics_paths = self.intrinsics_paths[::self.stride]
        self.poses = self.poses[::self.stride]
        # fmt: on

        # Calculate downsample ratios from first image
        if len(self.color_paths) > 0:
            # Load first image to get original size
            first_color = np.array(Image.open(self.color_paths[0]))
            self.orig_height, self.orig_width = first_color.shape[:2]
            self.height_downsample_ratio = float(self.desired_height) / self.orig_height
            self.width_downsample_ratio = float(self.desired_width) / self.orig_width

    def get_scene_metadata(self) -> dict:
        """Return the info needed to locate this scene."""

        return {
            "dataset_type": self.dataset_type,
            "root_path": str(self.dataset_root),
            "scene": self.scene_name,
            "video": self.video_name,
        }

    def _load_camera_axis(self) -> str:
        """
        Load camera axis orientation from metadata.csv.

        Returns:
            Camera axis orientation ('Up', 'Left', or 'Down')
        """
        metadata_path = (Path(self.dataset_root) / self.scene_name).parent / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        with open(metadata_path, encoding="utf-8") as f:
            meta_csv = np.loadtxt(f, str, delimiter=",")

        index = meta_csv[:, 0].tolist().index(self.video_name)
        camera_axis = meta_csv[index, 2]
        print(f"Camera axis for {self.scene_name}/{self.video_name}: {camera_axis}")
        return camera_axis

    def _validate_paths(self):
        """Validate that all required directories and files exist."""
        if not os.path.exists(self.sequence_dir):
            raise FileNotFoundError(f"Sequence directory not found: {self.sequence_dir}")
        if not os.path.exists(self.rgb_dir):
            raise FileNotFoundError(f"RGB directory not found: {self.rgb_dir}")
        if not os.path.exists(self.depth_dir):
            raise FileNotFoundError(f"Depth directory not found: {self.depth_dir}")
        if not os.path.exists(self.intrinsics_dir):
            raise FileNotFoundError(f"Intrinsics directory not found: {self.intrinsics_dir}")
        if not os.path.exists(self.traj_path):
            raise FileNotFoundError(f"Trajectory file not found: {self.traj_path}")

    def _load_file_paths(self) -> tuple[list, list, list]:
        """Load and sort file paths for RGB, depth, and intrinsics."""
        color_paths = natsorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        depth_paths = natsorted(glob.glob(os.path.join(self.depth_dir, "*.png")))
        intrinsics_paths = natsorted(glob.glob(os.path.join(self.intrinsics_dir, "*.pincam")))

        if not color_paths:
            raise ValueError(f"No RGB images found in {self.rgb_dir}")
        if not depth_paths:
            raise ValueError(f"No depth images found in {self.depth_dir}")
        if not intrinsics_paths:
            raise ValueError(f"No intrinsics files found in {self.intrinsics_dir}")

        return color_paths, depth_paths, intrinsics_paths

    def _filter_frames_with_poses(self):
        """
        Filter frames to only include those with valid poses and apply rotation correction.

        For sequences with 'Left' camera axis, applies a 90-degree rotation transformation
        to the camera pose to align with the rotated image coordinates.
        """
        valid_color_paths = []
        valid_depth_paths = []
        valid_intrinsics_paths = []
        valid_poses = []

        # Rotation matrix for 90-degree rotation around Z-axis (for camera axis correction)
        R_z_90 = np.array(
            [
                [0, 1, 0],
                [-1, 0, 0],
                [0, 0, 1],
            ]
        )

        for color_path, depth_path, intrinsics_path in zip(self.color_paths, self.depth_paths, self.intrinsics_paths):
            # Extract timestamp from filename (format: videoID_timestamp.ext)
            filename = os.path.basename(color_path)
            timestamp_str = filename.split(".png")[0].split("_")[1]

            # Find matching pose
            pose = find_nearest_pose(timestamp_str, self.poses_dict)

            if pose is not None:
                # Apply rotation correction if camera axis is 'Left'
                if self.camera_axis == "Left":
                    # Extract rotation and translation from camera-to-world pose
                    R_c2w = pose[:3, :3]
                    t_c2w = pose[:3, 3]

                    # Apply 90-degree rotation to align with rotated image
                    R_c2w_prime = np.dot(R_c2w, R_z_90)

                    # Construct corrected pose
                    adjusted_pose = np.eye(4, dtype=np.float32)
                    adjusted_pose[:3, :3] = R_c2w_prime
                    adjusted_pose[:3, 3] = t_c2w
                    pose = adjusted_pose

                valid_color_paths.append(color_path)
                valid_depth_paths.append(depth_path)
                valid_intrinsics_paths.append(intrinsics_path)
                valid_poses.append(pose)

        self.color_paths = valid_color_paths
        self.depth_paths = valid_depth_paths
        self.intrinsics_paths = valid_intrinsics_paths
        self.poses = valid_poses

        print(f"Loaded {len(self.color_paths)} frames with valid poses")

    def __len__(self) -> int:
        """Return the number of frames in the dataset."""
        return len(self.color_paths)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        """
        Get a single data sample.

        Args:
            idx: Frame index

        Returns:
            Dictionary containing:
                - 'color': RGB image (H, W, 3) uint8
                - 'depth': Depth image (H, W) float32 in meters
                - 'intrinsics': Camera intrinsics (3, 3) float32
                - 'pose': Camera pose (4, 4) float32 (camera-to-world transform)
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)})")

        # Load RGB image
        color = np.asarray(Image.open(self.color_paths[idx]), dtype=np.float32)
        color = self._preprocess_color(color).astype(np.uint8)

        # Load depth image
        depth = np.asarray(Image.open(self.depth_paths[idx]), dtype=np.float32)
        depth = self._preprocess_depth(depth)

        # Load and scale intrinsics
        intrinsics_data = parse_pincam_intrinsics(self.intrinsics_paths[idx])
        intrinsics = self._scale_intrinsics(intrinsics_data)

        # Get pose
        pose = self.poses[idx].astype(np.float32)

        return {"color": color, "depth": depth, "intrinsics": intrinsics, "pose": pose}

    def _preprocess_color(self, color: np.ndarray) -> np.ndarray:
        """Resize color image to desired dimensions and rotate if needed."""
        # Resize first
        color = cv2.resize(color, (self.desired_width, self.desired_height), interpolation=cv2.INTER_LINEAR)
        # Then rotate if camera axis is 'Left'
        if self.camera_axis == "Left":
            color = cv2.rotate(color, cv2.ROTATE_90_CLOCKWISE)
        return color

    def _preprocess_depth(self, depth: np.ndarray) -> np.ndarray:
        """Resize and scale depth image to desired dimensions, rotate if needed, and convert to meters."""
        # Resize first
        depth = cv2.resize(depth, (self.desired_width, self.desired_height), interpolation=cv2.INTER_NEAREST)
        # Then rotate if camera axis is 'Left'
        if self.camera_axis == "Left":
            depth = cv2.rotate(depth, cv2.ROTATE_90_CLOCKWISE)
        # Convert to meters
        depth = depth / self.png_depth_scale
        return depth

    def _scale_intrinsics(self, intrinsics_data: np.ndarray) -> np.ndarray:
        """
        Scale camera intrinsics based on image resizing and rotation.

        Args:
            intrinsics_data: Array of [fx, fy, cx, cy]

        Returns:
            Scaled 3x3 intrinsics matrix
        """
        fx, fy, cx, cy = intrinsics_data

        # Scale intrinsics for resized images
        fx_scaled = fx * self.width_downsample_ratio
        fy_scaled = fy * self.height_downsample_ratio
        cx_scaled = cx * self.width_downsample_ratio
        cy_scaled = cy * self.height_downsample_ratio

        # Create intrinsics matrix
        if self.camera_axis == "Left":
            # For rotated images, use rotated intrinsics
            # Pass desired_height since that's the height after resizing but before rotation
            K = as_intrinsics_matrix_rotated([fx_scaled, fy_scaled, cx_scaled, cy_scaled], self.desired_height)
        else:
            # For non-rotated images, use standard intrinsics
            K = as_intrinsics_matrix([fx_scaled, fy_scaled, cx_scaled, cy_scaled])

        return K.astype(np.float32)
