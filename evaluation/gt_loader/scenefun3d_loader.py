"""SceneFun3D dataset ground truth loader."""

import json

import numpy as np
import open3d as o3d
from rich.console import Console

from .base_loader import BaseGTLoader, GTObject, GTRelation

console = Console()

# Functional part labels for SceneFun3D dataset
CLASS_LABELS_FUNC = [
    "button / knob",
    "power strip",
    "light switch",
    "foucet / handle",
    "button",
    "handle",
    "knob",
    "knob / button",
    "foucet / knob / handle",
    "switch panel / electric outlet",
    "remote",
    "electric outlet / power strip",
    "handle / foucet",
    "switch panel",
    "electric outlet",
]

class SceneFun3DGroundTruthLoader(BaseGTLoader):
    """Ground truth loader for SceneFun3D dataset.

    SceneFun3D dataset structure:
        - SceneFun3D.annotations.json: Object annotations with labels and point indices
        - SceneFun3D.relations.json: Functional relations between objects
        - dev/{scene_id}/{scene_id}_laser_scan.ply: Scene point cloud
        - test/{scene_id}/{scene_id}_laser_scan.ply: Scene point cloud
        - all_labels.json: All possible object labels in the dataset
        - all_edges.json: All possible interaction types in the dataset
    """

    def __init__(self, root_path: str, scene: str, video_id: str):
        """Initialize SceneFun3D loader.

        Args:
            root_path: Path to SceneFun3D dataset root
            scene: Scene path including split (e.g., "dev/420683" or "test/421380")
            video_id: Video ID for this scene (e.g., "42445135"), taken from the scene metadata

        Raises:
            ValueError: If scene does not include split prefix
        """
        # Extract split and scene_id from scene path
        if "/" not in scene:
            raise ValueError(
                f"Scene name must include split prefix (e.g., 'dev/420683' or 'test/421380'). Got: '{scene}'"
            )

        self.split, scene_id = scene.split("/", 1)

        # Validate split
        if self.split not in ["dev", "test"]:
            raise ValueError(f"Invalid split '{self.split}'. Must be 'dev' or 'test'.")

        # Store full scene path and the video id provided by the scene metadata
        self.scene_path = scene
        self.video_id = video_id

        # Call parent with scene_id only (for filtering annotations)
        # Parent will set self.scene = scene_id
        super().__init__(root_path, scene_id)

    def load_objects(self) -> list[GTObject]:
        """Load ground truth objects from SceneFun3D.annotations.json."""
        annotations_path = self.root_path / "SceneFun3D.annotations.json"
        console.print(f"[blue]Loading SceneFun3D annotations from:[/blue] {annotations_path}")

        with open(annotations_path, "r") as f:
            all_annotations = json.load(f)

        # Filter annotations for this scene
        scene_annotations = [anno for anno in all_annotations if anno["scene_id"] == self.scene]
        console.print(f"Loaded {len(scene_annotations)} object annotations for scene {self.scene}")

        # Load scene point cloud to extract object points
        scene_pointcloud = self.get_scene_pointcloud()
        scene_points = np.asarray(scene_pointcloud.points)

        # Generate random colors for objects with fixed seed for reproducibility
        np.random.seed(42)
        num_objects = len(scene_annotations)
        colors = np.random.rand(num_objects, 3)  # Random RGB colors for each object

        # Convert to GTObject instances
        gt_objects = []
        for idx, anno in enumerate(scene_annotations):
            label = anno["label"]
            is_functional = label in CLASS_LABELS_FUNC

            # Extract points for this object and create PointCloud
            point_indices = np.array(anno["indices"], dtype=np.int32)
            obj_points = scene_points[point_indices]

            # Create Open3D PointCloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(obj_points)

            # Paint object with randomly generated color
            pcd.paint_uniform_color(colors[idx])

            gt_obj = GTObject(
                label=label,
                point_cloud=pcd,
                is_functional=is_functional,
                metadata={
                    "annot_id": anno["annot_id"],
                    "scene_id": anno["scene_id"],
                },
            )
            gt_objects.append(gt_obj)

        return gt_objects

    def load_relations(self) -> list[GTRelation]:
        """Load ground truth relations from SceneFun3D.relations.json."""
        relations_path = self.root_path / "SceneFun3D.relations.json"
        console.print(f"[blue]Loading SceneFun3D relations from:[/blue] {relations_path}")

        with open(relations_path, "r") as f:
            all_relations = json.load(f)

        # Filter relations for this scene
        scene_relations = [rel for rel in all_relations if rel["scene_id"] == self.scene]
        console.print(f"Loaded {len(scene_relations)} relations for scene {self.scene}")

        # Load objects to create UUID to index mapping
        objects = self.get_objects()
        uuid_to_idx = {obj.metadata["annot_id"]: idx for idx, obj in enumerate(objects)}

        # Convert to GTRelation instances
        gt_relations = []
        for rel in scene_relations:
            first_node_uuid = rel["first_node_annot_id"]
            second_node_uuid = rel["second_node_annot_id"]

            # Skip if UUIDs not found (shouldn't happen with valid data)
            if first_node_uuid not in uuid_to_idx or second_node_uuid not in uuid_to_idx:
                console.print(
                    f"[yellow]Warning:[/yellow] Skipping relation with invalid UUIDs: {first_node_uuid} -> {second_node_uuid}"
                )
                continue

            first_node_idx = uuid_to_idx[first_node_uuid]
            second_node_idx = uuid_to_idx[second_node_uuid]

            gt_rel = GTRelation(
                first_node_index=first_node_idx,
                second_node_index=second_node_idx,
                first_node_label=objects[first_node_idx].label,
                second_node_label=objects[second_node_idx].label,
                relation=rel["description"],
                metadata={
                    "first_node_annot_id": first_node_uuid,
                    "second_node_annot_id": second_node_uuid,
                    "scene_id": rel["scene_id"],
                    "relation_id": rel.get("relation_id"),
                },
            )
            gt_relations.append(gt_rel)

        return gt_relations

    def load_transformation(self) -> np.ndarray:
        """Load transformation matrix from video folder to align GT point cloud with mapping result.

        The transformation matrix aligns the laser scan coordinate system with the video coordinate system.

        Returns:
            4x4 transformation matrix
        """
        video_folder = self.root_path / self.split / self.scene / self.video_id
        transform_path = video_folder / f"{self.video_id}_refined_transform.npy"

        console.print(f"[blue]Loading transformation matrix from:[/blue] {transform_path}")

        if not transform_path.exists():
            raise FileNotFoundError(
                f"Transformation matrix not found at {transform_path}. "
                f"Expected format: {{video_id}}_refined_transform.npy"
            )

        transformation = np.load(transform_path)
        console.print(f"Loaded transformation matrix with shape {transformation.shape}")
        return transformation

    def load_scene_pointcloud(self) -> o3d.geometry.PointCloud:
        """Load scene point cloud from {split}/{scene_id}/{scene_id}_laser_scan.ply and apply transformation."""
        pc_path = self.root_path / self.split / self.scene / f"{self.scene}_laser_scan.ply"
        console.print(f"[blue]Loading scene point cloud from:[/blue] {pc_path}")

        if not pc_path.exists():
            raise FileNotFoundError(
                f"Scene point cloud not found at {pc_path}. "
                f"Make sure the scene '{self.scene}' exists in split '{self.split}'."
            )

        pointcloud = o3d.io.read_point_cloud(str(pc_path))
        console.print(f"Loaded point cloud with {len(pointcloud.points)} points")

        # Load and apply transformation to align with video coordinate system
        transformation = self.load_transformation()
        pointcloud.transform(transformation)
        console.print("[green]✓[/green] Applied transformation to align point cloud with video coordinate system")

        return pointcloud

    def load_all_labels(self) -> list[str]:
        """Load all possible object labels from all_labels.json."""
        labels_path = self.root_path / "all_labels.json"
        console.print(f"[blue]Loading all labels from:[/blue] {labels_path}")

        with open(labels_path, "r") as f:
            all_labels = json.load(f)

        console.print(f"Loaded {len(all_labels)} unique labels")
        return all_labels

    def load_all_interactions(self) -> list[str]:
        """Load all possible interactions from all_edges.json."""
        edges_path = self.root_path / "all_edges.json"
        console.print(f"[blue]Loading all interactions from:[/blue] {edges_path}")

        with open(edges_path, "r") as f:
            all_edges = json.load(f)

        console.print(f"Loaded {len(all_edges)} unique interactions")
        return all_edges

    def get_functional_labels(self) -> list[str]:
        """Get functional part labels for SceneFun3D."""
        return CLASS_LABELS_FUNC.copy()
