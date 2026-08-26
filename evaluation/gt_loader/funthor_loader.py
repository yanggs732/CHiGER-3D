"""AI2Thor dataset ground truth loader."""

import json
import pickle
import re

import open3d as o3d
from rich.console import Console

from .base_loader import BaseGTLoader, GTObject, GTRelation

console = Console()


def normalize_ai2thor_label(label: str) -> str:
    """Normalize AI2Thor UpperCamel case label to lowercase separated words.

    Args:
        label: UpperCamel case label (e.g., "StoveKnob", "LightSwitch")

    Returns:
        Normalized lowercase label with spaces (e.g., "stove knob", "light switch")

    Examples:
        >>> normalize_ai2thor_label("StoveKnob")
        'stove knob'
        >>> normalize_ai2thor_label("LightSwitch")
        'light switch'
        >>> normalize_ai2thor_label("RemoteControl")
        'remote control'
    """
    # Insert space before uppercase letters (except at the start)
    # This handles cases like "StoveKnob" -> "Stove Knob"
    spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", label)
    # Convert to lowercase
    return spaced.lower()


class FunThorGroundTruthLoader(BaseGTLoader):
    """Ground truth loader for AI2Thor dataset.

    AI2Thor dataset structure:
        - visible/node_list.pkl or node_list.pkl: Node list with objects and parts
        - functional_relations.json: Functional relations between objects
        - pointcloud.ply: Scene point cloud
        - object_metadata.json: Object metadata
        - unique_labels.json: Unique object labels in the scene
    """

    def __init__(self, root_path, scene, use_visible_subset: bool = True):
        """Initialize AI2Thor loader.

        Args:
            root_path: Path to dataset root
            scene: Scene identifier (e.g., "FloorPlan5_physics")
            use_visible_subset: Whether to use only visible objects (from visible/ subfolder)
        """
        super().__init__(root_path, scene)
        self.use_visible_subset = use_visible_subset

        # For AI2Thor, the scene path is typically root_path/scene
        self.scene_path = self.root_path / self.scene

        # Load and normalize functional labels from dataset
        self._functional_labels = self._load_functional_labels()

    def _load_functional_labels(self) -> list[str]:
        """Load and normalize functional labels from dataset.

        Returns:
            list of normalized functional part labels
        """
        functional_labels_path = self.root_path / "dataset_functional_labels.json"
        if not functional_labels_path.exists():
            console.print(f"[yellow]Warning:[/yellow] Functional labels file not found at {functional_labels_path}")
            return []

        with open(functional_labels_path, "r") as f:
            raw_labels = json.load(f)

        # Normalize all functional labels
        normalized_labels = [normalize_ai2thor_label(label) for label in raw_labels]
        console.print(f"[green]✓[/green] Loaded and normalized {len(normalized_labels)} functional labels")
        return normalized_labels

    def _get_node_list_path(self):
        """Get path to node_list.pkl based on visibility setting."""
        if self.use_visible_subset:
            return self.scene_path / "visible" / "node_list.pkl"
        else:
            return self.scene_path / "node_list.pkl"

    def load_objects(self) -> list[GTObject]:
        """Load ground truth objects from node_list.pkl."""
        node_list_path = self._get_node_list_path()
        console.print(f"[blue]Loading AI2Thor node list from:[/blue] {node_list_path}")

        with open(node_list_path, "rb") as f:
            node_list = pickle.load(f)

        console.print(f"[green]✓[/green] Loaded {len(node_list)} nodes for scene {self.scene}")

        # Convert to GTObject instances
        gt_objects = []
        for node in node_list:
            raw_label = node["label"]
            if raw_label == "Undefined":
                continue  # Skip undefined labels

            # Normalize the label
            label = normalize_ai2thor_label(raw_label)
            is_functional = label in self._functional_labels

            # Create Open3D PointCloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(node["pcd"])
            pcd.colors = o3d.utility.Vector3dVector(node["colors"] / 255.0)

            gt_obj = GTObject(
                label=label,
                point_cloud=pcd,
                is_functional=is_functional,
                metadata={
                    "node_id": node["node_id"],
                    "object_id": node["object_id"],
                    "is_part": node["is_part"],
                    "raw_label": raw_label,  # Keep original label for reference
                },
            )
            gt_objects.append(gt_obj)

        functional_count = sum(1 for obj in gt_objects if obj.is_functional)
        console.print(
            f"[cyan]Objects:[/cyan] {len(gt_objects)} total, {functional_count} functional parts, "
            f"{len(gt_objects) - functional_count} regular objects"
        )

        return gt_objects

    def load_relations(self) -> list[GTRelation]:
        """Load ground truth relations from functional_relations.json."""
        relations_path = self.scene_path / "functional_relations.json"
        console.print(f"[blue]Loading AI2Thor relations from:[/blue] {relations_path}")

        with open(relations_path, "r") as f:
            relations_data = json.load(f)

        console.print(f"[green]✓[/green] Loaded {len(relations_data)} relations")

        # Load objects to create node_id to index mapping
        objects = self.get_objects()
        node_id_to_idx = {obj.metadata["node_id"]: idx for idx, obj in enumerate(objects)}

        # Convert to GTRelation instances
        gt_relations = []
        for rel in relations_data:
            first_node_id = rel["first_node_id"]
            second_node_id = rel["second_node_id"]

            # Skip if node IDs not found (may happen if using visible subset)
            if first_node_id not in node_id_to_idx or second_node_id not in node_id_to_idx:
                continue

            first_node_idx = node_id_to_idx[first_node_id]
            second_node_idx = node_id_to_idx[second_node_id]

            # Normalize labels
            first_label = normalize_ai2thor_label(rel["first_label"])
            second_label = normalize_ai2thor_label(rel["second_label"])

            gt_rel = GTRelation(
                first_node_index=first_node_idx,
                second_node_index=second_node_idx,
                first_node_label=first_label,
                second_node_label=second_label,
                relation=rel["relation"],
                metadata={
                    "relation_type": rel.get("relation_type"),
                    "first_node_id": first_node_id,
                    "second_node_id": second_node_id,
                    "first_object_id": rel.get("first_object_id"),
                    "second_object_id": rel.get("second_object_id"),
                    "raw_first_label": rel["first_label"],  # Keep original labels
                    "raw_second_label": rel["second_label"],
                },
            )
            gt_relations.append(gt_rel)

        console.print(f"[cyan]Relations:[/cyan] {len(gt_relations)} valid relations in scene")
        return gt_relations

    def load_scene_pointcloud(self) -> o3d.geometry.PointCloud:
        """Load scene point cloud from pointcloud.ply."""
        pc_path = self.scene_path / "pointcloud.ply"
        console.print(f"[blue]Loading scene point cloud from:[/blue] {pc_path}")

        pointcloud = o3d.io.read_point_cloud(str(pc_path))
        console.print(f"[green]✓[/green] Loaded point cloud with {len(pointcloud.points)} points")

        return pointcloud

    def load_all_labels(self) -> list[str]:
        """Load all possible object labels.

        For AI2Thor, we use the dataset-wide unique labels from the dataset root.
        Falls back to scene-specific labels or extracting from objects if not available.
        """
        # First try to load dataset_unique_labels.json from dataset root
        dataset_labels_path = self.root_path / "dataset_unique_labels.json"
        if dataset_labels_path.exists():
            console.print(f"[blue]Loading dataset-wide unique labels from:[/blue] {dataset_labels_path}")
            with open(dataset_labels_path, "r") as f:
                raw_labels = json.load(f)
            # Normalize all labels
            all_labels = [normalize_ai2thor_label(label) for label in raw_labels]
            console.print(f"[green]✓[/green] Loaded and normalized {len(all_labels)} unique labels from dataset")
            return all_labels
        else:
            raise FileNotFoundError(f"Dataset-wide unique labels file not found at {dataset_labels_path}")

    def load_all_interactions(self) -> list[str]:
        """Load all possible interaction types.

        For AI2Thor, we extract unique interactions from functional_relations.json.
        """
        dataset_relation_path = self.root_path / "dataset_unique_relations.json"

        if dataset_relation_path.exists():
            console.print(f"[blue]Loading dataset-wide unique relations from:[/blue] {dataset_relation_path}")
            with open(dataset_relation_path, "r") as f:
                all_interactions = json.load(f)
            console.print(f"[green]✓[/green] Loaded {len(all_interactions)} unique relations from dataset")
            return all_interactions
        else:
            raise FileNotFoundError(f"Dataset-wide unique relations file not found at {dataset_relation_path}")

    def get_functional_labels(self) -> list[str]:
        """Get functional part labels for AI2Thor."""
        return self._functional_labels.copy()
