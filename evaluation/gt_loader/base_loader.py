"""Base classes for ground truth data loaders."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import open3d as o3d


@dataclass
class GTObject:
    """Ground truth object representation.

    Attributes:
        label: Object class label (e.g., "Cabinet", "Handle")
        point_cloud: Open3D PointCloud object belonging to this object
        is_functional: Whether this is a functional part (e.g., handle, knob, button)
        bbox: Optional pre-computed bounding box
        metadata: Additional dataset-specific metadata
    """

    label: str
    point_cloud: o3d.geometry.PointCloud
    is_functional: bool = False
    bbox: Optional[o3d.geometry.OrientedBoundingBox] = None
    metadata: Optional[dict[str, Any]] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class GTRelation:
    """Ground truth relation/interaction between objects.

    Attributes:
        first_node_index: Index of the first node in the relation
        second_node_index: Index of the second node in the relation
        first_node_label: Label of the first node
        second_node_label: Label of the second node
        relation: Relation/interaction description (e.g., "used to open", "toggle")
        metadata: Additional dataset-specific metadata (e.g., relation_type, distance)
    """

    first_node_index: int
    second_node_index: int
    first_node_label: str
    second_node_label: str
    relation: str
    metadata: Optional[dict[str, Any]] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseGTLoader(ABC):
    """Abstract base class for ground truth data loaders.

    This class defines the interface that all dataset-specific loaders must implement.
    Each dataset (FunGraph3D, AI2Thor, etc.) should have its own loader that inherits
    from this base class.
    """

    def __init__(self, root_path: Union[str, Path], scene: str):
        """Initialize the ground truth loader.

        Args:
            root_path: Path to the dataset root directory
            scene: Scene identifier (e.g., "scene_00032" for FunGraph3D, "FloorPlan5_physics" for AI2Thor)
        """
        self.root_path = Path(root_path)
        self.scene = scene

        # Cached data
        self._objects: Optional[list[GTObject]] = None
        self._relations: Optional[list[GTRelation]] = None
        self._scene_pointcloud: Optional[o3d.geometry.PointCloud] = None
        self._all_labels: Optional[list[str]] = None
        self._all_interactions: Optional[list[str]] = None

    @abstractmethod
    def load_objects(self) -> list[GTObject]:
        """Load ground truth objects for the scene.

        Returns:
            list of GTObject instances
        """
        pass

    @abstractmethod
    def load_relations(self) -> list[GTRelation]:
        """Load ground truth relations/interactions for the scene.

        Returns:
            list of GTRelation instances
        """
        pass

    @abstractmethod
    def load_scene_pointcloud(self) -> o3d.geometry.PointCloud:
        """Load the scene point cloud.

        Returns:
            Open3D PointCloud object
        """
        pass

    @abstractmethod
    def load_all_labels(self) -> list[str]:
        """Load all possible object labels in the dataset (for semantic matching).

        Returns:
            list of all object class labels across the entire dataset
        """
        pass

    @abstractmethod
    def load_all_interactions(self) -> list[str]:
        """Load all possible interaction/relation types in the dataset.

        Returns:
            list of all interaction/relation descriptions across the entire dataset
        """
        pass

    @abstractmethod
    def get_functional_labels(self) -> list[str]:
        """Get the list of labels that are considered functional parts.

        Returns:
            list of functional part labels (e.g., ["handle", "knob", "button"])
        """
        pass

    def load_all_labels_embeddings(self) -> np.ndarray:
        """Load pre-computed embeddings for all labels (optional, for performance).

        This method can be overridden by dataset loaders that have pre-computed
        embeddings available. If not implemented, raises NotImplementedError.

        Returns:
            numpy array of shape (n_labels, embedding_dim)

        Raises:
            NotImplementedError: If the dataset does not provide pre-computed embeddings
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not provide pre-computed label embeddings. "
            "Embeddings will be computed on-the-fly."
        )

    def load_all_interactions_embeddings(self) -> np.ndarray:
        """Load pre-computed embeddings for all interactions (optional, for performance).

        This method can be overridden by dataset loaders that have pre-computed
        embeddings available. If not implemented, raises NotImplementedError.

        Returns:
            numpy array of shape (n_interactions, embedding_dim)

        Raises:
            NotImplementedError: If the dataset does not provide pre-computed embeddings
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} does not provide pre-computed interaction embeddings. "
            "Embeddings will be computed on-the-fly."
        )

    # Public API methods with caching

    def get_objects(self, use_cache: bool = True) -> list[GTObject]:
        """Get ground truth objects (with caching).

        Args:
            use_cache: Whether to use cached data if available

        Returns:
            list of GTObject instances
        """
        if not use_cache or self._objects is None:
            self._objects = self.load_objects()
        return self._objects

    def get_relations(self, use_cache: bool = True) -> list[GTRelation]:
        """Get ground truth relations (with caching).

        Args:
            use_cache: Whether to use cached data if available

        Returns:
            list of GTRelation instances
        """
        if not use_cache or self._relations is None:
            self._relations = self.load_relations()
        return self._relations

    def get_scene_pointcloud(self, use_cache: bool = True) -> o3d.geometry.PointCloud:
        """Get scene point cloud (with caching).

        Args:
            use_cache: Whether to use cached data if available

        Returns:
            Open3D PointCloud object
        """
        if not use_cache or self._scene_pointcloud is None:
            self._scene_pointcloud = self.load_scene_pointcloud()
        return self._scene_pointcloud

    def get_all_labels(self, use_cache: bool = True) -> list[str]:
        """Get all possible labels (with caching).

        Args:
            use_cache: Whether to use cached data if available

        Returns:
            list of all object labels
        """
        if not use_cache or self._all_labels is None:
            self._all_labels = self.load_all_labels()
        return self._all_labels

    def get_all_interactions(self, use_cache: bool = True) -> list[str]:
        """Get all possible interactions (with caching).

        Args:
            use_cache: Whether to use cached data if available

        Returns:
            list of all interactions
        """
        if not use_cache or self._all_interactions is None:
            self._all_interactions = self.load_all_interactions()
        return self._all_interactions

    def clear_cache(self):
        """Clear all cached data."""
        self._objects = None
        self._relations = None
        self._scene_pointcloud = None
        self._all_labels = None
        self._all_interactions = None
