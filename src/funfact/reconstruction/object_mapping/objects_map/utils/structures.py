"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

import copy
import json
import logging
from collections import defaultdict
from collections.abc import Iterable

import matplotlib
import networkx as nx
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def to_numpy(tensor):
    if isinstance(tensor, np.ndarray):
        return tensor
    return tensor.detach().cpu().numpy()


def to_tensor(numpy_array, device=None):
    if isinstance(numpy_array, torch.Tensor):
        return numpy_array
    if device is None:
        return torch.from_numpy(numpy_array)
    else:
        return torch.from_numpy(numpy_array).to(device)


class DetectionList(list):
    def get_values(self, key, idx: int = None):
        if idx is None:
            return [detection[key] for detection in self]
        else:
            return [detection[key][idx] for detection in self]

    def get_stacked_values_torch(self, key, idx: int = None):
        values = []
        for detection in self:
            v = detection[key]
            if idx is not None:
                v = v[idx]
            if isinstance(v, (o3d.geometry.OrientedBoundingBox, o3d.geometry.AxisAlignedBoundingBox)):
                v = np.asarray(v.get_box_points())
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            values.append(v)
        return torch.stack(values, dim=0)

    def get_stacked_values_numpy(self, key, idx: int = None):
        values = self.get_stacked_values_torch(key, idx)
        return to_numpy(values)

    def __add__(self, other):
        new_list = copy.deepcopy(self)
        new_list.extend(other)
        return new_list

    def __iadd__(self, other):
        self.extend(other)
        return self

    def slice_by_indices(self, index: Iterable[int]):
        """
        Return a sublist of the current list by indexing
        """
        new_self = type(self)()
        for i in index:
            new_self.append(self[i])
        return new_self

    def slice_by_mask(self, mask: Iterable[bool]):
        """
        Return a sublist of the current list by masking
        """
        new_self = type(self)()
        for i, m in enumerate(mask):
            if m:
                new_self.append(self[i])
        return new_self

    def get_most_common_class(self) -> list[int]:
        classes = []
        for d in self:
            values, counts = np.unique(np.asarray(d["class_id"]), return_counts=True)
            most_common_class = values[np.argmax(counts)]
            classes.append(most_common_class)
        return classes

    def color_by_most_common_classes(self, colors_dict: dict[str, list[float]], color_bbox: bool = True):
        """
        Color the point cloud of each detection by the most common class
        """
        classes = self.get_most_common_class()
        for d, c in zip(self, classes, strict=True):
            color = colors_dict[str(c)]
            d["pcd"].paint_uniform_color(color)
            if color_bbox:
                d["bbox"].color = color

    def color_by_instance(self):
        if len(self) == 0:
            # Do nothing
            return

        if "inst_color" in self[0]:
            for d in self:
                d["pcd"].paint_uniform_color(d["inst_color"])
                d["bbox"].color = d["inst_color"]
        else:
            cmap = matplotlib.colormaps.get_cmap("turbo")
            instance_colors = cmap(np.linspace(0, 1, len(self)))
            instance_colors = instance_colors[:, :3]
            for i in range(len(self)):
                self[i]["pcd"].paint_uniform_color(instance_colors[i])
                self[i]["bbox"].color = instance_colors[i]


class MapObjectList(DetectionList):
    def compute_similarities(self, new_features):
        """
        The input feature should be of shape (D, ), a one-row vector
        This is mostly for backward compatibility
        """
        # if it is a numpy array, make it a tensor
        new_features = to_tensor(new_features)

        # assuming cosine similarity for features
        features = self.get_stacked_values_torch("descriptor")

        similarities = F.cosine_similarity(new_features.unsqueeze(0), features)
        return similarities

    def to_serializable(self):
        s_obj_list = []
        for obj in self:
            s_obj_dict = copy.deepcopy(obj)

            s_obj_dict["pcd_np"] = np.asarray(s_obj_dict["pcd"].points)
            s_obj_dict["bbox_np"] = np.asarray(s_obj_dict["bbox"].get_box_points())
            s_obj_dict["pcd_color_np"] = np.asarray(s_obj_dict["pcd"].colors)

            try:
                s_obj_dict["descriptor"] = to_numpy(s_obj_dict["descriptor"])
            except Exception:
                logger.warning("can't load descriptor")

            try:
                s_obj_dict["id"] = list(s_obj_dict["id"])
            except Exception:
                logger.warning("can't load id")

            del s_obj_dict["pcd"]
            del s_obj_dict["bbox"]

            s_obj_list.append(s_obj_dict)

        return s_obj_list

    def load_serializable(self, s_obj_list):
        assert len(self) == 0, "MapObjectList should be empty when loading"
        for s_obj_dict in s_obj_list:
            new_obj = copy.deepcopy(s_obj_dict)

            new_obj["pcd"] = o3d.geometry.PointCloud()
            new_obj["pcd"].points = o3d.utility.Vector3dVector(new_obj["pcd_np"])
            new_obj["bbox"] = o3d.geometry.OrientedBoundingBox.create_from_points(
                o3d.utility.Vector3dVector(new_obj["bbox_np"])
            )
            new_obj["bbox"].color = new_obj["pcd_color_np"][0]
            new_obj["pcd"].colors = o3d.utility.Vector3dVector(new_obj["pcd_color_np"])

            try:
                new_obj["descriptor"] = to_tensor(new_obj["descriptor"])
            except Exception:
                logger.warning("can't load descriptor")

            try:
                new_obj["id"] = set(new_obj["id"])
            except Exception:
                logger.warning("can't load id")

            del new_obj["pcd_np"]
            del new_obj["bbox_np"]
            del new_obj["pcd_color_np"]

            self.append(new_obj)

    def to_graph(self) -> nx.DiGraph:
        """
        Convert to a graph representation and save as DOT file.
        Each object is a node with unique numerical ID.
        Directed edges connect object nodes to non-object nodes in the same group.

        Args:
            file_path: Path where to save the DOT file
        """
        G = nx.DiGraph()

        # Generate unique numerical IDs and add nodes
        for i, obj in enumerate(self):
            node_id = i
            G.add_node(
                node_id,
                name=obj["name"],
                description=obj["description"],
                is_object=obj["is_object"],
            )

        # Group nodes by group_id_minor and group_id_major
        groups = defaultdict(list)
        for i, obj in enumerate(self):
            group_key = (obj["group_id_major"], obj["group_id_minor"])
            groups[group_key].append((i, obj))

        # Process each group
        for group_key, group_objects in groups.items():
            # Find object nodes (is_object == 1) in the group
            object_nodes = [(node_id, obj) for node_id, obj in group_objects if obj["is_object"] == 1]
            non_object_nodes = [(node_id, obj) for node_id, obj in group_objects if obj["is_object"] != 1]

            # Validate there's exactly one object node per group
            if len(object_nodes) == 0:
                raise ValueError(f"Group {group_key} has no object nodes")
            elif len(object_nodes) > 1:
                raise ValueError(f"Group {group_key} has {len(object_nodes)} object nodes, expected exactly 1")

            # Draw directed edges from object node to all non-object nodes in the same group
            object_node_id = object_nodes[0][0]
            G.nodes[object_node_id]["group_id"] = group_key
            for non_object_node_id, _ in non_object_nodes:
                G.nodes[non_object_node_id]["group_id"] = group_key
                G.add_edge(object_node_id, non_object_node_id, interaction="contains")

        return G

    def save_graph_dot_file(self, file_path: str):
        """
        Save the object list as a DOT file representing the scene graph.

        Args:
            file_path: Path where to save the DOT file
        """
        # Save graph as DOT file
        nx.nx_agraph.write_dot(self.to_graph(), file_path)

    def serialize_for_llm(self) -> list[dict]:

        # Group nodes by group_id_minor and group_id_major
        groups = defaultdict(list)
        for i, obj in enumerate(self):
            group_key = (obj["group_id_major"], obj["group_id_minor"])
            groups[group_key].append((i, obj))

        objects = []
        for group_key, group_objects in groups.items():
            # Find object nodes (is_object == 1) in the group
            object_nodes = [(node_id, obj) for node_id, obj in group_objects if obj["is_object"]]
            non_object_nodes = [(node_id, obj) for node_id, obj in group_objects if not obj["is_object"]]

            # Validate there's exactly one object node per group
            if len(object_nodes) == 0:
                raise ValueError(f"Group {group_key} has no object nodes")
            elif len(object_nodes) > 1:
                raise ValueError(f"Group {group_key} has {len(object_nodes)} object nodes, expected exactly 1")

            object_node = object_nodes[0][1]
            object_node_id = object_nodes[0][0]
            objects.append(
                {
                    "id": object_node_id,
                    "name": object_node["name"],
                    "description": object_node["description"],
                    "group_id_major": group_key[0],
                    "group_id_minor": group_key[1],
                    # "center_position": object_node["bbox"].get_center().round(decimals=1).tolist(),
                    "contained_parts": [
                        {
                            "id": non_object_node[0],
                            "name": non_object_node[1]["name"],
                            # "description": non_object_node[1]["description"],
                            # "center_position": non_object_node[1]["bbox"].get_center().round(decimals=1).tolist(),
                        }
                        for non_object_node in non_object_nodes
                    ],
                }
            )

        for obj in objects:
            if len(obj["contained_parts"]) == 0:
                del obj["contained_parts"]

        return objects

    def save_bounding_boxes(self, file_path: str):
        """
        Save the bounding boxes of the objects in the list to a file.
        Each bounding box is saved as an OrientedBoundingBox format compatible with Three.js.

        Args:
            file_path: Path where to save the bounding boxes
        """
        bounding_boxes_data = []

        for i, obj in enumerate(self):
            bbox = obj["bbox"]

            # Get the 8 vertices of the bounding box
            vertices = np.asarray(bbox.get_box_points())

            # Convert to Three.js OBB format
            bbox_data = {
                "id": i,
                "name": obj.get("name", f"object_{i}"),
                "vertices": vertices.tolist(),  # 8 corner vertices of the bounding box
            }

            bounding_boxes_data.append(bbox_data)

        # Save as JSON with proper formatting
        with open(file_path, "w") as f:
            json.dump(
                {
                    "bounding_boxes": bounding_boxes_data,
                },
                f,
                indent=2,
            )
