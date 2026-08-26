"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

import gzip
import logging
import os
import pickle
from collections.abc import Mapping
from typing import Any

import numpy as np
import supervision as sv
from sentence_transformers import SentenceTransformer

from ..models import DINOFeaturesExtractor
from .detections_assembler import DetectionsAssembler
from .objects_associator import ObjectsAssociator
from .utils import MapObjectList, postprocessing

logger = logging.getLogger(__name__)


class NodesConstructor:
    def __init__(self, config: Mapping[str, Any], log_dir=None):
        self.config = config
        self.objects = MapObjectList()

        self.sentence_similarity_model = SentenceTransformer(**config["sentence_transformer"])
        self.features_generator = DINOFeaturesExtractor(**config["dino_generator"])
        self.detections_assembler = DetectionsAssembler(**config["detections_assembler"])
        self.objects_mapper = ObjectsAssociator(**config["objects_associator"])

        # Setup logging directories
        self.log_root_dir = log_dir
        self.log_object_scene_graph_dir = None
        self.log_rgb_dir = None
        self.log_depth_dir = None
        self.log_camera_intrinsics_dir = None
        self.log_camera_poses_dir = None

        if log_dir:
            self.log_object_scene_graph_dir = os.path.join(log_dir, "object_scene_graph")
            os.makedirs(self.log_object_scene_graph_dir, exist_ok=True)

    def integrate(
        self,
        step_idx: int,
        rgb_img: np.ndarray,
        depth_img: np.ndarray,
        camera_intrinsics: np.ndarray,
        camera_pose: np.ndarray,
        grounded_detections: sv.Detections,
        vlm_objects,
    ):
        # generate DINO features
        descriptors = self.features_generator(rgb_img)
        # aggregate information about detected objects
        detected_objects = self.detections_assembler(
            step_idx,
            rgb_img,
            depth_img,
            camera_intrinsics,
            camera_pose,
            grounded_detections,
            descriptors,
            vlm_objects,
        )

        if len(detected_objects) == 0:
            logger.debug("no detected objects")

        if len(self.objects) == 0:
            # add all detections to the map
            for i in range(len(detected_objects)):
                self.objects.append(detected_objects[i])
            logger.debug(f"Initialize {len(detected_objects)} detections as objects")

        # objects accumulation
        self.objects = self.objects_mapper(detected_objects, self.objects)

        if self.config.get("save_per_step_objects", False):
            if not self.log_object_scene_graph_dir:
                logger.warning("Log directory is not set. Skipping saving of objects.")
                return
            results = {"objects": self.objects.to_serializable()}
            with gzip.open(
                os.path.join(self.log_object_scene_graph_dir, f"frame_{step_idx}_objects.pkl.gz"), "wb"
            ) as f:
                pickle.dump(results, f)

    def postprocessing(self, save_postprocessed: bool = False):
        self.objects, is_kept = postprocessing(self.objects, self.config, self.sentence_similarity_model)
        if save_postprocessed and self.log_object_scene_graph_dir:
            results = {"objects": self.objects.to_serializable()}
            with gzip.open(os.path.join(self.log_object_scene_graph_dir, "frame_final_objects.pkl.gz"), "wb") as f:
                pickle.dump(results, f)

            self.log_objects(step_idx="final")
        return is_kept

    def log_objects(self, step_idx: int | str):
        """
        Log the current objects to a file.
        """
        if not self.log_object_scene_graph_dir:
            logger.warning("Log directory is not set. Skipping logging of objects.")
            return

        filename = os.path.join(self.log_object_scene_graph_dir, f"objects_step_{step_idx}.dot")
        self.objects.save_graph_dot_file(filename)
        filename = os.path.join(self.log_object_scene_graph_dir, f"objects_step_{step_idx}.json")
        self.objects.save_bounding_boxes(filename)
