"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

from .utils import (
    compute_spatial_similarities,
    compute_visual_similarities,
    merge_obj2_into_obj1,
)
from .utils.name_compatibility import object_names_compatible


class ObjectsAssociator:
    def __init__(
        self,
        merge_det_obj_spatial_sim_thresh,
        merge_det_obj_visual_sim_thresh,
        downsample_voxel_size,
        require_name_compatibility=True,
        name_compatibility_threshold=0.8,
        name_alias_groups=None,
        prefer_description_label=False,
        **kwargs,
    ):
        self.merge_det_obj_spatial_sim_thresh = merge_det_obj_spatial_sim_thresh
        self.merge_det_obj_visual_sim_thresh = merge_det_obj_visual_sim_thresh
        self.downsample_voxel_size = downsample_voxel_size
        self.require_name_compatibility = bool(require_name_compatibility)
        self.name_compatibility_threshold = float(name_compatibility_threshold)
        self.name_alias_groups = name_alias_groups or []
        self.prefer_description_label = bool(prefer_description_label)

    def __call__(self, detected_objects, scene_objects):

        if len(detected_objects) == 0 or len(scene_objects) == 0:
            return scene_objects

        # compute spatial sim
        spatial_sim = compute_spatial_similarities(detected_objects, scene_objects)
        spatial_sim[spatial_sim <= self.merge_det_obj_spatial_sim_thresh] = float("-inf")

        # compute vis sim
        visual_sim = compute_visual_similarities(detected_objects, scene_objects, spatial_sim)
        visual_sim[visual_sim < self.merge_det_obj_visual_sim_thresh] = float("-inf")

        # merge det to objects
        scene_objects = self.merge_detections_to_objects(
            detected_objects, scene_objects, visual_sim, self.downsample_voxel_size
        )

        return scene_objects

    def merge_detections_to_objects(self, detected_objects, scene_objects, visual_sim, downsample_voxel_size):
        """
        Merge detected objects and parts into the scene objects based on visual similarity.

        Objects are processed first, followed by parts. This ensures that when parts are processed,
        their parent objects may have already been merged, requiring group ID updates.
        """
        # Track group ID changes when objects are merged
        merged_object_group_mapping = {}

        # Separate objects and parts for ordered processing
        objects = [i for i, det in enumerate(detected_objects) if det["is_object"] == 1]
        parts = [i for i, det in enumerate(detected_objects) if det["is_object"] == 0]

        # Process objects first, then parts
        for detection_indices in [objects, parts]:
            for detection_idx in detection_indices:
                scene_objects = self._process_single_detection(
                    detection_idx,
                    detected_objects,
                    scene_objects,
                    visual_sim,
                    downsample_voxel_size,
                    merged_object_group_mapping,
                )

        return scene_objects

    def _process_single_detection(
        self,
        detection_idx,
        detected_objects,
        scene_objects,
        visual_sim,
        downsample_voxel_size,
        merged_object_group_mapping,
    ):
        """Process a single detection by either adding it as new or merging with existing object."""
        detection = detected_objects[detection_idx]

        # For object detections, find best match that is also an object
        if detection["is_object"] == 1:
            best_match_idx = self._find_best_object_match(
                detection_idx, detection, scene_objects, visual_sim
            )
        else:
            # Keep object and part instances separate. Merging a part into an
            # object would preserve the target's ``is_object`` flag and make
            # the part disappear from the final map. Cross-parent part merges
            # are still allowed; the post-processing stage reassigns the
            # merged part to the parent with the larger spatial overlap.
            best_match_idx = self._find_best_part_match(detection_idx, scene_objects, visual_sim)

        if best_match_idx is None:
            # No match found - add as new object
            self._add_new_object(detection, scene_objects, merged_object_group_mapping)
        else:
            # Match found - merge with most similar existing object
            self._merge_with_existing_object(
                detection, scene_objects, best_match_idx, downsample_voxel_size, merged_object_group_mapping
            )

        return scene_objects

    def _find_best_object_match(self, detection_idx, detection, scene_objects, visual_sim):
        """Find the best matching object (not part) for an object detection."""
        # Get sorted indices by similarity (highest first)
        sorted_indices = visual_sim[detection_idx].argsort().numpy()[::-1]

        for scene_idx in sorted_indices:
            similarity = visual_sim[detection_idx][scene_idx].item()

            # No more valid similarities
            if similarity == float("-inf"):
                break

            # Check if the matched scene object is an object (not a part)
            if scene_objects[scene_idx]["is_object"] == 1:
                if self.require_name_compatibility and not object_names_compatible(
                    detection,
                    scene_objects[scene_idx],
                    similarity_threshold=self.name_compatibility_threshold,
                    alias_groups=self.name_alias_groups,
                ):
                    continue
                return scene_idx

        # No valid object match found
        return None

    def _find_best_part_match(self, detection_idx, scene_objects, visual_sim):
        """Find the best match among existing part nodes only."""
        sorted_indices = visual_sim[detection_idx].argsort().numpy()[::-1]

        for scene_idx in sorted_indices:
            similarity = visual_sim[detection_idx][scene_idx].item()

            if similarity == float("-inf"):
                break

            if scene_objects[scene_idx]["is_object"] == 0:
                return scene_idx

        return None

    def _add_new_object(self, detection, scene_objects, merged_object_group_mapping):
        """Add detection as a new object, updating group IDs if it's a part of a merged object."""
        is_part = detection["is_object"] == 0

        if is_part and self._should_update_part_group_id(detection, merged_object_group_mapping):
            # Part's parent object was merged - update to new group ID
            updated_group_ids = merged_object_group_mapping[detection["group_id_minor"]]
            detection.update(updated_group_ids)

        scene_objects.append(detection)

    def _merge_with_existing_object(
        self, detection, scene_objects, target_idx, downsample_voxel_size, merged_object_group_mapping
    ):
        """Merge detection with existing scene object and track group ID changes."""
        target_object = scene_objects[target_idx]

        merged_object = merge_obj2_into_obj1(
            target_object,
            detection,
            downsample_voxel_size,
            run_dbscan=False,
            are_objects=bool(detection["is_object"]),
        )
        scene_objects[target_idx] = merged_object

        # Track group ID mapping for merged objects (not parts)
        if detection["is_object"] == 1:
            merged_object_group_mapping[detection["group_id_minor"]] = {
                "group_id_major": target_object["group_id_major"],
                "group_id_minor": target_object["group_id_minor"],
            }

    def _should_update_part_group_id(self, part_detection, merged_object_group_mapping):
        """Check if a part's group ID should be updated due to parent object merge."""
        return part_detection["group_id_minor"] in merged_object_group_mapping
