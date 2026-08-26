from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from thefuzz import fuzz

if TYPE_CHECKING:
    from supervision.detection.core import Detections

    from ..scene_analysis.vlm_agent import SceneObject


def calculate_name_similarity(name1: str, name2: str) -> float:
    """Calculate similarity between two object names using fuzzy matching.

    Args:
        name1, name2: Object names to compare

    Returns:
        Similarity score between 0 and 1
    """
    name1_clean = name1.lower().strip()
    name2_clean = name2.lower().strip()

    # Return the maximum similarity score
    return fuzz.ratio(name1_clean, name2_clean) / 100.0


def calculate_bbox_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculate IoU for two normalized ``[x1, y1, x2, y2]`` boxes."""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - intersection
    return intersection / union if union > 0.0 else 0.0


def associate_detections(
    vlm_objects: list[SceneObject],
    grounding_detections: Detections,
    img_width: int,
    img_height: int,
    minimum_valid_name_similarity: float = 0.6,
    candidate_name_similarity_ratio: float = 0.8,
) -> tuple[Detections, dict[int, int]]:
    """Associate VLM objects with GroundingDINO detections using fuzzy matching.

    Args:
        vlm_objects: List of objects detected by VLM
        grounding_detections: Detections from GroundingDINO
        img_width: Width of the input image
        img_height: Height of the input image
        minimum_valid_name_similarity: Minimum name similarity for VLM object to be considered valid
        candidate_name_similarity_ratio: Proportion of maximum name similarity above which a grounding object is considered a match candidate

    Returns:
        Tuple containing:
            - Grounded detections with associated VLM object IDs
            - A dictionary mapping VLM object indices to GroundingDINO detection indices
    """
    # Handle empty detections
    # If vlm_objects is empty, grounding_detections will also be empty. We can skip the empty check of vlm_objects.
    if len(grounding_detections) == 0:
        grounding_detections.data["vlm_object_id"] = np.array([])
        return grounding_detections, {}

    if len(vlm_objects) == 0:
        grounded_detections = grounding_detections[[]]
        grounded_detections.data["vlm_object_id"] = np.array([], dtype=int)
        return grounded_detections, {}

    # Calculate normalized bbox centers and boxes.
    grounding_centers = (grounding_detections.xyxy[:, :2] + grounding_detections.xyxy[:, 2:4]) / 2.0
    grounding_centers[:, 0] /= img_width
    grounding_centers[:, 1] /= img_height
    grounding_boxes = grounding_detections.xyxy.astype(float).copy()
    grounding_boxes[:, [0, 2]] /= max(img_width, 1)
    grounding_boxes[:, [1, 3]] /= max(img_height, 1)

    # Convert VLM bbox. It has already been normalized to image size.
    vlm_boxes = np.asarray([obj.bounding_box for obj in vlm_objects], dtype=float)
    vlm_obj_centers = np.array(
        [
            [(obj.bounding_box[0] + obj.bounding_box[2]) / 2.0, (obj.bounding_box[1] + obj.bounding_box[3]) / 2.0]
            for obj in vlm_objects
        ]
    )

    # Calculate name similarity matrix
    similarity_matrix = np.zeros((len(vlm_objects), len(grounding_detections)))
    for i in range(len(vlm_objects)):
        for j in range(len(grounding_detections)):
            similarity_matrix[i, j] = calculate_name_similarity(
                vlm_objects[i].name,
                grounding_detections.data["obj_name"][j],
            )

    # Find valid VLM objects and their matches.  A VLM box is a stronger cue
    # than its center alone, especially for adjacent objects with the same
    # category.  Build candidate pairs and greedily solve the small one-to-one
    # assignment in descending geometric agreement.
    max_similarities = similarity_matrix.max(axis=1)
    candidate_pairs = []
    for i, max_sim in enumerate(max_similarities):
        if max_sim < minimum_valid_name_similarity:
            continue

        # Find candidate matches
        threshold = max(minimum_valid_name_similarity, candidate_name_similarity_ratio * max_sim)
        candidates = np.where(similarity_matrix[i] >= threshold)[0]

        for j in candidates:
            distance = np.sum(np.abs(vlm_obj_centers[i] - grounding_centers[j]))
            center_score = 1.0 - min(float(distance), 2.0) / 2.0
            bbox_iou = calculate_bbox_iou(vlm_boxes[i], grounding_boxes[j])
            geometry_score = 0.7 * bbox_iou + 0.3 * center_score
            candidate_pairs.append((geometry_score, bbox_iou, float(max_sim), -float(distance), i, int(j)))

    candidate_pairs.sort(reverse=True)
    associations: dict[int, int] = {}
    used_grounding_indices: set[int] = set()
    for _, _, _, _, vlm_idx, grounding_idx in candidate_pairs:
        if vlm_idx in associations or grounding_idx in used_grounding_indices:
            continue
        associations[vlm_idx] = grounding_idx
        used_grounding_indices.add(grounding_idx)

    # Create result detections
    if associations:
        matched_vlm_ids = sorted(associations)
        matched_grounding_ids = [associations[idx] for idx in matched_vlm_ids]
        grounded_detections = grounding_detections[matched_grounding_ids]
        grounded_detections.data["vlm_object_id"] = np.array(matched_vlm_ids, dtype=int)
    else:
        grounded_detections = grounding_detections[[]]  # Empty slice - keeps the keys of the detections
        grounded_detections.data["vlm_object_id"] = np.array([])

    return grounded_detections, associations
