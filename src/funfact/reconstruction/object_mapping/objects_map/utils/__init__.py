"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

from .objects import get_bounding_box, merge_obj2_into_obj1, merge_objects, process_pcd
from .postprocessing import postprocessing
from .similarities import compute_spatial_similarities, compute_visual_similarities
from .structures import DetectionList, MapObjectList

__all__ = [
    "MapObjectList",
    "DetectionList",
    "get_bounding_box",
    "process_pcd",
    "merge_objects",
    "merge_obj2_into_obj1",
    "compute_visual_similarities",
    "compute_spatial_similarities",
    "postprocessing",
]
