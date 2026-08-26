"""CHiGER-based functional-pair proposal without factor graphs."""

from .data import (
    FunctionalPairGraphDataset,
    append_exact_relation_targets,
    build_functional_pair_graph,
    select_supervision_node_mapping,
)
from .model import FunctionalPairCHiGER, FunctionalPairOutput
from .prototype import (
    directed_pair_descriptors,
    fuse_ranked_scores,
    percentile_rank,
    prototype_similarity,
)
from .selection import (
    SelectionCalibration,
    SelectionRecord,
    calibrate_selection_threshold,
    select_pairs,
)

__all__ = [
    "FunctionalPairCHiGER",
    "FunctionalPairGraphDataset",
    "FunctionalPairOutput",
    "SelectionCalibration",
    "SelectionRecord",
    "append_exact_relation_targets",
    "build_functional_pair_graph",
    "calibrate_selection_threshold",
    "directed_pair_descriptors",
    "fuse_ranked_scores",
    "percentile_rank",
    "prototype_similarity",
    "select_supervision_node_mapping",
    "select_pairs",
]
