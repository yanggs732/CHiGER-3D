"""Deterministic geometric relation rules."""

from __future__ import annotations

from typing import Any

import numpy as np

from .candidate_pairing import CandidatePair
from .config import GeometryRuleConfig
from .types import RelationEvidence


GEOMETRIC_RELATIONS = {
    "left_of",
    "right_of",
    "in_front_of",
    "behind",
    "above",
    "below",
    "near",
    "far",
    "contact",
    "overlap",
    "inside",
    "contains",
    "support",
    "supported_by",
}


def infer_geometry_relations(pair: CandidatePair, config: GeometryRuleConfig) -> list[RelationEvidence]:
    """Infer spatial and known-hierarchy facts without a learned model."""
    relations: list[RelationEvidence] = []
    geometry = pair.geometry
    if geometry is None:
        if pair.first.parent_id == pair.second.instance_id:
            relations.append(_known_part(pair.first.instance_id, pair.second.instance_id, config))
        elif pair.second.parent_id == pair.first.instance_id:
            relations.append(_known_part(pair.second.instance_id, pair.first.instance_id, config))
        return relations

    if geometry.known_subject_parent:
        relations.append(_known_part(pair.first.instance_id, pair.second.instance_id, config))
    if geometry.known_object_parent:
        relations.append(_known_part(pair.second.instance_id, pair.first.instance_id, config))

    # Packed scenes can provide a point/mass center that is more stable for
    # directional labels than the center of a rotated OBB. Distances,
    # contact, support gaps, containment and overlap still use the original
    # reconstructed geometry below.
    delta = geometry.directional_delta_center_m if geometry.directional_delta_center_m is not None else geometry.delta_center_m
    normalized = geometry.directional_normalized_delta if geometry.directional_normalized_delta is not None else geometry.normalized_delta
    sizes = geometry.subject_size_m, geometry.object_size_m
    if delta is None or normalized is None or sizes[0] is None or sizes[1] is None:
        return relations

    base_delta = geometry.delta_center_m
    base_normalized = geometry.normalized_delta
    for axis, negative_relation, positive_relation in (
        (0, "left_of", "right_of"),
        (1, "behind", "in_front_of"),
        (2, "below", "above"),
    ):
        threshold = max(
            config.axis_absolute_tolerance_m,
            config.axis_normalized_tolerance * max(sizes[0][axis], sizes[1][axis], 1e-6),
        )
        axis_delta = float(delta[axis])
        axis_normalized = float(normalized[axis])
        direction_source = geometry.direction_center_source
        # A point/mass center is useful when it confidently changes a
        # directional decision (e.g. a rotated cabinet). If it falls inside
        # the tolerance while the original OBB center is confidently
        # separated, retain the OBB decision instead of deleting a relation
        # merely because the alternate center is less stable on that axis.
        if (
            base_delta is not None
            and base_normalized is not None
            and abs(axis_delta) <= threshold
            and abs(float(base_delta[axis])) > threshold
        ):
            axis_delta = float(base_delta[axis])
            axis_normalized = float(base_normalized[axis])
            direction_source = "instance_center_fallback"
        # A centroid can hide a consistent interval shift when the two
        # instances have different sizes.  This matters for thin/unequal
        # objects such as two pillows: both centers may be within the
        # tolerance although the subject's lower and upper AABB bounds are
        # both above the object's corresponding bounds.  Use the midpoint
        # of the two interval offsets only when the center-based evidence is
        # still ambiguous.  This remains deterministic geometry, not a GT
        # label hint or a learned correction.
        if (
            abs(axis_delta) <= threshold
            and _same_semantic_label(pair.first.label, pair.second.label)
            and geometry.subject_bounds_min_m is not None
            and geometry.subject_bounds_max_m is not None
            and geometry.object_bounds_min_m is not None
            and geometry.object_bounds_max_m is not None
        ):
            interval_delta = 0.5 * (
                float(geometry.subject_bounds_min_m[axis] - geometry.object_bounds_min_m[axis])
                + float(geometry.subject_bounds_max_m[axis] - geometry.object_bounds_max_m[axis])
            )
            if abs(interval_delta) > threshold:
                axis_delta = interval_delta
                axis_normalized = interval_delta / max(float(max(sizes[0][axis], sizes[1][axis])), 1e-6)
                direction_source = "semantic_bounds_interval_fallback"
        if axis_delta < -threshold:
            relations.append(
                _relation(
                    pair.first.instance_id,
                    negative_relation,
                    pair.second.instance_id,
                    "spatial",
                    _margin_confidence(abs(axis_delta), threshold),
                    {
                        "axis": axis,
                        "delta_m": axis_delta,
                        "normalized_delta": axis_normalized,
                        "threshold_m": threshold,
                        "direction_source": direction_source,
                    },
                )
            )
        elif axis_delta > threshold:
            relations.append(
                _relation(
                    pair.first.instance_id,
                    positive_relation,
                    pair.second.instance_id,
                    "spatial",
                    _margin_confidence(abs(axis_delta), threshold),
                    {
                        "axis": axis,
                        "delta_m": axis_delta,
                        "normalized_delta": axis_normalized,
                        "threshold_m": threshold,
                        "direction_source": direction_source,
                    },
                )
            )

    surface_distance = geometry.surface_distance_m
    if surface_distance is not None:
        if surface_distance <= config.near_surface_distance_m:
            relations.append(
                _relation(
                    pair.first.instance_id,
                    "near",
                    pair.second.instance_id,
                    "spatial",
                    _scaled_confidence(
                        _inverse_threshold_confidence(surface_distance, config.near_surface_distance_m),
                        config.near_confidence_scale,
                    ),
                    {"surface_distance_m": surface_distance, "threshold_m": config.near_surface_distance_m},
                )
            )
        elif surface_distance >= config.far_surface_distance_m:
            relations.append(
                _relation(
                    pair.first.instance_id,
                    "far",
                    pair.second.instance_id,
                    "spatial",
                    _threshold_confidence(surface_distance, config.far_surface_distance_m),
                    {"surface_distance_m": surface_distance, "threshold_m": config.far_surface_distance_m},
                )
            )
        if surface_distance <= config.contact_surface_distance_m:
            relations.append(
                _relation(
                    pair.first.instance_id,
                    "contact",
                    pair.second.instance_id,
                    "spatial",
                    _inverse_threshold_confidence(surface_distance, config.contact_surface_distance_m),
                    {"surface_distance_m": surface_distance, "threshold_m": config.contact_surface_distance_m},
                )
            )

    if geometry.bbox_iou >= config.overlap_iou_threshold:
        relations.append(
            _relation(
                pair.first.instance_id,
                "overlap",
                pair.second.instance_id,
                "spatial",
                _ratio_confidence(geometry.bbox_iou, config.overlap_iou_threshold),
                {"bbox_iou": geometry.bbox_iou, "threshold": config.overlap_iou_threshold},
            )
        )

    if geometry.subject_inside_object_ratio >= config.inside_ratio_threshold and geometry.volume_ratio < 1.0:
        relations.append(
            _relation(
                pair.first.instance_id,
                "inside",
                pair.second.instance_id,
                "spatial",
                _ratio_confidence(geometry.subject_inside_object_ratio, config.inside_ratio_threshold),
                {
                    "subject_inside_object_ratio": geometry.subject_inside_object_ratio,
                    "volume_ratio": geometry.volume_ratio,
                },
            )
        )
    elif geometry.object_inside_subject_ratio >= config.inside_ratio_threshold and geometry.volume_ratio > 1.0:
        relations.append(
            _relation(
                pair.first.instance_id,
                "contains",
                pair.second.instance_id,
                "spatial",
                _ratio_confidence(geometry.object_inside_subject_ratio, config.inside_ratio_threshold),
                {
                    "object_inside_subject_ratio": geometry.object_inside_subject_ratio,
                    "volume_ratio": geometry.volume_ratio,
                },
            )
        )

    _add_support_relation(relations, pair, config)
    return relations


def _add_support_relation(
    relations: list[RelationEvidence], pair: CandidatePair, config: GeometryRuleConfig
) -> None:
    geometry = pair.geometry
    if geometry is None:
        return
    gap = geometry.subject_bottom_object_top_gap_m
    if (
        gap is not None
        and -config.support_max_penetration_m <= gap <= config.support_max_vertical_gap_m
        and geometry.xy_projection_overlap >= config.support_min_xy_overlap
        and (geometry.delta_center_m is not None and geometry.delta_center_m[2] >= 0.0)
    ):
        relations.append(
            _relation(
                pair.first.instance_id,
                "supported_by",
                pair.second.instance_id,
                "spatial",
                _support_confidence(gap, geometry.xy_projection_overlap, config),
                {
                    "subject_bottom_object_top_gap_m": gap,
                    "xy_projection_overlap": geometry.xy_projection_overlap,
                    "support_gap_threshold_m": config.support_max_vertical_gap_m,
                    "support_min_xy_overlap": config.support_min_xy_overlap,
                },
            )
        )
    reverse_gap = geometry.object_bottom_subject_top_gap_m
    if (
        reverse_gap is not None
        and -config.support_max_penetration_m <= reverse_gap <= config.support_max_vertical_gap_m
        and geometry.xy_projection_overlap >= config.support_min_xy_overlap
        and (geometry.delta_center_m is not None and geometry.delta_center_m[2] <= 0.0)
    ):
        relations.append(
            _relation(
                pair.second.instance_id,
                "supported_by",
                pair.first.instance_id,
                "spatial",
                _support_confidence(reverse_gap, geometry.xy_projection_overlap, config),
                {
                    "subject_bottom_object_top_gap_m": reverse_gap,
                    "xy_projection_overlap": geometry.xy_projection_overlap,
                    "support_gap_threshold_m": config.support_max_vertical_gap_m,
                    "support_min_xy_overlap": config.support_min_xy_overlap,
                },
            )
        )


def _known_part(child_id: str, parent_id: str, config: GeometryRuleConfig) -> RelationEvidence:
    return _relation(
        child_id,
        "part_of",
        parent_id,
        "structural",
        config.known_hierarchy_confidence,
        {"known_hierarchy": True},
        reason="The adapter found an explicit or same-group object/part relationship.",
    )


def _relation(
    subject_id: str,
    relation: str,
    object_id: str,
    relation_type: str,
    confidence: float,
    evidence: dict[str, Any],
    reason: str = "",
) -> RelationEvidence:
    return RelationEvidence(
        subject_id=subject_id,
        relation=relation,
        object_id=object_id,
        relation_type=relation_type,
        confidence=confidence,
        source="geometry_rule",
        evidence=evidence,
        reason=reason,
    )


def _margin_confidence(value: float, threshold: float) -> float:
    if threshold <= 0:
        return 1.0
    excess = max(0.0, value - threshold)
    return float(np.clip(0.5 + 0.5 * excess / (excess + threshold), 0.0, 1.0))


def _inverse_threshold_confidence(value: float, threshold: float) -> float:
    if threshold <= 0:
        return 1.0
    return float(np.clip(0.5 + 0.5 * (threshold - value) / threshold, 0.0, 1.0))


def _threshold_confidence(value: float, threshold: float) -> float:
    if threshold <= 0:
        return 1.0
    return float(np.clip(0.5 + 0.5 * (value - threshold) / max(value, threshold), 0.0, 1.0))


def _ratio_confidence(value: float, threshold: float) -> float:
    if threshold >= 1.0:
        return float(np.clip(value, 0.0, 1.0))
    return float(np.clip(0.5 + 0.5 * (value - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0))


def _support_confidence(gap: float, overlap: float, config: GeometryRuleConfig) -> float:
    gap_score = 1.0 - min(abs(gap) / max(config.support_max_vertical_gap_m, 1e-6), 1.0)
    overlap_score = np.clip(
        (overlap - config.support_min_xy_overlap) / max(1.0 - config.support_min_xy_overlap, 1e-6),
        0.0,
        1.0,
    )
    return float(np.clip(0.5 * gap_score + 0.5 * overlap_score, 0.0, 1.0))


def _scaled_confidence(value: float, scale: float) -> float:
    """Calibrate a relation score without changing its deterministic fact."""

    return float(np.clip(value * max(float(scale), 0.0), 0.0, 1.0))


def _same_semantic_label(first: str, second: str) -> bool:
    """Return whether two labels denote the same normalized semantic class."""

    normalize = lambda value: " ".join(str(value).lower().replace("_", " ").replace("-", " ").split())
    return normalize(first) == normalize(second)
