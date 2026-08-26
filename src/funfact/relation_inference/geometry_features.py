"""Deterministic, human-readable geometric features for instance pairs."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from .types import CoordinateSystem, UnifiedInstance, _json_value


def _semantic_bounds(instance: UnifiedInstance, coordinate_system: CoordinateSystem) -> tuple[np.ndarray, np.ndarray] | None:
    if instance.bbox_min is None or instance.bbox_max is None:
        return None
    corners = np.asarray(
        list(product(*zip(instance.bbox_min.tolist(), instance.bbox_max.tolist(), strict=True))),
        dtype=np.float64,
    )
    transformed = np.stack([coordinate_system.world_to_semantic(corner) for corner in corners], axis=0)
    return transformed.min(axis=0), transformed.max(axis=0)


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 1e-12 else 0.0


def _clamp(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


@dataclass
class PairGeometry:
    """All pair features are computed once in semantic (right, front, up) axes."""

    subject_id: str
    object_id: str
    available: bool
    subject_center_m: np.ndarray | None = None
    object_center_m: np.ndarray | None = None
    delta_center_m: np.ndarray | None = None
    normalized_delta: np.ndarray | None = None
    center_distance_m: float | None = None
    surface_distance_m: float | None = None
    subject_size_m: np.ndarray | None = None
    object_size_m: np.ndarray | None = None
    # Semantic AABB bounds are retained for a direction fallback when two
    # objects have nearly identical centers but their occupied intervals are
    # consistently shifted (common for unequal pillows/cushions). They are
    # intentionally kept out of the compact LLM payload; the fallback is a
    # deterministic geometric decision.
    subject_bounds_min_m: np.ndarray | None = None
    subject_bounds_max_m: np.ndarray | None = None
    object_bounds_min_m: np.ndarray | None = None
    object_bounds_max_m: np.ndarray | None = None
    size_ratio: np.ndarray | None = None
    volume_ratio: float = 0.0
    bbox_iou: float = 0.0
    subject_inside_object_ratio: float = 0.0
    object_inside_subject_ratio: float = 0.0
    xy_projection_overlap: float = 0.0
    xz_projection_overlap: float = 0.0
    yz_projection_overlap: float = 0.0
    xy_projection_iou: float = 0.0
    xz_projection_iou: float = 0.0
    yz_projection_iou: float = 0.0
    subject_bottom_object_top_gap_m: float | None = None
    object_bottom_subject_top_gap_m: float | None = None
    subject_is_smaller: bool = False
    known_subject_parent: bool = False
    known_object_parent: bool = False
    directional_delta_center_m: np.ndarray | None = None
    directional_normalized_delta: np.ndarray | None = None
    direction_center_source: str = "instance_center"
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "available": self.available,
            "relative_position_m": _vector_dict(self.delta_center_m, ("dx", "dy", "dz")),
            "normalized_relative_position": _vector_dict(
                self.normalized_delta, ("right", "front", "up")
            ),
            "directional_relative_position_m": _vector_dict(
                self.directional_delta_center_m, ("dx", "dy", "dz")
            ),
            "directional_normalized_relative_position": _vector_dict(
                self.directional_normalized_delta, ("right", "front", "up")
            ),
            "direction_center_source": self.direction_center_source,
            "subject_center_m": _vector_dict(self.subject_center_m, ("right", "front", "up")),
            "object_center_m": _vector_dict(self.object_center_m, ("right", "front", "up")),
            "center_distance_m": _number_or_none(self.center_distance_m),
            "surface_distance_m": _number_or_none(self.surface_distance_m),
            "subject_size_m": _vector_dict(self.subject_size_m, ("width", "depth", "height")),
            "object_size_m": _vector_dict(self.object_size_m, ("width", "depth", "height")),
            "size_ratio": _vector_dict(self.size_ratio, ("width", "depth", "height")),
            "subject_to_object_volume_ratio": float(self.volume_ratio),
            "bbox_iou": float(self.bbox_iou),
            "subject_inside_object_ratio": float(self.subject_inside_object_ratio),
            "object_inside_subject_ratio": float(self.object_inside_subject_ratio),
            "xy_projection_overlap": float(self.xy_projection_overlap),
            "xz_projection_overlap": float(self.xz_projection_overlap),
            "yz_projection_overlap": float(self.yz_projection_overlap),
            "xy_projection_iou": float(self.xy_projection_iou),
            "xz_projection_iou": float(self.xz_projection_iou),
            "yz_projection_iou": float(self.yz_projection_iou),
            "subject_bottom_object_top_gap_m": _number_or_none(self.subject_bottom_object_top_gap_m),
            "object_bottom_subject_top_gap_m": _number_or_none(self.object_bottom_subject_top_gap_m),
            "subject_significantly_smaller": self.subject_is_smaller,
            "known_hierarchy": {
                "subject_parent_is_object": self.known_subject_parent,
                "object_parent_is_subject": self.known_object_parent,
            },
            "evidence": _json_value(self.evidence),
        }


def compute_pair_geometry(
    subject: UnifiedInstance,
    object_instance: UnifiedInstance,
    coordinate_system: CoordinateSystem,
    direction_center_source: str = "instance_center",
) -> PairGeometry | None:
    """Compute AABB-derived pair features, returning ``None`` only for missing geometry."""
    subject_bounds = _semantic_bounds(subject, coordinate_system)
    object_bounds = _semantic_bounds(object_instance, coordinate_system)
    if subject_bounds is None or object_bounds is None or subject.center is None or object_instance.center is None:
        return None

    subject_min, subject_max = subject_bounds
    object_min, object_max = object_bounds
    subject_center = coordinate_system.world_to_semantic(subject.center)
    object_center = coordinate_system.world_to_semantic(object_instance.center)
    delta = subject_center - object_center
    subject_size = np.maximum(subject_max - subject_min, 0.0)
    object_size = np.maximum(object_max - object_min, 0.0)
    normalized_delta = delta / np.maximum(np.maximum(subject_size, object_size), 1e-6)

    overlap_extent = np.maximum(np.minimum(subject_max, object_max) - np.maximum(subject_min, object_min), 0.0)
    intersection_volume = float(np.prod(overlap_extent))
    subject_volume = float(np.prod(subject_size))
    object_volume = float(np.prod(object_size))
    union = subject_volume + object_volume - intersection_volume

    def projection(axis_a: int, axis_b: int) -> tuple[float, float]:
        extent = np.maximum(
            np.minimum(subject_max[[axis_a, axis_b]], object_max[[axis_a, axis_b]])
            - np.maximum(subject_min[[axis_a, axis_b]], object_min[[axis_a, axis_b]]),
            0.0,
        )
        intersection = float(np.prod(extent))
        subject_area = float(np.prod(subject_size[[axis_a, axis_b]]))
        object_area = float(np.prod(object_size[[axis_a, axis_b]]))
        return _safe_ratio(intersection, min(subject_area, object_area)), _safe_ratio(
            intersection, subject_area + object_area - intersection
        )

    xy_overlap, xy_iou = projection(0, 1)
    xz_overlap, xz_iou = projection(0, 2)
    yz_overlap, yz_iou = projection(1, 2)

    gap_subject_on_object = float(subject_min[2] - object_max[2])
    gap_object_on_subject = float(object_min[2] - subject_max[2])
    surface_gap = np.maximum(
        np.maximum(object_min - subject_max, subject_min - object_max),
        0.0,
    )

    directional_subject_center = _direction_center(subject, direction_center_source)
    directional_object_center = _direction_center(object_instance, direction_center_source)
    if directional_subject_center is None or directional_object_center is None:
        directional_delta = delta
        normalized_directional_delta = normalized_delta
        effective_direction_source = "instance_center"
    else:
        semantic_directional_subject = coordinate_system.world_to_semantic(directional_subject_center)
        semantic_directional_object = coordinate_system.world_to_semantic(directional_object_center)
        directional_delta = semantic_directional_subject - semantic_directional_object
        normalized_directional_delta = directional_delta / np.maximum(
            np.maximum(subject_size, object_size), 1e-6
        )
        effective_direction_source = str(direction_center_source)

    return PairGeometry(
        subject_id=subject.instance_id,
        object_id=object_instance.instance_id,
        available=True,
        subject_center_m=subject_center,
        object_center_m=object_center,
        delta_center_m=delta,
        normalized_delta=normalized_delta,
        center_distance_m=float(np.linalg.norm(delta)),
        surface_distance_m=float(np.linalg.norm(surface_gap)),
        subject_size_m=subject_size,
        object_size_m=object_size,
        subject_bounds_min_m=subject_min,
        subject_bounds_max_m=subject_max,
        object_bounds_min_m=object_min,
        object_bounds_max_m=object_max,
        size_ratio=subject_size / np.maximum(object_size, 1e-6),
        volume_ratio=_safe_ratio(subject_volume, object_volume),
        bbox_iou=_safe_ratio(intersection_volume, union),
        subject_inside_object_ratio=_safe_ratio(intersection_volume, subject_volume),
        object_inside_subject_ratio=_safe_ratio(intersection_volume, object_volume),
        xy_projection_overlap=xy_overlap,
        xz_projection_overlap=xz_overlap,
        yz_projection_overlap=yz_overlap,
        xy_projection_iou=xy_iou,
        xz_projection_iou=xz_iou,
        yz_projection_iou=yz_iou,
        subject_bottom_object_top_gap_m=gap_subject_on_object,
        object_bottom_subject_top_gap_m=gap_object_on_subject,
        subject_is_smaller=subject_volume < object_volume if object_volume > 0 else False,
        known_subject_parent=subject.parent_id == object_instance.instance_id,
        known_object_parent=object_instance.parent_id == subject.instance_id,
        directional_delta_center_m=directional_delta,
        directional_normalized_delta=normalized_directional_delta,
        direction_center_source=effective_direction_source,
        evidence={
            "surface_gap_vector_m": [float(value) for value in surface_gap.tolist()],
            "semantic_axes": ["right", "front", "up"],
            "direction_center_source": effective_direction_source,
        },
    )


def _direction_center(instance: UnifiedInstance, source: str) -> np.ndarray | None:
    """Return an optional alternate center for directional predicates."""

    if str(source).strip().lower() not in {"mass_center", "packed_mass_center"}:
        return instance.center
    value = instance.metadata.get("packed_mass_center")
    if value is None:
        return instance.center
    try:
        center = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return instance.center
    if center.size != 3 or not np.isfinite(center).all():
        return instance.center
    return center


def _vector_dict(value: np.ndarray | None, names: tuple[str, str, str]) -> dict[str, float] | None:
    if value is None:
        return None
    return {name: float(component) for name, component in zip(names, value, strict=True)}


def _number_or_none(value: float | None) -> float | None:
    return None if value is None else float(value)
