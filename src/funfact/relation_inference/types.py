"""Typed data structures used by the relation-inference pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _finite_vector(value: Any, *, length: int = 3) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.size != length:
        return None
    array = array.reshape(length)
    if not np.isfinite(array).all():
        return None
    return array


def _parse_axis_token(token: str) -> tuple[int, float]:
    normalized = str(token).strip().lower()
    if normalized not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
        raise ValueError(f"Axis must be one of +x, -x, +y, -y, +z, -z; got {token!r}")
    return "xyz".index(normalized[-1]), 1.0 if normalized[0] == "+" else -1.0


@dataclass(frozen=True)
class CoordinateSystem:
    """Semantic interpretation of world coordinates used by geometric rules."""

    right_axis: str = "+x"
    front_axis: str = "+y"
    up_axis: str = "+z"
    unit: str = "meter"

    def __post_init__(self) -> None:
        tokens = (self.right_axis, self.front_axis, self.up_axis)
        parsed = [_parse_axis_token(token) for token in tokens]
        if len({axis for axis, _ in parsed}) != 3:
            raise ValueError(f"right/front/up axes must refer to different world axes: {tokens}")
        if self.unit not in {"meter", "meters", "m"}:
            raise ValueError("Relation inference currently requires metric coordinates")

    def world_to_semantic(self, point: Any) -> np.ndarray:
        """Convert a world-coordinate vector to (right, front, up) coordinates."""
        world = _finite_vector(point)
        if world is None:
            raise ValueError(f"Expected a finite 3D point, got {point!r}")
        result = np.empty(3, dtype=np.float64)
        for semantic_index, token in enumerate((self.right_axis, self.front_axis, self.up_axis)):
            world_index, sign = _parse_axis_token(token)
            result[semantic_index] = sign * world[world_index]
        return result

    def to_dict(self) -> dict[str, str]:
        return {
            "right_axis": self.right_axis,
            "front_axis": self.front_axis,
            "up_axis": self.up_axis,
            "unit": "meter",
        }


@dataclass
class UnifiedInstance:
    """Repository-independent representation of one reconstructed 3D instance."""

    instance_id: str
    label: str
    functional_labels: list[str] = field(default_factory=list)
    parent_id: str | None = None
    part_ids: list[str] = field(default_factory=list)
    center: np.ndarray | None = None
    bbox_min: np.ndarray | None = None
    bbox_max: np.ndarray | None = None
    size: np.ndarray | None = None
    volume: float = 0.0
    num_points_or_gaussians: int = 0
    clip_feature: Any = None
    confidence: float = 0.0
    is_object: bool = True
    description: str = ""
    all_names: list[str] = field(default_factory=list)
    all_descriptions: list[str] = field(default_factory=list)
    group_id_major: Any = None
    group_id_minor: Any = None
    feature_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.instance_id = str(self.instance_id)
        self.label = " ".join(str(self.label or "unknown").split()) or "unknown"
        self.functional_labels = _unique_strings(self.functional_labels)
        self.part_ids = _unique_strings(self.part_ids)
        self.all_names = _unique_strings([*self.all_names, self.label])
        self.all_descriptions = _unique_strings([*self.all_descriptions, self.description])
        self.center = _finite_vector(self.center)
        self.bbox_min = _finite_vector(self.bbox_min)
        self.bbox_max = _finite_vector(self.bbox_max)
        self.size = _finite_vector(self.size)
        if self.bbox_min is not None and self.bbox_max is not None:
            low = np.minimum(self.bbox_min, self.bbox_max)
            high = np.maximum(self.bbox_min, self.bbox_max)
            self.bbox_min = low
            self.bbox_max = high
            self.size = high - low
            self.volume = float(np.prod(np.maximum(self.size, 0.0)))
            if self.center is None:
                self.center = (low + high) / 2.0
        elif self.center is not None and self.size is not None:
            half = np.maximum(self.size, 0.0) / 2.0
            self.bbox_min = self.center - half
            self.bbox_max = self.center + half
            self.volume = float(np.prod(np.maximum(self.size, 0.0)))
        if self.size is not None and self.volume <= 0.0:
            self.volume = float(np.prod(np.maximum(self.size, 0.0)))
        self.num_points_or_gaussians = max(0, int(self.num_points_or_gaussians))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    @property
    def has_geometry(self) -> bool:
        return (
            self.center is not None
            and self.bbox_min is not None
            and self.bbox_max is not None
            and np.isfinite(self.center).all()
            and np.isfinite(self.bbox_min).all()
            and np.isfinite(self.bbox_max).all()
        )

    def to_node_dict(self, *, include_clip_feature: bool = False) -> dict[str, Any]:
        node: dict[str, Any] = {
            "id": self.instance_id,
            "label": self.label,
            "functional_labels": list(self.functional_labels),
            "parent_id": self.parent_id,
            "part_ids": list(self.part_ids),
            "center": _json_vector(self.center),
            "bbox_min": _json_vector(self.bbox_min),
            "bbox_max": _json_vector(self.bbox_max),
            "size": _json_vector(self.size),
            "volume": float(self.volume),
            "num_points_or_gaussians": self.num_points_or_gaussians,
            "confidence": float(self.confidence),
            "is_object": bool(self.is_object),
            "description": self.description,
            "feature_type": self.feature_type,
        }
        if include_clip_feature:
            node["clip_feature"] = _json_value(self.clip_feature)
        else:
            node["clip_feature_available"] = self.clip_feature is not None
        if self.metadata.get("is_derived_context_union"):
            node["derived_from"] = list(self.metadata.get("source_instance_ids", []))
            node["derived_node_type"] = "predicted_context_union"
        return node


@dataclass
class RelationEvidence:
    """One directed relation proposal before consistency merging."""

    subject_id: str
    relation: str
    object_id: str
    relation_type: str
    confidence: float
    source: str
    evidence: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def __post_init__(self) -> None:
        self.subject_id = str(self.subject_id)
        self.object_id = str(self.object_id)
        self.relation = normalize_relation(self.relation)
        self.relation_type = str(self.relation_type or "structural")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "relation": self.relation,
            "object_id": self.object_id,
            "relation_type": self.relation_type,
            "confidence": float(self.confidence),
            "source": self.source,
            "evidence": _json_value(self.evidence),
            "reason": self.reason,
        }


def normalize_relation(relation: str) -> str:
    return "_".join(str(relation or "").strip().lower().replace("-", " ").split())


def _unique_strings(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    result: list[str] = []
    for value in values:
        text = " ".join(str(value).split())
        if text and text not in result:
            result.append(text)
    return result


def _json_vector(value: np.ndarray | None) -> list[float] | None:
    if value is None:
        return None
    return [float(item) for item in value.tolist()]


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, set):
        return [_json_value(item) for item in sorted(value, key=str)]
    return value
