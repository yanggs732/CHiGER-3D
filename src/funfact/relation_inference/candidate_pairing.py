"""Deterministic candidate pair selection with one geometry computation per pair."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import CandidatePairConfig
from .geometry_features import PairGeometry, compute_pair_geometry
from .types import CoordinateSystem, UnifiedInstance


@dataclass
class CandidatePair:
    first: UnifiedInstance
    second: UnifiedInstance
    geometry: PairGeometry | None
    reasons: list[str] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, str]:
        return tuple(sorted((self.first.instance_id, self.second.instance_id)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_id": self.first.instance_id,
            "second_id": self.second.instance_id,
            "reasons": list(self.reasons),
            "geometry": self.geometry.to_dict() if self.geometry is not None else None,
        }


def build_candidate_pairs(
    instances: list[UnifiedInstance],
    coordinate_system: CoordinateSystem,
    config: CandidatePairConfig,
) -> tuple[list[CandidatePair], list[dict[str, Any]]]:
    """Select nearby/hierarchical pairs and cap each node's neighborhood."""
    candidates: list[CandidatePair] = []
    filtered: list[dict[str, Any]] = []

    for first_index, first in enumerate(instances):
        for second in instances[first_index + 1 :]:
            geometry = compute_pair_geometry(first, second, coordinate_system)
            known_hierarchy = _known_hierarchy(first, second)
            center_distance = (
                geometry.center_distance_m if geometry is not None else None
            )
            surface_distance = (
                geometry.surface_distance_m if geometry is not None else None
            )
            spatial = geometry is not None and (
                (center_distance is not None and center_distance <= config.max_center_distance_m)
                or (surface_distance is not None and surface_distance <= config.max_surface_distance_m)
            )
            support_gaps = (
                abs(geometry.subject_bottom_object_top_gap_m)
                if geometry is not None and geometry.subject_bottom_object_top_gap_m is not None
                else float("inf"),
                abs(geometry.object_bottom_subject_top_gap_m)
                if geometry is not None and geometry.object_bottom_subject_top_gap_m is not None
                else float("inf"),
            )
            support_candidate = geometry is not None and config.include_potential_support and (
                min(support_gaps) <= config.potential_support_max_gap_m
                and geometry.xy_projection_overlap >= config.potential_support_min_xy_overlap
            )
            reasons = []
            if known_hierarchy and config.include_known_hierarchy:
                reasons.append("known_hierarchy")
            if spatial:
                reasons.append("spatial_proximity")
            if support_candidate:
                reasons.append("potential_support")
            if reasons:
                candidates.append(CandidatePair(first, second, geometry, reasons))
            else:
                filtered.append(
                    {
                        "first_id": first.instance_id,
                        "second_id": second.instance_id,
                        "reason": "outside_spatial_and_hierarchy_filters",
                        "center_distance_m": center_distance,
                        "surface_distance_m": surface_distance,
                    }
                )

    if config.max_neighbors_per_instance <= 0:
        return [], [*filtered, *[pair.to_dict() | {"reason": "max_neighbors_zero"} for pair in candidates]]

    retained_by_instance: dict[str, list[CandidatePair]] = {instance.instance_id: [] for instance in instances}
    for instance in instances:
        incident = [pair for pair in candidates if instance.instance_id in pair.key]
        incident.sort(key=lambda pair: _pair_rank(pair, instance.instance_id))
        retained_by_instance[instance.instance_id] = incident[: config.max_neighbors_per_instance]

    retained_keys: set[tuple[str, str]] = set()
    for pairs in retained_by_instance.values():
        retained_keys.update(pair.key for pair in pairs)

    retained: list[CandidatePair] = []
    for pair in candidates:
        if pair.key in retained_keys:
            retained.append(pair)
        else:
            filtered.append(pair.to_dict() | {"reason": "max_neighbors_per_instance"})
    retained.sort(key=lambda pair: pair.key)
    return retained, filtered


def _known_hierarchy(first: UnifiedInstance, second: UnifiedInstance) -> bool:
    return (
        first.parent_id == second.instance_id
        or second.parent_id == first.instance_id
        or first.instance_id in second.part_ids
        or second.instance_id in first.part_ids
    )


def _pair_rank(pair: CandidatePair, instance_id: str) -> tuple[float, float, tuple[str, str]]:
    geometry = pair.geometry
    if geometry is None:
        return (-1.0, -1.0, pair.key)
    known = 0.0 if "known_hierarchy" in pair.reasons else 1.0
    surface_distance = geometry.surface_distance_m
    return (known, surface_distance if surface_distance is not None else float("inf"), pair.key)
