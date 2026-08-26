"""Logical consistency correction for geometry and language-model proposals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .candidate_pairing import CandidatePair
from .config import ConsistencyConfig
from .geometry_features import PairGeometry
from .geometry_rules import GEOMETRIC_RELATIONS
from .types import RelationEvidence, UnifiedInstance, _json_value, normalize_relation


INVERSE_RELATIONS = {
    "left_of": "right_of",
    "right_of": "left_of",
    "in_front_of": "behind",
    "behind": "in_front_of",
    "above": "below",
    "below": "above",
    "inside": "contains",
    "contains": "inside",
    "support": "supported_by",
    "supported_by": "support",
    "part_of": "has_part",
    "has_part": "part_of",
}

SYMMETRIC_RELATIONS = {"near", "contact", "overlap", "attached_to", "connected_to", "same_as"}
ATTACHMENT_RELATIONS = {"attached_to", "mounted_on", "connected_to"}
SUPPORT_RELATIONS = {"support", "supported_by"}
PART_RELATIONS = {"part_of", "has_part"}
STRUCTURAL_RELATIONS = PART_RELATIONS | ATTACHMENT_RELATIONS | {"same_as"}
STRUCTURAL_RELATIONS = STRUCTURAL_RELATIONS | SUPPORT_RELATIONS


@dataclass
class FinalRelation:
    """Merged edge ready for scene-graph export."""

    subject_id: str
    relation: str
    object_id: str
    relation_type: str
    confidence: float
    sources: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "relation": self.relation,
            "object_id": self.object_id,
            "relation_type": self.relation_type,
            "confidence": float(self.confidence),
            "sources": list(self.sources),
            "evidence": _json_value(self.evidence),
            "reasons": list(self.reasons),
        }


class ConsistencyChecker:
    """Apply deterministic precedence, evidence filters, inverses, and deduplication."""

    def __init__(self, config: ConsistencyConfig):
        self.config = config

    def reconcile(
        self,
        geometry_relations: list[RelationEvidence],
        llm_relations: list[RelationEvidence],
        pairs: list[CandidatePair],
    ) -> tuple[list[FinalRelation], list[dict[str, Any]]]:
        pair_lookup = {pair.key: pair for pair in pairs}
        # Keep a second index containing every geometric proposal.  In
        # ``llm_only`` mode structural geometry proposals are removed from
        # the output, but they remain valid evidence for vetoing unsupported
        # LLM claims (for example, a support claim with no vertical/contact
        # evidence).
        geometry_evidence_by_key = {
            (relation.subject_id, relation.relation, relation.object_id): relation
            for relation in geometry_relations
        }
        geometry_for_merge: list[RelationEvidence] = []
        diagnostics: list[dict[str, Any]] = []
        for relation in geometry_relations:
            if self.config.structural_relation_source == "llm_only" and relation.relation in STRUCTURAL_RELATIONS:
                diagnostics.append(_drop(relation, "structural_relation_source_llm_only"))
                continue
            geometry_for_merge.append(relation)
        geometry_by_key = {
            (relation.subject_id, relation.relation, relation.object_id): relation
            for relation in geometry_for_merge
        }
        accepted_llm: list[RelationEvidence] = []
        for relation in llm_relations:
            pair = pair_lookup.get(tuple(sorted((relation.subject_id, relation.object_id))))
            if pair is None:
                diagnostics.append(_drop(relation, "candidate_pair_missing"))
                continue
            corrected_relation, correction_reason = self._correct_support_direction(
                relation,
                geometry_evidence_by_key,
                pair.geometry,
                self.config,
            )
            if corrected_relation is not relation:
                relation = corrected_relation
            if normalize_relation(relation.relation) in SUPPORT_RELATIONS:
                relation = _with_support_evidence(relation, pair.geometry, self.config)
            keep, reason = self._allow_llm_relation(
                relation,
                pair,
                geometry_by_key,
                geometry_evidence_by_key,
            )
            if keep:
                if correction_reason:
                    reason = f"{reason};{correction_reason}"
                accepted_llm.append(relation)
            else:
                diagnostics.append(_drop(relation, reason))

        raw = [*geometry_for_merge, *accepted_llm]
        merged = self._merge(raw)
        expanded = self._expand_inverse_and_symmetric(merged)
        resolved = self._resolve_conflicts(expanded, diagnostics)
        final = [edge for edge in resolved if edge.confidence >= self.config.min_confidence]
        final.sort(key=lambda edge: (edge.subject_id, edge.relation, edge.object_id))
        return final, diagnostics

    def _correct_support_direction(
        self,
        relation: RelationEvidence,
        geometry_evidence_by_key: dict[tuple[str, str, str], RelationEvidence],
        geometry: PairGeometry | None,
        config: ConsistencyConfig,
    ) -> tuple[RelationEvidence, str | None]:
        """Use a one-sided geometric support fact to correct argument order.

        Qwen occasionally writes ``floor supported_by table`` while its
        explanation says that the floor is below the table.  In this case the
        model selected the support predicate but reversed the directed edge.
        Geometry corrects only this direction; it does not create a support
        edge when Qwen returned none.
        """

        relation_name = normalize_relation(relation.relation)
        if relation_name not in SUPPORT_RELATIONS:
            return relation, None
        exact_key = (relation.subject_id, relation_name, relation.object_id)
        reverse_same_name = (relation.object_id, relation_name, relation.subject_id)
        if exact_key in geometry_evidence_by_key:
            return relation, None
        reverse_has_evidence = reverse_same_name in geometry_evidence_by_key
        if not reverse_has_evidence and geometry is not None:
            reverse_relation = RelationEvidence(
                subject_id=relation.object_id,
                relation=relation_name,
                object_id=relation.subject_id,
                relation_type=relation.relation_type,
                confidence=relation.confidence,
                source=relation.source,
            )
            reverse_has_evidence = _has_soft_support_evidence(reverse_relation, geometry, config)
        if not reverse_has_evidence:
            return relation, None
        evidence = dict(relation.evidence)
        evidence["consistency"] = {
            "direction_corrected": True,
            "original_subject_id": relation.subject_id,
            "original_relation": relation_name,
            "original_object_id": relation.object_id,
            "reason": "one_sided_geometry_support_evidence",
        }
        corrected = RelationEvidence(
            subject_id=relation.object_id,
            relation=relation_name,
            object_id=relation.subject_id,
            relation_type=relation.relation_type,
            confidence=relation.confidence,
            source=relation.source,
            evidence=evidence,
            reason=(relation.reason + " [direction corrected by geometry]").strip(),
        )
        return corrected, "support_direction_corrected_by_geometry"

    def _allow_llm_relation(
        self,
        relation: RelationEvidence,
        pair: CandidatePair,
        geometry_by_key: dict[tuple[str, str, str], RelationEvidence],
        geometry_evidence_by_key: dict[tuple[str, str, str], RelationEvidence],
    ) -> tuple[bool, str]:
        normalized = normalize_relation(relation.relation)
        llm_only_structural = (
            self.config.structural_relation_source == "llm_only"
            and normalized in STRUCTURAL_RELATIONS
        )

        # Support is also listed in the geometric vocabulary because the
        # deterministic ablation can produce it.  In strict LLM mode it is a
        # model decision, while the geometric result is only an evidence
        # gate.  All other spatial relations remain geometry-authoritative.
        if normalized in GEOMETRIC_RELATIONS and not llm_only_structural:
            exact = (relation.subject_id, normalized, relation.object_id) in geometry_by_key
            inverse_name = INVERSE_RELATIONS.get(normalized, "")
            equivalent_inverse_direction = (
                relation.object_id,
                inverse_name,
                relation.subject_id,
            ) in geometry_by_key
            opposite_same_direction = (
                relation.subject_id,
                inverse_name,
                relation.object_id,
            ) in geometry_by_key
            if exact or equivalent_inverse_direction:
                return True, "geometry_relation_reconfirmed"
            if opposite_same_direction:
                return False, "conflicts_with_geometry_direction"
            return False, "geometry_relation_requires_deterministic_rule"

        geometry = pair.geometry
        if normalized in ATTACHMENT_RELATIONS:
            if not self.config.require_geometry_for_attachment:
                return True, "attachment_geometry_not_required"
            if geometry is None:
                return False, "attachment_missing_geometry"
            if geometry.surface_distance_m is None or geometry.surface_distance_m > self._attachment_limit(normalized):
                return False, "attachment_without_contact_or_near_evidence"

        if normalized in SUPPORT_RELATIONS and self.config.require_geometry_for_support:
            if not _has_directional_support_evidence(geometry_evidence_by_key, relation) and not _has_soft_support_evidence(
                relation,
                geometry,
                self.config,
            ):
                return False, "support_without_vertical_and_projection_evidence"

        if normalized in PART_RELATIONS:
            if _known_parent_relation(relation, pair.first, pair.second):
                return True, "known_parent_child_evidence"
            if not self.config.allow_heuristic_part_of:
                return False, "part_relation_without_known_hierarchy"
            if not _heuristic_part_evidence(relation, pair.geometry, self.config):
                return False, "part_relation_without_size_containment_contact_evidence"

        return True, "accepted"

    def _attachment_limit(self, relation: str) -> float:
        if relation == "connected_to":
            return self.config.connected_max_surface_distance_m
        return self.config.attachment_max_surface_distance_m

    @staticmethod
    def _merge(relations: list[RelationEvidence | FinalRelation]) -> list[FinalRelation]:
        merged: dict[tuple[str, str, str], FinalRelation] = {}
        for relation in relations:
            if isinstance(relation, FinalRelation):
                sources = relation.sources or ["unknown"]
                evidence = relation.evidence
                reasons = relation.reasons
            else:
                sources = [relation.source]
                evidence = {relation.source: relation.evidence} if relation.evidence else {}
                reasons = [relation.reason] if relation.reason else []
            key = (relation.subject_id, normalize_relation(relation.relation), relation.object_id)
            existing = merged.get(key)
            if existing is None:
                merged[key] = FinalRelation(
                    subject_id=key[0],
                    relation=key[1],
                    object_id=key[2],
                    relation_type=relation.relation_type,
                    confidence=float(relation.confidence),
                    sources=list(dict.fromkeys(sources)),
                    evidence=evidence,
                    reasons=list(dict.fromkeys(reasons)),
                )
                continue
            existing.confidence = _fuse_confidence(existing.confidence, float(relation.confidence))
            for source in sources:
                if source not in existing.sources:
                    existing.sources.append(source)
            if evidence:
                existing.evidence = _merge_evidence(existing.evidence, evidence)
            for reason in reasons:
                if reason and reason not in existing.reasons:
                    existing.reasons.append(reason)
            if relation.relation_type == "functional":
                existing.relation_type = "functional"
        return list(merged.values())

    def _expand_inverse_and_symmetric(self, relations: list[FinalRelation]) -> list[FinalRelation]:
        expanded = list(relations)
        for relation in relations:
            inverse = INVERSE_RELATIONS.get(relation.relation)
            if inverse:
                expanded.append(
                    _derived_relation(
                        relation,
                        subject_id=relation.object_id,
                        relation=inverse,
                        object_id=relation.subject_id,
                        reason="inverse_relation",
                    )
                )
            if relation.relation in SYMMETRIC_RELATIONS:
                expanded.append(
                    _derived_relation(
                        relation,
                        subject_id=relation.object_id,
                        relation=relation.relation,
                        object_id=relation.subject_id,
                        reason="symmetric_relation",
                    )
                )
        return self._merge(expanded)

    @staticmethod
    def _resolve_conflicts(
        relations: list[FinalRelation], diagnostics: list[dict[str, Any]]
    ) -> list[FinalRelation]:
        conflict_groups = [
            {"left_of", "right_of"},
            {"in_front_of", "behind"},
            {"above", "below"},
            {"inside", "contains"},
        ]
        kept: list[FinalRelation] = []
        for relation in relations:
            conflict = next((group for group in conflict_groups if relation.relation in group), None)
            if conflict is None:
                kept.append(relation)
                continue
            conflicts = [
                item
                for item in kept
                if item.subject_id == relation.subject_id
                and item.object_id == relation.object_id
                and item.relation in conflict
            ]
            if not conflicts:
                kept.append(relation)
                continue
            winner = max([*conflicts, relation], key=_relation_priority)
            if winner is relation:
                for item in conflicts:
                    kept.remove(item)
                    diagnostics.append({"status": "dropped_conflict", "relation": item.to_dict(), "reason": "geometry_or_confidence_precedence"})
                kept.append(relation)
            else:
                diagnostics.append({"status": "dropped_conflict", "relation": relation.to_dict(), "reason": "geometry_or_confidence_precedence"})
        return kept


def _known_parent_relation(
    relation: RelationEvidence, first: UnifiedInstance, second: UnifiedInstance
) -> bool:
    instances = {first.instance_id: first, second.instance_id: second}
    child = instances.get(relation.subject_id)
    parent = instances.get(relation.object_id)
    if child is None or parent is None:
        return False
    if relation.relation == "part_of":
        return child.parent_id == parent.instance_id or child.instance_id in parent.part_ids
    if relation.relation == "has_part":
        return parent.parent_id == child.instance_id or parent.instance_id in child.part_ids
    return False


def _heuristic_part_evidence(
    relation: RelationEvidence, geometry: PairGeometry | None, config: ConsistencyConfig
) -> bool:
    if geometry is None:
        return False
    subject_is_first = relation.subject_id == geometry.subject_id
    subject_volume_ratio = geometry.volume_ratio if subject_is_first else 1.0 / max(geometry.volume_ratio, 1e-12)
    subject_inside_object = (
        geometry.subject_inside_object_ratio
        if subject_is_first
        else geometry.object_inside_subject_ratio
    )
    object_inside_subject = (
        geometry.object_inside_subject_ratio
        if subject_is_first
        else geometry.subject_inside_object_ratio
    )
    child_ratio = (
        subject_volume_ratio
        if relation.relation == "part_of"
        else 1.0 / max(subject_volume_ratio, 1e-12)
    )
    containment = subject_inside_object if relation.relation == "part_of" else object_inside_subject
    contact = geometry.surface_distance_m is not None and geometry.surface_distance_m <= config.attachment_max_surface_distance_m
    return (
        containment >= config.heuristic_part_min_containment
        and child_ratio <= config.heuristic_part_max_volume_ratio
        and contact
    )


def _has_geometry_relation(
    geometry_by_key: dict[tuple[str, str, str], RelationEvidence],
    relation: RelationEvidence,
    candidates: set[str],
) -> bool:
    return any(
        (relation.subject_id, candidate, relation.object_id) in geometry_by_key
        or (relation.object_id, candidate, relation.subject_id) in geometry_by_key
        for candidate in candidates
    )


def _has_directional_support_evidence(
    geometry_evidence_by_key: dict[tuple[str, str, str], RelationEvidence],
    relation: RelationEvidence,
) -> bool:
    """Check support evidence without confusing an inverse direction.

    A geometry rule for ``object supported_by subject`` is evidence for the
    LLM claim ``subject support object``.  It is not evidence for
    ``subject supported_by object`` on the same directed pair.
    """

    relation_name = normalize_relation(relation.relation)
    inverse_name = INVERSE_RELATIONS.get(relation_name)
    exact = (relation.subject_id, relation_name, relation.object_id)
    inverse_direction = (
        (relation.object_id, inverse_name, relation.subject_id)
        if inverse_name
        else None
    )
    return exact in geometry_evidence_by_key or (
        inverse_direction is not None and inverse_direction in geometry_evidence_by_key
    )


def _has_soft_support_evidence(
    relation: RelationEvidence,
    geometry: PairGeometry | None,
    config: ConsistencyConfig,
) -> bool:
    """Check direction-aware contact evidence without requiring exact gap.

    Packed scene AABBs may include non-supporting geometry (for example the
    full body of a cabinet), which makes the strict bottom-to-top gap
    negative even when the labeled points are adjacent.  The soft gate still
    requires all four observable cues: the supported instance is not below
    its support, surfaces are close, the XY footprints overlap, and the
    vertical penetration is bounded by a config threshold.
    """

    evidence = _support_evidence_values(relation, geometry)
    if evidence is None:
        return False
    return (
        evidence["surface_distance_m"] is not None
        and evidence["surface_distance_m"] <= config.support_evidence_max_surface_distance_m
        and evidence["xy_projection_overlap"] >= config.support_evidence_min_xy_overlap
        and evidence["center_delta_up_m"] >= config.support_evidence_min_center_delta_m
        and evidence["vertical_gap_m"] is not None
        and -config.support_evidence_max_penetration_m
        <= evidence["vertical_gap_m"]
        <= config.support_evidence_max_gap_m
    )


def _support_evidence_values(
    relation: RelationEvidence,
    geometry: PairGeometry | None,
) -> dict[str, Any] | None:
    if geometry is None:
        return None
    supported_id = relation.subject_id if relation.relation == "supported_by" else relation.object_id
    supporting_id = relation.object_id if relation.relation == "supported_by" else relation.subject_id
    if supported_id == geometry.subject_id and supporting_id == geometry.object_id:
        gap = geometry.subject_bottom_object_top_gap_m
        center_delta = _z_component(geometry.delta_center_m)
    elif supported_id == geometry.object_id and supporting_id == geometry.subject_id:
        gap = geometry.object_bottom_subject_top_gap_m
        center_delta = -_z_component(geometry.delta_center_m)
    else:
        return None
    return {
        "supported_subject_id": supported_id,
        "supporting_object_id": supporting_id,
        "vertical_gap_m": gap,
        "center_delta_up_m": center_delta,
        "surface_distance_m": geometry.surface_distance_m,
        "xy_projection_overlap": geometry.xy_projection_overlap,
    }


def _with_support_evidence(
    relation: RelationEvidence,
    geometry: PairGeometry | None,
    config: ConsistencyConfig,
) -> RelationEvidence:
    evidence = dict(relation.evidence)
    values = _support_evidence_values(relation, geometry)
    evidence["support_geometry"] = {
        "available": values is not None,
        "values": values or {},
        "thresholds": {
            "max_surface_distance_m": config.support_evidence_max_surface_distance_m,
            "min_xy_projection_overlap": config.support_evidence_min_xy_overlap,
            "min_center_delta_up_m": config.support_evidence_min_center_delta_m,
            "max_penetration_m": config.support_evidence_max_penetration_m,
            "max_gap_m": config.support_evidence_max_gap_m,
        },
    }
    return RelationEvidence(
        subject_id=relation.subject_id,
        relation=relation.relation,
        object_id=relation.object_id,
        relation_type=relation.relation_type,
        confidence=relation.confidence,
        source=relation.source,
        evidence=evidence,
        reason=relation.reason,
    )


def _z_component(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value[2])
    except (IndexError, TypeError, ValueError):
        return float("nan")


def _derived_relation(
    original: FinalRelation,
    *,
    subject_id: str,
    relation: str,
    object_id: str,
    reason: str,
) -> FinalRelation:
    return FinalRelation(
        subject_id=subject_id,
        relation=relation,
        object_id=object_id,
        relation_type=relation_type_for(relation, relation_type=original.relation_type),
        confidence=original.confidence,
        sources=[*original.sources, "consistency"],
        evidence={"derived_from": original.to_dict()},
        reasons=[reason],
    )


def relation_type_for(relation: str, relation_type: str = "") -> str:
    if relation_type == "functional" or relation.startswith("used_to_") or relation in {
        "supports_function_of",
        "functionally_associated_with",
    }:
        return "functional"
    return "structural" if relation in PART_RELATIONS | ATTACHMENT_RELATIONS or relation in GEOMETRIC_RELATIONS else relation_type or "structural"


def _relation_priority(relation: FinalRelation) -> tuple[int, float, int]:
    geometry_priority = 1 if "geometry_rule" in relation.sources else 0
    return geometry_priority, relation.confidence, -len(relation.sources)


def _fuse_confidence(first: float, second: float) -> float:
    return float(1.0 - (1.0 - first) * (1.0 - second))


def _merge_evidence(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    merged = dict(first)
    for key, value in second.items():
        if key not in merged:
            merged[key] = value
        elif merged[key] != value:
            merged.setdefault("additional", []).append({key: value})
    return merged


def _drop(relation: RelationEvidence, reason: str) -> dict[str, Any]:
    return {"status": "dropped", "reason": reason, "relation": relation.to_dict()}
