"""Deterministic JSON and natural-language geometry descriptions."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .candidate_pairing import CandidatePair
from .types import _json_value


def build_geometry_description(
    pair: CandidatePair,
    geometry_relations: list[str] | None = None,
    coordinate_system: dict[str, str] | None = None,
    scene_context: list[dict[str, Any]] | None = None,
    visual_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the structured, human-readable payload sent to a language model.

    Position encodings are intentionally represented as decoded metric
    geometry. Raw sinusoidal arrays are neither necessary nor interpretable by
    the language model.
    """
    subject = pair.first
    object_instance = pair.second
    geometry = pair.geometry
    relation_names = list(geometry_relations or [])
    axes = dict(coordinate_system or {
        "right_axis": "semantic_right",
        "front_axis": "semantic_front",
        "up_axis": "semantic_up",
        "unit": "meter",
    })

    def instance_payload(instance: Any) -> dict[str, Any]:
        return {
            "id": instance.instance_id,
            "label": instance.label,
            "functional_labels": list(instance.functional_labels),
            "description": instance.description,
            "all_names": list(instance.all_names),
            "all_descriptions": list(instance.all_descriptions),
            "functional_role": {
                "is_object": bool(instance.is_object),
                "parent_id": instance.parent_id,
                "part_ids": list(instance.part_ids),
            },
            "reconstruction": {
                "confidence": float(instance.confidence),
                "num_points_or_gaussians": int(instance.num_points_or_gaussians),
            },
            "semantic_feature": {
                "type": instance.feature_type,
                **dict(instance.metadata.get("semantic_feature_summary", {})),
            },
        }

    geometry_dict = geometry.to_dict() if geometry is not None else {"available": False}
    feature_similarity = _feature_cosine_similarity(subject, object_instance)
    relation_direction = _relation_direction_card(subject, object_instance, geometry_dict)
    payload: dict[str, Any] = {
        "coordinate_system": axes,
        "candidate_pair": {
            "subject_id": subject.instance_id,
            "object_id": object_instance.instance_id,
            "allowed_instance_ids": [subject.instance_id, object_instance.instance_id],
        },
        "subject": instance_payload(subject),
        "object": instance_payload(object_instance),
        "geometry": geometry_dict,
        "position_encoding": {
            "representation": "decoded_relative_3d_geometry",
            "coordinate_system": axes,
            "subject_id": subject.instance_id,
            "object_id": object_instance.instance_id,
            "subject_center": geometry_dict.get("subject_center_m"),
            "object_center": geometry_dict.get("object_center_m"),
            "relative_position": geometry_dict.get("relative_position_m"),
            "normalized_relative_position": geometry_dict.get("normalized_relative_position"),
        },
        # This is deliberately redundant with candidate_pair: language
        # models frequently reverse a relation after reading a long scene
        # context.  The card makes the directed semantics explicit without
        # passing a learned/raw positional vector to the model.
        "relation_direction": relation_direction,
        # This is a semantic direction hint derived from dataset label roles,
        # not a predicted relation. Qwen must still verify the geometry and
        # may return an empty relation list.
        "structural_label_hint": _structural_label_hint(subject, object_instance),
        "semantic_feature_relation": {
            "comparison": "cosine_similarity",
            "subject_feature_type": subject.feature_type,
            "object_feature_type": object_instance.feature_type,
            "same_feature_type": (
                subject.feature_type is not None
                and subject.feature_type == object_instance.feature_type
            ),
            "cosine_similarity": feature_similarity,
            "raw_vector_in_prompt": False,
        },
        "known_hierarchy": {
            "subject_parent_id": subject.parent_id,
            "object_parent_id": object_instance.parent_id,
            "subject_is_known_part": subject.parent_id == object_instance.instance_id,
            "object_is_known_part": object_instance.parent_id == subject.instance_id,
            "candidate_reasons": list(pair.reasons),
        },
        "geometry_relations": relation_names,
        "scene_context": list(scene_context or []),
        "visual_evidence": dict(visual_evidence or {"available": False, "reason": "not_requested"}),
    }
    payload["natural_language_description"] = natural_language_description(payload)
    return payload


def _relation_direction_card(
    subject: Any,
    object_instance: Any,
    geometry: dict[str, Any],
) -> dict[str, Any]:
    """Create a deterministic direction/evidence card for the LLM.

    The two support entries are both included because the candidate pair is
    stored once as an undirected pair while the model may emit either
    directed edge.  They are evidence, not a predicted relation.
    """

    return {
        "read_every_proposal_as": (
            f"{subject.instance_id} ({subject.label}) RELATION "
            f"{object_instance.instance_id} ({object_instance.label})"
        ),
        "subject_id_must_be_first_argument": True,
        "do_not_swap_subject_and_object": True,
        "relation_definitions": {
            "supported_by": "the subject rests on or is physically carried by the object",
            "support": "the subject physically carries or supports the object",
            "part_of": (
                "the subject is a physical, integrated, built-in, or 3DSSG belonging-to component "
                "of the object"
            ),
            "has_part": "the subject contains the object as a physical component",
            "attached_to": (
                "the subject is directly fastened, hinged, hung, embedded, or structurally connected "
                "to the object; in 3DSSG this includes architectural wall/floor/ceiling/window/door "
                "connections"
            ),
            "mounted_on": "the subject is fixed/installed on the object",
            "connected_to": "the subject and object have a direct physical connection",
        },
        "support_direction_evidence": {
            "pair_order": {
                "supported_by_subject_id": subject.instance_id,
                "supporting_object_id": object_instance.instance_id,
                "subject_bottom_to_object_top_gap_m": geometry.get(
                    "subject_bottom_object_top_gap_m"
                ),
                "xy_projection_overlap": geometry.get("xy_projection_overlap"),
            },
            "reverse_order": {
                "supported_by_subject_id": object_instance.instance_id,
                "supporting_object_id": subject.instance_id,
                "subject_bottom_to_object_top_gap_m": geometry.get(
                    "object_bottom_subject_top_gap_m"
                ),
                "xy_projection_overlap": geometry.get("xy_projection_overlap"),
            },
        },
    }


def _structural_label_hint(subject: Any, object_instance: Any) -> dict[str, Any] | None:
    """Return a readable 3DSSG label-role hint for Qwen adjudication.

    The hint describes a possible semantic direction only. It never creates
    an edge and must be checked against the supplied geometry by Qwen.
    """

    subject_family = _label_family(subject.label)
    object_family = _label_family(object_instance.label)

    if {subject_family, object_family} == {"wall", "floor"}:
        if subject_family == "wall":
            return _hint(subject, object_instance, "attached_to", "architectural wall-to-floor connection")
        return _hint(object_instance, subject, "attached_to", "architectural wall-to-floor connection")

    if {subject_family, object_family} == {"wall", "ceiling"}:
        if subject_family == "ceiling":
            return _hint(subject, object_instance, "attached_to", "ceiling-to-wall connection")
        return _hint(object_instance, subject, "attached_to", "ceiling-to-wall connection")

    if "wall" in {subject_family, object_family} and {subject_family, object_family} & {
        "window",
        "curtain",
        "door",
    }:
        child = subject if subject_family in {"window", "curtain", "door"} else object_instance
        wall = object_instance if child is subject else subject
        return _hint(child, wall, "attached_to", "architectural opening or curtain-to-wall connection")

    if {subject_family, object_family} == {"cabinet", "wall"}:
        child = subject if subject_family == "cabinet" else object_instance
        wall = object_instance if child is subject else subject
        return _hint(child, wall, "part_of", "built-in or belonging cabinet-to-wall relation")

    if subject_family == "floor" and object_family not in {"floor", "wall", "ceiling"}:
        return _hint(object_instance, subject, "supported_by", "ordinary object standing or lying on a floor")
    if object_family == "floor" and subject_family not in {"floor", "wall", "ceiling"}:
        return _hint(subject, object_instance, "supported_by", "ordinary object standing or lying on a floor")
    return None


def _hint(subject: Any, object_instance: Any, relation: str, semantic_role: str) -> dict[str, Any]:
    return {
        "available": True,
        "is_prediction": False,
        "expected_subject_id": subject.instance_id,
        "expected_subject_label": subject.label,
        "expected_relation": relation,
        "expected_object_id": object_instance.instance_id,
        "expected_object_label": object_instance.label,
        "semantic_role": semantic_role,
        "verification_required": [
            "labels",
            "contact_or_near_geometry",
            "projection_or_support_evidence",
        ],
    }


def _label_family(label: Any) -> str:
    words = set(str(label).lower().replace("_", " ").replace("-", " ").split())
    for family, aliases in (
        ("floor", {"floor", "ground"}),
        ("wall", {"wall"}),
        ("ceiling", {"ceiling"}),
        ("window", {"window"}),
        ("curtain", {"curtain", "drape"}),
        ("door", {"door"}),
        ("cabinet", {"cabinet", "wardrobe"}),
    ):
        if words & aliases:
            return family
    return "other"


def natural_language_description(payload: dict[str, Any]) -> str:
    """Produce a stable template description; no model is called here."""
    subject = payload["subject"]
    object_instance = payload["object"]
    geometry = payload.get("geometry", {})
    if not geometry.get("available", False):
        return (
            f"{subject['id']} ({subject['label']}) and {object_instance['id']} ({object_instance['label']}) "
            "have no valid 3D geometry in the input."
        )
    delta = geometry.get("relative_position_m") or {}
    relations = ", ".join(payload.get("geometry_relations", [])) or "no deterministic relation passed the thresholds"
    return (
        f"{subject['id']} ({subject['label']}) is at right={delta.get('dx', 0.0):.3f} m, "
        f"front={delta.get('dy', 0.0):.3f} m, up={delta.get('dz', 0.0):.3f} m relative to "
        f"{object_instance['id']} ({object_instance['label']}). Read every relation as "
        f"{subject['id']} ({subject['label']}) RELATION {object_instance['id']} "
        f"({object_instance['label']}); never reverse these IDs. The center distance is "
        f"{geometry.get('center_distance_m', 0.0):.3f} m and the AABB surface distance is "
        f"{geometry.get('surface_distance_m', 0.0):.3f} m. The deterministic relations are: {relations}. "
        "For support, supported_by means subject rests on object; support is the inverse."
    )


def build_scene_context(
    instances: list[Any],
    pair: CandidatePair,
    *,
    max_nodes: int = 32,
    semantic_top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return a compact, deterministic neighbourhood description for Qwen.

    The context contains decoded metric positions and readable semantic
    candidates.  It deliberately excludes raw CLIP/DINO coordinates; their
    scalar summary and pairwise cosine similarity remain in the pair payload.
    """

    subject = pair.first
    object_instance = pair.second
    pair_ids = {subject.instance_id, object_instance.instance_id}

    def distance_to_pair(instance: Any) -> tuple[int, float, str]:
        if instance.instance_id in pair_ids:
            return (0, 0.0, instance.instance_id)
        if instance.center is None:
            return (1, float("inf"), instance.instance_id)
        centers = [candidate.center for candidate in (subject, object_instance) if candidate.center is not None]
        distance = min((float(np.linalg.norm(instance.center - center)) for center in centers), default=float("inf"))
        return (1, distance, instance.instance_id)

    ordered = sorted(instances, key=distance_to_pair)
    limit = max(2, int(max_nodes))
    result: list[dict[str, Any]] = []
    for instance in ordered[:limit]:
        result.append(
            {
                "id": instance.instance_id,
                "label": instance.label,
                "semantic_candidates": _semantic_candidates(instance, semantic_top_k),
                "functional_labels": list(instance.functional_labels),
                "is_object": bool(instance.is_object),
                "parent_id": instance.parent_id,
                "part_ids": list(instance.part_ids),
                "center_world_m": _json_vector(instance.center),
                "size_m": _json_vector(instance.size),
                "semantic_feature": {
                    "type": instance.feature_type,
                    **dict(instance.metadata.get("semantic_feature_summary", {})),
                },
            }
        )
    return result


def compact_json(payload: dict[str, Any]) -> str:
    return json.dumps(_json_value(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _semantic_candidates(instance: Any, top_k: int) -> list[str]:
    values = [
        instance.label,
        *list(instance.all_names),
        *list(instance.functional_labels),
    ]
    candidates: list[str] = []
    for value in values:
        text = " ".join(str(value).split())
        if text and text.lower() not in {item.lower() for item in candidates}:
            candidates.append(text)
    return candidates[: max(1, int(top_k))]


def _json_vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size != 3 or not np.isfinite(array).all():
        return None
    return [float(item) for item in array.tolist()]


def _feature_cosine_similarity(first: Any, second: Any) -> float | None:
    """Convert available DINO/CLIP vectors into one interpretable scalar."""
    first_vector = first.metadata.get("semantic_feature_vector")
    second_vector = second.metadata.get("semantic_feature_vector")
    if first_vector is None or second_vector is None:
        return None
    first_array = np.asarray(first_vector, dtype=np.float64).reshape(-1)
    second_array = np.asarray(second_vector, dtype=np.float64).reshape(-1)
    if first_array.shape != second_array.shape:
        return None
    first_norm = float(np.linalg.norm(first_array))
    second_norm = float(np.linalg.norm(second_array))
    if first_norm <= 1e-12 or second_norm <= 1e-12:
        return None
    return float(np.dot(first_array, second_array) / (first_norm * second_norm))
