"""Adapters from FunFact serialized objects to the relation-inference schema."""

from __future__ import annotations

import gzip
import logging
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import ContextAggregationConfig
from .types import UnifiedInstance

logger = logging.getLogger(__name__)


def load_instances(
    input_path: str | Path,
    *,
    context_aggregation: ContextAggregationConfig | None = None,
    up_world_axis: int | None = None,
) -> list[UnifiedInstance]:
    """Load a final object-map file or a run directory and normalize its instances."""
    path = Path(input_path)
    if path.is_dir():
        path = path / "object_scene_graph" / "frame_final_objects.pkl.gz"
    if not path.exists():
        raise FileNotFoundError(f"Relation-inference input does not exist: {path}")

    if path.name.endswith(".pkl.gz"):
        with gzip.open(path, "rb") as handle:
            payload = pickle.load(handle)
    elif path.suffix == ".pkl":
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    elif path.suffix == ".json":
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported relation-inference input format: {path}")

    if isinstance(payload, Mapping):
        payload = payload.get("objects", payload.get("instances", payload))
    if not isinstance(payload, Iterable) or isinstance(payload, (str, bytes, Mapping)):
        raise TypeError(f"Expected a list of serialized instances, got {type(payload)!r}")
    return adapt_instances(
        list(payload),
        context_aggregation=context_aggregation,
        up_world_axis=up_world_axis,
    )


def adapt_instances(
    raw_instances: list[Mapping[str, Any]],
    *,
    context_aggregation: ContextAggregationConfig | None = None,
    up_world_axis: int | None = None,
) -> list[UnifiedInstance]:
    """Convert heterogeneous object records without changing upstream modules."""
    normalized: list[UnifiedInstance] = []
    used_ids: dict[str, int] = {}
    raw_id_to_normalized: dict[str, str] = {}

    for index, raw in enumerate(raw_instances):
        if not isinstance(raw, Mapping):
            logger.warning("Skipping non-mapping instance at index %d", index)
            continue
        base_id = _instance_id(raw, index)
        count = used_ids.get(base_id, 0)
        used_ids[base_id] = count + 1
        instance_id = base_id if count == 0 else f"{base_id}#{count + 1}"
        if count:
            logger.warning("Duplicate instance ID %r; normalized to %r", base_id, instance_id)
        raw_id_to_normalized.setdefault(base_id, instance_id)

        points = _points_from_record(raw)
        bbox_min, bbox_max = _bounds_from_record(raw, points)
        center = _vector(raw.get("center"))
        size = _vector(raw.get("size"))
        if bbox_min is not None and bbox_max is not None:
            center = (bbox_min + bbox_max) / 2.0
            size = bbox_max - bbox_min

        labels = _strings(raw.get("functional_labels"))
        labels.extend(_strings(raw.get("functional_parts")))
        description = str(raw.get("description", "") or "")
        feature = raw.get("clip_feature", raw.get("clip_embedding"))
        feature_type = "clip" if feature is not None else None
        if feature is None and raw.get("descriptor") is not None:
            # DINO is deliberately not exposed as a CLIP feature.
            feature_type = "dinov2_descriptor"
        semantic_feature = feature if feature is not None else raw.get("descriptor")

        normalized.append(
            UnifiedInstance(
                instance_id=instance_id,
                label=str(raw.get("label", raw.get("name", "unknown")) or "unknown"),
                functional_labels=labels,
                parent_id=_optional_id(raw.get("parent_id", raw.get("parent"))),
                part_ids=[str(value) for value in _iter_values(raw.get("part_ids"))],
                center=center,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                size=size,
                num_points_or_gaussians=int(
                    raw.get("num_points_or_gaussians", raw.get("num_points", len(points))) or 0
                ),
                clip_feature=feature,
                confidence=float(raw.get("confidence", raw.get("score", 0.0)) or 0.0),
                is_object=_as_bool(raw.get("is_object", True)),
                description=description,
                all_names=_strings(raw.get("all_names")),
                all_descriptions=_strings(raw.get("all_descriptions")),
                group_id_major=raw.get("group_id_major"),
                group_id_minor=raw.get("group_id_minor"),
                feature_type=feature_type,
                metadata={
                    "raw_index": index,
                    "raw_id": _safe_scalar(raw.get("id")),
                    "has_dino_descriptor": raw.get("descriptor") is not None,
                    "semantic_feature_summary": _feature_summary(semantic_feature),
                    "semantic_feature_vector": _feature_vector(semantic_feature),
                    # Preserve optional links to the semantic frame store.
                    # Most historical FunFact object maps do not contain
                    # these fields, so the adapter remains backward compatible.
                    "visual_instance_id": _first_visual_id(raw),
                    "visual_instance_ids": _visual_ids_from_record(raw),
                    "visual_views": _visual_views_from_record(raw),
                },
            )
        )

    _resolve_hierarchy(normalized, raw_id_to_normalized)
    if context_aggregation is not None and context_aggregation.enabled:
        normalized = _append_context_union_nodes(
            normalized,
            context_aggregation,
            up_world_axis=up_world_axis,
        )
    return normalized


def _append_context_union_nodes(
    instances: list[UnifiedInstance],
    config: ContextAggregationConfig,
    *,
    up_world_axis: int | None = None,
) -> list[UnifiedInstance]:
    """Add union nodes for repeated predicted architectural context proposals.

    The upstream FunFact map can contain several partial floor/ceiling
    proposals from different views.  Treating each partial proposal as a
    separate support surface makes a nearby object appear far away.  This
    adapter-level repair creates one conservative union AABB per configured
    semantic family while retaining every original instance.  It never reads
    dataset nodes or relation annotations.
    """

    target_labels = {" ".join(str(value).lower().replace("_", " ").split()) for value in config.labels}
    description = " ".join(str(config.supplemental_description).split()).lower()
    grouped: dict[str, list[UnifiedInstance]] = {}
    for instance in instances:
        label = " ".join(instance.label.lower().replace("_", " ").split())
        if label not in target_labels:
            continue
        if " ".join(instance.description.split()).lower() != description:
            continue
        if not instance.has_geometry:
            continue
        grouped.setdefault(label, []).append(instance)

    additions: list[UnifiedInstance] = []
    used_ids = {instance.instance_id for instance in instances}
    for label, sources in sorted(grouped.items()):
        if len(sources) < config.min_source_instances:
            continue
        # A single mislabelled floor proposal at a different elevation can
        # make the union box several decimetres thick and suppress an otherwise
        # valid support relation. Keep the dominant plane cluster on the
        # configured gravity axis, but retain every original proposal in the
        # output graph for traceability.
        selected_sources = list(sources)
        excluded_sources: list[UnifiedInstance] = []
        if up_world_axis in {0, 1, 2} and label in {"floor", "ceiling"}:
            centers = np.asarray([source.center[up_world_axis] for source in sources], dtype=np.float64)
            median_center = float(np.median(centers))
            inliers = [
                source
                for source in sources
                if abs(float(source.center[up_world_axis]) - median_center)
                <= config.max_plane_center_deviation_m
            ]
            if len(inliers) >= config.min_source_instances:
                selected_sources = inliers
                excluded_sources = [source for source in sources if source not in inliers]

        low = np.min(np.stack([source.bbox_min for source in selected_sources]), axis=0)
        high = np.max(np.stack([source.bbox_max for source in selected_sources]), axis=0)
        base_id = f"scene_context_{label.replace(' ', '_')}"
        aggregate_id = base_id
        suffix = 2
        while aggregate_id in used_ids:
            aggregate_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(aggregate_id)

        visual_ids: list[str] = []
        raw_indices: list[int] = []
        all_names: list[str] = []
        all_descriptions: list[str] = []
        functional_labels: list[str] = []
        for source in selected_sources:
            for value in source.metadata.get("visual_instance_ids", []):
                text = str(value).strip()
                if text and text not in visual_ids:
                    visual_ids.append(text)
            raw_index = source.metadata.get("raw_index")
            if isinstance(raw_index, (int, np.integer)):
                raw_indices.append(int(raw_index))
            for value in (*source.all_names, *source.all_descriptions):
                text = " ".join(str(value).split())
                if text and text not in all_names and value in source.all_names:
                    all_names.append(text)
                if text and value in source.all_descriptions and text not in all_descriptions:
                    all_descriptions.append(text)
            for value in source.functional_labels:
                if value not in functional_labels:
                    functional_labels.append(value)

        additions.append(
            UnifiedInstance(
                instance_id=aggregate_id,
                label=label,
                functional_labels=functional_labels,
                center=(low + high) / 2.0,
                bbox_min=low,
                bbox_max=high,
                num_points_or_gaussians=sum(source.num_points_or_gaussians for source in sources),
                confidence=max(source.confidence for source in sources),
                is_object=True,
                description=(
                    "aggregated supplemental scene-context category proposal; "
                    f"union of {len(selected_sources)} predicted {label} proposals"
                ),
                all_names=all_names,
                all_descriptions=all_descriptions,
                feature_type=None,
                metadata={
                    "is_derived_context_union": True,
                    "source_instance_ids": [source.instance_id for source in selected_sources],
                    "excluded_source_instance_ids": [source.instance_id for source in excluded_sources],
                    "raw_indices": raw_indices,
                    "raw_index": min(raw_indices) if raw_indices else None,
                    "visual_instance_ids": visual_ids,
                    "semantic_feature_summary": {
                        "available": False,
                        "derived_from": "union_of_predicted_context_proposals",
                    },
                },
            )
        )

    if additions:
        logger.info(
            "Added %d predicted context union node(s): %s",
            len(additions),
            ", ".join(instance.instance_id for instance in additions),
        )
    return [*instances, *additions]


def _resolve_hierarchy(instances: list[UnifiedInstance], raw_id_to_normalized: dict[str, str]) -> None:
    by_id = {instance.instance_id: instance for instance in instances}
    for instance in instances:
        if instance.parent_id is not None:
            instance.parent_id = raw_id_to_normalized.get(instance.parent_id, instance.parent_id)
            if instance.parent_id not in by_id:
                logger.warning("Instance %s references missing parent %s", instance.instance_id, instance.parent_id)
                instance.parent_id = None
        instance.part_ids = [
            raw_id_to_normalized.get(part_id, part_id)
            for part_id in instance.part_ids
            if raw_id_to_normalized.get(part_id, part_id) in by_id
        ]

    groups: dict[tuple[Any, Any], list[UnifiedInstance]] = {}
    for instance in instances:
        if instance.group_id_major is not None or instance.group_id_minor is not None:
            groups.setdefault((instance.group_id_major, instance.group_id_minor), []).append(instance)

    for group_key, members in groups.items():
        object_members = [member for member in members if member.is_object]
        part_members = [member for member in members if not member.is_object]
        if len(object_members) != 1 or not part_members:
            continue
        parent = object_members[0]
        for part in part_members:
            if part.parent_id is None:
                part.parent_id = parent.instance_id
            if part.instance_id not in parent.part_ids:
                parent.part_ids.append(part.instance_id)
        logger.debug("Resolved %d part(s) in group %s to parent %s", len(part_members), group_key, parent.instance_id)


def _instance_id(raw: Mapping[str, Any], index: int) -> str:
    candidate = raw.get("instance_id", raw.get("id"))
    if isinstance(candidate, (str, int, float)) and str(candidate).strip():
        return str(candidate)
    return f"object_{index:03d}"


def _points_from_record(raw: Mapping[str, Any]) -> np.ndarray:
    for key in ("pcd_np", "points", "gaussian_centers", "gaussians"):
        value = raw.get(key)
        if value is None:
            continue
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            # A Gaussian container may be a list of dictionaries or custom
            # objects.  It is not an XYZ array, so try the next conventional
            # field instead of aborting the complete scene conversion.
            continue
        if array.ndim == 2 and array.shape[1] == 3:
            valid = np.isfinite(array).all(axis=1)
            return array[valid]
    return np.empty((0, 3), dtype=np.float64)


def _bounds_from_record(raw: Mapping[str, Any], points: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    if len(points):
        return points.min(axis=0), points.max(axis=0)
    bbox_min = _vector(raw.get("bbox_min"))
    bbox_max = _vector(raw.get("bbox_max"))
    if bbox_min is not None and bbox_max is not None:
        return np.minimum(bbox_min, bbox_max), np.maximum(bbox_min, bbox_max)
    try:
        corners = np.asarray(raw.get("bbox_np", raw.get("bbox", [])), dtype=np.float64)
    except (TypeError, ValueError):
        return None, None
    if corners.ndim == 2 and corners.shape[1] == 3:
        valid = corners[np.isfinite(corners).all(axis=1)]
        if len(valid):
            return valid.min(axis=0), valid.max(axis=0)
    return None, None


def _vector(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.size != 3:
        return None
    array = array.reshape(3)
    return array if np.isfinite(array).all() else None


def _optional_id(value: Any) -> str | None:
    if value is None or isinstance(value, (list, tuple, set, dict)):
        return None
    text = str(value).strip()
    return text or None


def _iter_values(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, int, float)):
        return [value]
    return list(value)


def _strings(value: Any) -> list[str]:
    return [" ".join(str(item).split()) for item in _iter_values(value) if " ".join(str(item).split())]


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "object"}
    return bool(value)


def _safe_scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _visual_ids_from_record(raw: Mapping[str, Any]) -> list[str]:
    """Read optional persistent IDs used by semantic frame ``.npz`` files."""

    values: list[Any] = []
    for key in ("global_instance_id", "global_id", "visual_instance_id", "visual_instance_ids"):
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, (str, int, float)):
            values.append(value)
        else:
            try:
                values.extend(list(value))
            except TypeError:
                values.append(value)
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def _first_visual_id(raw: Mapping[str, Any]) -> str | None:
    values = _visual_ids_from_record(raw)
    return values[0] if values else None


def _visual_views_from_record(raw: Mapping[str, Any]) -> list[str]:
    """Preserve explicit image paths without loading image data in the adapter."""

    value = raw.get("visual_views", raw.get("views", raw.get("image_views")))
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    try:
        return [str(item) for item in value if str(item).strip()]
    except TypeError:
        return [str(value)]


def _feature_summary(value: Any) -> dict[str, Any]:
    """Return an LLM-readable summary without dumping a high-dimensional vector.

    DINO/CLIP vectors are useful to neural models but their raw floating-point
    coordinates are not interpretable by a language model. The relation prompt
    therefore carries the feature type and stable statistics, while textual
    labels/descriptions carry the semantic content.
    """
    if value is None:
        return {"available": False}
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return {"available": False, "parse_error": True}
    if array.size == 0:
        return {"available": False, "dimension": 0}
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"available": False, "dimension": int(array.size), "finite_ratio": 0.0}
    return {
        "available": True,
        "dimension": int(array.size),
        "finite_ratio": float(finite.size / array.size),
        "l2_norm": float(np.linalg.norm(finite)),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def _feature_vector(value: Any) -> np.ndarray | None:
    """Keep a finite vector for deterministic pairwise similarity only."""
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    return array if array.size and np.isfinite(array).all() else None
