"""Scene-graph JSON, triplet, and debugging exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .consistency_checker import FinalRelation
from .schema import validate_scene_graph
from .types import CoordinateSystem, UnifiedInstance, _json_value


def build_scene_graph_document(
    scene_id: str,
    instances: list[UnifiedInstance],
    relations: list[FinalRelation],
    coordinate_system: CoordinateSystem,
    *,
    include_clip_feature: bool = False,
) -> dict[str, Any]:
    return {
        "scene_id": str(scene_id),
        "coordinate_system": coordinate_system.to_dict(),
        "nodes": [
            instance.to_node_dict(include_clip_feature=include_clip_feature)
            for instance in sorted(instances, key=lambda item: item.instance_id)
        ],
        "edges": [relation.to_dict() for relation in relations],
    }


def build_triplet_document(scene_graph: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene_id": scene_graph["scene_id"],
        "triplets": [
            {
                "subject_id": edge["subject_id"],
                "subject_label": _node_label(scene_graph["nodes"], edge["subject_id"]),
                "relation": edge["relation"],
                "object_id": edge["object_id"],
                "object_label": _node_label(scene_graph["nodes"], edge["object_id"]),
                "confidence": edge["confidence"],
                "sources": edge["sources"],
            }
            for edge in scene_graph["edges"]
        ],
    }


def write_exports(
    output_dir: str | Path,
    scene_graph: dict[str, Any],
    *,
    triplets_filename: str,
    scene_graph_filename: str,
    debug_filename: str,
    debug_report: dict[str, Any] | None = None,
    include_debug_report: bool = True,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    validate_scene_graph(scene_graph)
    scene_graph_path = directory / scene_graph_filename
    triplets_path = directory / triplets_filename
    scene_graph_path.write_text(json.dumps(_json_value(scene_graph), ensure_ascii=False, indent=2), encoding="utf-8")
    triplets_path.write_text(
        json.dumps(_json_value(build_triplet_document(scene_graph)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths = {"scene_graph": scene_graph_path, "triplets": triplets_path}
    if include_debug_report and debug_report is not None:
        debug_path = directory / debug_filename
        debug_path.write_text(json.dumps(_json_value(debug_report), ensure_ascii=False, indent=2), encoding="utf-8")
        paths["debug"] = debug_path
    return paths


def _node_label(nodes: list[dict[str, Any]], instance_id: str) -> str:
    for node in nodes:
        if node.get("id") == instance_id:
            return str(node.get("label", "unknown"))
    return "unknown"
