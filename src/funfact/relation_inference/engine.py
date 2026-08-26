"""End-to-end orchestration for training-free 3D relation inference."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from .adapters import load_instances
from .candidate_pairing import build_candidate_pairs
from .config import RelationInferenceConfig
from .consistency_checker import ConsistencyChecker
from .exporter import build_scene_graph_document, write_exports
from .geometry_description import build_geometry_description, build_scene_context
from .geometry_rules import infer_geometry_relations
from .graph_context import GraphContextRunner
from .relation_llm import RelationLLMRunner
from .visual_evidence import build_pair_visual_evidence

logger = logging.getLogger(__name__)


class RelationInferenceEngine:
    """Build a relation graph from one serialized FunFact object map."""

    def __init__(self, config: RelationInferenceConfig):
        self.config = config

    def run(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        *,
        scene_id: str | None = None,
        dry_run: bool | None = None,
        visual_root: str | Path | None = None,
    ) -> dict[str, Any]:
        resolved_scene_id = scene_id or _infer_scene_id(input_path)
        run_config = self.config
        if dry_run is True:
            run_config = replace(
                run_config,
                graph_context=replace(run_config.graph_context, enabled=False),
                llm=replace(run_config.llm, dry_run=True, backend="dry_run"),
            )
        instances = load_instances(
            input_path,
            context_aggregation=run_config.context_aggregation,
            up_world_axis="xyz".index(run_config.coordinate_system.up_axis[-1].lower()),
        )

        pairs, filtered_pairs = build_candidate_pairs(
            instances,
            run_config.coordinate_system,
            run_config.candidate_pairs,
        )
        visual_images: dict[tuple[str, str], str] = {}
        visual_summaries: dict[tuple[str, str], dict[str, Any]] = {
            pair.key: {"available": False, "reason": "not_requested"} for pair in pairs
        }
        if run_config.llm.image_evidence_enabled and not run_config.llm.dry_run:
            visual_images, visual_summaries = build_pair_visual_evidence(
                instances,
                pairs,
                visual_root if visual_root is not None else input_path,
                top_k=run_config.llm.visual_top_k,
                max_side=run_config.llm.visual_max_side,
            )
        geometry_relations = []
        payloads: dict[tuple[str, str], dict[str, Any]] = {}
        for pair in pairs:
            pair_relations = infer_geometry_relations(pair, run_config.geometry_rules)
            geometry_relations.extend(pair_relations)
            relation_names = [
                relation.relation
                for relation in pair_relations
                if {relation.subject_id, relation.object_id} == {pair.first.instance_id, pair.second.instance_id}
            ]
            payloads[pair.key] = build_geometry_description(
                pair,
                relation_names,
                coordinate_system=run_config.coordinate_system.to_dict(),
                scene_context=build_scene_context(
                    instances,
                    pair,
                    max_nodes=run_config.llm.scene_context_max_nodes,
                    semantic_top_k=run_config.llm.semantic_top_k,
                ),
                visual_evidence=visual_summaries.get(pair.key),
            )

        graph_relations, graph_debug = GraphContextRunner(
            run_config.graph_context,
            output_dir=output_dir,
        ).infer(
            instances,
            pairs,
            run_config.coordinate_system,
        )
        _attach_graph_priors(
            payloads,
            graph_relations,
            graph_debug,
            enabled=run_config.graph_context.include_in_llm_prompt,
        )
        llm_pairs, llm_skipped_pairs = _select_llm_pairs(pairs, graph_debug, run_config.llm)
        llm_runner = RelationLLMRunner(run_config.llm, output_dir=output_dir)
        llm_relations, llm_debug = llm_runner.infer_pairs(
            llm_pairs,
            payloads,
            images=visual_images,
        )
        llm_debug.extend(llm_skipped_pairs)
        final_relations, consistency_debug = ConsistencyChecker(run_config.consistency).reconcile(
            geometry_relations,
            [*graph_relations, *llm_relations],
            pairs,
        )
        scene_graph = build_scene_graph_document(
            resolved_scene_id,
            instances,
            final_relations,
            run_config.coordinate_system,
            include_clip_feature=run_config.output.include_clip_feature,
        )
        debug_report = {
            "scene_id": resolved_scene_id,
            "coordinate_system": run_config.coordinate_system.to_dict(),
            "input": str(input_path),
            "dry_run": run_config.llm.dry_run,
            "summary": {
                "num_instances": len(instances),
                "num_candidate_pairs": len(pairs),
                "num_filtered_pairs": len(filtered_pairs),
                "num_geometry_relations": len(geometry_relations),
                "num_graph_context_relations": len(graph_relations),
                "num_llm_candidate_pairs": len(llm_pairs),
                "num_llm_gated_pairs": len(llm_skipped_pairs),
                "num_llm_relations": len(llm_relations),
                "num_final_relations": len(final_relations),
                "visual_images_available": len(visual_images),
            },
            "candidate_pairs": [pair.to_dict() for pair in pairs],
            "filtered_pairs": filtered_pairs,
            "geometry_relations": [relation.to_dict() for relation in geometry_relations],
            "graph_context": graph_debug,
            "graph_context_relations": [relation.to_dict() for relation in graph_relations],
            "visual_evidence": visual_summaries,
            "llm": llm_debug,
            "consistency": consistency_debug,
        }
        paths = write_exports(
            output_dir,
            scene_graph,
            triplets_filename=run_config.output.triplets_filename,
            scene_graph_filename=run_config.output.scene_graph_filename,
            debug_filename=run_config.output.debug_filename,
            debug_report=debug_report,
            include_debug_report=run_config.output.include_debug_report,
        )
        result = {
            "scene_graph": scene_graph,
            "debug": debug_report,
            "paths": {key: str(value) for key, value in paths.items()},
        }
        logger.info(
            "Relation inference completed: %d instances, %d candidates, %d final relations",
            len(instances),
            len(pairs),
            len(final_relations),
        )
        return result


def _infer_scene_id(input_path: str | Path) -> str:
    path = Path(input_path)
    run_dir = path if path.is_dir() else path.parent
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists() and run_dir.name == "object_scene_graph":
        metadata_path = run_dir.parent / "metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("scene"):
                return str(metadata["scene"])
        except (OSError, json.JSONDecodeError):
            pass
    return path.name.removesuffix(".pkl.gz").removesuffix(".pkl").removesuffix(".json")


def _attach_graph_priors(
    payloads: dict[tuple[str, str], dict[str, Any]],
    relations: list[Any],
    graph_debug: dict[str, Any],
    *,
    enabled: bool = True,
) -> None:
    """Expose auditable GNN candidates to Qwen without making them facts."""

    if not enabled:
        return

    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for relation in relations:
        key = tuple(sorted((relation.subject_id, relation.object_id)))
        by_pair.setdefault(key, []).append(
            {
                "subject_id": relation.subject_id,
                "relation": relation.relation,
                "object_id": relation.object_id,
                "confidence": float(relation.confidence),
                "source": relation.source,
                "evidence": relation.evidence,
                "status": "non_authoritative_prior",
            }
        )
    ranked_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for edge in graph_debug.get("edges", []):
        key = tuple(sorted((str(edge.get("subject_id")), str(edge.get("object_id")))))
        ranked_by_pair.setdefault(key, []).append(
            {
                "subject_id": str(edge.get("subject_id")),
                "object_id": str(edge.get("object_id")),
                "ranked_candidates": edge.get("candidates", []),
                "edge_status": edge.get("status"),
                "top1_margin": edge.get("top1_margin"),
            }
        )
    for key, payload in payloads.items():
        payload["graph_context_prior"] = {
            "authoritative": False,
            "ranked_candidates": ranked_by_pair.get(key, []),
            "accepted_scene_graph_priors": by_pair.get(key, []),
        }


def _select_llm_pairs(
    pairs: list[Any],
    graph_debug: dict[str, Any],
    config: Any,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Select expensive VLM requests using prediction-only structural evidence."""

    if config.pair_selection_mode == "all":
        return pairs, []
    uncertain_graph_pairs: set[tuple[str, str]] = set()
    margin_threshold = float(config.pair_selection_graph_uncertainty_max_margin)
    for edge in graph_debug.get("edges", []):
        if not isinstance(edge, dict) or not edge.get("accepted"):
            continue
        try:
            margin = float(edge.get("top1_margin", float("inf")))
        except (TypeError, ValueError):
            continue
        if margin <= margin_threshold:
            uncertain_graph_pairs.add(
                tuple(sorted((str(edge.get("subject_id")), str(edge.get("object_id")))))
            )

    alias_groups = [
        {_normalize_selector_label(label) for label in group}
        for group in config.pair_selection_label_alias_groups
    ]
    structural_label_pairs = {
        frozenset((_normalize_selector_label(first), _normalize_selector_label(second)))
        for first, second in config.pair_selection_structural_label_pairs
    }
    same_label_exclusions = {
        _normalize_selector_label(label) for label in config.pair_selection_same_label_exclusions
    }
    selected_with_priority: list[tuple[tuple[Any, ...], Any]] = []
    skipped: list[dict[str, Any]] = []
    for pair in pairs:
        reasons: list[str] = []
        geometry = pair.geometry
        if (
            config.pair_selection_include_surface_proximity
            and
            geometry is not None
            and geometry.available
            and geometry.surface_distance_m
            <= float(config.pair_selection_max_surface_distance_m)
        ):
            reasons.append("surface_proximity")
        if config.pair_selection_include_potential_support and "potential_support" in pair.reasons:
            reasons.append("potential_support")
        if config.pair_selection_include_known_hierarchy and "known_hierarchy" in pair.reasons:
            reasons.append("known_hierarchy")
        first_labels = {_normalize_selector_label(pair.first.label)}
        second_labels = {_normalize_selector_label(pair.second.label)}
        # Exact same-label review uses the fused primary prediction only.
        # Per-view ``all_names`` often contains generic alternatives shared
        # by unrelated instances and would otherwise flood the request gate.
        primary_first_label = _normalize_selector_label(pair.first.label)
        primary_second_label = _normalize_selector_label(pair.second.label)
        same_label = (
            primary_first_label == primary_second_label
            and primary_first_label not in same_label_exclusions
        )
        semantic_alias = any(
            bool(first_labels & group) and bool(second_labels & group)
            for group in alias_groups
        )
        structural_label_pair = any(
            frozenset((first_label, second_label)) in structural_label_pairs
            for first_label in first_labels
            for second_label in second_labels
        )
        if config.pair_selection_include_same_label and same_label:
            reasons.append("same_label")
        if semantic_alias:
            reasons.append("semantic_label_alias")
        if structural_label_pair:
            reasons.append("structural_label_pair")
        if config.pair_selection_include_graph_uncertainty and pair.key in uncertain_graph_pairs:
            reasons.append("uncertain_graph_structural_prior")
        if reasons:
            surface_distance = (
                float(geometry.surface_distance_m)
                if geometry is not None and geometry.surface_distance_m is not None
                else float("inf")
            )
            priority = (
                0 if "known_hierarchy" in reasons else 1,
                0 if "potential_support" in reasons else 1,
                0 if "semantic_label_alias" in reasons or "same_label" in reasons else 1,
                0 if "structural_label_pair" in reasons else 1,
                0 if "surface_proximity" in reasons else 1,
                0 if "uncertain_graph_structural_prior" in reasons else 1,
                surface_distance,
                pair.key,
            )
            selected_with_priority.append((priority, pair))
        else:
            skipped.append(
                {
                    "pair": pair.to_dict(),
                    "status": "skipped_pair_selection_gate",
                    "selection_mode": config.pair_selection_mode,
                }
            )
    if config.pair_selection_sort_by_priority:
        selected_with_priority.sort(key=lambda item: item[0])
    return [pair for _, pair in selected_with_priority], skipped


def _normalize_selector_label(value: Any) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").replace("-", " ").split())
