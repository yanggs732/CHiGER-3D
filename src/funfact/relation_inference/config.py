"""Configuration objects for the training-free relation inference pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .types import CoordinateSystem


@dataclass(frozen=True)
class CandidatePairConfig:
    max_center_distance_m: float
    max_surface_distance_m: float
    max_neighbors_per_instance: int
    include_known_hierarchy: bool
    include_potential_support: bool
    potential_support_max_gap_m: float
    potential_support_min_xy_overlap: float


@dataclass(frozen=True)
class ContextAggregationConfig:
    """Configuration for derived scene-context union nodes.

    FunFact may emit several partial proposals for one architectural plane
    (most often floor or ceiling). The union node is derived only from those
    predicted records and is added alongside the original nodes, so the
    upstream object map and its instance identities remain untouched.
    """

    enabled: bool = False
    labels: tuple[str, ...] = ("floor", "ceiling")
    supplemental_description: str = "supplemental scene-context category proposal"
    min_source_instances: int = 2
    max_plane_center_deviation_m: float = 0.25


@dataclass(frozen=True)
class GeometryRuleConfig:
    axis_absolute_tolerance_m: float
    axis_normalized_tolerance: float
    near_surface_distance_m: float
    far_surface_distance_m: float
    contact_surface_distance_m: float
    overlap_iou_threshold: float
    inside_ratio_threshold: float
    support_max_vertical_gap_m: float
    support_max_penetration_m: float
    support_min_xy_overlap: float
    potential_part_min_containment: float
    potential_part_max_volume_ratio: float
    potential_part_require_contact: bool
    known_hierarchy_confidence: float
    max_relation_confidence: float = 1.0
    near_confidence_scale: float = 1.0
    # Packed 3DSSG nodes expose both an OBB center and a point/mass center.
    # Directional predicates can use the latter when it is available while
    # AABB/support/containment geometry continues to use the reconstruction
    # center and bounds. Generic adapters fall back automatically.
    direction_center_source: str = "instance_center"


@dataclass(frozen=True)
class LLMConfig:
    backend: str
    dry_run: bool
    model_name_or_path: str
    device: str
    torch_dtype: str
    min_pixels: int
    max_pixels: int
    max_new_tokens: int
    retries: int
    max_pairs: int
    cache_path: str
    api_model: str
    api_base_url: str | None
    api_key_env: str
    timeout_s: float
    allow_open_vocabulary_functional_relations: bool
    structural_relations: tuple[str, ...]
    functional_relations: tuple[str, ...]
    image_evidence_enabled: bool
    # The language model receives compact semantic/context summaries rather
    # than high-dimensional feature arrays.  These knobs control the amount
    # of context and deterministic multi-view evidence in each request.
    scene_context_max_nodes: int = 32
    semantic_top_k: int = 5
    visual_top_k: int = 2
    visual_max_side: int = 768
    structural_adjudication_enabled: bool = False
    structural_adjudication_max_pairs: int = 0
    semantic_same_as_enabled: bool = False
    semantic_same_as_min_cosine: float = 0.80
    semantic_same_as_max_pairs: int = 0
    # Optional deterministic request gate. ``structural_evidence`` calls the
    # expensive VLM only for pairs with contact/proximity, hierarchy, support,
    # same-label, or uncertain accepted graph evidence. Candidate generation
    # and final evaluation remain unchanged.
    pair_selection_mode: str = "all"
    pair_selection_max_surface_distance_m: float = 0.10
    pair_selection_include_surface_proximity: bool = True
    pair_selection_include_potential_support: bool = True
    pair_selection_include_known_hierarchy: bool = True
    pair_selection_include_same_label: bool = True
    pair_selection_same_label_exclusions: tuple[str, ...] = ()
    pair_selection_include_graph_uncertainty: bool = True
    pair_selection_graph_uncertainty_max_margin: float = 0.05
    # These vocabularies select pairs for Qwen review; they never create a
    # relation.  This keeps open-vocabulary aliases and plausible component
    # categories reviewable without sending every nearby pair to the VLM.
    pair_selection_label_alias_groups: tuple[tuple[str, ...], ...] = ()
    pair_selection_structural_label_pairs: tuple[tuple[str, str], ...] = ()
    pair_selection_sort_by_priority: bool = False


@dataclass(frozen=True)
class GraphContextConfig:
    """Optional graph-transformer inference and confidence gating.

    ``relags_pretrained`` uses the frozen official checkpoint; ``chiger`` uses
    a separately trained research checkpoint; ``chiger_relags_fusion`` uses
    validation-calibrated rank or standardized-score fusion of both frozen
    predictors.
    No backend replaces deterministic geometry, and all are disabled by
    dry-run.
    """

    enabled: bool = False
    backend: str = "relags_pretrained"
    checkpoint_path: str = ""
    relags_checkpoint_path: str = ""
    fusion_method: str = "rrf"
    fusion_chiger_weight: float = 0.46
    fusion_rrf_constant: float = 1.0
    device: str = "cuda"
    semantic_feature_dim: int = 768
    semantic_feature_source: str = "compatible_instance"
    minimum_feature_coverage: float = 1.0
    missing_feature_policy: str = "skip_scene"
    center_node_geometry: bool = True
    relationship_encoder_model: str = "jinaai/jina-embeddings-v3"
    relationship_embeddings_cache: str = "graph_context_relationship_embeddings.npz"
    relationship_encoder_local_files_only: bool = True
    relationship_vocabulary: tuple[str, ...] = ()
    relation_map: dict[str, str | None] = field(default_factory=dict)
    allowed_relations: tuple[str, ...] = ()
    # The frozen graph model can be used either as evidence visible to the
    # LLM or only as a late ranking signal.  Keeping this switch explicit
    # makes the latter mode reproducible and leaves the Qwen request payload
    # unchanged, which is important for controlled ablations and cache reuse.
    include_in_llm_prompt: bool = True
    top_k: int = 3
    max_relations_per_edge: int = 2
    min_similarity: float = 0.0
    min_top1_margin: float = 0.0
    confidence_temperature: float = 0.10
    none_blocks_edge: bool = True
    label_clip_model: str = "ViT-L-14-336"
    label_clip_pretrained: str = "openai"
    label_clip_checkpoint_path: str = ""
    label_prompt_templates: tuple[str, ...] = (
        "{}",
        "a photo of a {}",
        "an image of the {}",
    )
    fail_on_error: bool = False


@dataclass(frozen=True)
class ConsistencyConfig:
    attachment_max_surface_distance_m: float
    connected_max_surface_distance_m: float
    require_geometry_for_attachment: bool
    require_geometry_for_support: bool
    allow_heuristic_part_of: bool
    heuristic_part_min_containment: float
    heuristic_part_max_volume_ratio: float
    min_confidence: float
    # ``geometry_and_llm`` preserves the original behavior.  ``llm_only``
    # makes structural relations an LLM decision; geometry remains evidence
    # in the prompt but cannot create or veto those structural relations.
    structural_relation_source: str = "geometry_and_llm"
    # Soft support evidence is used when an OBB/point AABB penetrates the
    # supporting object, so long as center ordering, contact distance and
    # horizontal overlap remain plausible.  These are all configurable
    # tolerances rather than hidden relation rules.
    support_evidence_max_surface_distance_m: float = 0.05
    support_evidence_min_xy_overlap: float = 0.35
    support_evidence_min_center_delta_m: float = 0.0
    support_evidence_max_penetration_m: float = 0.65
    support_evidence_max_gap_m: float = 0.08


@dataclass(frozen=True)
class OutputConfig:
    scene_graph_filename: str
    triplets_filename: str
    debug_filename: str
    include_debug_report: bool
    include_clip_feature: bool


@dataclass(frozen=True)
class RelationInferenceConfig:
    coordinate_system: CoordinateSystem
    candidate_pairs: CandidatePairConfig
    context_aggregation: ContextAggregationConfig
    geometry_rules: GeometryRuleConfig
    graph_context: GraphContextConfig
    llm: LLMConfig
    consistency: ConsistencyConfig
    output: OutputConfig
    relation_type_by_name: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> RelationInferenceConfig:
        coordinate = CoordinateSystem(**raw.get("coordinate_system", {}))
        candidate_raw = raw["candidate_pairs"]
        aggregation_raw = raw.get("context_aggregation", {})
        geometry_raw = raw["geometry_rules"]
        graph_raw = raw.get("graph_context", {})
        llm_raw = raw["llm"]
        consistency_raw = raw["consistency"]
        output_raw = raw.get("output", {})
        llm = LLMConfig(
            backend=str(llm_raw.get("backend", "qwen")),
            dry_run=bool(llm_raw.get("dry_run", False)),
            model_name_or_path=str(llm_raw.get("model_name_or_path", "")),
            device=str(llm_raw.get("device", "cuda")),
            torch_dtype=str(llm_raw.get("torch_dtype", "bfloat16")),
            min_pixels=int(llm_raw.get("min_pixels", 200704)),
            max_pixels=int(llm_raw.get("max_pixels", 1003520)),
            max_new_tokens=int(llm_raw.get("max_new_tokens", 1024)),
            retries=int(llm_raw.get("retries", 1)),
            max_pairs=int(llm_raw.get("max_pairs", 256)),
            cache_path=str(llm_raw.get("cache_path", "relation_llm_cache.json")),
            api_model=str(llm_raw.get("api_model", "")),
            api_base_url=llm_raw.get("api_base_url"),
            api_key_env=str(llm_raw.get("api_key_env", "OPENAI_API_KEY")),
            timeout_s=float(llm_raw.get("timeout_s", 60.0)),
            allow_open_vocabulary_functional_relations=bool(
                llm_raw.get("allow_open_vocabulary_functional_relations", True)
            ),
            structural_relations=tuple(str(value) for value in llm_raw.get("structural_relations", [])),
            functional_relations=tuple(str(value) for value in llm_raw.get("functional_relations", [])),
            image_evidence_enabled=bool(llm_raw.get("image_evidence_enabled", False)),
            scene_context_max_nodes=int(llm_raw.get("scene_context_max_nodes", 32)),
            semantic_top_k=int(llm_raw.get("semantic_top_k", 5)),
            visual_top_k=int(llm_raw.get("visual_top_k", 2)),
            visual_max_side=int(llm_raw.get("visual_max_side", 768)),
            structural_adjudication_enabled=bool(llm_raw.get("structural_adjudication_enabled", False)),
            structural_adjudication_max_pairs=int(llm_raw.get("structural_adjudication_max_pairs", 0)),
            semantic_same_as_enabled=bool(llm_raw.get("semantic_same_as_enabled", False)),
            semantic_same_as_min_cosine=float(llm_raw.get("semantic_same_as_min_cosine", 0.80)),
            semantic_same_as_max_pairs=int(llm_raw.get("semantic_same_as_max_pairs", 0)),
            pair_selection_mode=str(llm_raw.get("pair_selection_mode", "all")),
            pair_selection_max_surface_distance_m=float(
                llm_raw.get("pair_selection_max_surface_distance_m", 0.10)
            ),
            pair_selection_include_surface_proximity=bool(
                llm_raw.get("pair_selection_include_surface_proximity", True)
            ),
            pair_selection_include_potential_support=bool(
                llm_raw.get("pair_selection_include_potential_support", True)
            ),
            pair_selection_include_known_hierarchy=bool(
                llm_raw.get("pair_selection_include_known_hierarchy", True)
            ),
            pair_selection_include_same_label=bool(
                llm_raw.get("pair_selection_include_same_label", True)
            ),
            pair_selection_same_label_exclusions=tuple(
                str(value) for value in llm_raw.get("pair_selection_same_label_exclusions", [])
            ),
            pair_selection_include_graph_uncertainty=bool(
                llm_raw.get("pair_selection_include_graph_uncertainty", True)
            ),
            pair_selection_graph_uncertainty_max_margin=float(
                llm_raw.get("pair_selection_graph_uncertainty_max_margin", 0.05)
            ),
            pair_selection_label_alias_groups=tuple(
                tuple(str(label) for label in group)
                for group in llm_raw.get("pair_selection_label_alias_groups", [])
                if isinstance(group, (list, tuple)) and len(group) >= 2
            ),
            pair_selection_structural_label_pairs=tuple(
                (str(pair[0]), str(pair[1]))
                for pair in llm_raw.get("pair_selection_structural_label_pairs", [])
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ),
            pair_selection_sort_by_priority=bool(
                llm_raw.get("pair_selection_sort_by_priority", False)
            ),
        )
        if llm.pair_selection_mode not in {"all", "structural_evidence"}:
            raise ValueError("llm.pair_selection_mode must be all or structural_evidence")
        relation_type_by_name = {name: "structural" for name in llm.structural_relations} | {
            name: "functional" for name in llm.functional_relations
        }
        relation_map: dict[str, str | None] = {}
        for key, value in dict(graph_raw.get("relation_map", {})).items():
            relation_map[str(key)] = None if value is None else str(value)
        graph_context = GraphContextConfig(
            enabled=bool(graph_raw.get("enabled", False)),
            backend=str(graph_raw.get("backend", "relags_pretrained")),
            checkpoint_path=str(graph_raw.get("checkpoint_path", "")),
            relags_checkpoint_path=str(graph_raw.get("relags_checkpoint_path", "")),
            fusion_method=str(graph_raw.get("fusion_method", "rrf")),
            fusion_chiger_weight=float(graph_raw.get("fusion_chiger_weight", 0.46)),
            fusion_rrf_constant=max(0.0, float(graph_raw.get("fusion_rrf_constant", 1.0))),
            device=str(graph_raw.get("device", "cuda")),
            semantic_feature_dim=max(1, int(graph_raw.get("semantic_feature_dim", 768))),
            semantic_feature_source=str(graph_raw.get("semantic_feature_source", "compatible_instance")),
            minimum_feature_coverage=float(min(max(float(graph_raw.get("minimum_feature_coverage", 1.0)), 0.0), 1.0)),
            missing_feature_policy=str(graph_raw.get("missing_feature_policy", "skip_scene")),
            center_node_geometry=bool(graph_raw.get("center_node_geometry", True)),
            relationship_encoder_model=str(graph_raw.get("relationship_encoder_model", "jinaai/jina-embeddings-v3")),
            relationship_embeddings_cache=str(
                graph_raw.get(
                    "relationship_embeddings_cache",
                    "graph_context_relationship_embeddings.npz",
                )
            ),
            relationship_encoder_local_files_only=bool(graph_raw.get("relationship_encoder_local_files_only", True)),
            relationship_vocabulary=tuple(str(value) for value in graph_raw.get("relationship_vocabulary", [])),
            relation_map=relation_map,
            allowed_relations=tuple(str(value) for value in graph_raw.get("allowed_relations", [])),
            include_in_llm_prompt=bool(graph_raw.get("include_in_llm_prompt", True)),
            top_k=max(1, int(graph_raw.get("top_k", 3))),
            max_relations_per_edge=max(0, int(graph_raw.get("max_relations_per_edge", 2))),
            min_similarity=float(graph_raw.get("min_similarity", 0.0)),
            min_top1_margin=max(0.0, float(graph_raw.get("min_top1_margin", 0.0))),
            confidence_temperature=max(1e-6, float(graph_raw.get("confidence_temperature", 0.10))),
            none_blocks_edge=bool(graph_raw.get("none_blocks_edge", True)),
            label_clip_model=str(graph_raw.get("label_clip_model", "ViT-L-14-336")),
            label_clip_pretrained=str(graph_raw.get("label_clip_pretrained", "openai")),
            label_clip_checkpoint_path=str(graph_raw.get("label_clip_checkpoint_path", "")),
            label_prompt_templates=tuple(
                str(value)
                for value in graph_raw.get(
                    "label_prompt_templates",
                    ("{}", "a photo of a {}", "an image of the {}"),
                )
            ),
            fail_on_error=bool(graph_raw.get("fail_on_error", False)),
        )
        if graph_context.enabled and not graph_context.relationship_vocabulary:
            raise ValueError("graph_context.relationship_vocabulary cannot be empty when enabled")
        if graph_context.semantic_feature_source not in {
            "compatible_instance",
            "compatible_or_label_clip",
            "compatible_or_multiview_label_clip",
        }:
            raise ValueError(
                "graph_context.semantic_feature_source must be compatible_instance, "
                "compatible_or_label_clip, or compatible_or_multiview_label_clip"
            )
        if graph_context.missing_feature_policy not in {"skip_scene", "zero_fill", "error"}:
            raise ValueError("graph_context.missing_feature_policy must be skip_scene, zero_fill, or error")
        if graph_context.backend not in {"relags_pretrained", "chiger", "chiger_relags_fusion"}:
            raise ValueError(
                "graph_context.backend must be relags_pretrained, chiger or chiger_relags_fusion"
            )
        if graph_context.fusion_method not in {"rrf", "zscore"}:
            raise ValueError("graph_context.fusion_method must be rrf or zscore")
        if not 0.0 <= graph_context.fusion_chiger_weight <= 1.0:
            raise ValueError("graph_context.fusion_chiger_weight must be in [0, 1]")
        if graph_context.backend == "chiger_relags_fusion" and not graph_context.relags_checkpoint_path:
            raise ValueError("chiger_relags_fusion requires graph_context.relags_checkpoint_path")
        return cls(
            coordinate_system=coordinate,
            candidate_pairs=CandidatePairConfig(**candidate_raw),
            context_aggregation=ContextAggregationConfig(
                enabled=bool(aggregation_raw.get("enabled", False)),
                labels=tuple(
                    str(value).strip().lower()
                    for value in aggregation_raw.get("labels", ("floor", "ceiling"))
                    if str(value).strip()
                ),
                supplemental_description=str(
                    aggregation_raw.get(
                        "supplemental_description",
                        "supplemental scene-context category proposal",
                    )
                ),
                min_source_instances=max(2, int(aggregation_raw.get("min_source_instances", 2))),
                max_plane_center_deviation_m=max(
                    0.0,
                    float(aggregation_raw.get("max_plane_center_deviation_m", 0.25)),
                ),
            ),
            geometry_rules=GeometryRuleConfig(**geometry_raw),
            graph_context=graph_context,
            llm=llm,
            consistency=ConsistencyConfig(**consistency_raw),
            output=OutputConfig(
                scene_graph_filename=str(output_raw.get("scene_graph_filename", "scene_graph.json")),
                triplets_filename=str(output_raw.get("triplets_filename", "triplets.json")),
                debug_filename=str(output_raw.get("debug_filename", "relation_debug.json")),
                include_debug_report=bool(output_raw.get("include_debug_report", True)),
                include_clip_feature=bool(output_raw.get("include_clip_feature", False)),
            ),
            relation_type_by_name=relation_type_by_name,
        )


def load_config(path: str | Path) -> RelationInferenceConfig:
    config_path = Path(path).resolve()
    raw = _load_config_mapping(config_path, stack=())
    return RelationInferenceConfig.from_mapping(raw)


def _load_config_mapping(config_path: Path, *, stack: tuple[Path, ...]) -> dict[str, Any]:
    if config_path in stack:
        chain = " -> ".join(str(value) for value in (*stack, config_path))
        raise ValueError(f"Cyclic relation config inheritance: {chain}")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Relation inference config must be a mapping: {config_path}")
    parent = raw.pop("extends", None)
    parents = parent if isinstance(parent, list) else ([parent] if parent else [])
    merged: dict[str, Any] = {}
    for parent_value in parents:
        parent_path = Path(str(parent_value))
        if not parent_path.is_absolute():
            parent_path = config_path.parent / parent_path
        parent_raw = _load_config_mapping(parent_path.resolve(), stack=(*stack, config_path))
        merged = _deep_merge(merged, parent_raw)
    return _deep_merge(merged, raw)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
