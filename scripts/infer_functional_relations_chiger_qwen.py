#!/usr/bin/env python3
"""Resolve Functional-CHiGER candidate pairs with local Qwen2.5-VL.

CHiGER proposes exact directed instance pairs from all predicted nodes.  Qwen
receives IDs, multi-view semantics, object/part roles, hierarchy and readable
3D geometry, then either emits one active functional interaction or rejects
the pair.  No factor graph or GT annotation is used at inference time.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import re
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from funfact.local_qwen import get_local_qwen

PROMPT_VERSION = "functional_chiger_subject_competition_v14"
SYSTEM_PROMPT = (
    "You are a sparse 3D functional scene-graph classifier. Decide whether each supplied "
    "directed exact instance pair has an active functional interaction: the subject operates, "
    "controls, opens, closes, "
    "powers, adjusts, fills, supports the intended use of, or otherwise functionally affects "
    "the object. Ordinary spatial proximity, containment, decoration, or passive co-occurrence "
    "alone is not a functional relation. Use only supplied instance IDs and evidence. Reject "
    "uncertain pairs. When a public benchmark interaction vocabulary is supplied, select the "
    "single best relation ID from that vocabulary. The vocabulary is candidate-independent and "
    "never reveals which edge is positive. Never output a spatial predicate. Output ONLY positive "
    "pairs; omission means negative. Do not copy every input candidate into the output. "
    "The edge direction is always functional part/tool as subject and the affected object as "
    "object: handles pull doors or drawers open; buttons press to start their appliance; switches "
    "and knobs turn their appliance on or off; faucets run water into a receptacle; cutting tools "
    "slice or cut their target. Treat these only as affordance definitions, never as proof that a "
    "specific pair is connected. Return compact valid JSON only."
)

FAMILY_INTERACTIONS = {
    "open_close": "open or close",
    "control_adjust": "control or adjust the setting",
    "activate_power": "turn on or off",
    "fluid_operation": "control the water flow",
}


class PairDecision(BaseModel):
    """Compact wire schema with descriptive internal field names."""

    model_config = ConfigDict(populate_by_name=True)

    candidate_id: str = Field(alias="i")
    decision: Literal["relation", "none"] = Field(alias="d")
    interaction: str = Field(default="", alias="r")
    confidence: float = Field(alias="c", ge=0.0, le=1.0)
    reason: str = Field(default="", alias="why")


class PairDecisionBatch(BaseModel):
    """Compact batch wrapper used to reduce local-Qwen output tokens."""

    model_config = ConfigDict(populate_by_name=True)

    decisions: list[PairDecision] = Field(default_factory=list, alias="items")


class CompactPositiveDecision(BaseModel):
    """Minimal Qwen wire format; omitted candidates are negative."""

    model_config = ConfigDict(populate_by_name=True)

    candidate_id: str = Field(alias="i")
    relation_id: int = Field(alias="r", ge=0)


class CompactPositiveBatch(BaseModel):
    """Sparse positive decisions with vocabulary indices instead of free text."""

    model_config = ConfigDict(populate_by_name=True)

    decisions: list[CompactPositiveDecision] = Field(default_factory=list, alias="items")


class CompactSubjectBatch(BaseModel):
    """Node IDs that can plausibly act as a functional relation subject."""

    model_config = ConfigDict(populate_by_name=True)

    subject_ids: list[int] = Field(default_factory=list, alias="ids")


class CompactOntologyEntry(BaseModel):
    """Zero-shot semantic constraints for one public relation label."""

    model_config = ConfigDict(populate_by_name=True)

    relation_id: int = Field(alias="r", ge=0)
    subject_terms: list[str] = Field(default_factory=list, alias="s")
    object_terms: list[str] = Field(default_factory=list, alias="o")
    geometry_mode: Literal["parent", "component", "nearest", "global"] = Field(
        default="nearest", alias="g"
    )
    max_targets: int = Field(default=1, alias="m", ge=1, le=20)


class CompactOntologyBatch(BaseModel):
    """Compact relation-ontology response generated without scene instances."""

    model_config = ConfigDict(populate_by_name=True)

    relations: list[CompactOntologyEntry] = Field(default_factory=list, alias="items")


def _load_objects(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        payload = pickle.load(handle)
    objects = payload.get("objects")
    if not isinstance(objects, list):
        raise TypeError(f"No object list in {path}")
    return objects


def _bounds(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    values = item.get("pcd_np", item.get("bbox_np"))
    points = np.asarray(values, dtype=np.float64)
    finite = points[np.isfinite(points).all(axis=1)]
    if finite.ndim != 2 or finite.shape[1] != 3 or len(finite) == 0:
        raise ValueError("Missing finite node geometry")
    return finite.min(axis=0), finite.max(axis=0)


def _pair_payload(
    candidate_id: str,
    subject_index: int,
    object_index: int,
    confidence: float,
    objects: list[dict[str, Any]],
    functional_family: str = "",
    functional_family_confidence: float = 0.0,
    functional_family_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    subject, obj = objects[subject_index], objects[object_index]
    s_min, s_max = _bounds(subject)
    o_min, o_max = _bounds(obj)
    s_center, o_center = (s_min + s_max) * 0.5, (o_min + o_max) * 0.5
    delta = o_center - s_center
    separation = np.maximum(np.maximum(s_min - o_max, o_min - s_max), 0.0)
    surface_distance = float(np.linalg.norm(separation))
    same_group = (
        str(subject.get("group_id_major")) == str(obj.get("group_id_major"))
        and str(subject.get("group_id_minor")) == str(obj.get("group_id_minor"))
    )
    return {
        "candidate_id": candidate_id,
        "subject": {
            "id": subject_index,
            "label": str(subject.get("name", "unknown")),
            "description": str(subject.get("description", ""))[:500],
            "node_type": "object" if bool(subject.get("is_object", True)) else "part",
            "observed_names": list(dict.fromkeys(map(str, subject.get("all_names", []))))[:6],
        },
        "object": {
            "id": object_index,
            "label": str(obj.get("name", "unknown")),
            "description": str(obj.get("description", ""))[:500],
            "node_type": "object" if bool(obj.get("is_object", True)) else "part",
            "observed_names": list(dict.fromkeys(map(str, obj.get("all_names", []))))[:6],
        },
        "predicted_geometry": {
            "relative_center_m": [round(float(value), 4) for value in delta],
            "center_distance_m": round(float(np.linalg.norm(delta)), 4),
            "bbox_surface_distance_m": round(surface_distance, 4),
            "same_predicted_object_part_group": same_group,
            "subject_size_m": [round(float(value), 4) for value in (s_max - s_min)],
            "object_size_m": [round(float(value), 4) for value in (o_max - o_min)],
        },
        "functional_chiger_confidence": round(float(confidence), 6),
        "functional_chiger_family": functional_family,
        "functional_chiger_family_confidence": round(
            float(functional_family_confidence), 6
        ),
        "functional_chiger_family_scores": {
            str(name): round(float(value), 6)
            for name, value in (functional_family_scores or {}).items()
        },
    }


def _same_predicted_group(subject: dict[str, Any], obj: dict[str, Any]) -> bool:
    """Return whether two mapper nodes share a non-empty object/part group."""

    subject_major = subject.get("group_id_major")
    subject_minor = subject.get("group_id_minor")
    object_major = obj.get("group_id_major")
    object_minor = obj.get("group_id_minor")
    if subject_major is None or object_major is None:
        return False
    return str(subject_major) == str(object_major) and str(subject_minor) == str(
        object_minor
    )


def _is_predicted_child_parent_pair(
    subject: dict[str, Any], obj: dict[str, Any]
) -> bool:
    """Identify mapper child-to-parent evidence without consulting benchmark GT."""

    return (
        not bool(subject.get("is_object", True))
        and bool(obj.get("is_object", True))
        and _same_predicted_group(subject, obj)
    )


def _candidate_batches(
    candidates: list[dict[str, Any]],
    *,
    max_batch: int,
    group_by_subject: bool,
) -> list[list[dict[str, Any]]]:
    """Create deterministic batches, optionally preserving subject competition."""

    if max_batch <= 0:
        raise ValueError("max_batch must be positive")
    if not group_by_subject:
        return [
            candidates[start : start + max_batch]
            for start in range(0, len(candidates), max_batch)
        ]
    grouped: dict[int, list[dict[str, Any]]] = {}
    for candidate in candidates:
        grouped.setdefault(int(candidate["subject_index"]), []).append(candidate)
    return [
        group[start : start + max_batch]
        for subject in sorted(grouped)
        for group in [grouped[subject]]
        for start in range(0, len(group), max_batch)
    ]


def _cache_key(prompt: str) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{prompt}".encode()).hexdigest()


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _save_cache(path: Path, cache: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_public_relation_vocabulary(run: Path) -> list[str]:
    """Load a dataset-wide benchmark vocabulary without reading scene GT edges."""

    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    dataset = str(metadata.get("dataset_type", "")).lower()
    root = Path(str(metadata["root_path"])).expanduser()
    vocabulary_path = (
        root / "dataset_unique_relations.json"
        if dataset == "funthor"
        else root / "all_edges.json"
    )
    if not vocabulary_path.exists():
        raise FileNotFoundError(
            f"Dataset-wide relation vocabulary not found: {vocabulary_path}"
        )
    values = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise TypeError(f"Relation vocabulary must be a JSON list: {vocabulary_path}")
    return sorted({str(value).strip() for value in values if str(value).strip()})


def _constrain_to_public_vocabulary(
    response: PairDecisionBatch,
    vocabulary: list[str],
) -> tuple[PairDecisionBatch, int]:
    """Canonicalize exact vocabulary choices and reject invented predicates."""

    if not vocabulary:
        return response, 0
    canonical = {value.casefold(): value for value in vocabulary}
    constrained: list[PairDecision] = []
    rejected = 0
    for decision in response.decisions:
        if decision.decision != "relation":
            constrained.append(decision)
            continue
        interaction = canonical.get(decision.interaction.strip().casefold())
        if interaction is None:
            rejected += 1
            constrained.append(
                decision.model_copy(
                    update={
                        "decision": "none",
                        "interaction": "",
                        "reason": "predicate outside public benchmark vocabulary",
                    }
                )
            )
        else:
            constrained.append(decision.model_copy(update={"interaction": interaction}))
    return PairDecisionBatch(decisions=constrained), rejected


def _node_semantic_text(item: dict[str, Any]) -> str:
    """Return the fused primary label used by the compatibility gate.

    Per-view ``all_names`` remain visible to Qwen, but are intentionally not
    used for hard gating because a single noisy view can name a nearby object.
    """

    return str(item.get("name", "")).casefold()


def _term_variants(term: str) -> list[str]:
    """Expand compact LLM synonyms such as ``button/switch`` deterministically."""

    return [
        value.strip()
        for value in re.split(r"\s*(?:/|\bor\b|\|)\s*", str(term).casefold())
        if value.strip()
    ]


def _contains_term(text: str, term: str) -> bool:
    """Match ontology synonyms on word boundaries to avoid e.g. can/cabinet."""

    return any(
        re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", text) is not None
        for variant in _term_variants(term)
    )


def _relation_geometry_mode(relation: str, generated_mode: str) -> str:
    """Apply a vocabulary-only structural prior to an LLM-generated mode.

    Visible controls described by manipulation verbs normally act on the whole
    object to which they belong.  This rule depends only on the public predicate
    wording, never on scene annotations or endpoint labels.
    """

    normalized = " ".join(str(relation).casefold().split())
    parent_prefixes = (
        "key in ",
        "press to ",
        "pull to ",
        "push down to ",
        "push to flush",
        "turn to open",
    )
    return "parent" if normalized.startswith(parent_prefixes) else generated_mode


def _allowed_relation_ids(
    subject: dict[str, Any],
    obj: dict[str, Any],
    vocabulary: list[str],
    relation_rules: dict[str, Any],
    *,
    fallback_to_all: bool,
) -> list[int]:
    """Resolve relation IDs compatible with predicted semantics, without edge GT."""

    subject_text = _node_semantic_text(subject)
    object_text = _node_semantic_text(obj)
    allowed: list[int] = []
    for relation_id, relation in enumerate(vocabulary):
        raw_rule = relation_rules.get(relation)
        if raw_rule is None:
            if fallback_to_all:
                allowed.append(relation_id)
            continue
        rule = raw_rule if isinstance(raw_rule, dict) else {}
        geometry_mode = _relation_geometry_mode(
            relation, str(rule.get("geometry_mode", "nearest"))
        )
        if geometry_mode == "parent" and not _is_predicted_child_parent_pair(
            subject, obj
        ):
            continue
        subject_terms = [str(value) for value in rule.get("subject_terms", [])]
        object_terms = [str(value) for value in rule.get("object_terms", [])]
        subject_matches = not subject_terms or any(
            _contains_term(subject_text, term) for term in subject_terms
        )
        object_matches = not object_terms or any(
            _contains_term(object_text, term) for term in object_terms
        )
        if subject_matches and object_matches:
            allowed.append(relation_id)
    return allowed


def _deduplicate_relations(relations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge identical directed triplets while retaining all evidence sources."""

    merged: dict[tuple[int, str, int], dict[str, Any]] = {}
    for relation in relations:
        key = (
            int(relation["first_node_index"]),
            str(relation["interaction"]),
            int(relation["second_node_index"]),
        )
        if key not in merged:
            merged[key] = relation
            continue
        current = merged[key]
        current["confidence"] = max(
            float(current.get("confidence", 0.0)),
            float(relation.get("confidence", 0.0)),
        )
        current["source"] = list(
            dict.fromkeys(
                [
                    *map(str, current.get("source", [])),
                    *map(str, relation.get("source", [])),
                ]
            )
        )
        current_evidence = current.setdefault("evidence", {})
        merged_evidence = current_evidence.setdefault("merged_evidence", [])
        merged_evidence.append(relation.get("evidence", {}))
    return list(merged.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-scores", type=Path, required=True)
    parser.add_argument(
        "--packed-manifest",
        type=Path,
        default=Path("artifacts/functional_pair_graphs/manifest.json"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--source-relation-vocabulary",
        type=Path,
        action="append",
        default=None,
        help="Source-domain relation-name JSON lists; never use target labels here.",
    )
    parser.add_argument("--scene-id", action="append", default=None)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional response-cache path for deterministic replay into a new output root.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/functional_relation.yaml"),
    )
    parser.add_argument(
        "--gnn-only",
        action="store_true",
        help=(
            "Export the CHiGER family prediction directly as a deterministic "
            "functional predicate; do not load or call Qwen."
        ),
    )
    parser.add_argument(
        "--skip-qwen",
        action="store_true",
        help=(
            "Export the GNN family union plus public-ontology fallback without "
            "loading Qwen; useful for a deterministic ablation."
        ),
    )
    parser.add_argument(
        "--ontology-fallback-max-targets",
        type=int,
        default=None,
        help="Override the configured per-subject ontology fallback budget.",
    )
    args = parser.parse_args()

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    config = raw.get("functional_pair_reasoning", raw)
    qwen_config = dict(config["qwen"])
    max_batch = max(1, int(config.get("max_candidates_per_prompt", 8)))
    qwen_max_neighbors = max(
        0, int(config.get("qwen_max_candidates_per_subject", 0))
    )
    min_subject_role_confidence = float(
        config.get("min_subject_role_confidence", 0.0)
    )
    if not 0.0 <= min_subject_role_confidence <= 1.0:
        raise ValueError("min_subject_role_confidence must be in [0, 1]")
    group_candidates_by_subject = bool(
        config.get("group_candidates_by_subject", False)
    )
    include_predicted_parent = bool(
        config.get("always_include_predicted_parent", False)
    )
    max_positive_per_subject = max(
        0, int(config.get("max_positive_relations_per_subject", 0))
    )
    subject_prefilter_enabled = bool(config.get("qwen_subject_prefilter", False))
    subject_prefilter_batch_size = max(
        1, int(config.get("subject_prefilter_batch_size", 32))
    )
    generate_affordance_ontology = bool(
        config.get("generate_affordance_ontology", False)
    )
    ontology_batch_size = max(1, int(config.get("ontology_batch_size", 4)))
    sparse_positive_output = bool(config.get("sparse_positive_output", True))
    use_public_vocabulary = bool(config.get("use_public_relation_vocabulary", True))
    min_qwen = float(config.get("min_qwen_confidence", 0.4))
    qwen_positive_confidence = float(config.get("qwen_positive_confidence", 0.9))
    if not 0.0 <= qwen_positive_confidence <= 1.0:
        raise ValueError("qwen_positive_confidence must be in [0, 1]")
    compatibility_raw = config.get("affordance_compatibility", {})
    compatibility = (
        dict(compatibility_raw) if isinstance(compatibility_raw, dict) else {}
    )
    compatibility_enabled = bool(compatibility.get("enabled", False))
    compatibility_fallback = bool(
        compatibility.get("fallback_to_all_relations", True)
    )
    raw_relation_rules = compatibility.get("relations", {})
    relation_rules = (
        dict(raw_relation_rules) if isinstance(raw_relation_rules, dict) else {}
    )
    include_ontology_fallback = bool(
        config.get("include_ontology_fallback_edges", False)
    )
    ontology_fallback_max_targets = max(
        0,
        int(
            args.ontology_fallback_max_targets
            if args.ontology_fallback_max_targets is not None
            else config.get("ontology_fallback_max_targets_per_subject", 0)
        ),
    )
    ontology_fallback_confidence = float(
        config.get("ontology_fallback_confidence", 0.8)
    )
    if not 0.0 <= ontology_fallback_confidence <= 1.0:
        raise ValueError("ontology_fallback_confidence must be in [0, 1]")
    min_output = float(config.get("min_output_confidence", 0.35))
    include_gnn_family_edges = bool(config.get("include_gnn_family_edges", True))
    confidence_fusion = str(config.get("confidence_fusion", "qwen")).lower()
    if confidence_fusion not in {"qwen", "geometric_mean", "minimum"}:
        raise ValueError("confidence_fusion must be qwen, geometric_mean, or minimum")
    scores = json.loads(args.pair_scores.read_text(encoding="utf-8"))
    if scores.get("artifact_type") != "label_blind_source_gnn_pair_scores":
        raise ValueError("--pair-scores must be a sanitized label-blind artifact")
    for field in (
        "uses_scene_relation_ground_truth",
        "uses_target_annotation_rules",
        "uses_target_domain_checkpoint",
        "target_domain_fitting",
    ):
        if bool(scores.get(field, True)):
            raise ValueError(f"Pair-score artifact is not label blind: {field}")
    packed = json.loads(args.packed_manifest.read_text(encoding="utf-8"))
    if (
        packed.get("artifact_type") != "label_blind_functional_inference_manifest"
        or bool(packed.get("contains_relation_targets", True))
        or bool(packed.get("contains_positive_pairs", True))
        or bool(packed.get("contains_mapping_results", True))
    ):
        raise ValueError("--packed-manifest must be a sanitized inference manifest")
    record_by_scene = {str(item["scene_id"]): item for item in packed["scenes"]}
    run_by_scene = {
        scene_id: Path(item["run"]) for scene_id, item in record_by_scene.items()
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    cache_path = (
        args.cache_path
        if args.cache_path is not None
        else args.output_root
        / str(config.get("cache_filename", "functional_pair_chiger_qwen_cache.json"))
    )
    cache = _load_cache(cache_path)
    qwen = None
    aggregate = {
        "scenes": 0,
        "candidates": 0,
        "qwen_candidates": 0,
        "accepted": 0,
        "cache_hits": 0,
        "fresh_calls": 0,
        "subject_prefilter_cache_hits": 0,
        "subject_prefilter_fresh_calls": 0,
        "subject_prefilter_selected_nodes": 0,
        "ontology_cache_hits": 0,
        "ontology_fresh_calls": 0,
        "rejected_out_of_vocabulary": 0,
    }

    source_vocabulary = {
        str(relation).strip()
        for path in args.source_relation_vocabulary or []
        for relation in json.loads(path.read_text(encoding="utf-8"))
        if str(relation).strip()
    }
    if not source_vocabulary:
        raise ValueError("At least one non-target --source-relation-vocabulary is required")
    datasets = {
        str(item.get("dataset") or str(item["scene_id"]).split("__", 1)[0])
        for item in packed["scenes"]
    }
    source_vocabulary_by_target = {
        dataset: sorted(source_vocabulary) for dataset in datasets
    }

    public_vocabulary_by_dataset: dict[str, list[str]] = {}
    if use_public_vocabulary:
        for scene_id, run in run_by_scene.items():
            dataset = scene_id.split("__", maxsplit=1)[0]
            if dataset not in public_vocabulary_by_dataset:
                public_vocabulary_by_dataset[dataset] = (
                    _load_public_relation_vocabulary(run)
                )

    def request_decisions(
        payloads: list[dict[str, Any]],
        source_interaction_vocabulary: list[str],
        public_interaction_vocabulary: list[str],
        scene_id: str,
    ) -> PairDecisionBatch:
        """Run one cached batch; model/parser failures safely produce no decisions."""
        nonlocal qwen
        indexed_vocabulary = [
            {"id": index, "relation": relation}
            for index, relation in enumerate(public_interaction_vocabulary)
        ]
        positive_budget = (
            f"Return at most {max_positive_per_subject} positive pair(s) for this subject group. "
            if max_positive_per_subject > 0 and group_candidates_by_subject
            else ""
        )
        prompt = (
            "Compare the directed candidates and return the functionally connected pair(s). "
            + positive_budget
            + "Return ONLY supported positive "
            "functional pairs as {\"items\":[{\"i\":candidate_id,\"r\":relation_id}]}. "
            "Omit all negative or uncertain candidates; an empty result is "
            "{\"items\":[]}. Never emit a row with a negative decision. `r` must be the integer "
            "ID of the single best relation in public_relation_vocabulary and MUST occur in that "
            "candidate's allowed_relation_ids. Do not paraphrase the relation. Rank returned items "
            "from strongest to weakest. Compare all targets of the same subject jointly, using known "
            "object-part grouping, semantics, geometry, and functional plausibility. Do not copy one "
            "relation to every target. The source vocabulary is "
            "cross-dataset semantic guidance only; neither vocabulary identifies positive pairs.\n"
            + json.dumps(
                {
                    "scene_id": scene_id,
                    "source_training_relation_examples": source_interaction_vocabulary,
                    "public_relation_vocabulary": indexed_vocabulary,
                    "candidates": payloads,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        key = _cache_key(prompt)
        if key in cache:
            aggregate["cache_hits"] += 1
            return PairDecisionBatch.model_validate(cache[key]["response"])
        if qwen is None:
            qwen = get_local_qwen(**qwen_config)
        try:
            compact = qwen.generate_structured(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=prompt,
                response_model=CompactPositiveBatch,
            )
            status = "ok"
        except Exception as error:  # one failed batch must not stop the benchmark
            compact = CompactPositiveBatch()
            status = f"error:{type(error).__name__}"
        decoded: list[PairDecision] = []
        rejected = 0
        allowed_by_candidate = {
            str(payload["candidate_id"]): {
                int(value)
                for value in payload.get(
                    "allowed_relation_ids",
                    range(len(public_interaction_vocabulary)),
                )
            }
            for payload in payloads
        }
        for item in compact.decisions:
            if (
                item.relation_id >= len(public_interaction_vocabulary)
                or item.relation_id
                not in allowed_by_candidate.get(item.candidate_id, set())
            ):
                rejected += 1
                continue
            relation = public_interaction_vocabulary[item.relation_id]
            decoded.append(
                PairDecision(
                    candidate_id=item.candidate_id,
                    decision="relation",
                    interaction=relation,
                    confidence=qwen_positive_confidence,
                    reason=f"Qwen public relation id {item.relation_id}",
                )
            )
        response = PairDecisionBatch(decisions=decoded)
        aggregate["rejected_out_of_vocabulary"] += rejected
        cache[key] = {
            "prompt_version": PROMPT_VERSION,
            "status": status,
            "response": response.model_dump(by_alias=True),
        }
        _save_cache(cache_path, cache)
        aggregate["fresh_calls"] += 1
        return response

    def request_functional_subjects(
        nodes: list[dict[str, Any]],
        public_interaction_vocabulary: list[str],
        scene_id: str,
    ) -> set[int]:
        """Recall-oriented zero-shot subject filtering with cached Qwen output."""

        nonlocal qwen
        valid_ids = {int(node["id"]) for node in nodes}
        prompt = (
            "Select every supplied 3D instance that can plausibly be the SUBJECT of an active "
            "functional relation to another instance in the same scene. Be recall-oriented. "
            "Typical subjects include handles, knobs, switches, buttons, faucets, controls, "
            "tools, containers that pour/fill, and devices that actively affect another object. "
            "Do not select ordinary passive furniture, walls, floors, decorations, or generic "
            "surfaces unless their supplied semantics clearly indicate an active function. "
            "Return valid JSON only as {\"ids\":[integer_node_id,...]}; never invent an ID.\n"
            + json.dumps(
                {
                    "scene_id": scene_id,
                    "public_relation_vocabulary": public_interaction_vocabulary,
                    "nodes": nodes,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        key = _cache_key("subject_prefilter\n" + prompt)
        if key in cache:
            aggregate["subject_prefilter_cache_hits"] += 1
            response = CompactSubjectBatch.model_validate(cache[key]["response"])
            return {int(value) for value in response.subject_ids if int(value) in valid_ids}
        if qwen is None:
            qwen = get_local_qwen(**qwen_config)
        try:
            response = qwen.generate_structured(
                system_prompt=(
                    "You identify candidate functional subjects in a 3D scene. Use only supplied "
                    "node semantics and IDs. Favor recall but reject clearly passive instances. "
                    "Output compact valid JSON only."
                ),
                user_prompt=prompt,
                response_model=CompactSubjectBatch,
            )
            status = "ok"
        except Exception as error:  # safe degradation keeps the scene process alive
            response = CompactSubjectBatch()
            status = f"error:{type(error).__name__}"
        response = CompactSubjectBatch(
            subject_ids=sorted(
                {int(value) for value in response.subject_ids if int(value) in valid_ids}
            )
        )
        cache[key] = {
            "prompt_version": PROMPT_VERSION,
            "status": status,
            "response": response.model_dump(by_alias=True),
        }
        _save_cache(cache_path, cache)
        aggregate["subject_prefilter_fresh_calls"] += 1
        return set(response.subject_ids)

    def request_affordance_ontology(
        vocabulary: list[str], dataset: str
    ) -> dict[str, dict[str, Any]]:
        """Generate semantic endpoint constraints from the public vocabulary only."""

        nonlocal qwen
        indexed = [
            {"id": relation_id, "relation": relation}
            for relation_id, relation in enumerate(vocabulary)
        ]
        rules: dict[str, dict[str, Any]] = {}
        seen: set[int] = set()
        for start in range(0, len(indexed), ontology_batch_size):
            relation_batch = indexed[start : start + ontology_batch_size]
            prompt = (
                "For every supplied public 3D functional relation, derive ACTIVE-VOICE endpoint "
                "types for a directed triplet SUBJECT --relation--> OBJECT. The SUBJECT is always "
                "the physical implement, interface, controller, tool, or functional part that "
                "PERFORMS the named action. The OBJECT is always the entity whose state is changed, "
                "which receives the action, or which is affected. Never reverse this direction. "
                "For example, for 'press to start brewing', SUBJECT terms include button/switch and "
                "OBJECT terms include coffee machine; for 'plunge to unclog', SUBJECT includes "
                "plunger and OBJECT includes toilet/sink; for 'pull to open', SUBJECT includes "
                "handle and OBJECT includes door/drawer/cabinet; for 'water and nourish', SUBJECT "
                "includes watering can/faucet and OBJECT includes plant. Before returning an entry, "
                "silently read it as 'a SUBJECT [relation] an OBJECT' and swap its endpoint terms if "
                "that sentence has the action backwards. Provide several short, concrete visual "
                "category synonyms when appropriate; do not use abstract placeholders such as "
                "device, object, container, holder, supported object, or water source. Choose "
                "geometry mode parent only when the performing subject is normally an attached part "
                "of the affected object, nearest when the closest compatible target is intended, or "
                "global when one controller can affect several room objects. Set m to a conservative "
                "maximum target count. Return compact JSON only as {\"items\":[{\"r\":relation_id,"
                "\"s\":[terms],\"o\":[terms],\"g\":\"parent|nearest|global\",\"m\":integer}]}. "
                "Include every supplied relation ID exactly once. No scene instances, annotations, "
                "or positive edges are provided.\n"
                + json.dumps(
                    {"dataset": dataset, "public_relation_vocabulary": relation_batch},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            key = _cache_key("affordance_ontology_batch\n" + prompt)
            if key in cache:
                aggregate["ontology_cache_hits"] += 1
                response = CompactOntologyBatch.model_validate(cache[key]["response"])
            else:
                if qwen is None:
                    qwen = get_local_qwen(**qwen_config)
                try:
                    response = qwen.generate_structured(
                        system_prompt=(
                            "You derive a directed generic visual affordance ontology from relation "
                            "names. Preserve active-voice causality: the subject performs the action "
                            "and the object is affected. Never infer scene edges and never invent "
                            "relation IDs. Output JSON only."
                        ),
                        user_prompt=prompt,
                        response_model=CompactOntologyBatch,
                    )
                    status = "ok"
                except Exception as error:
                    response = CompactOntologyBatch()
                    status = f"error:{type(error).__name__}"
                cache[key] = {
                    "prompt_version": PROMPT_VERSION,
                    "status": status,
                    "response": response.model_dump(by_alias=True),
                }
                _save_cache(cache_path, cache)
                aggregate["ontology_fresh_calls"] += 1
            valid_batch_ids = {int(item["id"]) for item in relation_batch}
            for entry in response.relations:
                if (
                    entry.relation_id not in valid_batch_ids
                    or entry.relation_id >= len(vocabulary)
                    or entry.relation_id in seen
                ):
                    continue
                seen.add(entry.relation_id)
                subject_terms = sorted(
                    {
                        str(value).strip().casefold()
                        for value in entry.subject_terms
                        if str(value).strip()
                    }
                )
                object_terms = sorted(
                    {
                        str(value).strip().casefold()
                        for value in entry.object_terms
                        if str(value).strip()
                    }
                )
                if not subject_terms or not object_terms:
                    continue
                rules[vocabulary[entry.relation_id]] = {
                    "subject_terms": subject_terms,
                    "object_terms": object_terms,
                    "geometry_mode": _relation_geometry_mode(
                        vocabulary[entry.relation_id], entry.geometry_mode
                    ),
                    "max_targets": entry.max_targets,
                    "generated_from_public_vocabulary_only": True,
                }
        return rules

    generated_rules_by_dataset: dict[str, dict[str, dict[str, Any]]] = {}

    requested_scenes = set(args.scene_id or [])
    for scene in scores.get("scenes", []):
        scene_id = str(scene["scene_id"])
        if requested_scenes and scene_id not in requested_scenes:
            continue
        target_dataset = scene_id.split("__", maxsplit=1)[0]
        source_interaction_vocabulary = source_vocabulary_by_target.get(target_dataset, [])
        public_interaction_vocabulary = public_vocabulary_by_dataset.get(
            target_dataset, []
        )
        scene_relation_rules = relation_rules
        if generate_affordance_ontology and public_interaction_vocabulary:
            if target_dataset not in generated_rules_by_dataset:
                generated_rules_by_dataset[target_dataset] = request_affordance_ontology(
                    public_interaction_vocabulary, target_dataset
                )
            scene_relation_rules = generated_rules_by_dataset[target_dataset]
        source_run = run_by_scene[scene_id]
        objects = _load_objects(source_run / "object_scene_graph/frame_final_objects.pkl.gz")
        candidates = scene.get("pair_scores", [])
        ordered_candidates = sorted(
            candidates,
            key=lambda item: (
                int(item["subject_index"]),
                -float(item["confidence"]),
                int(item["object_index"]),
            ),
        )
        selected_subjects: set[int] | None = None
        if subject_prefilter_enabled and not (args.gnn_only or args.skip_qwen):
            selected_subjects = set()
            node_payloads = [
                {
                    "id": index,
                    "label": str(item.get("name", "unknown")),
                    "node_type": (
                        "object" if bool(item.get("is_object", True)) else "interactive_part"
                    ),
                    "observed_names": list(
                        dict.fromkeys(map(str, item.get("all_names", [])))
                    )[:5],
                    "description": str(item.get("description", ""))[:240],
                }
                for index, item in enumerate(objects)
            ]
            for start in range(0, len(node_payloads), subject_prefilter_batch_size):
                selected_subjects.update(
                    request_functional_subjects(
                        node_payloads[start : start + subject_prefilter_batch_size],
                        public_interaction_vocabulary,
                        scene_id,
                    )
                )
            aggregate["subject_prefilter_selected_nodes"] += len(selected_subjects)
            ordered_candidates = [
                item
                for item in ordered_candidates
                if int(item["subject_index"]) in selected_subjects
            ]
        if min_subject_role_confidence > 0.0 and not args.gnn_only:
            ordered_candidates = [
                item
                for item in ordered_candidates
                if float(item.get("functional_subject_confidence", 1.0))
                >= min_subject_role_confidence
            ]
        if (
            (compatibility_enabled or bool(scene_relation_rules))
            and public_interaction_vocabulary
            and not args.gnn_only
        ):
            compatible_candidates: list[dict[str, Any]] = []
            for item in ordered_candidates:
                subject = int(item["subject_index"])
                obj = int(item["object_index"])
                allowed_ids = _allowed_relation_ids(
                    objects[subject],
                    objects[obj],
                    public_interaction_vocabulary,
                    scene_relation_rules,
                    fallback_to_all=(
                        compatibility_fallback if scene_relation_rules else True
                    ),
                )
                if not allowed_ids:
                    continue
                compatible = dict(item)
                compatible["allowed_relation_ids"] = allowed_ids
                compatible_candidates.append(compatible)
            ordered_candidates = compatible_candidates
        if qwen_max_neighbors > 0 and not args.gnn_only:
            per_subject_count: dict[int, int] = {}
            qwen_candidates: list[dict[str, Any]] = []
            for item in ordered_candidates:
                subject = int(item["subject_index"])
                count = per_subject_count.get(subject, 0)
                obj = int(item["object_index"])
                is_parent = include_predicted_parent and _is_predicted_child_parent_pair(
                    objects[subject], objects[obj]
                )
                if count >= qwen_max_neighbors and not is_parent:
                    continue
                qwen_candidates.append(item)
                if not is_parent:
                    per_subject_count[subject] = count + 1
            ordered_candidates = qwen_candidates
        ontology_fallback_by_candidate: dict[str, list[int]] = {}
        if (
            include_ontology_fallback
            and ontology_fallback_max_targets > 0
            and public_interaction_vocabulary
            and not args.gnn_only
        ):
            fallback_count_by_subject: dict[int, int] = {}
            for item in ordered_candidates:
                subject = int(item["subject_index"])
                count = fallback_count_by_subject.get(subject, 0)
                if count >= ontology_fallback_max_targets:
                    continue
                obj = int(item["object_index"])
                candidate_id = f"{scene_id}:{subject}:{obj}"
                ontology_fallback_by_candidate[candidate_id] = [
                    int(value) for value in item.get("allowed_relation_ids", [])
                ]
                fallback_count_by_subject[subject] = count + 1
        decisions: dict[str, PairDecision] = {}
        batches = _candidate_batches(
            ordered_candidates,
            max_batch=max_batch,
            group_by_subject=group_candidates_by_subject,
        )
        candidate_offset = 0
        for batch in batches:
            start = candidate_offset
            candidate_offset += len(batch)
            if args.gnn_only:
                for item in batch:
                    subject = int(item["subject_index"])
                    obj = int(item["object_index"])
                    candidate_id = f"{scene_id}:{subject}:{obj}"
                    family = str(item.get("functional_family", ""))
                    family_confidence = float(
                        item.get("functional_family_confidence", 0.0)
                    )
                    interaction = FAMILY_INTERACTIONS.get(family, "")
                    decisions[candidate_id] = PairDecision(
                        candidate_id=candidate_id,
                        decision="relation" if interaction else "none",
                        interaction=interaction,
                        confidence=family_confidence,
                        reason=f"CHiGER family: {family}",
                    )
                continue
            if args.skip_qwen:
                continue
            global_id_by_short_id = {
                f"p{start + offset}": (
                    f"{scene_id}:{int(item['subject_index'])}:{int(item['object_index'])}"
                )
                for offset, item in enumerate(batch)
            }
            payloads = []
            for offset, item in enumerate(batch):
                pair_payload = _pair_payload(
                    f"p{start + offset}",
                    int(item["subject_index"]),
                    int(item["object_index"]),
                    float(item["confidence"]),
                    objects,
                    str(item.get("functional_family", "")),
                    float(item.get("functional_family_confidence", 0.0)),
                    {
                        str(name): float(value)
                        for name, value in item.get(
                            "functional_family_scores", {}
                        ).items()
                    },
                )
                if "allowed_relation_ids" in item:
                    pair_payload["allowed_relation_ids"] = list(
                        map(int, item["allowed_relation_ids"])
                    )
                pair_payload["functional_subject_confidence"] = round(
                    float(item.get("functional_subject_confidence", 0.0)), 6
                )
                pair_payload["functional_object_confidence"] = round(
                    float(item.get("functional_object_confidence", 0.0)), 6
                )
                payloads.append(pair_payload)
            response = request_decisions(
                payloads,
                source_interaction_vocabulary,
                public_interaction_vocabulary,
                scene_id,
            )
            allowed = set(global_id_by_short_id)
            returned: set[str] = set()
            for decision in response.decisions:
                if decision.candidate_id in allowed:
                    returned.add(decision.candidate_id)
                    global_id = global_id_by_short_id[decision.candidate_id]
                    decisions[global_id] = decision.model_copy(
                        update={"candidate_id": global_id}
                    )
            if not sparse_positive_output:
                # In dense-output mode, a long structured response can omit
                # one entry. Retry only missing IDs as compact single-pair
                # requests. Sparse mode intentionally interprets omission as
                # a negative decision and therefore performs no fallback.
                missing = allowed - returned
                payload_by_id = {item["candidate_id"]: item for item in payloads}
                for candidate_id in sorted(missing):
                    fallback = request_decisions(
                        [payload_by_id[candidate_id]],
                        source_interaction_vocabulary,
                        public_interaction_vocabulary,
                        scene_id,
                    )
                    for decision in fallback.decisions:
                        if decision.candidate_id == candidate_id:
                            global_id = global_id_by_short_id[candidate_id]
                            decisions[global_id] = decision.model_copy(
                                update={"candidate_id": global_id}
                            )

        if max_positive_per_subject > 0 and decisions:
            score_by_candidate = {
                f"{scene_id}:{int(item['subject_index'])}:{int(item['object_index'])}": float(
                    item["confidence"]
                )
                for item in ordered_candidates
            }
            retained: dict[str, PairDecision] = {}
            by_subject: dict[int, list[tuple[str, PairDecision]]] = {}
            for candidate_id, decision in decisions.items():
                _, subject, _ = candidate_id.rsplit(":", maxsplit=2)
                by_subject.setdefault(int(subject), []).append(
                    (candidate_id, decision)
                )
            for subject in sorted(by_subject):
                ranked = sorted(
                    by_subject[subject],
                    key=lambda item: (
                        -score_by_candidate.get(item[0], 0.0),
                        item[0],
                    ),
                )
                retained.update(ranked[:max_positive_per_subject])
            decisions = retained

        relations: list[dict[str, Any]] = []
        for candidate in candidates:
            subject = int(candidate["subject_index"])
            obj = int(candidate["object_index"])
            candidate_id = f"{scene_id}:{subject}:{obj}"
            gnn_confidence = float(candidate["confidence"])
            family = str(candidate.get("functional_family", ""))
            family_confidence = float(
                candidate.get("functional_family_confidence", 0.0)
            )
            family_interaction = FAMILY_INTERACTIONS.get(family, "")
            if (
                (args.gnn_only or include_gnn_family_edges)
                and family_interaction
                and family_confidence >= min_output
            ):
                relations.append(
                    {
                        "first_node_index": subject,
                        "first_node_label": str(
                            objects[subject].get("name", "unknown")
                        ),
                        "interaction": family_interaction,
                        "second_node_index": obj,
                        "second_node_label": str(objects[obj].get("name", "unknown")),
                        "confidence": family_confidence,
                        "edge_type": "functional_chiger_family",
                        "source": ["functional_chiger"],
                        "evidence": {
                            "gnn_confidence": gnn_confidence,
                            "family": family,
                            "family_confidence": family_confidence,
                        },
                    }
                )
            for relation_id in ontology_fallback_by_candidate.get(
                candidate_id, []
            ):
                if relation_id >= len(public_interaction_vocabulary):
                    continue
                relations.append(
                    {
                        "first_node_index": subject,
                        "first_node_label": str(
                            objects[subject].get("name", "unknown")
                        ),
                        "interaction": public_interaction_vocabulary[relation_id],
                        "second_node_index": obj,
                        "second_node_label": str(
                            objects[obj].get("name", "unknown")
                        ),
                        "confidence": ontology_fallback_confidence,
                        "edge_type": "functional_chiger_public_ontology",
                        "source": ["functional_chiger", "public_ontology"],
                        "evidence": {
                            "gnn_confidence": gnn_confidence,
                            "public_relation_id": relation_id,
                            "subject_neighbor_rank_budget": (
                                ontology_fallback_max_targets
                            ),
                        },
                    }
                )
            if args.gnn_only:
                continue
            decision = decisions.get(candidate_id)
            if (
                decision is None
                or decision.decision != "relation"
                or not decision.interaction.strip()
                or decision.confidence < min_qwen
            ):
                continue
            if confidence_fusion == "qwen":
                # CHiGER is trained as a cross-domain ranker and its raw
                # sigmoid is not a calibrated probability on the target
                # dataset. Qwen is the verifier, so its confidence controls
                # the final edge while the GNN score remains traceable.
                fused = float(decision.confidence)
            elif confidence_fusion == "minimum":
                fused = min(gnn_confidence, float(decision.confidence))
            else:
                fused = math.sqrt(max(gnn_confidence, 0.0) * max(decision.confidence, 0.0))
            if fused < min_output:
                continue
            relations.append(
                {
                    "first_node_index": subject,
                    "first_node_label": str(objects[subject].get("name", "unknown")),
                    "interaction": decision.interaction.strip(),
                    "second_node_index": obj,
                    "second_node_label": str(objects[obj].get("name", "unknown")),
                    "confidence": fused,
                    "edge_type": "functional_chiger_qwen",
                    "source": ["functional_chiger", "qwen2.5_vl"],
                    "evidence": {
                        "gnn_confidence": gnn_confidence,
                        "qwen_confidence": decision.confidence,
                        "qwen_reason": decision.reason,
                    },
                }
            )

        relations = _deduplicate_relations(relations)

        target = args.output_root / scene_id.split("__", maxsplit=1)[1]
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_run / "metadata.json", target / "metadata.json")
        object_dir = target / "object_scene_graph"
        object_dir.mkdir(exist_ok=True)
        object_link = object_dir / "frame_final_objects.pkl.gz"
        if not object_link.exists():
            object_link.symlink_to(
                (source_run / "object_scene_graph/frame_final_objects.pkl.gz").resolve()
            )
        evaluation_dir = target / "evaluation"
        evaluation_dir.mkdir(exist_ok=True)
        mapping_topk = int(record_by_scene[scene_id]["mapping_topk"])
        # Stage every already-computed official node mapping so the same
        # relation predictions can be evaluated at both Table-2 cutoffs
        # (R@5/R@10, or R@3/R@5 for FunThor) without rerunning inference or
        # silently reusing a mapping produced at a different K.
        available_mapping_topk: list[int] = []
        for candidate_topk in sorted({3, 5, 10, mapping_topk}):
            mapping_name = f"eval_mapping_result_top_{candidate_topk}_iou_0_1.json"
            mapping_source = source_run / "evaluation" / mapping_name
            if not mapping_source.exists():
                continue
            mapping_link = evaluation_dir / mapping_name
            if not mapping_link.exists():
                mapping_link.symlink_to(mapping_source.resolve())
            available_mapping_topk.append(candidate_topk)
        functional = target / "functional"
        functional.mkdir(exist_ok=True)
        payload = {
            "relations": relations,
            "num_local_relations": 0,
            "num_remote_relations": len(relations),
            "total_relations": len(relations),
            "inference_strategy": (
                "functional_chiger_family_direct"
                if args.gnn_only
                else (
                    "functional_chiger_family_union_public_ontology"
                    if args.skip_qwen
                    else (
                    "functional_chiger_family_union_qwen"
                    if include_gnn_family_edges
                    else "functional_chiger_all_pairs_plus_qwen"
                    )
                )
            ),
            "uses_factor_graph": False,
            "uses_qwen": not (args.gnn_only or args.skip_qwen),
            "uses_scene_relation_ground_truth": False,
            "uses_target_annotation_rules": False,
            "uses_target_domain_checkpoint": False,
            "uses_mapping_evaluation_during_inference": False,
            "target_domain_fitting": False,
            "pair_score_artifact_type": scores["artifact_type"],
            "pair_rows_sha256": scores.get("pair_rows_sha256"),
            "source_relation_vocabulary_files": [
                str(path.resolve()) for path in args.source_relation_vocabulary or []
            ],
            "includes_gnn_family_edges": bool(
                args.gnn_only or include_gnn_family_edges
            ),
            "prompt_version": PROMPT_VERSION,
            "confidence_fusion": confidence_fusion,
            "available_mapping_topk": available_mapping_topk,
            "source_training_interaction_vocabulary": source_interaction_vocabulary,
            "public_benchmark_interaction_vocabulary": public_interaction_vocabulary,
            "qwen_max_candidates_per_subject": qwen_max_neighbors,
            "min_subject_role_confidence": min_subject_role_confidence,
            "group_candidates_by_subject": group_candidates_by_subject,
            "always_include_predicted_parent": include_predicted_parent,
            "max_positive_relations_per_subject": max_positive_per_subject,
            "qwen_subject_prefilter": subject_prefilter_enabled,
            "subject_prefilter_batch_size": subject_prefilter_batch_size,
            "subject_prefilter_selected_nodes": (
                len(selected_subjects) if selected_subjects is not None else None
            ),
            "generated_affordance_ontology": generate_affordance_ontology,
            "ontology_batch_size": ontology_batch_size,
            "generated_affordance_rule_count": len(scene_relation_rules),
            "sparse_positive_output": sparse_positive_output,
            "affordance_compatibility_enabled": compatibility_enabled,
            "affordance_compatibility_fallback_to_all": compatibility_fallback,
            "includes_ontology_fallback_edges": include_ontology_fallback,
            "ontology_fallback_max_targets_per_subject": (
                ontology_fallback_max_targets
            ),
            "ontology_fallback_confidence": ontology_fallback_confidence,
        }
        (functional / "functional_relations.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (functional / "functional_pair_reasoning_debug.json").write_text(
            json.dumps(
                {
                    "scene_id": scene_id,
                    "candidate_count": len(candidates),
                    "qwen_candidate_count": len(ordered_candidates),
                    "ontology_fallback_pair_count": len(
                        ontology_fallback_by_candidate
                    ),
                    "decision_count": len(decisions),
                    "accepted_count": len(relations),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        aggregate["scenes"] += 1
        aggregate["candidates"] += len(candidates)
        aggregate["qwen_candidates"] += len(ordered_candidates)
        aggregate["accepted"] += len(relations)
        print(f"{scene_id}: candidates={len(candidates)}, accepted={len(relations)}", flush=True)

    summary = dict(aggregate) | {
        "uses_scene_relation_ground_truth": False,
        "uses_target_annotation_rules": False,
        "uses_target_domain_checkpoint": False,
        "uses_mapping_evaluation_during_inference": False,
        "target_domain_fitting": False,
        "pair_score_artifact_type": scores["artifact_type"],
        "pair_rows_sha256": scores.get("pair_rows_sha256"),
        "source_relation_vocabulary_files": [
            str(path.resolve()) for path in args.source_relation_vocabulary or []
        ],
    }
    (args.output_root / "inference_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
