#!/usr/bin/env python3
"""Export frozen cross-dataset CHiGER predictions as functional scene graphs.

The input pair-score file already contains pairs selected with a cutoff fixed
on source validation data.  This exporter only stages predicted nodes and
mapping files and writes each target-vocabulary top-1 predicate; it never reads
functional relation annotations or mapping contents.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-scores", type=Path, required=True)
    parser.add_argument("--packed-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--relation-top-k",
        type=int,
        default=1,
        help=(
            "Export at most this many frozen open-vocabulary predicate candidates "
            "for each selected endpoint pair."
        ),
    )
    args = parser.parse_args()
    if args.relation_top_k <= 0:
        raise ValueError("relation-top-k must be positive")

    scores = json.loads(args.pair_scores.read_text(encoding="utf-8"))
    manifest = json.loads(args.packed_manifest.read_text(encoding="utf-8"))
    source_by_scene = {
        str(item["scene_id"]): item for item in manifest["scenes"]
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for scene in scores["scenes"]:
        scene_id = str(scene["scene_id"])
        source = source_by_scene[scene_id]
        source_run = Path(source["run"])
        target = args.output_root / source_run.name
        _stage_source(source_run, target)
        relations = []
        for pair in scene.get("pair_scores", []):
            pair_score = float(pair["confidence"])
            candidates = pair.get("functional_relation_candidates") or [
                {
                    "relation": pair.get("functional_relation", ""),
                    "confidence": pair.get("functional_relation_confidence", 0.0),
                    "rank": 1,
                }
            ]
            for candidate in candidates[: args.relation_top_k]:
                relation = str(candidate.get("relation", "")).strip()
                if not relation:
                    continue
                predicate_score = float(candidate.get("confidence", 0.0))
                relations.append({
                    "first_node_index": int(pair["subject_index"]),
                    "first_node_label": "predicted_node",
                    "interaction": relation,
                    "second_node_index": int(pair["object_index"]),
                    "second_node_label": "predicted_node",
                    "confidence": 0.5
                    + 0.5 * math.sqrt(max(pair_score * predicate_score, 0.0)),
                    "edge_type": "functional_chiger_open_vocabulary_transfer",
                    "source": ["functional_chiger", "public_relation_text"],
                    "evidence": {
                        "pair_score": pair_score,
                        "predicate_score": predicate_score,
                        "predicate_rank": int(candidate.get("rank", 1)),
                        "functional_subject_confidence": float(
                            pair.get("functional_subject_confidence", 0.0)
                        ),
                        "functional_object_confidence": float(
                            pair.get("functional_object_confidence", 0.0)
                        ),
                        "functional_family": str(
                            pair.get("functional_family", "unknown")
                        ),
                        "functional_family_confidence": float(
                            pair.get("functional_family_confidence", 0.0)
                        ),
                        "target_dataset_ground_truth_used": False,
                    },
                })
        functional = target / "functional"
        functional.mkdir(exist_ok=True)
        payload = {
            "relations": relations,
            "total_relations": len(relations),
            "inference_strategy": "functional_chiger_open_vocabulary_cross_dataset",
            "uses_factor_graph": False,
            "uses_qwen": False,
            "uses_target_relation_ground_truth": False,
            "uses_scene_relation_ground_truth": False,
            "uses_target_annotation_rules": False,
            "uses_target_domain_checkpoint": False,
            "uses_mapping_evaluation_during_inference": False,
            "target_domain_fitting": False,
            "relation_top_k": args.relation_top_k,
        }
        (functional / "functional_relations.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summaries.append({"scene_id": scene_id, "relations": len(relations)})
        print(f"{scene_id}: {len(relations)} relations", flush=True)

    (args.output_root / "inference_summary.json").write_text(
        json.dumps(
            {
                "method": "frozen cross-dataset open-vocabulary Functional-CHiGER",
                "scene_count": len(summaries),
                "uses_target_relation_ground_truth": False,
                "uses_scene_relation_ground_truth": False,
                "uses_target_annotation_rules": False,
                "uses_target_domain_checkpoint": False,
                "uses_mapping_evaluation_during_inference": False,
                "target_domain_fitting": False,
                "relation_top_k": args.relation_top_k,
                "scenes": summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _stage_source(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    metadata = target / "metadata.json"
    if not metadata.exists():
        shutil.copy2(source / "metadata.json", metadata)
    for relative in (
        "object_scene_graph/frame_final_objects.pkl.gz",
        "evaluation/eval_mapping_result_top_3_iou_0_1.json",
        "evaluation/eval_mapping_result_top_5_iou_0_1.json",
        "evaluation/eval_mapping_result_top_10_iou_0_1.json",
    ):
        source_file = source / relative
        if not source_file.exists():
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() and not destination.is_symlink():
            destination.symlink_to(source_file.resolve())


if __name__ == "__main__":
    main()
