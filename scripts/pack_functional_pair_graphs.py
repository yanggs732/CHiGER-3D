#!/usr/bin/env python3
"""Pack predicted-node all-pairs graphs for functional CHiGER training.

The script uses mapping GT only to create labels in the packed training/eval
artifact.  Every model input feature is derived from predicted nodes, their
multi-view names, hierarchy, and 3D geometry.  Inference uses the same adapter
with an empty ``positive_pairs`` set.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import pickle
import sys
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.gt_loader import (
    FunGraph3DGroundTruthLoader,
    FunThorGroundTruthLoader,
    SceneFun3DGroundTruthLoader,
)
from funfact.functional_relation_gnn.data import (
    build_functional_pair_graph,
    select_supervision_node_mapping,
)


def _ground_truth_loader(dataset_type: str, metadata: dict):
    root_path = metadata["root_path"]
    scene = metadata["scene"]
    if dataset_type == "fungraph3d":
        return FunGraph3DGroundTruthLoader(root_path, scene)
    if dataset_type == "funthor":
        return FunThorGroundTruthLoader(root_path, scene, use_visible_subset=True)
    if dataset_type == "scenefun3d":
        return SceneFun3DGroundTruthLoader(root_path, scene, metadata["video"])
    raise ValueError(f"Unsupported dataset: {dataset_type}")


def _encode_texts(texts: list[str], model: CLIPModel, processor: CLIPProcessor, *, batch_size: int) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = processor(
            text=texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        with torch.inference_mode():
            features = model.get_text_features(**batch)
        chunks.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu())
    return torch.cat(chunks, dim=0)


def _load_objects(path: Path) -> list[dict]:
    with gzip.open(path, "rb") as handle:
        payload = pickle.load(handle)
    objects = payload.get("objects")
    if not isinstance(objects, list):
        raise TypeError(f"Expected serialized objects list in {path}")
    return objects


def _semantic_text(item: dict) -> str:
    """Build a deterministic multi-view semantic summary without GT data."""
    node_type = "object" if bool(item.get("is_object", True)) else "interactive part"
    names = list(dict.fromkeys(str(value).strip() for value in item.get("all_names", []) if str(value).strip()))[:6]
    descriptions = list(
        dict.fromkeys(str(value).strip() for value in item.get("all_descriptions", []) if str(value).strip())
    )[:3]
    fallback_description = str(item.get("description", "")).strip()
    return (
        f"{node_type}: {str(item.get('name', 'unknown')).strip()}. "
        f"Observed names: {', '.join(names) if names else 'unknown'}. "
        f"Descriptions: {' '.join(descriptions) if descriptions else fallback_description}"
    )


def _visual_descriptors(objects: list[dict], dimension: int = 384) -> torch.Tensor:
    """Load mapper DINO instance descriptors, zero-filling unavailable nodes."""
    rows: list[torch.Tensor] = []
    for item in objects:
        value = torch.as_tensor(item.get("descriptor", []), dtype=torch.float32).flatten()
        if value.numel() == dimension and bool(torch.isfinite(value).all()):
            rows.append(torch.nn.functional.normalize(value, dim=0))
        else:
            rows.append(torch.zeros(dimension, dtype=torch.float32))
    return torch.stack(rows)


def _positive_pairs(
    run: Path, topk: int, *, supervision_matching: str
) -> tuple[set[tuple[int, int]], dict[tuple[int, int], set[str]], dict]:
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):
        relations = _ground_truth_loader(metadata["dataset_type"].lower(), metadata).get_relations()
    mapping_path = run / "evaluation" / f"eval_mapping_result_top_{topk}_iou_0_1.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if supervision_matching == "functional_subject_expanded":
        subject_mapping = select_supervision_node_mapping(
            mapping["matching_results"], mode="all_semantic"
        )
        object_mapping = select_supervision_node_mapping(
            mapping["matching_results"], mode="first_positive"
        )
    else:
        subject_mapping = object_mapping = select_supervision_node_mapping(
            mapping["matching_results"], mode=supervision_matching
        )
    pairs: set[tuple[int, int]] = set()
    pair_relations: dict[str, set[str]] = {}
    node_associated = 0
    for relation in relations:
        subjects = subject_mapping.get(relation.first_node_index, [])
        objects = object_mapping.get(relation.second_node_index, [])
        if subjects and objects:
            node_associated += 1
        for subject in subjects:
            for obj in objects:
                pair = (int(subject), int(obj))
                if pair[0] == pair[1]:
                    continue
                pairs.add(pair)
                pair_relations.setdefault(f"{pair[0]}:{pair[1]}", set()).add(str(relation.relation))
    return (
        pairs,
        {tuple(map(int, key.split(":"))): set(values) for key, values in pair_relations.items()},
        {
            "gt_relation_count": len(relations),
            "node_associated_relation_count": node_associated,
            "positive_pair_count": len(pairs),
            "supervision_node_matching": supervision_matching,
            "positive_pair_relations": {key: sorted(values) for key, values in pair_relations.items()},
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("output/scene_mapping"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help=(
            "Optional existing packed-graph manifest whose exact per-scene run "
            "paths and mapping Top-K values are reused for a controlled relabeling."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/functional_pair_graphs"),
    )
    parser.add_argument(
        "--model",
        default="openai/clip-vit-base-patch16",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument(
        "--supervision-matching",
        choices=(
            "all_semantic",
            "first_positive",
            "functional_subject_expanded",
        ),
        default="all_semantic",
        help=(
            "How GT nodes map to predicted nodes when constructing training labels. "
            "first_positive prevents duplicate-detection Cartesian expansion; "
            "functional_subject_expanded retains duplicate functional-subject "
            "fragments while using one object endpoint."
        ),
    )
    args = parser.parse_args()

    topk_by_dataset = {"fungraph3d": 10, "scenefun3d": 10, "funthor": 5}
    requested = set(args.dataset) or set(topk_by_dataset)
    unknown = requested - set(topk_by_dataset)
    if unknown:
        raise ValueError(f"Unsupported datasets: {sorted(unknown)}")

    model = CLIPModel.from_pretrained(args.model, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(args.model, local_files_only=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_runs: list[tuple[str, str, Path, int]] = []
    if args.source_manifest is not None:
        source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
        for record in source_manifest.get("scenes", []):
            dataset = str(record["dataset"])
            if dataset not in requested:
                continue
            source_runs.append(
                (
                    dataset,
                    str(record["scene_id"]),
                    Path(str(record["run"])),
                    int(record.get("mapping_topk", topk_by_dataset[dataset])),
                )
            )
    else:
        for dataset in sorted(requested):
            dataset_root = args.input_root / dataset
            for run in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
                source_runs.append(
                    (
                        dataset,
                        f"{dataset}__{run.name}",
                        run,
                        topk_by_dataset[dataset],
                    )
                )

    records: list[dict] = []
    for dataset, scene_id, run, mapping_topk in source_runs:
        objects = _load_objects(run / "object_scene_graph/frame_final_objects.pkl.gz")
        names = [str(item.get("name", "unknown")) for item in objects]
        semantic_texts = [_semantic_text(item) for item in objects]
        text_semantics = _encode_texts(semantic_texts, model, processor, batch_size=args.batch_size)
        visual_semantics = _visual_descriptors(objects)
        semantics = torch.cat([text_semantics, visual_semantics], dim=-1)
        positive_pairs, positive_pair_relations, supervision = _positive_pairs(
            run,
            mapping_topk,
            supervision_matching=args.supervision_matching,
        )
        graph = build_functional_pair_graph(
            scene_id=scene_id,
            objects=objects,
            node_semantic=semantics,
            positive_pairs=positive_pairs,
            positive_pair_relations=positive_pair_relations,
        )
        record = {
            "scene_id": scene_id,
            "dataset": dataset,
            "run": str(run.resolve()),
            "mapping_topk": mapping_topk,
            "num_nodes": graph.num_nodes,
            "num_directed_pairs": graph.num_edges,
            **supervision,
        }
        torch.save(
            {
                "graph": graph,
                "record": record,
                "node_names": names,
                "semantic_texts": semantic_texts,
                "semantic_components": {
                    "clip_text_dim": int(text_semantics.shape[1]),
                    "dino_visual_dim": int(visual_semantics.shape[1]),
                },
                "positive_pairs": sorted(positive_pairs),
            },
            args.output_root / f"{scene_id}.pt",
        )
        records.append(record)
        print(
            f"[{len(records)}] {scene_id}: nodes={graph.num_nodes}, "
            f"pairs={graph.num_edges}, positives={len(positive_pairs)}",
            flush=True,
        )

    manifest = {
        "input_root": str(args.input_root.resolve()),
        "source_manifest": (str(args.source_manifest.resolve()) if args.source_manifest is not None else None),
        "clip_model": args.model,
        "semantic_features": "CLIP multi-view text summary + mapped DINO instance descriptor",
        "semantic_dim": 896,
        "uses_predicted_node_features_only": True,
        "supervision_scope": "positive pair labels in packed train/eval artifacts only",
        "supervision_node_matching": args.supervision_matching,
        "scene_count": len(records),
        "scenes": records,
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
