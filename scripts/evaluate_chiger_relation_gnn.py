#!/usr/bin/env python3
"""Evaluate a trained CHiGER checkpoint on an explicit packed-scene split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from funfact.relation_gnn.data import (
    PackedSceneGraphDataset,
    collate_relation_graphs,
    load_semantic_feature_bank,
    read_scene_ids,
)
from funfact.relation_gnn.metrics import RelationMetricAccumulator, count_directional_conflicts
from funfact.relation_gnn.model import CHiGERConfig, CHiGERRelationTransformer
from funfact.relation_gnn.vocabulary import mutually_exclusive_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--packed-directory", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != "CHiGER":
        raise ValueError(f"Not a CHiGER checkpoint: {args.checkpoint}")
    relation_names = [str(value) for value in checkpoint["relation_names"]]
    relation_bank = torch.as_tensor(checkpoint["relation_text_embeddings"], dtype=torch.float32, device=device)
    family_ids = torch.as_tensor(checkpoint["relation_family_index"], dtype=torch.long, device=device)
    model = CHiGERRelationTransformer(CHiGERConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    checkpoint_manifest = dict(checkpoint.get("manifest", {}))
    semantic_feature_source = str(checkpoint_manifest.get("semantic_feature_source", "packed_clip"))
    semantic_feature_bank_path = str(checkpoint_manifest.get("semantic_feature_bank", ""))
    dataset = PackedSceneGraphDataset(
        args.packed_directory,
        read_scene_ids(args.split_file),
        relation_names,
        strict=True,
        semantic_feature_source=semantic_feature_source,
        semantic_feature_bank=(
            load_semantic_feature_bank(semantic_feature_bank_path)
            if semantic_feature_source == "node_label_clip"
            else None
        ),
        geometry_feature_mode=str(checkpoint_manifest.get("geometry_feature_mode", "packed_obb")),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_relation_graphs,
        pin_memory=device.type == "cuda",
    )
    none_id = next((index for index, name in enumerate(relation_names) if name.strip().lower() == "none"), -1)
    accumulator = RelationMetricAccumulator(
        relation_names,
        top_k=(3, 5),
        exclude_relation_ids=(none_id,) if none_id >= 0 else (),
    )
    exclusive_groups = mutually_exclusive_indices(relation_names)
    conflicts = 0
    edges = 0
    started = time.perf_counter()
    for graph in loader:
        graph = graph.to(device)
        output = model(
            graph.edge_index,
            graph.node_semantic,
            graph.node_geometry,
            graph.edge_geometry,
            relation_text_embeddings=relation_bank,
            relation_family_index=family_ids,
            node_view_stats=graph.node_view_stats,
            parent_index=graph.parent_index,
            reverse_edge_index=graph.reverse_edge_index,
        )
        assert output.relation_logits is not None
        accumulator.update(output.relation_logits, graph.relation_targets, output.existence_logits)
        conflicts += count_directional_conflicts(output.relation_logits, exclusive_groups)
        edges += graph.num_edges
    elapsed = time.perf_counter() - started
    report = {
        "architecture": "CHiGER",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "input_adapter": {
            "semantic_feature_source": semantic_feature_source,
            "semantic_feature_bank": semantic_feature_bank_path,
            "geometry_feature_mode": str(
                checkpoint_manifest.get("geometry_feature_mode", "packed_obb")
            ),
        },
        "split_file": str(args.split_file),
        "scene_ids": read_scene_ids(args.split_file),
        "metrics": {
            **accumulator.compute(),
            "directional_conflicts": conflicts,
            "candidate_edges": edges,
        },
        "runtime": {
            "total_s": elapsed,
            "mean_scene_s": elapsed / len(dataset),
            "edges_per_s": edges / max(elapsed, 1e-12),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
