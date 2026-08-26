#!/usr/bin/env python3
"""Train CHiGER as an all-pairs functional endpoint proposer.

For each requested target dataset, supervision is drawn only from the other
datasets.  This cross-dataset protocol prevents target benchmark annotations
from tuning the model while preserving a fully predicted-node test path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor

from funfact.functional_relation_gnn import (
    FunctionalPairCHiGER,
    SelectionRecord,
    calibrate_selection_threshold,
    fuse_ranked_scores,
    percentile_rank,
    prototype_similarity,
    select_pairs,
)
from funfact.functional_relation_gnn.data import FUNCTIONAL_FAMILIES, FunctionalPairGraphDataset
from funfact.relation_gnn.data import PackedRelationGraph, collate_relation_graphs
from funfact.relation_gnn.model import CHiGERConfig


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-root", type=Path, default=Path("artifacts/functional_pair_graphs"))
    parser.add_argument("--target-dataset", choices=("fungraph3d", "scenefun3d", "funthor"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument(
        "--functional-pair-residual",
        action="store_true",
        help=(
            "Add a functional-specific directed endpoint residual head over "
            "local node interactions and the propagated edge embedding."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight", type=float, default=24.0)
    parser.add_argument(
        "--existence-loss",
        choices=("focal", "bce"),
        default="focal",
        help=(
            "Edge-existence objective. Weighted BCE retains gradients from "
            "cross-domain hard negatives and generally produces sparser scores."
        ),
    )
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument(
        "--object-ranking-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for ranking functional subjects that compete for the same "
            "object endpoint. This complements the historical subject-to-object loss."
        ),
    )
    parser.add_argument("--ranking-margin", type=float, default=0.25)
    parser.add_argument("--hard-negatives", type=int, default=8)
    parser.add_argument(
        "--subject-listwise-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for a per-subject multi-positive softmax retrieval loss. "
            "Unlike pairwise margins, this normalizes over every candidate object."
        ),
    )
    parser.add_argument(
        "--object-listwise-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the reverse per-object retrieval loss over candidate "
            "functional subjects."
        ),
    )
    parser.add_argument(
        "--listwise-temperature",
        type=float,
        default=1.0,
        help="Positive temperature for grouped multi-positive softmax losses.",
    )
    parser.add_argument(
        "--unlabeled-hierarchy-weight",
        type=float,
        default=1.0,
        help=(
            "Negative-loss weight for unlabeled child-to-parent edges. Values "
            "below one implement positive-unlabeled learning for sparse annotations."
        ),
    )
    parser.add_argument("--role-weight", type=float, default=0.25)
    parser.add_argument("--family-weight", type=float, default=0.25)
    parser.add_argument("--max-neighbors", type=int, default=10)
    parser.add_argument(
        "--selection-recall",
        type=float,
        default=0.90,
        help="Positive-pair recall used to calibrate the cutoff on source validation only.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--source-split-manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON file with explicit train_scenes and validation_scenes. "
            "Both lists must contain only non-target source scenes. This is used "
            "to produce leakage-free stacking/out-of-fold checkpoints."
        ),
    )
    parser.add_argument(
        "--fixed-final-checkpoint",
        action="store_true",
        help=(
            "Always use the final requested epoch instead of selecting an epoch "
            "on validation metrics. Required when validation scenes are exported "
            "as out-of-fold features for a downstream learner."
        ),
    )
    parser.add_argument(
        "--export-validation-pair-scores",
        action="store_true",
        help=(
            "Export label-blind scores for the explicit validation scenes. "
            "The export cutoff and neighbor budget are fixed CLI values and do "
            "not use validation labels."
        ),
    )
    parser.add_argument(
        "--export-score-threshold",
        type=float,
        default=0.0,
        help="Fixed score cutoff for --export-validation-pair-scores.",
    )
    parser.add_argument(
        "--export-max-neighbors",
        type=int,
        default=40,
        help="Fixed per-subject neighbor budget for validation score export.",
    )
    parser.add_argument(
        "--relation-export-top-k",
        type=int,
        default=5,
        help="Open-vocabulary predicate candidates exported per endpoint pair.",
    )
    parser.add_argument(
        "--source-validation-only",
        action="store_true",
        help=(
            "Train and select checkpoints using source-domain train/validation "
            "scenes only. Target graphs, predicates and labels are never loaded."
        ),
    )
    parser.add_argument(
        "--exact-open-vocabulary",
        action="store_true",
        help=(
            "Train a CLIP-text-conditioned exact predicate head on the source "
            "datasets and query it with the untouched target vocabulary."
        ),
    )
    parser.add_argument(
        "--relation-text-model",
        default="openai/clip-vit-base-patch16",
    )
    parser.add_argument(
        "--relation-prompt",
        default="a functional interaction described as: {relation}",
    )
    parser.add_argument("--exact-relation-weight", type=float, default=1.0)
    parser.add_argument(
        "--checkpoint-objective",
        choices=(
            "joint",
            "pair_ap",
            "pair_f1",
            "triplet_proxy",
            "triplet_top3_proxy",
        ),
        default="joint",
        help=(
            "Source-validation criterion used to save best.pt. triplet_proxy "
            "multiplies pair F1 by exact-predicate Top-1 accuracy; "
            "triplet_top3_proxy uses Top-3 for R@3/R@5 evaluation."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _args()
    if not 0.0 < args.selection_recall <= 1.0:
        raise ValueError("selection-recall must be in (0, 1]")
    if not 0.0 <= args.export_score_threshold <= 1.0:
        raise ValueError("export-score-threshold must be in [0, 1]")
    if args.export_max_neighbors <= 0 or args.relation_export_top_k <= 0:
        raise ValueError("export neighbor and relation Top-K budgets must be positive")
    if not 0.0 <= args.unlabeled_hierarchy_weight <= 1.0:
        raise ValueError("unlabeled-hierarchy-weight must be in [0, 1]")
    if args.subject_listwise_weight < 0.0 or args.object_listwise_weight < 0.0:
        raise ValueError("listwise loss weights must be non-negative")
    if args.listwise_temperature <= 0.0:
        raise ValueError("listwise-temperature must be positive")
    _seed(args.seed)
    manifest = json.loads((args.packed_root / "manifest.json").read_text(encoding="utf-8"))
    all_ids = [str(item["scene_id"]) for item in manifest["scenes"]]
    test_ids = [scene for scene in all_ids if scene.startswith(f"{args.target_dataset}__")]
    source_ids = [scene for scene in all_ids if scene not in set(test_ids)]
    train_ids, validation_ids, split_metadata = _resolve_source_split(
        source_ids,
        args.source_split_manifest,
    )
    if set(train_ids) & set(validation_ids) or (set(train_ids) | set(validation_ids)) & set(test_ids):
        raise RuntimeError("Functional CHiGER split leakage detected")

    source_relation_names = (
        _relation_vocabulary_for_scenes(manifest["scenes"], source_ids)
        if args.exact_open_vocabulary
        else []
    )
    target_relation_names = (
        _relation_vocabulary_for_scenes(manifest["scenes"], test_ids)
        if args.exact_open_vocabulary and not args.source_validation_only
        else []
    )
    source_relation_bank = (
        _encode_relation_bank(
            source_relation_names,
            model_name=args.relation_text_model,
            prompt=args.relation_prompt,
        )
        if source_relation_names
        else None
    )
    target_relation_bank = (
        _encode_relation_bank(
            target_relation_names,
            model_name=args.relation_text_model,
            prompt=args.relation_prompt,
        )
        if target_relation_names
        else None
    )
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if source_relation_bank is not None:
        source_relation_bank = source_relation_bank.to(device)
    if target_relation_bank is not None:
        target_relation_bank = target_relation_bank.to(device)
    datasets = {
        "train": FunctionalPairGraphDataset(
            args.packed_root, train_ids, exact_relation_names=source_relation_names
        ),
        "validation": FunctionalPairGraphDataset(
            args.packed_root, validation_ids, exact_relation_names=source_relation_names
        ),
    }
    if not args.source_validation_only:
        datasets["test"] = FunctionalPairGraphDataset(
            args.packed_root, test_ids, exact_relation_names=target_relation_names
        )
    semantic_dim = int(datasets["train"][0].node_semantic.shape[1])
    if any(
        int(dataset[0].node_semantic.shape[1]) != semantic_dim
        for dataset in datasets.values()
    ):
        raise ValueError("Functional graph splits use inconsistent semantic dimensions")
    model_config = CHiGERConfig(
        semantic_dim=semantic_dim,
        node_geometry_dim=19,
        edge_geometry_dim=19,
        view_stats_dim=6,
        relation_embedding_dim=512,
        hidden_dim=args.hidden_dim,
        num_heads=8,
        num_layers=args.num_layers,
        num_relation_families=len(FUNCTIONAL_FAMILIES),
        dropout=0.10,
        attention_dropout=0.05,
        family_bias_scale=0.0,
        use_cross_view_gate=True,
        use_hierarchy=True,
        use_reverse_coupling=True,
        use_local_context_fusion=True,
        use_functional_pair_residual=args.functional_pair_residual,
    )
    model = FunctionalPairCHiGER(model_config).to(device)
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=1,
            shuffle=name == "train",
            num_workers=0,
            collate_fn=collate_relation_graphs,
            pin_memory=device.type == "cuda",
        )
        for name, dataset in datasets.items()
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.learning_rate * 0.05
    )
    mixed = device.type == "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "architecture": "Functional-CHiGER all-pairs endpoint proposer",
        "target_dataset": args.target_dataset,
        "protocol": (
            "source-domain train/validation only; target graphs and labels not loaded"
            if args.source_validation_only
            else "cross-dataset supervision; target GT excluded from optimization and selection"
        ),
        "packed_root": str(args.packed_root.resolve()),
        "train_scenes": train_ids,
        "validation_scenes": validation_ids,
        "test_scenes": test_ids,
        "source_split": split_metadata,
        "fixed_final_checkpoint": bool(args.fixed_final_checkpoint),
        "epochs": args.epochs,
        "validation_pair_score_export": {
            "enabled": bool(args.export_validation_pair_scores),
            "score_threshold": args.export_score_threshold,
            "max_neighbors": args.export_max_neighbors,
            "relation_top_k": args.relation_export_top_k,
            "selection_uses_validation_labels": False,
        },
        "source_validation_only": bool(args.source_validation_only),
        "target_graphs_loaded": not args.source_validation_only,
        "target_evaluation_performed": not args.source_validation_only,
        "model_config": model_config.to_dict(),
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "positive_weight": args.positive_weight,
        "existence_loss": args.existence_loss,
        "ranking_weight": args.ranking_weight,
        "object_ranking_weight": args.object_ranking_weight,
        "ranking_margin": args.ranking_margin,
        "hard_negatives": args.hard_negatives,
        "subject_listwise_weight": args.subject_listwise_weight,
        "object_listwise_weight": args.object_listwise_weight,
        "listwise_temperature": args.listwise_temperature,
        "unlabeled_hierarchy_weight": args.unlabeled_hierarchy_weight,
        "role_weight": args.role_weight,
        "family_weight": args.family_weight,
        "functional_families": list(FUNCTIONAL_FAMILIES),
        "max_neighbors": args.max_neighbors,
        "selection_recall": args.selection_recall,
        "exact_open_vocabulary": args.exact_open_vocabulary,
        "source_relation_names": source_relation_names,
        "target_relation_names": target_relation_names,
        "relation_text_model": args.relation_text_model,
        "relation_prompt": args.relation_prompt,
        "exact_relation_weight": args.exact_relation_weight,
        "checkpoint_objective": args.checkpoint_objective,
        "seed": args.seed,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_manifest, ensure_ascii=False), flush=True)

    history: list[dict[str, Any]] = []
    best_ap = -1.0
    exact_class_weights = _exact_class_weights(
        datasets["train"], len(source_relation_names)
    ).to(device)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train = _train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            mixed=mixed,
            positive_weight=args.positive_weight,
            existence_loss=args.existence_loss,
            ranking_weight=args.ranking_weight,
            object_ranking_weight=args.object_ranking_weight,
            ranking_margin=args.ranking_margin,
            hard_negatives=args.hard_negatives,
            subject_listwise_weight=args.subject_listwise_weight,
            object_listwise_weight=args.object_listwise_weight,
            listwise_temperature=args.listwise_temperature,
            unlabeled_hierarchy_weight=args.unlabeled_hierarchy_weight,
            role_weight=args.role_weight,
            family_weight=args.family_weight,
            relation_bank=source_relation_bank,
            exact_class_weights=exact_class_weights,
            exact_relation_weight=args.exact_relation_weight,
        )
        validation = _evaluate(
            model,
            loaders["validation"],
            device,
            mixed=mixed,
            relation_bank=source_relation_bank,
            relation_names=source_relation_names,
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "elapsed_s": time.perf_counter() - started,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train,
            "validation": validation,
        }
        history.append(record)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "elapsed_s": record["elapsed_s"],
                    "learning_rate": record["learning_rate"],
                    "train_loss": train["loss"],
                    "validation_average_precision": validation[
                        "average_precision"
                    ],
                    "validation_best_f1": validation["best_f1"],
                    "validation_exact_top1": validation[
                        "exact_relation_top1_accuracy"
                    ],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        (args.output / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _save(args.output / "last.pt", model, epoch, run_manifest, record)
        checkpoint_score = _checkpoint_score(
            validation,
            objective=args.checkpoint_objective,
            has_exact_relations=bool(source_relation_names),
        )
        if args.fixed_final_checkpoint:
            if epoch == args.epochs:
                _save(args.output / "best.pt", model, epoch, run_manifest, record)
        elif checkpoint_score > best_ap:
            best_ap = checkpoint_score
            _save(args.output / "best.pt", model, epoch, run_manifest, record)

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    validation = _evaluate(
        model,
        loaders["validation"],
        device,
        mixed=mixed,
        relation_bank=source_relation_bank,
        relation_names=source_relation_names,
    )
    selection_calibration = _calibrate_selection(
        model,
        loaders["validation"],
        device,
        mixed=mixed,
        desired_recall=args.selection_recall,
        max_neighbors=args.max_neighbors,
    )
    threshold = float(selection_calibration["threshold"])
    validation_selection = _evaluate(
        model,
        loaders["validation"],
        device,
        mixed=mixed,
        threshold=threshold,
        max_neighbors=args.max_neighbors,
    )
    validation_export = None
    if args.export_validation_pair_scores:
        validation_export = _evaluate(
            model,
            loaders["validation"],
            device,
            mixed=mixed,
            threshold=args.export_score_threshold,
            max_neighbors=args.export_max_neighbors,
            export_path=args.output / "validation_pair_scores.json",
            relation_bank=source_relation_bank,
            relation_names=source_relation_names,
            preserve_parent_child=True,
            preserve_siblings=False,
            parent_child_direction="child_to_parent",
            relation_export_top_k=args.relation_export_top_k,
        )
    if args.source_validation_only:
        report = {
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "threshold_selected_on_source_validation": threshold,
            "threshold_selection": {
                "criterion": "positive_pair_recall_after_neighbor_pruning",
                "target_recall": args.selection_recall,
                "achieved_recall": selection_calibration["achieved_recall"],
                "max_achievable_recall": selection_calibration[
                    "max_achievable_recall"
                ],
                "selected_pairs": selection_calibration["selected_pairs"],
                "selected_positive_pairs": selection_calibration[
                    "selected_positive_pairs"
                ],
                "max_neighbors": args.max_neighbors,
                "uses_target_ground_truth": False,
            },
            "validation": validation,
            "validation_selection": validation_selection,
            "validation_pair_score_export": {
                "path": (
                    str((args.output / "validation_pair_scores.json").resolve())
                    if validation_export is not None
                    else None
                ),
                "score_threshold": args.export_score_threshold,
                "max_neighbors": args.export_max_neighbors,
                "relation_top_k": args.relation_export_top_k,
                "selection_uses_validation_labels": False,
            },
            "target_graphs_loaded": False,
            "target_evaluation_performed": False,
        }
        (args.output / "source_validation_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "checkpoint_epoch": report["checkpoint_epoch"],
                    "threshold_selection": report["threshold_selection"],
                    "validation": {
                        key: value
                        for key, value in validation.items()
                        if key not in {"scenes", "score_histogram"}
                    },
                    "target_evaluation_performed": False,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return
    test = _evaluate(
        model,
        loaders["test"],
        device,
        mixed=mixed,
        threshold=threshold,
        max_neighbors=args.max_neighbors,
        export_path=args.output / "test_pair_scores.json",
        relation_bank=target_relation_bank,
        relation_names=target_relation_names,
    )
    report = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "threshold_selected_on_source_validation": threshold,
        "threshold_selection": {
            "criterion": "positive_pair_recall_after_neighbor_pruning",
            "target_recall": args.selection_recall,
            "achieved_recall": selection_calibration["achieved_recall"],
            "max_achievable_recall": selection_calibration[
                "max_achievable_recall"
            ],
            "selected_pairs": selection_calibration["selected_pairs"],
            "selected_positive_pairs": selection_calibration[
                "selected_positive_pairs"
            ],
            "max_neighbors": args.max_neighbors,
            "uses_target_ground_truth": False,
        },
        "validation": validation,
        "validation_selection": validation_selection,
        "test": test,
    }
    (args.output / "test_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "checkpoint_epoch": report["checkpoint_epoch"],
                "threshold_selection": report["threshold_selection"],
                "validation_selection": report["validation_selection"],
                "test": {
                    key: value
                    for key, value in report["test"].items()
                    if key not in {"scenes", "score_histogram"}
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def _source_split(scene_ids: list[str]) -> tuple[list[str], list[str]]:
    train: list[str] = []
    validation: list[str] = []
    by_dataset: dict[str, list[str]] = {}
    for scene in scene_ids:
        by_dataset.setdefault(scene.split("__", maxsplit=1)[0], []).append(scene)
    for scenes in by_dataset.values():
        scenes = sorted(scenes)
        ranked = sorted(
            scenes,
            key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest(),
        )
        count = max(1, round(len(ranked) * 0.2))
        validation.extend(ranked[:count])
        train.extend(ranked[count:])
    return sorted(train), sorted(validation)


def _resolve_source_split(
    source_ids: list[str],
    split_manifest: Path | None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Resolve and validate the source train/validation boundary.

    Explicit manifests may intentionally leave some source scenes unused.  This
    is necessary for stacking folds: the fixed seven-scene development split is
    kept outside both the fold training set and its held-out export set.
    """

    available = set(source_ids)
    if split_manifest is None:
        train, validation = _source_split(source_ids)
        return train, validation, {
            "mode": "deterministic_source_80_20",
            "manifest": None,
            "unused_source_scenes": [],
        }
    payload = json.loads(split_manifest.read_text(encoding="utf-8"))
    train = [str(value) for value in payload.get("train_scenes", [])]
    validation = [str(value) for value in payload.get("validation_scenes", [])]
    if not train or not validation:
        raise ValueError(
            "Explicit source split requires non-empty train_scenes and "
            "validation_scenes"
        )
    if len(train) != len(set(train)) or len(validation) != len(set(validation)):
        raise ValueError("Explicit source split contains duplicate scene IDs")
    overlap = set(train) & set(validation)
    if overlap:
        raise ValueError(
            f"Explicit source train/validation overlap: {sorted(overlap)[:5]}"
        )
    unknown = (set(train) | set(validation)) - available
    if unknown:
        raise ValueError(
            "Explicit source split contains target or unknown scenes: "
            f"{sorted(unknown)[:5]}"
        )
    unused = sorted(available - set(train) - set(validation))
    return sorted(train), sorted(validation), {
        "mode": "explicit_manifest",
        "manifest": str(split_manifest.resolve()),
        "manifest_sha256": hashlib.sha256(
            split_manifest.read_bytes()
        ).hexdigest(),
        "name": str(payload.get("name", split_manifest.stem)),
        "unused_source_scenes": unused,
    }


def _forward(
    model,
    graph: PackedRelationGraph,
    relation_bank: torch.Tensor | None = None,
):
    return model(
        graph.edge_index,
        graph.node_semantic,
        graph.node_geometry,
        graph.edge_geometry,
        relation_text_embeddings=relation_bank,
        node_view_stats=graph.node_view_stats,
        parent_index=graph.parent_index,
        reverse_edge_index=graph.reverse_edge_index,
    )


def _train_epoch(
    model,
    loader,
    optimizer,
    device,
    *,
    mixed: bool,
    positive_weight: float,
    existence_loss: str,
    ranking_weight: float,
    object_ranking_weight: float,
    ranking_margin: float,
    hard_negatives: int,
    subject_listwise_weight: float,
    object_listwise_weight: float,
    listwise_temperature: float,
    unlabeled_hierarchy_weight: float,
    role_weight: float,
    family_weight: float,
    relation_bank: torch.Tensor | None,
    exact_class_weights: torch.Tensor,
    exact_relation_weight: float,
) -> dict[str, float]:
    model.train()
    totals = {
        "loss": 0.0,
        "classification": 0.0,
        "ranking": 0.0,
        "role": 0.0,
        "family": 0.0,
        "exact": 0.0,
    }
    batches = 0
    for graph in loader:
        graph = graph.to(device)
        targets = graph.relation_targets[:, 0]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
            output = _forward(model, graph, relation_bank)
            edge_weights, certain_negatives = _positive_unlabeled_edge_weights(
                targets,
                graph.edge_index,
                graph.parent_index,
                unlabeled_hierarchy_weight=unlabeled_hierarchy_weight,
            )
            if existence_loss == "bce":
                classification_per_edge = F.binary_cross_entropy_with_logits(
                    output.existence_logits,
                    targets,
                    pos_weight=torch.as_tensor(
                        positive_weight,
                        dtype=output.existence_logits.dtype,
                        device=output.existence_logits.device,
                    ),
                    reduction="none",
                )
                classification = (
                    classification_per_edge * edge_weights
                ).sum() / edge_weights.sum().clamp_min(1.0)
            else:
                classification = _focal_bce(
                    output.existence_logits,
                    targets,
                    positive_weight=positive_weight,
                )
            ranking = _subject_hard_negative_ranking(
                output.existence_logits,
                targets,
                graph.edge_index,
                margin=ranking_margin,
                hard_negatives=hard_negatives,
                eligible_negatives=certain_negatives,
            )
            object_ranking = _object_hard_negative_ranking(
                output.existence_logits,
                targets,
                graph.edge_index,
                margin=ranking_margin,
                hard_negatives=hard_negatives,
                eligible_negatives=certain_negatives,
            )
            subject_listwise = _grouped_multi_positive_softmax(
                output.existence_logits,
                targets,
                graph.edge_index[0],
                temperature=listwise_temperature,
                eligible_negatives=certain_negatives,
            )
            object_listwise = _grouped_multi_positive_softmax(
                output.existence_logits,
                targets,
                graph.edge_index[1],
                temperature=listwise_temperature,
                eligible_negatives=certain_negatives,
            )
            subject_targets, object_targets = _node_role_targets(
                targets, graph.edge_index, graph.num_nodes
            )
            role = 0.5 * (
                _focal_bce(
                    output.subject_role_logits,
                    subject_targets,
                    positive_weight=math.sqrt(positive_weight),
                )
                + _focal_bce(
                    output.object_role_logits,
                    object_targets,
                    positive_weight=math.sqrt(positive_weight),
                )
            )
            family_targets = graph.relation_targets[:, 1 : 1 + len(FUNCTIONAL_FAMILIES)]
            positive_edges = targets > 0
            if bool(positive_edges.any()):
                family = F.binary_cross_entropy_with_logits(
                    output.family_logits[positive_edges],
                    family_targets[positive_edges],
                )
            else:
                family = output.family_logits.sum() * 0.0
            exact_targets = graph.relation_targets[
                :, 1 + len(FUNCTIONAL_FAMILIES) :
            ]
            exact_labeled = exact_targets.sum(dim=-1) > 0
            if relation_bank is not None and output.relation_logits is not None:
                exact = _balanced_soft_target_loss(
                    output.relation_logits[exact_labeled],
                    exact_targets[exact_labeled],
                    exact_class_weights,
                )
            else:
                exact = output.existence_logits.sum() * 0.0
            reliability = F.mse_loss(output.semantic_reliability, output.reliability_prior)
            router = output.router_weights.mean(dim=0).clamp_min(1e-8)
            uniform = torch.full_like(router, 1.0 / router.numel())
            balance = F.kl_div(router.log(), uniform, reduction="sum")
            loss = (
                classification
                + ranking_weight * ranking
                + object_ranking_weight * object_ranking
                + subject_listwise_weight * subject_listwise
                + object_listwise_weight * object_listwise
                + role_weight * role
                + family_weight * family
                + exact_relation_weight * exact
                + 0.05 * reliability
                + 0.01 * balance
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        batches += 1
        totals["loss"] += float(loss.detach())
        totals["classification"] += float(classification.detach())
        totals["ranking"] += float(ranking.detach())
        totals.setdefault("object_ranking", 0.0)
        totals["object_ranking"] += float(object_ranking.detach())
        totals.setdefault("subject_listwise", 0.0)
        totals["subject_listwise"] += float(subject_listwise.detach())
        totals.setdefault("object_listwise", 0.0)
        totals["object_listwise"] += float(object_listwise.detach())
        totals["role"] += float(role.detach())
        totals["family"] += float(family.detach())
        totals["exact"] += float(exact.detach())
    return {key: value / max(batches, 1) for key, value in totals.items()}


def _focal_bce(logits: torch.Tensor, targets: torch.Tensor, *, positive_weight: float) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    positive = -positive_weight * targets * torch.log(probabilities.clamp_min(1e-8))
    negative = -(1.0 - targets) * probabilities.square() * torch.log(
        (1.0 - probabilities).clamp_min(1e-8)
    )
    return (positive + negative).mean()


def _balanced_soft_target_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    """Train one text-conditioned predicate scorer across source vocabularies."""

    if logits.numel() == 0:
        return logits.sum() * 0.0
    normalized = targets / targets.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = (normalized * class_weights.unsqueeze(0)).sum(dim=-1)
    per_edge = -(normalized * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
    return (per_edge * weights).sum() / weights.sum().clamp_min(1e-8)


def _exact_class_weights(
    dataset: FunctionalPairGraphDataset,
    relation_count: int,
) -> torch.Tensor:
    if relation_count == 0:
        return torch.empty(0, dtype=torch.float32)
    counts = torch.zeros(relation_count, dtype=torch.float32)
    offset = 1 + len(FUNCTIONAL_FAMILIES)
    for graph in dataset:
        counts += graph.relation_targets[:, offset:].sum(dim=0)
    observed = counts > 0
    weights = torch.ones_like(counts)
    if bool(observed.any()):
        maximum = counts[observed].max()
        weights[observed] = (maximum / counts[observed]).sqrt().clamp(max=4.0)
    return weights


def _subject_hard_negative_ranking(
    logits: torch.Tensor,
    targets: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    margin: float = 0.25,
    hard_negatives: int = 8,
    eligible_negatives: torch.Tensor | None = None,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    source = edge_index[0]
    negative_mask = targets <= 0
    if eligible_negatives is not None:
        negative_mask &= eligible_negatives
    for positive_edge in torch.nonzero(targets > 0, as_tuple=False).flatten():
        negatives = logits[(source == source[positive_edge]) & negative_mask]
        if negatives.numel() == 0:
            continue
        hard = torch.topk(negatives, k=min(hard_negatives, negatives.numel())).values
        losses.append(F.softplus(hard - logits[positive_edge] + margin).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def _object_hard_negative_ranking(
    logits: torch.Tensor,
    targets: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    margin: float = 0.25,
    hard_negatives: int = 8,
    eligible_negatives: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rank functional controls above other candidate subjects per object."""

    losses: list[torch.Tensor] = []
    target_nodes = edge_index[1]
    negative_mask = targets <= 0
    if eligible_negatives is not None:
        negative_mask &= eligible_negatives
    for positive_edge in torch.nonzero(targets > 0, as_tuple=False).flatten():
        negatives = logits[
            (target_nodes == target_nodes[positive_edge]) & negative_mask
        ]
        if negatives.numel() == 0:
            continue
        hard = torch.topk(
            negatives, k=min(hard_negatives, negatives.numel())
        ).values
        losses.append(F.softplus(hard - logits[positive_edge] + margin).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def _grouped_multi_positive_softmax(
    logits: torch.Tensor,
    targets: torch.Tensor,
    group_index: torch.Tensor,
    *,
    temperature: float = 1.0,
    eligible_negatives: torch.Tensor | None = None,
) -> torch.Tensor:
    """Maximize positive probability mass within each endpoint candidate set.

    A group is included only when it contains at least one labeled positive. All
    positives remain eligible, while uncertain negatives can be removed under
    positive-unlabeled hierarchy supervision.
    """

    positive_mask = targets > 0
    negative_mask = ~positive_mask
    if eligible_negatives is not None:
        negative_mask &= eligible_negatives
    losses: list[torch.Tensor] = []
    for group in torch.unique(group_index[positive_mask]):
        in_group = group_index == group
        positives = in_group & positive_mask
        candidates = positives | (in_group & negative_mask)
        scaled = logits[candidates].float() / temperature
        positive_scaled = logits[positives].float() / temperature
        losses.append(torch.logsumexp(scaled, dim=0) - torch.logsumexp(positive_scaled, dim=0))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def _positive_unlabeled_edge_weights(
    targets: torch.Tensor,
    edge_index: torch.Tensor,
    parent_index: torch.Tensor,
    *,
    unlabeled_hierarchy_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Downweight sparse-dataset unknown hierarchy edges without relabeling them."""

    source, target = edge_index
    child_to_parent = parent_index[source] == target
    uncertain = (targets <= 0) & child_to_parent
    weights = torch.ones_like(targets)
    weights[uncertain] = unlabeled_hierarchy_weight
    certain_negatives = ~uncertain
    return weights, certain_negatives


def _checkpoint_score(
    validation: dict[str, Any],
    *,
    objective: str,
    has_exact_relations: bool,
) -> float:
    """Compute a source-validation-only checkpoint score."""

    pair_ap = float(validation["average_precision"])
    pair_f1 = float(validation["best_f1"])
    exact_top1 = float(validation["exact_relation_top1_accuracy"])
    exact_top3 = float(validation["exact_relation_top3_accuracy"])
    if not has_exact_relations:
        exact_top1 = 1.0
        exact_top3 = 1.0
    if objective == "pair_ap":
        return pair_ap
    if objective == "pair_f1":
        return pair_f1
    if objective == "triplet_proxy":
        return pair_f1 * exact_top1
    if objective == "triplet_top3_proxy":
        return pair_f1 * exact_top3
    if objective == "joint":
        return 0.5 * pair_ap + 0.5 * exact_top1
    raise ValueError(f"Unsupported checkpoint objective: {objective}")


def _node_role_targets(
    edge_targets: torch.Tensor,
    edge_index: torch.Tensor,
    node_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive binary functional-subject/object roles from positive edges."""
    subjects = torch.zeros(node_count, dtype=edge_targets.dtype, device=edge_targets.device)
    objects = torch.zeros_like(subjects)
    positive = edge_targets > 0
    subjects[edge_index[0, positive]] = 1.0
    objects[edge_index[1, positive]] = 1.0
    return subjects, objects


@torch.inference_mode()
def _evaluate(
    model,
    loader,
    device,
    *,
    mixed: bool,
    threshold: float | None = None,
    max_neighbors: int | None = None,
    export_path: Path | None = None,
    relation_bank: torch.Tensor | None = None,
    relation_names: list[str] | None = None,
    preserve_parent_child: bool = True,
    preserve_siblings: bool = True,
    parent_child_direction: str = "both",
    parent_child_top_fraction: float = 1.0,
    parent_child_max_per_parent: int | None = None,
    parent_child_fraction_scope: str = "scene",
    prototype_bank: torch.Tensor | None = None,
    prototype_weight: float = 0.0,
    prototype_semantic_dim: int = 512,
    prototype_top_k: int = 3,
    prototype_score_cache: dict[str, torch.Tensor] | None = None,
    existence_ensemble_model: torch.nn.Module | None = None,
    existence_ensemble_weight: float = 0.0,
    existence_ensemble_models: list[torch.nn.Module] | None = None,
    predicate_selection_weight: float = 0.0,
    role_selection_weight: float = 0.0,
    relation_export_top_k: int = 1,
) -> dict[str, Any]:
    if relation_export_top_k <= 0:
        raise ValueError("relation_export_top_k must be positive")
    model.eval()
    scores: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    scene_rows: list[dict[str, Any]] = []
    family_true_positive = 0
    family_false_positive = 0
    family_false_negative = 0
    family_top1_correct = 0
    family_labeled_edges = 0
    exact_top1_correct = 0
    exact_top3_correct = 0
    exact_labeled_edges = 0
    selected_exact_top1_correct = 0
    for graph in loader:
        graph = graph.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
            output = _forward(model, graph, relation_bank)
        probability = torch.sigmoid(output.existence_logits.float()).cpu()
        if existence_ensemble_model is not None and existence_ensemble_weight > 0.0:
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=mixed
            ):
                ensemble_output = _forward(existence_ensemble_model, graph)
            ensemble_probability = torch.sigmoid(
                ensemble_output.existence_logits.float()
            ).cpu()
            probability = fuse_ranked_scores(
                probability,
                ensemble_probability,
                prototype_weight=existence_ensemble_weight,
            )
        if existence_ensemble_models:
            ranked = [percentile_rank(probability)]
            for ensemble_model in existence_ensemble_models:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=mixed
                ):
                    ensemble_output = _forward(ensemble_model, graph)
                ranked.append(
                    percentile_rank(
                        torch.sigmoid(
                            ensemble_output.existence_logits.float()
                        ).cpu()
                    )
                )
            probability = torch.stack(ranked).mean(dim=0)
        if prototype_bank is not None and prototype_weight > 0.0:
            cached = (
                prototype_score_cache.get(graph.scene_id)
                if prototype_score_cache is not None
                else None
            )
            if cached is None:
                cached = prototype_similarity(
                    graph.node_semantic,
                    graph.edge_index,
                    prototype_bank,
                    semantic_dim=prototype_semantic_dim,
                    top_k=prototype_top_k,
                ).float().cpu()
                if prototype_score_cache is not None:
                    prototype_score_cache[graph.scene_id] = cached
            probability = fuse_ranked_scores(
                probability,
                cached,
                prototype_weight=prototype_weight,
            )
        subject_role = torch.sigmoid(output.subject_role_logits.float()).cpu()
        object_role = torch.sigmoid(output.object_role_logits.float()).cpu()
        if role_selection_weight > 0.0:
            source, target_nodes = graph.edge_index.cpu()
            role_compatibility = torch.sqrt(
                subject_role[source] * object_role[target_nodes]
            )
            probability = fuse_ranked_scores(
                probability,
                role_compatibility,
                prototype_weight=role_selection_weight,
            )
        family_probability = torch.sigmoid(output.family_logits.float()).cpu()
        family_index = family_probability.argmax(dim=-1)
        target = graph.relation_targets[:, 0].cpu()
        family_target = graph.relation_targets[:, 1 : 1 + len(FUNCTIONAL_FAMILIES)].cpu()
        family_labeled = family_target.sum(dim=-1) > 0
        family_prediction = family_probability >= 0.5
        family_true_positive += int((family_prediction & (family_target > 0)).sum())
        family_false_positive += int((family_prediction & (family_target <= 0) & family_labeled[:, None]).sum())
        family_false_negative += int(((~family_prediction) & (family_target > 0)).sum())
        family_top1_correct += int(
            family_target[family_labeled]
            .gather(1, family_index[family_labeled, None])
            .sum()
        )
        family_labeled_edges += int(family_labeled.sum())
        relation_probability: torch.Tensor | None = None
        relation_index: torch.Tensor | None = None
        relation_topk_index: torch.Tensor | None = None
        exact_labeled = torch.zeros_like(target, dtype=torch.bool)
        exact_top1_mask = torch.zeros_like(target, dtype=torch.bool)
        if relation_bank is not None and output.relation_logits is not None:
            relation_probability = torch.softmax(
                output.relation_logits.float(), dim=-1
            ).cpu()
            relation_index = relation_probability.argmax(dim=-1)
            relation_topk_index = relation_probability.topk(
                k=min(relation_export_top_k, relation_probability.shape[1]),
                dim=-1,
            ).indices
            exact_target = graph.relation_targets[
                :, 1 + len(FUNCTIONAL_FAMILIES) :
            ].cpu()
            exact_labeled = exact_target.sum(dim=-1) > 0
            exact_top1_mask = (
                exact_target.gather(1, relation_index[:, None]).squeeze(1) > 0
            )
            exact_top1_correct += int(
                exact_target[exact_labeled]
                .gather(1, relation_index[exact_labeled, None])
                .sum()
            )
            top3 = relation_probability[exact_labeled].topk(
                k=min(3, relation_probability.shape[1]), dim=-1
            ).indices
            exact_top3_correct += int(
                exact_target[exact_labeled].gather(1, top3).amax(dim=-1).sum()
            )
            exact_labeled_edges += int(exact_labeled.sum())
            if predicate_selection_weight > 0.0:
                probability = fuse_ranked_scores(
                    probability,
                    relation_probability.max(dim=-1).values,
                    prototype_weight=predicate_selection_weight,
                )
        scores.append(probability)
        targets.append(target)
        selected = select_pairs(
            probability,
            graph.edge_index.cpu(),
            threshold=threshold,
            max_neighbors=max_neighbors,
            parent_index=graph.parent_index.cpu(),
            preserve_parent_child=preserve_parent_child,
            preserve_siblings=preserve_siblings,
            parent_child_direction=parent_child_direction,
            parent_child_top_fraction=parent_child_top_fraction,
            parent_child_max_per_parent=parent_child_max_per_parent,
            parent_child_fraction_scope=parent_child_fraction_scope,
        )
        positives = target > 0
        scene_selected_exact = int(
            (selected & exact_labeled & exact_top1_mask).sum()
        )
        selected_exact_top1_correct += scene_selected_exact
        scene_rows.append(
            {
                "scene_id": graph.scene_id,
                "num_pairs": graph.num_edges,
                "num_positive_pairs": int(positives.sum()),
                "selected_pairs": int(selected.sum()),
                "selected_positive_pairs": int((selected & positives).sum()),
                "selected_exact_top1_correct": scene_selected_exact,
                "exact_relation_labeled_edges": int(exact_labeled.sum()),
                "pair_scores": [
                    {
                        "subject_index": int(graph.edge_index[0, edge]),
                        "object_index": int(graph.edge_index[1, edge]),
                        "confidence": float(probability[edge]),
                        "functional_subject_confidence": float(
                            subject_role[int(graph.edge_index[0, edge])]
                        ),
                        "functional_object_confidence": float(
                            object_role[int(graph.edge_index[1, edge])]
                        ),
                        "functional_family": FUNCTIONAL_FAMILIES[
                            int(family_index[edge])
                        ],
                        "functional_family_confidence": float(
                            family_probability[edge].max()
                        ),
                        "functional_family_scores": {
                            name: float(family_probability[edge, family_offset])
                            for family_offset, name in enumerate(FUNCTIONAL_FAMILIES)
                        },
                        **(
                            {
                                "functional_relation": relation_names[
                                    int(relation_index[edge])
                                ],
                                "functional_relation_confidence": float(
                                    relation_probability[
                                        edge, int(relation_index[edge])
                                    ]
                                ),
                                "functional_relation_candidates": [
                                    {
                                        "relation": relation_names[int(index)],
                                        "confidence": float(
                                            relation_probability[edge, int(index)]
                                        ),
                                        "rank": rank + 1,
                                    }
                                    for rank, index in enumerate(
                                        relation_topk_index[edge].tolist()
                                    )
                                ],
                            }
                            if relation_probability is not None
                            and relation_index is not None
                            and relation_topk_index is not None
                            and relation_names
                            else {}
                        ),
                    }
                    for edge in torch.nonzero(selected, as_tuple=False).flatten().tolist()
                ]
                if export_path is not None
                else [],
            }
        )
    all_scores = torch.cat(scores)
    all_targets = torch.cat(targets)
    best_threshold, best_f1 = _best_f1_threshold(all_scores, all_targets)
    selected_positive = sum(item["selected_positive_pairs"] for item in scene_rows)
    selected_total = sum(item["selected_pairs"] for item in scene_rows)
    positive_total = int(all_targets.sum())
    selected_triplet_precision = (
        selected_exact_top1_correct / selected_total if selected_total else 0.0
    )
    selected_triplet_recall = (
        selected_exact_top1_correct / exact_labeled_edges
        if exact_labeled_edges
        else 0.0
    )
    metrics = {
        "average_precision": _average_precision(all_scores, all_targets),
        "best_f1": best_f1,
        "best_f1_threshold": best_threshold,
        "positive_pairs": positive_total,
        "selected_pairs": selected_total,
        "selected_positive_pairs": selected_positive,
        "selected_pair_recall": selected_positive / positive_total if positive_total else 0.0,
        "selected_pair_precision": selected_positive / selected_total if selected_total else 0.0,
        "selected_triplet_precision": selected_triplet_precision,
        "selected_triplet_recall": selected_triplet_recall,
        "selected_triplet_f1": (
            2.0
            * selected_triplet_precision
            * selected_triplet_recall
            / max(selected_triplet_precision + selected_triplet_recall, 1e-12)
        ),
        "selected_exact_top1_correct": selected_exact_top1_correct,
        "functional_family_micro_f1": (
            2 * family_true_positive
            / max(2 * family_true_positive + family_false_positive + family_false_negative, 1)
        ),
        "functional_family_top1_accuracy": (
            family_top1_correct / family_labeled_edges if family_labeled_edges else 0.0
        ),
        "functional_family_labeled_edges": family_labeled_edges,
        "exact_relation_top1_accuracy": (
            exact_top1_correct / exact_labeled_edges if exact_labeled_edges else 0.0
        ),
        "exact_relation_top3_accuracy": (
            exact_top3_correct / exact_labeled_edges if exact_labeled_edges else 0.0
        ),
        "exact_relation_labeled_edges": exact_labeled_edges,
        "score_histogram": _positive_score_histogram(all_scores, all_targets),
        "scenes": scene_rows,
    }
    if export_path is not None:
        export_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _average_precision(scores: torch.Tensor, targets: torch.Tensor) -> float:
    positives = int(targets.sum())
    if positives == 0:
        return 0.0
    order = torch.argsort(scores, descending=True)
    ranked = targets[order]
    precision = ranked.cumsum(0) / torch.arange(1, len(ranked) + 1)
    return float((precision * ranked).sum() / positives)


def _best_f1_threshold(scores: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    candidates = torch.unique(torch.quantile(scores, torch.linspace(0.50, 0.999, 128))).tolist()
    best = (0.5, 0.0)
    positives = float(targets.sum())
    for threshold in candidates:
        selected = scores >= float(threshold)
        true_positive = float(targets[selected].sum())
        precision = true_positive / max(float(selected.sum()), 1.0)
        recall = true_positive / max(positives, 1.0)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        if f1 > best[1]:
            best = (float(threshold), f1)
    return best


def _positive_score_histogram(scores: torch.Tensor, targets: torch.Tensor) -> list[float]:
    """Serialize sorted validation-positive scores for deterministic calibration."""
    positive = scores[targets > 0]
    return sorted((float(value) for value in positive.tolist()), reverse=True)


def _threshold_at_recall_from_histogram(
    positive_scores: list[float], desired_recall: float
) -> float:
    """Choose a cutoff attaining the requested recall on source validation."""
    if not positive_scores:
        return 0.5
    rank = max(0, min(len(positive_scores) - 1, math.ceil(desired_recall * len(positive_scores)) - 1))
    return float(positive_scores[rank])


def _relation_vocabulary_for_scenes(
    manifest_records: list[dict[str, Any]],
    scene_ids: list[str],
) -> list[str]:
    """Load public dataset vocabularies without reading target edge assignments."""

    wanted = set(scene_ids)
    datasets = {
        str(item["dataset"])
        for item in manifest_records
        if str(item["scene_id"]) in wanted
    }
    paths = {
        "fungraph3d": Path("datasets/FunGraph3D/all_edges.json"),
        "scenefun3d": Path("datasets/SceneFun3D_Graph/all_edges.json"),
        "funthor": Path("datasets/FunThor/dataset_unique_relations.json"),
    }
    names: list[str] = []
    seen: set[str] = set()
    for dataset in sorted(datasets):
        path = paths.get(dataset)
        if path is None or not path.exists():
            raise FileNotFoundError(f"No public relation vocabulary for {dataset}")
        for value in json.loads(path.read_text(encoding="utf-8")):
            name = str(value).strip()
            normalized = " ".join(name.casefold().replace("_", " ").split())
            if name and normalized not in seen:
                names.append(name)
                seen.add(normalized)
    return names


@torch.inference_mode()
def _encode_relation_bank(
    relation_names: list[str],
    *,
    model_name: str,
    prompt: str,
) -> torch.Tensor:
    model = CLIPModel.from_pretrained(model_name, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
    text = [prompt.format(relation=name) for name in relation_names]
    batch = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    return F.normalize(model.get_text_features(**batch).float(), dim=-1)


@torch.inference_mode()
def _calibrate_selection(
    model,
    loader,
    device,
    *,
    mixed: bool,
    desired_recall: float,
    max_neighbors: int | None,
    preserve_parent_child: bool = True,
    preserve_siblings: bool = True,
    parent_child_direction: str = "both",
    parent_child_top_fraction: float = 1.0,
    parent_child_max_per_parent: int | None = None,
    parent_child_fraction_scope: str = "scene",
):
    """Collect source-validation scores and calibrate after neighbor pruning."""

    model.eval()
    records: list[SelectionRecord] = []
    for graph in loader:
        graph = graph.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
            output = _forward(model, graph)
        records.append(
            {
                "scores": torch.sigmoid(output.existence_logits.float()).cpu(),
                "targets": graph.relation_targets[:, 0].cpu(),
                "edge_index": graph.edge_index.cpu(),
                "parent_index": graph.parent_index.cpu(),
            }
        )
    return calibrate_selection_threshold(
        records,
        desired_recall=desired_recall,
        max_neighbors=max_neighbors,
        preserve_parent_child=preserve_parent_child,
        preserve_siblings=preserve_siblings,
        parent_child_direction=parent_child_direction,
        parent_child_top_fraction=parent_child_top_fraction,
        parent_child_max_per_parent=parent_child_max_per_parent,
        parent_child_fraction_scope=parent_child_fraction_scope,
    )


def _save(path: Path, model, epoch: int, manifest: dict, metrics: dict) -> None:
    torch.save(
        {
            "architecture": "Functional-CHiGER",
            "epoch": epoch,
            "model_config": model.config.to_dict(),
            "model_state": model.state_dict(),
            "manifest": manifest,
            "metrics": metrics,
        },
        path,
    )


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
