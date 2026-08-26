#!/usr/bin/env python3
"""Train CHiGER with leak-free scene splits and open-vocabulary relation loss."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from funfact.relation_gnn.data import (
    PackedRelationGraph,
    PackedSceneGraphDataset,
    collate_relation_graphs,
    load_relation_bank,
    load_semantic_feature_bank,
    read_scene_ids,
)
from funfact.relation_gnn.losses import RelationLossConfig, compute_relation_loss
from funfact.relation_gnn.metrics import RelationMetricAccumulator, count_directional_conflicts
from funfact.relation_gnn.model import CHiGERConfig, CHiGERRelationTransformer
from funfact.relation_gnn.vocabulary import (
    inverse_relation_indices,
    mutually_exclusive_indices,
    relation_family_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/relation_gnn.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Initialize model weights only; optimizer, scheduler, and epoch start fresh.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-scenes", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = _load_yaml(args.config)
    seed = int(raw.get("training", {}).get("seed", 0))
    _seed_everything(seed)
    data_config = raw["data"]
    train_ids = read_scene_ids(data_config["train_split_file"])
    validation_ids = (
        read_scene_ids(data_config["validation_split_file"])
        if data_config.get("validation_split_file")
        else []
    )
    test_ids = read_scene_ids(data_config["test_split_file"]) if data_config.get("test_split_file") else []
    excluded = (
        set(read_scene_ids(data_config["exclude_scenes_file"]))
        if data_config.get("exclude_scenes_file")
        else set()
    )
    train_ids = [scene for scene in train_ids if scene not in excluded and scene not in set(test_ids)]
    if bool(data_config.get("exclude_test_from_validation", True)):
        validation_ids = [scene for scene in validation_ids if scene not in set(test_ids)]
    if args.max_train_scenes > 0:
        train_ids = train_ids[: args.max_train_scenes]
    _assert_disjoint_splits(
        train_ids,
        validation_ids,
        test_ids,
        require_validation=not bool(data_config.get("allow_empty_validation", False)),
    )

    relation_names, relation_bank = load_relation_bank(data_config["relation_bank"])
    family_ids = relation_family_indices(relation_names)
    inverse_ids = inverse_relation_indices(relation_names)
    exclusive_groups = mutually_exclusive_indices(relation_names)
    none_id = next((index for index, name in enumerate(relation_names) if name.strip().lower() == "none"), -1)

    packed_directory = Path(data_config["packed_directory"])
    strict = bool(data_config.get("strict_packed_files", True))
    semantic_feature_source = str(data_config.get("semantic_feature_source", "packed_clip"))
    semantic_feature_bank = (
        load_semantic_feature_bank(data_config["semantic_feature_bank"])
        if semantic_feature_source == "node_label_clip"
        else None
    )
    dataset_options = {
        "strict": strict,
        "semantic_feature_source": semantic_feature_source,
        "semantic_feature_bank": semantic_feature_bank,
        "geometry_feature_mode": str(data_config.get("geometry_feature_mode", "packed_obb")),
    }
    train_dataset = PackedSceneGraphDataset(packed_directory, train_ids, relation_names, **dataset_options)
    validation_dataset = (
        PackedSceneGraphDataset(packed_directory, validation_ids, relation_names, **dataset_options)
        if validation_ids
        else None
    )
    test_dataset = (
        PackedSceneGraphDataset(packed_directory, test_ids, relation_names, **dataset_options)
        if test_ids
        else None
    )

    model_config = CHiGERConfig(**raw.get("model", {}))
    if relation_bank.shape[1] != model_config.relation_embedding_dim:
        raise ValueError(
            f"Relation bank dimension {relation_bank.shape[1]} does not match model "
            f"relation_embedding_dim={model_config.relation_embedding_dim}"
        )
    loss_config = RelationLossConfig(**raw.get("loss", {}))
    training = raw.get("training", {})
    requested_device = args.device or training.get("device", "cuda")
    device = torch.device(requested_device if requested_device != "cuda" or torch.cuda.is_available() else "cpu")
    relation_class_weights = _relation_class_weights(
        train_dataset,
        power=loss_config.class_balance_power,
        maximum=loss_config.max_class_weight,
    ).to(device)
    model = CHiGERRelationTransformer(model_config).to(device)
    if args.init_checkpoint is not None:
        initialization = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        incompatible = model.load_state_dict(initialization["model_state"], strict=False)
        allowed_missing_prefixes = ("geometry_relation_adapter.", "relation_adapter_scale")
        invalid_missing = [
            name for name in incompatible.missing_keys if not name.startswith(allowed_missing_prefixes)
        ]
        if invalid_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "Initialization checkpoint is incompatible: "
                f"missing={invalid_missing}, unexpected={incompatible.unexpected_keys}"
            )
    trainable_prefixes = tuple(str(value) for value in training.get("trainable_parameter_prefixes", []))
    if trainable_prefixes:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(any(name == prefix or name.startswith(prefix) for prefix in trainable_prefixes))
        if not any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError(
                "training.trainable_parameter_prefixes did not select any model parameters: "
                f"{trainable_prefixes}"
            )
    relation_bank = relation_bank.to(device)
    family_ids = family_ids.to(device)
    inverse_ids = inverse_ids.to(device)

    batch_size = int(training.get("batch_size", 4))
    workers = int(training.get("num_workers", 4))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_relation_graphs,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = (
        DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=collate_relation_graphs,
            pin_memory=device.type == "cuda",
        )
        if validation_dataset is not None
        else None
    )
    test_loader = (
        DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=collate_relation_graphs,
            pin_memory=device.type == "cuda",
        )
        if test_dataset is not None
        else None
    )

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    epochs = args.epochs or int(training.get("epochs", 80))
    warmup_epochs = int(training.get("warmup_epochs", 5))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: _warmup_cosine_multiplier(epoch, epochs, warmup_epochs),
    )
    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scheduler_state"):
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1

    output = args.output or Path(raw.get("output", {}).get("directory", "output/chiger_relation_gnn"))
    output.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "architecture": "CHiGER",
        "config": str(args.config.resolve()),
        "device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable_parameters),
        "trainable_parameter_prefixes": list(trainable_prefixes),
        "train_scenes": train_ids,
        "validation_scenes": validation_ids,
        "test_scenes": test_ids,
        "excluded_scenes": sorted(excluded),
        "relation_names": relation_names,
        "semantic_feature_source": semantic_feature_source,
        "semantic_feature_bank": str(data_config.get("semantic_feature_bank", "")),
        "geometry_feature_mode": str(data_config.get("geometry_feature_mode", "packed_obb")),
        "initialization_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "model_config": model_config.to_dict(),
        "loss_config": asdict(loss_config),
        "relation_class_weights": relation_class_weights.detach().cpu().tolist(),
        "protocol_warning": raw.get("protocol_warning", ""),
    }
    (output / "manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    print(json.dumps(run_manifest, ensure_ascii=False))

    best_metric = -math.inf
    history: list[dict[str, Any]] = []
    mixed_precision = bool(training.get("mixed_precision", True)) and device.type == "cuda"
    gradient_clip = float(training.get("gradient_clip_norm", 1.0))
    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        train_summary = _train_epoch(
            model,
            train_loader,
            optimizer,
            relation_bank,
            family_ids,
            inverse_ids,
            exclusive_groups,
            loss_config,
            relation_class_weights,
            device,
            mixed_precision=mixed_precision,
            gradient_clip=gradient_clip,
            frozen_backbone_eval=bool(training.get("frozen_backbone_eval", False)),
        )
        validation_summary = (
            evaluate(
                model,
                validation_loader,
                relation_bank,
                family_ids,
                relation_names,
                exclusive_groups,
                device,
                none_id=none_id,
                mixed_precision=mixed_precision,
            )
            if validation_loader is not None
            else {
                "R@3": 0.0,
                "R@5": 0.0,
                "mR@3": 0.0,
                "mR@5": 0.0,
                "positive_annotations": 0,
                "hits": {"R@3": 0, "R@5": 0},
                "per_relation": {},
                "directional_conflicts": 0,
                "candidate_edges": 0,
            }
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_s": time.perf_counter() - started,
            "train": train_summary,
            "validation": validation_summary,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        (output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        _save_checkpoint(
            output / "last.pt",
            epoch,
            model,
            optimizer,
            scheduler,
            relation_names,
            relation_bank,
            family_ids,
            run_manifest,
            record,
        )
        selection_name = str(training.get("selection_metric", "mR@5"))
        if selection_name == "mean_recall_composite":
            selection_metric = sum(
                float(validation_summary[name]) for name in ("R@3", "R@5", "mR@3", "mR@5")
            ) / 4.0
        else:
            selection_metric = float(validation_summary.get(selection_name, validation_summary.get("mR@5", 0.0)))
        if selection_metric > best_metric:
            best_metric = selection_metric
            _save_checkpoint(
                output / "best.pt",
                epoch,
                model,
                optimizer,
                scheduler,
                relation_names,
                relation_bank,
                family_ids,
                run_manifest,
                record,
            )

    if test_loader is not None:
        best = torch.load(output / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model_state"])
        test_summary = evaluate(
            model,
            test_loader,
            relation_bank,
            family_ids,
            relation_names,
            exclusive_groups,
            device,
            none_id=none_id,
            mixed_precision=mixed_precision,
        )
        (output / "test_metrics.json").write_text(
            json.dumps(test_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps({"test": test_summary}, ensure_ascii=False))


def _train_epoch(
    model: CHiGERRelationTransformer,
    loader: DataLoader[PackedRelationGraph],
    optimizer: torch.optim.Optimizer,
    relation_bank: torch.Tensor,
    family_ids: torch.Tensor,
    inverse_ids: torch.Tensor,
    exclusive_groups: tuple[tuple[int, ...], ...],
    loss_config: RelationLossConfig,
    relation_class_weights: torch.Tensor,
    device: torch.device,
    *,
    mixed_precision: bool,
    gradient_clip: float,
    frozen_backbone_eval: bool = False,
) -> dict[str, float]:
    # Head-only target-domain calibration should not inject stochastic dropout
    # noise into a frozen source-domain backbone. Gradients remain enabled for
    # the selected heads even when the containing model is in evaluation mode.
    if frozen_backbone_eval:
        model.eval()
    else:
        model.train()
    totals: dict[str, float] = {}
    batches = 0
    for graph in loader:
        graph = graph.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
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
            loss, terms = compute_relation_loss(
                output,
                graph.relation_targets,
                relation_bank,
                family_ids,
                reverse_edge_index=graph.reverse_edge_index,
                inverse_relation_index=inverse_ids,
                mutually_exclusive_groups=exclusive_groups,
                relation_class_weights=relation_class_weights,
                config=loss_config,
            )
        loss.backward()
        if gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        batches += 1
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
    return {name: value / max(batches, 1) for name, value in totals.items()}


@torch.inference_mode()
def evaluate(
    model: CHiGERRelationTransformer,
    loader: DataLoader[PackedRelationGraph],
    relation_bank: torch.Tensor,
    family_ids: torch.Tensor,
    relation_names: list[str],
    exclusive_groups: tuple[tuple[int, ...], ...],
    device: torch.device,
    *,
    none_id: int,
    mixed_precision: bool,
) -> dict[str, Any]:
    model.eval()
    accumulator = RelationMetricAccumulator(
        relation_names,
        top_k=(3, 5),
        exclude_relation_ids=(none_id,) if none_id >= 0 else (),
    )
    conflicts = 0
    edges = 0
    for graph in loader:
        graph = graph.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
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
    return {**accumulator.compute(), "directional_conflicts": conflicts, "candidate_edges": edges}


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: CHiGERRelationTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    relation_names: list[str],
    relation_bank: torch.Tensor,
    family_ids: torch.Tensor,
    manifest: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    torch.save(
        {
            "architecture": "CHiGER",
            "epoch": epoch,
            "model_config": model.config.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "relation_names": relation_names,
            "relation_text_embeddings": relation_bank.detach().cpu(),
            "relation_family_index": family_ids.detach().cpu(),
            "manifest": manifest,
            "metrics": metrics,
        },
        path,
    )


def _assert_disjoint_splits(
    train: list[str],
    validation: list[str],
    test: list[str],
    *,
    require_validation: bool = True,
) -> None:
    split_sets = {"train": set(train), "validation": set(validation), "test": set(test)}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_sets[first] & split_sets[second]
        if overlap:
            raise ValueError(f"Scene leakage between {first} and {second}: {sorted(overlap)[:10]}")
    if not train or (require_validation and not validation):
        raise ValueError("Train and validation splits must both be non-empty")


def _warmup_cosine_multiplier(epoch: int, epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return max((epoch + 1) / warmup_epochs, 1e-3)
    progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def _relation_class_weights(
    dataset: PackedSceneGraphDataset,
    *,
    power: float,
    maximum: float,
) -> torch.Tensor:
    """Compute bounded inverse-frequency weights from the training split only."""

    counts = torch.zeros(len(dataset.relation_names), dtype=torch.float64)
    for graph in dataset:
        counts += graph.relation_targets.sum(dim=0).double()
    observed = counts > 0
    weights = torch.ones_like(counts)
    if power > 0.0 and bool(observed.any()):
        reference = counts[observed].median()
        weights[observed] = (reference / counts[observed]).pow(float(power))
        weights[observed] = weights[observed].clamp(min=0.25, max=max(float(maximum), 0.25))
        weights[observed] /= weights[observed].mean().clamp_min(1e-12)
    return weights.float()


def _load_yaml(path: Path, *, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a training config with the same recursive ``extends`` policy as inference."""

    config_path = path.resolve()
    if config_path in stack:
        chain = " -> ".join(str(value) for value in (*stack, config_path))
        raise ValueError(f"Cyclic training config inheritance: {chain}")
    with config_path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise TypeError(f"Configuration must be a mapping: {config_path}")
    parent = value.pop("extends", None)
    parents = parent if isinstance(parent, list) else ([parent] if parent else [])
    merged: dict[str, Any] = {}
    for parent_value in parents:
        parent_path = Path(str(parent_value))
        if not parent_path.is_absolute():
            parent_path = config_path.parent / parent_path
        merged = _deep_merge(merged, _load_yaml(parent_path, stack=(*stack, config_path)))
    return _deep_merge(merged, value)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
