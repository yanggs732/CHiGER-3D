"""Data adapters for training CHiGER on packed 3DSSG/ReLaGS scenes."""

from __future__ import annotations

import math
import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import build_reverse_edge_index


@dataclass
class PackedRelationGraph:
    """One tensorized scene with explicit multi-label relation targets."""

    scene_id: str
    node_ids: list[str]
    edge_index: torch.Tensor
    node_semantic: torch.Tensor
    node_geometry: torch.Tensor
    edge_geometry: torch.Tensor
    node_view_stats: torch.Tensor
    parent_index: torch.Tensor
    reverse_edge_index: torch.Tensor
    relation_targets: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.node_semantic.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to(self, device: torch.device | str) -> PackedRelationGraph:
        return PackedRelationGraph(
            scene_id=self.scene_id,
            node_ids=self.node_ids,
            edge_index=self.edge_index.to(device),
            node_semantic=self.node_semantic.to(device),
            node_geometry=self.node_geometry.to(device),
            edge_geometry=self.edge_geometry.to(device),
            node_view_stats=self.node_view_stats.to(device),
            parent_index=self.parent_index.to(device),
            reverse_edge_index=self.reverse_edge_index.to(device),
            relation_targets=self.relation_targets.to(device),
        )


class PackedSceneGraphDataset(Dataset[PackedRelationGraph]):
    """Load packed scenes without importing the ReLaGS training package.

    Unlike the released ``Scan3RDataset``, this adapter never appends the
    validation split implicitly. Train/evaluation overlap is checked by the
    training entry point before this dataset is constructed.
    """

    def __init__(
        self,
        packed_directory: str | Path,
        scene_ids: Iterable[str],
        relation_names: list[str],
        *,
        strict: bool = True,
        semantic_feature_source: str = "packed_clip",
        semantic_feature_bank: dict[str, torch.Tensor] | None = None,
        geometry_feature_mode: str = "packed_obb",
    ) -> None:
        self.packed_directory = Path(packed_directory)
        self.relation_names = list(relation_names)
        self.relation_lookup = {normalize_relation_name(name): index for index, name in enumerate(relation_names)}
        self.semantic_feature_source = str(semantic_feature_source)
        self.semantic_feature_bank = semantic_feature_bank
        self.geometry_feature_mode = str(geometry_feature_mode).strip().lower()
        if self.semantic_feature_source not in {"packed_clip", "node_label_clip"}:
            raise ValueError("semantic_feature_source must be packed_clip or node_label_clip")
        if self.semantic_feature_source == "node_label_clip" and not self.semantic_feature_bank:
            raise ValueError("node_label_clip requires a non-empty semantic_feature_bank")
        if self.geometry_feature_mode not in {"packed_obb", "aabb_identity"}:
            raise ValueError("geometry_feature_mode must be packed_obb or aabb_identity")
        self.paths: list[Path] = []
        missing: list[Path] = []
        for scene_id in scene_ids:
            path = self.packed_directory / f"{str(scene_id).strip()}.pkl"
            if path.exists():
                self.paths.append(path)
            else:
                missing.append(path)
        if strict and missing:
            preview = ", ".join(str(path) for path in missing[:5])
            raise FileNotFoundError(f"Missing {len(missing)} packed scene(s), including: {preview}")
        if not self.paths:
            raise FileNotFoundError(f"No packed scenes found in {self.packed_directory}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> PackedRelationGraph:
        path = self.paths[index]
        with path.open("rb") as handle:
            sample = pickle.load(handle)  # noqa: S301 - trusted local benchmark artifact
        if not isinstance(sample, dict):
            raise TypeError(f"Packed scene {path} is not a mapping")
        return packed_sample_to_graph(
            sample,
            path.stem,
            self.relation_names,
            self.relation_lookup,
            semantic_feature_source=self.semantic_feature_source,
            semantic_feature_bank=self.semantic_feature_bank,
            geometry_feature_mode=self.geometry_feature_mode,
        )


def packed_sample_to_graph(
    sample: dict[str, Any],
    scene_id: str,
    relation_names: list[str],
    relation_lookup: dict[str, int] | None = None,
    *,
    semantic_feature_source: str = "packed_clip",
    semantic_feature_bank: dict[str, torch.Tensor] | None = None,
    geometry_feature_mode: str = "packed_obb",
) -> PackedRelationGraph:
    """Convert one ReLaGS packed dictionary without using GT hierarchy as input."""

    relation_lookup = relation_lookup or {
        normalize_relation_name(name): index for index, name in enumerate(relation_names)
    }
    required = {"node_id", "node_clip_feat", "node_geo_feat", "neighbor_edge_index", "obbs", "rel_gt"}
    missing = required - set(sample)
    if missing:
        raise KeyError(f"Packed scene {scene_id} misses fields: {sorted(missing)}")

    node_ids = [str(value) for value in sample["node_id"]]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError(f"Packed scene {scene_id} contains duplicate node IDs")
    if semantic_feature_source == "packed_clip":
        node_semantic = torch.as_tensor(sample["node_clip_feat"], dtype=torch.float32)
    elif semantic_feature_source == "node_label_clip":
        if not semantic_feature_bank:
            raise ValueError("node_label_clip requires a non-empty semantic_feature_bank")
        node_labels = sample.get("node_gt", {})
        if not isinstance(node_labels, dict):
            raise TypeError(f"Packed scene {scene_id} has no node_gt label mapping")
        vectors: list[torch.Tensor] = []
        missing_labels: list[str] = []
        for node_id in node_ids:
            label = str(node_labels.get(node_id, node_labels.get(_maybe_int(node_id), "unknown")))
            vector = semantic_feature_bank.get(normalize_semantic_label(label))
            if vector is None:
                missing_labels.append(label)
                continue
            vectors.append(vector)
        if missing_labels:
            preview = ", ".join(sorted(set(missing_labels))[:5])
            raise KeyError(f"Semantic feature bank misses labels in {scene_id}: {preview}")
        node_semantic = torch.stack(vectors).to(dtype=torch.float32)
    else:
        raise ValueError("semantic_feature_source must be packed_clip or node_label_clip")
    edge_index = torch.as_tensor(sample["neighbor_edge_index"], dtype=torch.long).T.contiguous()
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Packed scene {scene_id} has invalid neighbor_edge_index")
    centers, rotations, extents = [torch.as_tensor(value, dtype=torch.float32) for value in sample["obbs"]]
    geometry_feature_mode = str(geometry_feature_mode).strip().lower()
    if geometry_feature_mode == "packed_obb":
        node_geometry = torch.as_tensor(sample["node_geo_feat"], dtype=torch.float32)
    elif geometry_feature_mode == "aabb_identity":
        # Predicted end-to-end instances generally expose an AABB but no OBB
        # orientation.  Training this variant from the exact same information
        # removes the train/inference OBB-domain mismatch without consulting
        # any target-scene annotation.
        extents = torch.bmm(rotations.abs(), extents.unsqueeze(-1)).squeeze(-1)
        rotations = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(len(centers), 1, 1)
        node_geometry = build_legacy_node_geometry(centers, rotations, extents)
    else:
        raise ValueError("geometry_feature_mode must be packed_obb or aabb_identity")
    edge_geometry = build_legacy_edge_geometry(centers, rotations, extents, edge_index)
    node_view_stats = _node_view_statistics(sample, node_ids)
    parent_index = explicit_parent_index(sample, node_ids)
    reverse_edge_index = build_reverse_edge_index(edge_index, node_count=len(node_ids))
    relation_targets = build_relation_targets(
        sample["rel_gt"],
        node_ids,
        edge_index,
        relation_lookup,
        len(relation_names),
    )
    return PackedRelationGraph(
        scene_id=str(scene_id),
        node_ids=node_ids,
        edge_index=edge_index,
        node_semantic=node_semantic,
        node_geometry=node_geometry,
        edge_geometry=edge_geometry,
        node_view_stats=node_view_stats,
        parent_index=parent_index,
        reverse_edge_index=reverse_edge_index,
        relation_targets=relation_targets,
    )


def _node_view_statistics(sample: dict[str, Any], node_ids: list[str]) -> torch.Tensor:
    """Load explicit predicted-node statistics or derive legacy view summaries.

    Predicted FunFact nodes already expose the six reliability values consumed
    by CHiGER at inference time.  Preserving those values in a supervised
    predicted-node training pack avoids silently replacing them with the
    legacy ReLaGS ``original_clip_node_dict`` convention.  Historical packed
    3DSSG scenes continue to use the original deterministic derivation.
    """

    explicit = sample.get("node_view_stats")
    if explicit is None:
        return build_cross_view_statistics(sample.get("original_clip_node_dict"), node_ids)
    values = torch.as_tensor(explicit, dtype=torch.float32)
    expected = (len(node_ids), 6)
    if values.shape != expected:
        raise ValueError(f"Explicit node_view_stats has shape {tuple(values.shape)}, expected {expected}")
    if not torch.isfinite(values).all():
        raise ValueError("Explicit node_view_stats contains non-finite values")
    return values.clamp(0.0, 1.0)


def build_cross_view_statistics(
    original_clip_node_dict: dict[Any, Any] | None,
    node_ids: list[str],
) -> torch.Tensor:
    """Build six deterministic reliability statistics in ``[0, 1]``.

    Columns are normalized view count, total visual support, largest-view
    dominance, support entropy, mean feature consistency and feature
    dispersion. No category or relation ground truth is used.
    """

    rows: list[list[float]] = []
    source = original_clip_node_dict or {}
    for node_id in node_ids:
        item = source.get(node_id, source.get(_maybe_int(node_id), {}))
        if not isinstance(item, dict):
            item = {}
        pixels = np.asarray(item.get("pixel_nums", []), dtype=np.float64).reshape(-1)
        pixels = pixels[np.isfinite(pixels) & (pixels > 0)]
        view_count = len(pixels)
        count_score = min(1.0, math.log1p(view_count) / math.log(65.0))
        total_score = min(1.0, math.log1p(float(pixels.sum())) / math.log(10_000_001.0)) if view_count else 0.0
        dominance = float(pixels.max() / pixels.sum()) if view_count else 1.0
        if view_count > 1:
            probabilities = pixels / pixels.sum()
            entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum() / math.log(view_count))
        else:
            entropy = 0.0

        features = torch.as_tensor(item.get("feats", torch.empty((0, 1))), dtype=torch.float32)
        if features.ndim == 2 and features.shape[0] > 0:
            features = torch.nn.functional.normalize(torch.nan_to_num(features), dim=-1)
            centroid = torch.nn.functional.normalize(features.mean(dim=0, keepdim=True), dim=-1)
            cosines = (features @ centroid.T).squeeze(-1).clamp(-1.0, 1.0)
            consistency = float(((cosines.mean() + 1.0) * 0.5).clamp(0.0, 1.0))
            dispersion = float(cosines.std(unbiased=False).clamp(0.0, 1.0))
        else:
            consistency = 0.0
            dispersion = 1.0
        rows.append([count_score, total_score, dominance, entropy, consistency, dispersion])
    return torch.tensor(rows, dtype=torch.float32)


def explicit_parent_index(sample: dict[str, Any], node_ids: list[str]) -> torch.Tensor:
    """Read only upstream hierarchy fields; never infer parents from GT edges."""

    raw = sample.get("parent_index")
    if raw is not None:
        parent = torch.as_tensor(raw, dtype=torch.long).reshape(-1)
        if parent.shape != (len(node_ids),):
            raise ValueError("parent_index has an incompatible length")
        return parent
    parent_ids = sample.get("parent_ids")
    if parent_ids is None:
        return torch.full((len(node_ids),), -1, dtype=torch.long)
    if len(parent_ids) != len(node_ids):
        raise ValueError("parent_ids has an incompatible length")
    lookup = {node_id: index for index, node_id in enumerate(node_ids)}
    return torch.tensor(
        [lookup.get(str(parent_id), -1) if parent_id is not None else -1 for parent_id in parent_ids],
        dtype=torch.long,
    )


def build_relation_targets(
    relation_annotations: Iterable[Any],
    node_ids: list[str],
    edge_index: torch.Tensor,
    relation_lookup: dict[str, int],
    relation_count: int,
) -> torch.Tensor:
    """Construct multi-hot targets; unlabeled candidate edges remain negatives."""

    node_lookup = {node_id: index for index, node_id in enumerate(node_ids)}
    edge_lookup = {
        (int(source), int(target)): index for index, (source, target) in enumerate(edge_index.T.tolist())
    }
    targets = torch.zeros((edge_index.shape[1], relation_count), dtype=torch.float32)
    for annotation in relation_annotations:
        if not isinstance(annotation, (list, tuple)) or len(annotation) < 4:
            continue
        source = node_lookup.get(str(annotation[0]))
        target = node_lookup.get(str(annotation[1]))
        relation = relation_lookup.get(normalize_relation_name(str(annotation[3])))
        if source is None or target is None or relation is None:
            continue
        edge = edge_lookup.get((source, target))
        if edge is not None:
            targets[edge, relation] = 1.0
    return targets


def build_legacy_edge_geometry(
    centers: torch.Tensor,
    rotations: torch.Tensor,
    extents: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Reproduce the 19-D ReLaGS geometry convention for fair comparison."""

    source, target = edge_index
    delta_center = centers[target] - centers[source]
    distance = delta_center.norm(dim=-1, keepdim=True)
    direction = delta_center / (distance + 1e-6)
    source_rotation, target_rotation = rotations[source], rotations[target]
    axis_alignment = torch.stack(
        [
            (source_rotation[:, :, 0] * target_rotation[:, :, 0]).sum(-1),
            (source_rotation[:, :, 1] * target_rotation[:, :, 1]).sum(-1),
            (source_rotation[:, :, 2] * target_rotation[:, :, 2]).sum(-1),
        ],
        dim=-1,
    )
    source_extent, target_extent = extents[source], extents[target]
    size_ratio = target_extent / (source_extent + 1e-6)
    volume_difference = (
        torch.log(target_extent.prod(-1) + 1e-6) - torch.log(source_extent.prod(-1) + 1e-6)
    ).unsqueeze(-1)
    source_transpose = source_rotation.transpose(1, 2)
    local_delta = (source_transpose @ delta_center.unsqueeze(-1)).squeeze(-1)
    relative_axes = torch.abs(source_transpose @ target_rotation)
    expansion = source_extent + (relative_axes @ target_extent.unsqueeze(-1)).squeeze(-1)
    separation = torch.clamp(torch.abs(local_delta) - expansion, min=0.0)
    obb_gap = separation.norm(dim=-1, keepdim=True)
    vertical_offset = delta_center[:, 2:3]
    axis_overlap = torch.clamp(
        1.0 - separation / (source_extent + target_extent + 1e-6),
        0.0,
        1.0,
    )
    return torch.cat(
        [
            delta_center,
            distance,
            direction,
            axis_alignment,
            size_ratio,
            volume_difference,
            obb_gap,
            vertical_offset,
            axis_overlap,
        ],
        dim=-1,
    )


def build_legacy_node_geometry(
    centers: torch.Tensor,
    rotations: torch.Tensor,
    extents: torch.Tensor,
) -> torch.Tensor:
    """Build the 19-D ReLaGS node geometry from explicit box tensors."""

    log_extents = torch.log(extents.clamp_min(1e-6))
    ratios = torch.stack(
        [
            extents[:, 0] / (extents[:, 1] + 1e-6),
            extents[:, 1] / (extents[:, 2] + 1e-6),
            extents[:, 0] / (extents[:, 2] + 1e-6),
        ],
        dim=-1,
    )
    volume = 8.0 * extents.prod(dim=-1, keepdim=True)
    orientation = torch.cat([rotations[:, :, 0], rotations[:, :, 1]], dim=-1)
    return torch.cat([centers, extents, log_extents, ratios, volume, orientation], dim=-1)


def collate_relation_graphs(graphs: list[PackedRelationGraph]) -> PackedRelationGraph:
    """Batch disjoint scene graphs while preserving reverse and parent indices."""

    if not graphs:
        raise ValueError("Cannot collate an empty graph list")
    node_offset = 0
    edge_offset = 0
    edge_indices: list[torch.Tensor] = []
    parent_indices: list[torch.Tensor] = []
    reverse_indices: list[torch.Tensor] = []
    node_ids: list[str] = []
    for graph in graphs:
        edge_indices.append(graph.edge_index + node_offset)
        parent = graph.parent_index.clone()
        parent[parent >= 0] += node_offset
        parent_indices.append(parent)
        reverse = graph.reverse_edge_index.clone()
        reverse[reverse >= 0] += edge_offset
        reverse_indices.append(reverse)
        node_ids.extend(f"{graph.scene_id}:{node_id}" for node_id in graph.node_ids)
        node_offset += graph.num_nodes
        edge_offset += graph.num_edges
    return PackedRelationGraph(
        scene_id="+".join(graph.scene_id for graph in graphs),
        node_ids=node_ids,
        edge_index=torch.cat(edge_indices, dim=1),
        node_semantic=torch.cat([graph.node_semantic for graph in graphs]),
        node_geometry=torch.cat([graph.node_geometry for graph in graphs]),
        edge_geometry=torch.cat([graph.edge_geometry for graph in graphs]),
        node_view_stats=torch.cat([graph.node_view_stats for graph in graphs]),
        parent_index=torch.cat(parent_indices),
        reverse_edge_index=torch.cat(reverse_indices),
        relation_targets=torch.cat([graph.relation_targets for graph in graphs]),
    )


def read_scene_ids(path: str | Path) -> list[str]:
    values = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [value for value in values if value and not value.startswith("#")]


def load_relation_bank(path: str | Path) -> tuple[list[str], torch.Tensor]:
    with np.load(path, allow_pickle=False) as data:
        names = [str(value) for value in data["relationship_names"].tolist()]
        features = torch.from_numpy(np.asarray(data["features"], dtype=np.float32))
    if features.ndim != 2 or len(names) != features.shape[0]:
        raise ValueError(f"Invalid relation bank: {path}")
    return names, torch.nn.functional.normalize(features, dim=-1)


def load_semantic_feature_bank(path: str | Path) -> dict[str, torch.Tensor]:
    """Load normalized category-text CLIP features keyed by canonical label."""

    with np.load(path, allow_pickle=False) as data:
        labels = [str(value) for value in data["labels"].tolist()]
        features = torch.from_numpy(np.asarray(data["features"], dtype=np.float32))
    if features.ndim != 2 or len(labels) != features.shape[0]:
        raise ValueError(f"Invalid semantic feature bank: {path}")
    features = torch.nn.functional.normalize(features, dim=-1)
    result: dict[str, torch.Tensor] = {}
    for label, feature in zip(labels, features, strict=True):
        key = normalize_semantic_label(label)
        if key in result:
            raise ValueError(f"Duplicate semantic label after normalization: {label}")
        result[key] = feature
    return result


def normalize_relation_name(value: str) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").replace("-", " ").split())


def normalize_semantic_label(value: str) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def _maybe_int(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value
