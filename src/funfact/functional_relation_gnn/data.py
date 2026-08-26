"""Tensor adapters for end-to-end functional-pair CHiGER training.

Graphs are constructed from predicted mapper nodes.  Every directed non-self
pair is retained, so Qwen's category-level proposal stage cannot impose a
candidate-recall ceiling.  Ground-truth pairs are used only when packing a
declared training/evaluation split; they never enter inference features.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from funfact.relation_gnn.data import PackedRelationGraph, build_legacy_edge_geometry
from funfact.relation_gnn.model import build_reverse_edge_index

FUNCTIONAL_FAMILIES = (
    "open_close",
    "control_adjust",
    "activate_power",
    "fluid_operation",
)


def select_supervision_node_mapping(
    matching_results: Iterable[dict[str, Any]],
    *,
    mode: str = "all_semantic",
) -> dict[int, list[int]]:
    """Map GT nodes to predicted nodes for functional-edge supervision.

    ``all_semantic`` reproduces the historical weak supervision and retains
    every geometrically eligible prediction whose semantic Top-K contains the
    GT label. ``first_positive`` retains only the evaluator's final
    ``matched=true`` prediction (falling back to the first semantic match for
    old mapping files). The latter avoids turning duplicate detections at both
    endpoints into a Cartesian product of positive functional edges.
    """

    if mode not in {"all_semantic", "first_positive"}:
        raise ValueError(f"Unsupported supervision node-matching mode: {mode}")
    mapping: dict[int, list[int]] = {}
    for gt_index, result in enumerate(matching_results):
        if not bool(result.get("matched", False)):
            continue
        candidates = [
            candidate
            for candidate in result.get("candidate_detections", [])
            if bool(candidate.get("semantic_matched", False))
        ]
        if mode == "first_positive" and candidates:
            selected = next(
                (candidate for candidate in candidates if candidate.get("matched")),
                candidates[0],
            )
            candidates = [selected]
        indices = list(
            dict.fromkeys(int(candidate["object_index"]) for candidate in candidates)
        )
        if indices:
            mapping[gt_index] = indices
    return mapping


def infer_functional_families(relations: Iterable[str]) -> set[str]:
    """Map open-vocabulary source labels to deterministic functional families."""

    text = " ".join(str(value).strip().lower() for value in relations)
    families: set[str] = set()
    if any(token in text for token in ("open", "close", "cover", "uncover")):
        families.add("open_close")
    if any(
        token in text
        for token in ("control", "adjust", "setting", "temperature", "flow", "rotate")
    ):
        families.add("control_adjust")
    if any(
        token in text
        for token in ("switch", "power", "turn on", "turn off", "start", "operate", "brewing")
    ):
        families.add("activate_power")
    if any(token in text for token in ("water", "flush", "fill")):
        families.add("fluid_operation")
    return families


def build_functional_pair_graph(
    *,
    scene_id: str,
    objects: list[dict[str, Any]],
    node_semantic: torch.Tensor,
    positive_pairs: Iterable[tuple[int, int]] = (),
    positive_pair_relations: dict[tuple[int, int], Iterable[str]] | None = None,
) -> PackedRelationGraph:
    """Build an all-directed-pairs graph from predicted 3D instances."""

    node_count = len(objects)
    if node_count < 2:
        raise ValueError(f"Functional graph {scene_id} requires at least two nodes")
    if node_semantic.ndim != 2 or node_semantic.shape[0] != node_count:
        raise ValueError("node_semantic must be [N, D] and align with objects")

    centers, half_extents, point_counts = _object_geometry(objects)
    rotations = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(node_count, 1, 1)
    edge_index = torch.tensor(
        [(source, target) for source in range(node_count) for target in range(node_count) if source != target],
        dtype=torch.long,
    ).T.contiguous()
    edge_geometry = build_legacy_edge_geometry(centers, rotations, half_extents, edge_index)
    parent_index = _parent_indices(objects)
    node_geometry = _node_geometry_features(
        objects,
        centers,
        half_extents,
        point_counts,
        parent_index,
    )
    node_view_stats = _node_view_statistics(objects, point_counts)
    reverse_edge_index = build_reverse_edge_index(edge_index, node_count=node_count)
    edge_lookup = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(edge_index.T.tolist())
    }
    targets = torch.zeros(
        (edge_index.shape[1], 1 + len(FUNCTIONAL_FAMILIES)), dtype=torch.float32
    )
    relation_by_pair = positive_pair_relations or {}
    for source, target in set((int(a), int(b)) for a, b in positive_pairs):
        edge = edge_lookup.get((source, target))
        if edge is not None:
            targets[edge, 0] = 1.0
            families = infer_functional_families(relation_by_pair.get((source, target), ()))
            for family in families:
                targets[edge, 1 + FUNCTIONAL_FAMILIES.index(family)] = 1.0

    return PackedRelationGraph(
        scene_id=str(scene_id),
        node_ids=[str(index) for index in range(node_count)],
        edge_index=edge_index,
        node_semantic=torch.nn.functional.normalize(node_semantic.float(), dim=-1),
        node_geometry=node_geometry,
        edge_geometry=edge_geometry,
        node_view_stats=node_view_stats,
        parent_index=parent_index,
        reverse_edge_index=reverse_edge_index,
        relation_targets=targets,
    )


class FunctionalPairGraphDataset(Dataset[PackedRelationGraph]):
    """Load prepacked predicted-node functional graphs."""

    def __init__(
        self,
        packed_root: str | Path,
        scene_ids: Iterable[str],
        *,
        strict: bool = True,
        exact_relation_names: Iterable[str] | None = None,
    ) -> None:
        self.packed_root = Path(packed_root)
        self.exact_relation_names = tuple(
            str(name).strip() for name in (exact_relation_names or ()) if str(name).strip()
        )
        if len(self.exact_relation_names) != len(set(self.exact_relation_names)):
            raise ValueError("exact_relation_names contains duplicate labels")
        self.paths: list[Path] = []
        missing: list[str] = []
        for scene_id in scene_ids:
            path = self.packed_root / f"{scene_id}.pt"
            if path.exists():
                self.paths.append(path)
            else:
                missing.append(str(path))
        if strict and missing:
            raise FileNotFoundError(f"Missing functional graph(s): {missing[:5]}")
        if not self.paths:
            raise FileNotFoundError(f"No functional graphs found under {self.packed_root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> PackedRelationGraph:
        payload = torch.load(self.paths[index], map_location="cpu", weights_only=False)
        graph = payload.get("graph") if isinstance(payload, dict) else None
        if not isinstance(graph, PackedRelationGraph):
            raise TypeError(f"Invalid functional graph payload: {self.paths[index]}")
        if self.exact_relation_names:
            record = payload.get("record", {})
            pair_relations = record.get("positive_pair_relations", {})
            graph = append_exact_relation_targets(
                graph,
                pair_relations,
                self.exact_relation_names,
            )
        return graph


def append_exact_relation_targets(
    graph: PackedRelationGraph,
    pair_relations: dict[str | tuple[int, int], Iterable[str]],
    relation_names: Iterable[str],
) -> PackedRelationGraph:
    """Append exact FunThor predicate targets to an existing pair graph.

    Packed functional graphs historically stored only edge existence and four
    coarse functional-family targets.  This adapter keeps those tensors
    backward compatible and appends a dataset-vocabulary multi-hot target for
    supervised predicate learning.  The labels are used only by declared
    training/evaluation splits and never become model input features.
    """

    names = tuple(str(name).strip() for name in relation_names)
    if not names or any(not name for name in names):
        raise ValueError("relation_names must contain non-empty labels")
    normalized_lookup = {_normalize_relation(name): index for index, name in enumerate(names)}
    if len(normalized_lookup) != len(names):
        raise ValueError("relation_names contains duplicates after normalization")

    family_width = 1 + len(FUNCTIONAL_FAMILIES)
    if graph.relation_targets.ndim != 2 or graph.relation_targets.shape[0] != graph.num_edges:
        raise ValueError("graph relation_targets must align with graph edges")
    if graph.relation_targets.shape[1] < family_width:
        raise ValueError(
            f"functional targets require at least {family_width} columns, "
            f"got {graph.relation_targets.shape[1]}"
        )
    targets = torch.zeros(
        (graph.num_edges, family_width + len(names)),
        dtype=graph.relation_targets.dtype,
        device=graph.relation_targets.device,
    )
    targets[:, :family_width] = graph.relation_targets[:, :family_width]
    edge_lookup = {
        (int(source), int(target)): edge
        for edge, (source, target) in enumerate(graph.edge_index.T.tolist())
    }
    for raw_pair, relations in pair_relations.items():
        if isinstance(raw_pair, str):
            fields = raw_pair.split(":")
            if len(fields) != 2:
                continue
            try:
                pair = (int(fields[0]), int(fields[1]))
            except ValueError:
                continue
        elif isinstance(raw_pair, tuple) and len(raw_pair) == 2:
            pair = (int(raw_pair[0]), int(raw_pair[1]))
        else:
            continue
        edge = edge_lookup.get(pair)
        if edge is None:
            continue
        for relation in relations:
            relation_index = normalized_lookup.get(_normalize_relation(str(relation)))
            if relation_index is not None:
                targets[edge, family_width + relation_index] = 1.0

    return PackedRelationGraph(
        scene_id=graph.scene_id,
        node_ids=graph.node_ids,
        edge_index=graph.edge_index,
        node_semantic=graph.node_semantic,
        node_geometry=graph.node_geometry,
        edge_geometry=graph.edge_geometry,
        node_view_stats=graph.node_view_stats,
        parent_index=graph.parent_index,
        reverse_edge_index=graph.reverse_edge_index,
        relation_targets=targets,
    )


def _normalize_relation(value: str) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def _object_geometry(
    objects: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    centers: list[np.ndarray] = []
    half_extents: list[np.ndarray] = []
    counts: list[float] = []
    for index, item in enumerate(objects):
        points = item.get("pcd_np")
        if points is None and item.get("pcd") is not None:
            points = np.asarray(item["pcd"].points)
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(f"Node {index} has missing or empty point geometry")
        finite = points[np.isfinite(points).all(axis=1)]
        if len(finite) == 0:
            raise ValueError(f"Node {index} has no finite 3D points")
        minimum, maximum = finite.min(axis=0), finite.max(axis=0)
        centers.append((minimum + maximum) * 0.5)
        half_extents.append(np.maximum((maximum - minimum) * 0.5, 1e-4))
        counts.append(float(len(finite)))
    return (
        torch.tensor(np.stack(centers), dtype=torch.float32),
        torch.tensor(np.stack(half_extents), dtype=torch.float32),
        torch.tensor(counts, dtype=torch.float32),
    )


def _parent_indices(objects: list[dict[str, Any]]) -> torch.Tensor:
    object_by_group: dict[tuple[str, str], int] = {}
    for index, item in enumerate(objects):
        if bool(item.get("is_object", True)):
            key = (str(item.get("group_id_major")), str(item.get("group_id_minor")))
            object_by_group.setdefault(key, index)
    parents = []
    for index, item in enumerate(objects):
        if bool(item.get("is_object", True)):
            parents.append(-1)
            continue
        key = (str(item.get("group_id_major")), str(item.get("group_id_minor")))
        parent = object_by_group.get(key, -1)
        parents.append(parent if parent != index else -1)
    return torch.tensor(parents, dtype=torch.long)


def _node_geometry_features(
    objects: list[dict[str, Any]],
    centers: torch.Tensor,
    half_extents: torch.Tensor,
    point_counts: torch.Tensor,
    parent_index: torch.Tensor,
) -> torch.Tensor:
    sizes = half_extents * 2.0
    scene_min = (centers - half_extents).min(dim=0).values
    scene_max = (centers + half_extents).max(dim=0).values
    scene_size = (scene_max - scene_min).clamp_min(1e-4)
    normalized_center = (centers - scene_min) / scene_size
    normalized_size = sizes / scene_size
    volume = sizes.prod(dim=-1, keepdim=True).clamp_min(1e-12).log1p()
    points = point_counts.log1p().unsqueeze(-1) / math.log(1_000_001.0)
    detections = torch.tensor(
        [math.log1p(max(int(item.get("num_detections", 1)), 0)) / math.log(257.0) for item in objects],
        dtype=torch.float32,
    ).unsqueeze(-1)
    is_object = torch.tensor(
        [float(bool(item.get("is_object", True))) for item in objects],
        dtype=torch.float32,
    ).unsqueeze(-1)
    has_parent = (parent_index >= 0).float().unsqueeze(-1)
    sorted_sizes = sizes.sort(dim=-1).values.clamp_min(1e-4)
    aspect = torch.stack(
        [sorted_sizes[:, 2] / sorted_sizes[:, 0], sorted_sizes[:, 1] / sorted_sizes[:, 0]],
        dim=-1,
    ).log1p()
    features = torch.cat(
        [
            centers,
            sizes,
            normalized_center,
            normalized_size,
            volume,
            points,
            detections,
            is_object,
            has_parent,
            aspect,
        ],
        dim=-1,
    )
    if features.shape[1] != 19:
        raise AssertionError(f"Expected 19 node geometry features, got {features.shape[1]}")
    return torch.nan_to_num(features.float())


def _node_view_statistics(
    objects: list[dict[str, Any]], point_counts: torch.Tensor
) -> torch.Tensor:
    rows: list[list[float]] = []
    for item, points in zip(objects, point_counts.tolist(), strict=True):
        names = [str(value).strip().lower() for value in item.get("all_names", []) if str(value).strip()]
        if not names:
            names = [str(item.get("name", "unknown")).strip().lower()]
        counts = {name: names.count(name) for name in set(names)}
        probabilities = np.asarray(list(counts.values()), dtype=np.float64) / len(names)
        entropy = (
            float(-(probabilities * np.log(probabilities + 1e-12)).sum() / math.log(len(probabilities)))
            if len(probabilities) > 1
            else 0.0
        )
        dominance = max(counts.values()) / len(names)
        unique_ratio = len(counts) / len(names)
        detections = max(int(item.get("num_detections", len(names))), 0)
        rows.append(
            [
                min(1.0, math.log1p(detections) / math.log(257.0)),
                min(1.0, math.log1p(points) / math.log(1_000_001.0)),
                dominance,
                entropy,
                dominance,
                unique_ratio,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32).clamp(0.0, 1.0)
