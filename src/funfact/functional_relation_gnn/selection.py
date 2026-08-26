"""Leak-free candidate selection for functional relation inference.

The GNN produces one score for every directed instance pair. This module
applies the per-subject neighbor budget and calibrates a score cutoff on
source-validation graphs *after* that budget has been applied. Calibrating
before pruning can substantially overstate the candidate recall available to
the downstream Qwen verifier.
"""

from __future__ import annotations

from typing import TypedDict

import torch


class SelectionRecord(TypedDict):
    """Prediction tensors required for validation-only cutoff calibration."""

    scores: torch.Tensor
    targets: torch.Tensor
    edge_index: torch.Tensor
    parent_index: torch.Tensor


class SelectionCalibration(TypedDict):
    """Traceable result of source-validation cutoff calibration."""

    threshold: float
    target_recall: float
    achieved_recall: float
    max_achievable_recall: float
    selected_pairs: int
    selected_positive_pairs: int
    positive_pairs: int
    max_neighbors: int | None


def select_pairs(
    scores: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    threshold: float | None,
    max_neighbors: int | None,
    parent_index: torch.Tensor | None = None,
    preserve_parent_child: bool = True,
    preserve_siblings: bool = True,
    parent_child_direction: str = "both",
    parent_child_top_fraction: float = 1.0,
    parent_child_max_per_parent: int | None = None,
    parent_child_fraction_scope: str = "scene",
) -> torch.Tensor:
    """Select directed candidates while preserving predicted hierarchy edges.

    ``preserve_siblings`` defaults to the historical candidate-proposal
    behavior. Exact functional-predicate inference may disable it because a
    parent with many detected parts otherwise creates a dense all-sibling
    clique before the configured neighbor budget is applied.
    """

    if parent_child_direction not in {"both", "child_to_parent"}:
        raise ValueError(
            "parent_child_direction must be 'both' or 'child_to_parent'"
        )
    if not 0.0 <= parent_child_top_fraction <= 1.0:
        raise ValueError("parent_child_top_fraction must be in [0, 1]")
    if parent_child_fraction_scope not in {"scene", "parent"}:
        raise ValueError("parent_child_fraction_scope must be 'scene' or 'parent'")
    if parent_child_max_per_parent is not None and parent_child_max_per_parent <= 0:
        raise ValueError("parent_child_max_per_parent must be positive or None")
    selected = torch.zeros_like(scores, dtype=torch.bool)
    cutoff = 0.5 if threshold is None else threshold
    forced = torch.zeros_like(selected)
    if parent_index is not None:
        source, target = edge_index
        source_parent = parent_index[source]
        target_parent = parent_index[target]
        if preserve_parent_child:
            hierarchy = source_parent == target
            if parent_child_direction == "both":
                hierarchy |= target_parent == source
            hierarchy_edges = torch.nonzero(hierarchy, as_tuple=False).flatten()
            if parent_child_top_fraction < 1.0 and len(hierarchy_edges):
                fraction_selected = torch.zeros_like(hierarchy)
                if parent_child_fraction_scope == "scene":
                    groups = [hierarchy_edges]
                else:
                    parent_nodes = torch.where(source_parent == target, target, source)
                    groups = [
                        torch.nonzero(
                            hierarchy & (parent_nodes == parent), as_tuple=False
                        ).flatten()
                        for parent in torch.unique(parent_nodes[hierarchy])
                    ]
                for group_edges in groups:
                    keep_count = int(
                        torch.ceil(
                            torch.tensor(
                                len(group_edges) * parent_child_top_fraction
                            )
                        ).item()
                    )
                    ranked = torch.topk(scores[group_edges], k=keep_count).indices
                    fraction_selected[group_edges[ranked]] = True
                hierarchy = fraction_selected
            if parent_child_max_per_parent is not None and bool(hierarchy.any()):
                capped = torch.zeros_like(hierarchy)
                # Resolve both child->parent and the optional reverse direction
                # to the shared parent endpoint, then rank children locally.
                parent_nodes = torch.where(source_parent == target, target, source)
                for parent in torch.unique(parent_nodes[hierarchy]):
                    parent_edges = torch.nonzero(
                        hierarchy & (parent_nodes == parent), as_tuple=False
                    ).flatten()
                    keep = min(parent_child_max_per_parent, len(parent_edges))
                    ranked = torch.topk(scores[parent_edges], k=keep).indices
                    capped[parent_edges[ranked]] = True
                hierarchy = capped
            forced |= hierarchy
        if preserve_siblings:
            forced |= (source_parent >= 0) & (source_parent == target_parent)
    for subject in torch.unique(edge_index[0]):
        edges = torch.nonzero(edge_index[0] == subject, as_tuple=False).flatten()
        required = edges[forced[edges]]
        eligible = edges[(scores[edges] >= cutoff) & ~forced[edges]]
        if max_neighbors is not None and len(eligible) > max_neighbors:
            eligible = (
                eligible[torch.topk(scores[eligible], k=max_neighbors).indices]
                if max_neighbors
                else eligible[:0]
            )
        selected[required] = True
        selected[eligible] = True
    return selected


def calibrate_selection_threshold(
    records: list[SelectionRecord],
    *,
    desired_recall: float,
    max_neighbors: int | None,
    preserve_parent_child: bool = True,
    preserve_siblings: bool = True,
    parent_child_direction: str = "both",
    parent_child_top_fraction: float = 1.0,
    parent_child_max_per_parent: int | None = None,
    parent_child_fraction_scope: str = "scene",
) -> SelectionCalibration:
    """Choose the highest cutoff reaching recall after neighbor pruning.

    Only validation records may be supplied. If the requested recall is not
    reachable under the neighbor budget, the lowest possible cutoff is used
    and ``max_achievable_recall`` makes the shortfall explicit.
    """

    if not 0.0 < desired_recall <= 1.0:
        raise ValueError("desired_recall must be in (0, 1]")
    positive_scores = sorted(
        {
            float(score)
            for record in records
            for score in record["scores"][record["targets"] > 0].tolist()
        },
        reverse=True,
    )
    positive_total = sum(int((record["targets"] > 0).sum()) for record in records)
    if positive_total == 0:
        return {
            "threshold": 0.5,
            "target_recall": desired_recall,
            "achieved_recall": 0.0,
            "max_achievable_recall": 0.0,
            "selected_pairs": 0,
            "selected_positive_pairs": 0,
            "positive_pairs": 0,
            "max_neighbors": max_neighbors,
        }

    def evaluate(cutoff: float) -> tuple[float, int, int]:
        selected_total = 0
        selected_positive = 0
        for record in records:
            selected = select_pairs(
                record["scores"],
                record["edge_index"],
                threshold=cutoff,
                max_neighbors=max_neighbors,
                parent_index=record["parent_index"],
                preserve_parent_child=preserve_parent_child,
                preserve_siblings=preserve_siblings,
                parent_child_direction=parent_child_direction,
                parent_child_top_fraction=parent_child_top_fraction,
                parent_child_max_per_parent=parent_child_max_per_parent,
                parent_child_fraction_scope=parent_child_fraction_scope,
            )
            selected_total += int(selected.sum())
            selected_positive += int((selected & (record["targets"] > 0)).sum())
        return selected_positive / positive_total, selected_total, selected_positive

    # GNN confidences are sigmoid probabilities, so zero is a finite and
    # standards-compliant representation of a fully open threshold.
    max_recall, max_selected, max_positive = evaluate(0.0)
    if max_recall < desired_recall:
        threshold = 0.0
        achieved, selected_total, selected_positive = (
            max_recall,
            max_selected,
            max_positive,
        )
    else:
        # Recall is monotonic as the threshold moves down this list. Binary
        # search finds the highest cutoff satisfying the requested recall.
        low, high = 0, len(positive_scores) - 1
        while low < high:
            middle = (low + high) // 2
            recall, _, _ = evaluate(positive_scores[middle])
            if recall >= desired_recall:
                high = middle
            else:
                low = middle + 1
        threshold = positive_scores[low]
        achieved, selected_total, selected_positive = evaluate(threshold)

    return {
        "threshold": threshold,
        "target_recall": desired_recall,
        "achieved_recall": achieved,
        "max_achievable_recall": max_recall,
        "selected_pairs": selected_total,
        "selected_positive_pairs": selected_positive,
        "positive_pairs": positive_total,
        "max_neighbors": max_neighbors,
    }
