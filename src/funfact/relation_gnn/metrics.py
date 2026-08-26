"""Recall, calibration and consistency metrics for relation GNN experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class RelationMetricAccumulator:
    relation_names: list[str]
    top_k: tuple[int, ...] = (3, 5)
    exclude_relation_ids: tuple[int, ...] = ()
    hits: dict[int, int] = field(default_factory=dict)
    positives: int = 0
    class_hits: dict[int, dict[int, int]] = field(default_factory=dict)
    class_positives: dict[int, int] = field(default_factory=dict)
    existence_tp: int = 0
    existence_fp: int = 0
    existence_fn: int = 0

    def __post_init__(self) -> None:
        self.hits = {value: 0 for value in self.top_k}
        self.class_hits = {value: {} for value in self.top_k}

    @torch.inference_mode()
    def update(
        self,
        relation_logits: torch.Tensor,
        relation_targets: torch.Tensor,
        existence_logits: torch.Tensor,
    ) -> None:
        logits = relation_logits.detach().float().cpu()
        targets = relation_targets.detach().bool().cpu()
        if logits.shape != targets.shape:
            raise ValueError("Metric logits and targets have incompatible shapes")
        for relation_id in self.exclude_relation_ids:
            if 0 <= relation_id < targets.shape[1]:
                targets[:, relation_id] = False
        max_k = min(max(self.top_k), logits.shape[1])
        ranking = torch.topk(logits, k=max_k, dim=1).indices
        for edge_id, relation_id in torch.nonzero(targets, as_tuple=False).tolist():
            self.positives += 1
            self.class_positives[relation_id] = self.class_positives.get(relation_id, 0) + 1
            for value in self.top_k:
                hit = relation_id in ranking[edge_id, : min(value, max_k)].tolist()
                if hit:
                    self.hits[value] += 1
                    per_class = self.class_hits[value]
                    per_class[relation_id] = per_class.get(relation_id, 0) + 1

        predicted_existence = existence_logits.detach().float().cpu().sigmoid() >= 0.5
        target_existence = targets.any(dim=1)
        self.existence_tp += int((predicted_existence & target_existence).sum())
        self.existence_fp += int((predicted_existence & ~target_existence).sum())
        self.existence_fn += int((~predicted_existence & target_existence).sum())

    def compute(self) -> dict[str, object]:
        recall = {f"R@{value}": self.hits[value] / max(self.positives, 1) for value in self.top_k}
        mean_recall: dict[str, float] = {}
        per_relation: dict[str, dict[str, float | int]] = {}
        valid_classes = sorted(self.class_positives)
        for value in self.top_k:
            recalls = [
                self.class_hits[value].get(relation_id, 0) / self.class_positives[relation_id]
                for relation_id in valid_classes
            ]
            mean_recall[f"mR@{value}"] = sum(recalls) / max(len(recalls), 1)
        for relation_id in valid_classes:
            per_relation[self.relation_names[relation_id]] = {
                "positives": self.class_positives[relation_id],
                **{
                    f"R@{value}": self.class_hits[value].get(relation_id, 0)
                    / self.class_positives[relation_id]
                    for value in self.top_k
                },
            }
        precision = self.existence_tp / max(self.existence_tp + self.existence_fp, 1)
        existence_recall = self.existence_tp / max(self.existence_tp + self.existence_fn, 1)
        f1 = 2.0 * precision * existence_recall / max(precision + existence_recall, 1e-12)
        return {
            **recall,
            **mean_recall,
            "positive_annotations": self.positives,
            "hits": {f"R@{value}": self.hits[value] for value in self.top_k},
            "existence_precision": precision,
            "existence_recall": existence_recall,
            "existence_f1": f1,
            "per_relation": per_relation,
        }


def count_directional_conflicts(
    relation_logits: torch.Tensor,
    mutually_exclusive_groups: tuple[tuple[int, ...], ...],
    *,
    threshold: float = 0.5,
) -> int:
    probabilities = relation_logits.detach().float().sigmoid()
    conflicts = 0
    for group in mutually_exclusive_groups:
        if group:
            conflicts += int((probabilities[:, list(group)] >= threshold).sum(dim=1).gt(1).sum())
    return conflicts
