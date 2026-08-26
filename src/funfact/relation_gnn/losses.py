"""Training objectives for CHiGER relation prediction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import CHiGEROutput


@dataclass(frozen=True)
class RelationLossConfig:
    """Weights and imbalance parameters for the multi-objective loss."""

    relation_weight: float = 1.0
    alignment_weight: float = 0.25
    existence_weight: float = 0.30
    family_weight: float = 0.15
    inverse_weight: float = 0.20
    exclusivity_weight: float = 0.10
    reliability_weight: float = 0.05
    router_balance_weight: float = 0.01
    ranking_weight: float = 0.0
    ranking_margin: float = 0.20
    ranking_hard_negatives: int = 8
    class_balance_power: float = 0.0
    max_class_weight: float = 4.0
    positive_weight: float = 4.0
    negative_focal_gamma: float = 2.0
    positive_focal_gamma: float = 0.0


def compute_relation_loss(
    output: CHiGEROutput,
    relation_targets: torch.Tensor,
    relation_text_embeddings: torch.Tensor,
    relation_family_index: torch.Tensor,
    *,
    reverse_edge_index: torch.Tensor | None = None,
    inverse_relation_index: torch.Tensor | None = None,
    mutually_exclusive_groups: tuple[tuple[int, ...], ...] = (),
    relation_class_weights: torch.Tensor | None = None,
    config: RelationLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute multi-label, open-vocabulary and logic-consistency losses.

    ``relation_targets`` is a multi-hot ``[E, R]`` matrix. Candidate edges
    without annotations remain all-zero and provide explicit no-relation
    supervision, which the released ReLaGS objective omits.
    """

    config = config or RelationLossConfig()
    if output.relation_logits is None:
        raise ValueError("Model output has no relation_logits; pass relation_text_embeddings to forward")
    logits = output.relation_logits
    targets = relation_targets.to(logits.device, dtype=logits.dtype)
    if targets.shape != logits.shape:
        raise ValueError(f"relation_targets shape {tuple(targets.shape)} != logits shape {tuple(logits.shape)}")
    if relation_family_index.shape != (logits.shape[1],):
        raise ValueError("relation_family_index has an incompatible shape")

    relation_loss = _asymmetric_focal_bce(
        logits,
        targets,
        positive_weight=config.positive_weight,
        positive_gamma=config.positive_focal_gamma,
        negative_gamma=config.negative_focal_gamma,
    )
    ranking_loss = _hard_negative_ranking_loss(
        logits,
        targets,
        margin=config.ranking_margin,
        hard_negatives=config.ranking_hard_negatives,
        class_weights=relation_class_weights,
    )
    alignment_loss = _positive_embedding_alignment(
        output.relation_embeddings,
        targets,
        relation_text_embeddings,
    )
    existence_target = targets.any(dim=1).to(logits.dtype)
    existence_loss = F.binary_cross_entropy_with_logits(
        output.existence_logits,
        existence_target,
        pos_weight=torch.as_tensor(config.positive_weight, dtype=logits.dtype, device=logits.device),
    )

    family_targets = torch.zeros_like(output.family_logits)
    family_ids = relation_family_index.to(logits.device).long()
    for relation_id in range(targets.shape[1]):
        family_targets[:, family_ids[relation_id]] = torch.maximum(
            family_targets[:, family_ids[relation_id]],
            targets[:, relation_id],
        )
    family_loss = F.binary_cross_entropy_with_logits(output.family_logits, family_targets)
    inverse_loss = _inverse_consistency_loss(
        logits,
        reverse_edge_index,
        inverse_relation_index,
    )
    exclusivity_loss = _mutual_exclusivity_loss(logits, mutually_exclusive_groups)
    reliability_loss = F.mse_loss(output.semantic_reliability, output.reliability_prior)

    mean_router = output.router_weights.mean(dim=0).clamp_min(1e-8)
    uniform = torch.full_like(mean_router, 1.0 / mean_router.numel())
    router_balance_loss = F.kl_div(mean_router.log(), uniform, reduction="sum")

    losses = {
        "relation": relation_loss,
        "ranking": ranking_loss,
        "alignment": alignment_loss,
        "existence": existence_loss,
        "family": family_loss,
        "inverse": inverse_loss,
        "exclusivity": exclusivity_loss,
        "reliability": reliability_loss,
        "router_balance": router_balance_loss,
    }
    total = (
        config.relation_weight * relation_loss
        + config.ranking_weight * ranking_loss
        + config.alignment_weight * alignment_loss
        + config.existence_weight * existence_loss
        + config.family_weight * family_loss
        + config.inverse_weight * inverse_loss
        + config.exclusivity_weight * exclusivity_loss
        + config.reliability_weight * reliability_loss
        + config.router_balance_weight * router_balance_loss
    )
    losses["total"] = total
    return total, losses


def _hard_negative_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    margin: float,
    hard_negatives: int,
    class_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Push each positive predicate above the strongest predicates on its edge.

    Unlike BCE over every unlabelled candidate edge, this objective optimizes
    the per-edge ranking measured by Predicate Recall@K. Multiple valid labels
    on one edge are excluded from one another's negative set.
    """

    positive_index = torch.nonzero(targets > 0, as_tuple=False)
    if positive_index.numel() == 0 or logits.shape[1] <= 1:
        return logits.sum() * 0.0
    negative_logits = logits.masked_fill(targets > 0, -torch.inf)
    count = min(max(int(hard_negatives), 1), logits.shape[1] - 1)
    hard = torch.topk(negative_logits, k=count, dim=1).values
    edge_ids = positive_index[:, 0]
    relation_ids = positive_index[:, 1]
    positives = logits[edge_ids, relation_ids].unsqueeze(-1)
    losses = F.softplus(hard[edge_ids] - positives + float(margin)).mean(dim=1)
    if class_weights is not None:
        weights = class_weights.to(logits.device, dtype=logits.dtype)
        if weights.shape != (logits.shape[1],):
            raise ValueError("relation_class_weights has an incompatible shape")
        losses = losses * weights[relation_ids]
    return losses.mean()


def _asymmetric_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    positive_weight: float,
    positive_gamma: float,
    negative_gamma: float,
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    positive = -targets * torch.log(probabilities.clamp_min(1e-8))
    negative = -(1.0 - targets) * torch.log((1.0 - probabilities).clamp_min(1e-8))
    if positive_gamma > 0.0:
        positive = positive * (1.0 - probabilities).pow(positive_gamma)
    if negative_gamma > 0.0:
        negative = negative * probabilities.pow(negative_gamma)
    return (positive_weight * positive + negative).mean()


def _positive_embedding_alignment(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    relation_text_embeddings: torch.Tensor,
) -> torch.Tensor:
    positive_edges = targets.any(dim=1)
    if not bool(positive_edges.any()):
        return predictions.sum() * 0.0
    bank = F.normalize(relation_text_embeddings.to(predictions.device).float(), dim=-1)
    target_embeddings = targets[positive_edges] @ bank
    target_embeddings = target_embeddings / targets[positive_edges].sum(dim=1, keepdim=True).clamp_min(1.0)
    return (1.0 - F.cosine_similarity(predictions[positive_edges], target_embeddings, dim=-1)).mean()


def _inverse_consistency_loss(
    logits: torch.Tensor,
    reverse_edge_index: torch.Tensor | None,
    inverse_relation_index: torch.Tensor | None,
) -> torch.Tensor:
    if reverse_edge_index is None or inverse_relation_index is None:
        return logits.sum() * 0.0
    reverse_edge_index = reverse_edge_index.to(logits.device).long()
    inverse_relation_index = inverse_relation_index.to(logits.device).long()
    valid_edges = (reverse_edge_index >= 0) & (
        torch.arange(logits.shape[0], device=logits.device) < reverse_edge_index
    )
    valid_relations = inverse_relation_index >= 0
    if not bool(valid_edges.any()) or not bool(valid_relations.any()):
        return logits.sum() * 0.0
    edge_ids = torch.nonzero(valid_edges, as_tuple=False).flatten()
    relation_ids = torch.nonzero(valid_relations, as_tuple=False).flatten()
    probabilities = torch.sigmoid(logits)
    forward = probabilities[edge_ids][:, relation_ids]
    inverse_ids = inverse_relation_index[relation_ids]
    backward = probabilities[reverse_edge_index[edge_ids]][:, inverse_ids]
    return F.smooth_l1_loss(forward, backward)


def _mutual_exclusivity_loss(
    logits: torch.Tensor,
    groups: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    penalties: list[torch.Tensor] = []
    for group in groups:
        valid = [index for index in group if 0 <= index < probabilities.shape[1]]
        for first_offset, first in enumerate(valid):
            for second in valid[first_offset + 1 :]:
                penalties.append((probabilities[:, first] * probabilities[:, second]).mean())
    return torch.stack(penalties).mean() if penalties else logits.sum() * 0.0
