"""Domain-robust semantic prototypes for directed functional pairs.

The prototype branch is deliberately non-parametric. It stores normalized
CLIP endpoint descriptors from positive source-training edges and scores a new
directed pair by its nearest source prototypes. No target annotation or
target-specific optimization is involved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def directed_pair_descriptors(
    node_semantic: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    semantic_dim: int = 512,
) -> torch.Tensor:
    """Return unit-normalized ``[subject CLIP, object CLIP]`` descriptors."""

    if node_semantic.ndim != 2:
        raise ValueError("node_semantic must be a two-dimensional tensor")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if not 0 < semantic_dim <= node_semantic.shape[1]:
        raise ValueError("semantic_dim must fit within node_semantic")
    semantic = F.normalize(node_semantic[:, :semantic_dim].float(), dim=-1)
    source, target = edge_index
    return F.normalize(
        torch.cat([semantic[source], semantic[target]], dim=-1), dim=-1
    )


def prototype_similarity(
    node_semantic: torch.Tensor,
    edge_index: torch.Tensor,
    prototype_bank: torch.Tensor,
    *,
    semantic_dim: int = 512,
    top_k: int = 3,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Score directed pairs by mean cosine similarity to Top-K prototypes."""

    if prototype_bank.ndim != 2:
        raise ValueError("prototype_bank must be a two-dimensional tensor")
    if prototype_bank.shape[1] != semantic_dim * 2:
        raise ValueError("prototype_bank width must equal 2 * semantic_dim")
    if top_k <= 0 or chunk_size <= 0:
        raise ValueError("top_k and chunk_size must be positive")
    if prototype_bank.shape[0] == 0:
        return torch.zeros(edge_index.shape[1], device=node_semantic.device)
    bank = F.normalize(prototype_bank.float(), dim=-1)
    keep = min(top_k, bank.shape[0])
    rows: list[torch.Tensor] = []
    for start in range(0, edge_index.shape[1], chunk_size):
        stop = min(start + chunk_size, edge_index.shape[1])
        descriptors = directed_pair_descriptors(
            node_semantic,
            edge_index[:, start:stop],
            semantic_dim=semantic_dim,
        )
        similarities = descriptors @ bank.T
        rows.append(similarities.topk(k=keep, dim=-1).values.mean(dim=-1))
    return torch.cat(rows, dim=0)


def percentile_rank(scores: torch.Tensor) -> torch.Tensor:
    """Map arbitrary scores to deterministic within-scene percentile ranks."""

    flattened = scores.flatten()
    if flattened.numel() <= 1:
        return torch.ones_like(flattened)
    order = torch.argsort(flattened, stable=True)
    ranks = torch.empty_like(flattened)
    ranks[order] = torch.linspace(
        0.0,
        1.0,
        flattened.numel(),
        dtype=flattened.dtype,
        device=flattened.device,
    )
    return ranks.reshape(scores.shape)


def fuse_ranked_scores(
    gnn_scores: torch.Tensor,
    prototype_scores: torch.Tensor,
    *,
    prototype_weight: float,
) -> torch.Tensor:
    """Fuse per-scene ranks so absolute score shifts cannot cross domains."""

    if gnn_scores.shape != prototype_scores.shape:
        raise ValueError("gnn_scores and prototype_scores must have equal shapes")
    if not 0.0 <= prototype_weight <= 1.0:
        raise ValueError("prototype_weight must be in [0, 1]")
    return (
        (1.0 - prototype_weight) * percentile_rank(gnn_scores)
        + prototype_weight * percentile_rank(prototype_scores)
    )
