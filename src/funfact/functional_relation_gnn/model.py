"""Functional-role extension of CHiGER for directed endpoint proposal."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from funfact.relation_gnn.model import CHiGERConfig, CHiGEROutput, CHiGERRelationTransformer


@dataclass
class FunctionalPairOutput:
    """CHiGER edge predictions plus directed subject/object role logits."""

    relation_embeddings: torch.Tensor
    relation_logits: torch.Tensor | None
    existence_logits: torch.Tensor
    family_logits: torch.Tensor
    router_weights: torch.Tensor
    semantic_reliability: torch.Tensor
    reliability_prior: torch.Tensor
    node_embeddings: torch.Tensor
    edge_embeddings: torch.Tensor
    subject_role_logits: torch.Tensor
    object_role_logits: torch.Tensor


class FunctionalPairCHiGER(nn.Module):
    """Predict functional pairs with an auxiliary directed node-role task.

    Functional edges are strongly asymmetric: controls such as handles tend
    to be subjects, while appliances or containers tend to be objects.  The
    auxiliary heads learn these reusable roles from source datasets and add a
    calibrated role prior to every directed edge.  Geometry and graph context
    remain in the CHiGER backbone; no factor graph is introduced.
    """

    def __init__(self, config: CHiGERConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = CHiGERRelationTransformer(config)
        hidden = config.hidden_dim
        self.subject_role_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(hidden // 2, 1)
        )
        self.object_role_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(hidden // 2, 1)
        )
        self.role_scale_unconstrained = nn.Parameter(torch.tensor(-0.43275213))
        if config.use_functional_pair_residual:
            self.functional_pair_residual = nn.Sequential(
                nn.Linear(hidden * 5, hidden),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(hidden // 2, 1),
            )
            self.functional_pair_scale_unconstrained = nn.Parameter(
                torch.tensor(-1.5077718)
            )

    def forward(
        self,
        edge_index: torch.Tensor,
        node_semantic: torch.Tensor,
        node_geometry: torch.Tensor,
        edge_geometry: torch.Tensor,
        *,
        relation_text_embeddings: torch.Tensor | None = None,
        relation_family_index: torch.Tensor | None = None,
        node_view_stats: torch.Tensor | None = None,
        parent_index: torch.Tensor | None = None,
        reverse_edge_index: torch.Tensor | None = None,
    ) -> FunctionalPairOutput:
        output: CHiGEROutput = self.backbone(
            edge_index,
            node_semantic,
            node_geometry,
            edge_geometry,
            relation_text_embeddings=relation_text_embeddings,
            relation_family_index=relation_family_index,
            node_view_stats=node_view_stats,
            parent_index=parent_index,
            reverse_edge_index=reverse_edge_index,
        )
        subject_logits = self.subject_role_head(output.node_embeddings).squeeze(-1)
        object_logits = self.object_role_head(output.node_embeddings).squeeze(-1)
        source, target = edge_index
        role_scale = F.softplus(self.role_scale_unconstrained)
        role_prior = 0.5 * (subject_logits[source] + object_logits[target])
        existence_logits = output.existence_logits + role_scale * role_prior
        if self.config.use_functional_pair_residual:
            subject = output.node_embeddings[source]
            object_ = output.node_embeddings[target]
            directed_pair = torch.cat(
                [
                    output.edge_embeddings,
                    subject,
                    object_,
                    subject * object_,
                    object_ - subject,
                ],
                dim=-1,
            )
            pair_residual = self.functional_pair_residual(directed_pair).squeeze(-1)
            pair_scale = F.softplus(self.functional_pair_scale_unconstrained)
            existence_logits = existence_logits + pair_scale * pair_residual
        return FunctionalPairOutput(
            relation_embeddings=output.relation_embeddings,
            relation_logits=output.relation_logits,
            existence_logits=existence_logits,
            family_logits=output.family_logits,
            router_weights=output.router_weights,
            semantic_reliability=output.semantic_reliability,
            reliability_prior=output.reliability_prior,
            node_embeddings=output.node_embeddings,
            edge_embeddings=output.edge_embeddings,
            subject_role_logits=subject_logits,
            object_role_logits=object_logits,
        )
