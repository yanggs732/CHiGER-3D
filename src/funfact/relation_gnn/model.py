"""Cross-view hierarchical geometry-evidence relation Transformer (CHiGER).

CHiGER keeps ReLaGS' useful open-vocabulary relation-embedding interface but
changes the reasoning architecture in four ways:

1. semantic node features are calibrated by deterministic multi-view quality
   statistics before they enter the graph;
2. object/part nodes exchange typed parent-to-child and child-to-parent
   messages without converting the graph to a factor graph;
3. geometric, semantic and hierarchical edge experts are routed per directed
   edge instead of being collapsed by a single early fusion layer;
4. every directed edge is explicitly coupled to its reverse edge so symmetric
   and antisymmetric evidence can be represented separately.

The implementation uses only PyTorch scatter primitives and therefore does not
depend on torch-geometric or torch-scatter.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CHiGERConfig:
    """Serializable architecture configuration."""

    semantic_dim: int = 768
    node_geometry_dim: int = 19
    edge_geometry_dim: int = 19
    view_stats_dim: int = 6
    relation_embedding_dim: int = 512
    hidden_dim: int = 512
    num_heads: int = 8
    num_layers: int = 3
    num_relation_families: int = 4
    dropout: float = 0.10
    attention_dropout: float = 0.05
    family_bias_scale: float = 0.25
    use_cross_view_gate: bool = True
    use_hierarchy: bool = True
    use_reverse_coupling: bool = True
    use_local_context_fusion: bool = False
    use_functional_pair_residual: bool = False
    use_geometry_relation_adapter: bool = False
    relation_adapter_hidden_dim: int = 128
    relation_adapter_max_scale: float = 0.35
    relation_adapter_initial_scale: float = 0.05

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        for name in (
            "semantic_dim",
            "node_geometry_dim",
            "edge_geometry_dim",
            "view_stats_dim",
            "relation_embedding_dim",
            "hidden_dim",
            "num_heads",
            "num_layers",
            "num_relation_families",
            "relation_adapter_hidden_dim",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("dropout values must be in [0, 1)")
        if not 0.0 < self.relation_adapter_max_scale <= 10.0:
            raise ValueError("relation_adapter_max_scale must be in (0, 10]")
        if not 0.0 < self.relation_adapter_initial_scale < self.relation_adapter_max_scale:
            raise ValueError("relation_adapter_initial_scale must be in (0, relation_adapter_max_scale)")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class CHiGEROutput:
    """Outputs used by both training and open-vocabulary inference."""

    relation_embeddings: torch.Tensor
    relation_logits: torch.Tensor | None
    existence_logits: torch.Tensor
    family_logits: torch.Tensor
    router_weights: torch.Tensor
    semantic_reliability: torch.Tensor
    reliability_prior: torch.Tensor
    node_embeddings: torch.Tensor
    edge_embeddings: torch.Tensor


class _MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        dropout: float,
        final_activation: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        ]
        if final_activation:
            layers.append(nn.GELU())
        self.layers = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class _CrossViewNodeEncoder(nn.Module):
    """Fuse node semantics and geometry after view-reliability calibration."""

    def __init__(self, config: CHiGERConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.config = config
        self.semantic = _MLP(config.semantic_dim, dim, dim, dropout=config.dropout)
        self.geometry = _MLP(config.node_geometry_dim, dim // 2, dim, dropout=config.dropout)
        self.view = _MLP(config.view_stats_dim, dim // 2, dim, dropout=config.dropout)
        self.learned_reliability = _MLP(
            config.view_stats_dim,
            max(dim // 4, 32),
            1,
            dropout=config.dropout,
        )
        self.missing_semantic = nn.Parameter(torch.zeros(dim))
        self.fusion = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        semantic: torch.Tensor,
        geometry: torch.Tensor,
        view_stats: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_count = semantic.shape[0]
        semantic_embedding = self.semantic(semantic)
        geometry_embedding = self.geometry(geometry)

        if view_stats is None or not self.config.use_cross_view_gate:
            reliability_prior = torch.ones((node_count, 1), dtype=semantic.dtype, device=semantic.device)
            reliability = reliability_prior
            view_embedding = torch.zeros_like(semantic_embedding)
        else:
            if view_stats.shape != (node_count, self.config.view_stats_dim):
                raise ValueError(
                    f"view_stats must have shape {(node_count, self.config.view_stats_dim)}, "
                    f"got {tuple(view_stats.shape)}"
                )
            view_stats = torch.nan_to_num(view_stats.float()).clamp(0.0, 1.0)
            view_embedding = self.view(view_stats)
            # Statistics follow the data adapter convention documented in
            # relation_gnn.data: count, support, dominance, entropy,
            # consistency and dispersion.  This fixed prior anchors the gate
            # and prevents a small training split from learning arbitrary
            # confidence values.
            reliability_prior = (
                0.20 * view_stats[:, 0:1]
                + 0.15 * view_stats[:, 1:2]
                + 0.10 * (1.0 - view_stats[:, 2:3])
                + 0.15 * view_stats[:, 3:4]
                + 0.30 * view_stats[:, 4:5]
                + 0.10 * (1.0 - view_stats[:, 5:6])
            ).clamp(0.0, 1.0)
            learned = torch.sigmoid(self.learned_reliability(view_stats))
            reliability = (0.5 * reliability_prior + 0.5 * learned).clamp(0.0, 1.0)

        missing = self.missing_semantic.unsqueeze(0).expand_as(semantic_embedding)
        calibrated_semantic = reliability * semantic_embedding + (1.0 - reliability) * missing
        fused = self.fusion(torch.cat([calibrated_semantic, geometry_embedding, view_embedding], dim=-1))
        return self.norm(fused + calibrated_semantic + geometry_embedding), reliability, reliability_prior


class _HierarchyExchange(nn.Module):
    """Typed object-part message exchange on a parent-index forest."""

    def __init__(self, dimension: int, dropout: float) -> None:
        super().__init__()
        self.child_to_parent = _MLP(dimension, dimension, dimension, dropout=dropout)
        self.parent_to_child = _MLP(dimension, dimension, dimension, dropout=dropout)
        self.gate = nn.Linear(dimension * 2 + 1, dimension)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, nodes: torch.Tensor, parent_index: torch.Tensor | None) -> torch.Tensor:
        if parent_index is None:
            return nodes
        if parent_index.shape != (nodes.shape[0],):
            raise ValueError(f"parent_index must have shape {(nodes.shape[0],)}, got {tuple(parent_index.shape)}")
        valid = (parent_index >= 0) & (parent_index < nodes.shape[0])
        if not bool(valid.any()):
            return nodes

        child_indices = torch.nonzero(valid, as_tuple=False).flatten()
        parent_indices = parent_index[child_indices].long()
        context = torch.zeros_like(nodes)

        # Linear layers are autocast to bfloat16 on CUDA while the residual
        # node tensor can remain float32. ``index_add_`` requires an exact
        # dtype match, so cast messages to the accumulation dtype explicitly.
        child_messages = self.child_to_parent(nodes[child_indices]).to(nodes.dtype)
        child_sum = torch.zeros_like(nodes)
        child_sum.index_add_(0, parent_indices, child_messages)
        child_count = torch.zeros((nodes.shape[0], 1), dtype=nodes.dtype, device=nodes.device)
        child_count.index_add_(
            0,
            parent_indices,
            torch.ones((len(child_indices), 1), dtype=nodes.dtype, device=nodes.device),
        )
        context += child_sum / child_count.clamp_min(1.0)
        context[child_indices] += self.parent_to_child(nodes[parent_indices]).to(nodes.dtype)

        role = valid.to(nodes.dtype).unsqueeze(-1)
        update_gate = torch.sigmoid(self.gate(torch.cat([nodes, context, role], dim=-1)))
        return self.norm(nodes + update_gate * context)


def _hierarchy_edge_flags(edge_index: torch.Tensor, parent_index: torch.Tensor | None) -> torch.Tensor:
    source, target = edge_index
    flags = torch.zeros((edge_index.shape[1], 4), dtype=torch.float32, device=edge_index.device)
    if parent_index is None:
        return flags
    source_parent = parent_index[source]
    target_parent = parent_index[target]
    flags[:, 0] = (source_parent == target).float()  # source is a part of target
    flags[:, 1] = (target_parent == source).float()  # target is a part of source
    flags[:, 2] = ((source_parent >= 0) & (source_parent == target_parent)).float()
    flags[:, 3] = ((source_parent >= 0) | (target_parent >= 0)).float()
    return flags


class _EvidenceRoutedEdgeEncoder(nn.Module):
    """Route geometry, semantics and hierarchy without destructive early fusion."""

    def __init__(self, config: CHiGERConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.geometry_expert = _MLP(config.edge_geometry_dim, dim, dim, dropout=config.dropout)
        pair_dim = dim * 4
        self.semantic_expert = _MLP(pair_dim, dim * 2, dim, dropout=config.dropout)
        self.hierarchy_expert = _MLP(dim * 2 + 4, dim, dim, dropout=config.dropout)
        self.router = _MLP(dim * 3 + 8, dim, 3, dropout=config.dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_geometry: torch.Tensor,
        reliability: torch.Tensor,
        parent_index: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source, target = edge_index
        source_node, target_node = nodes[source], nodes[target]
        pair = torch.cat(
            [source_node, target_node, source_node * target_node, target_node - source_node],
            dim=-1,
        )
        hierarchy_flags = _hierarchy_edge_flags(edge_index, parent_index)
        geometry = self.geometry_expert(edge_geometry)
        semantic = self.semantic_expert(pair)
        hierarchy = self.hierarchy_expert(torch.cat([source_node, target_node, hierarchy_flags], dim=-1))
        quality = torch.cat(
            [
                reliability[source],
                reliability[target],
                torch.minimum(reliability[source], reliability[target]),
                torch.abs(reliability[source] - reliability[target]),
                hierarchy_flags,
            ],
            dim=-1,
        )
        router_weights = torch.softmax(
            self.router(torch.cat([geometry, semantic, hierarchy, quality], dim=-1)),
            dim=-1,
        )
        experts = torch.stack([geometry, semantic, hierarchy], dim=1)
        fused = (router_weights.unsqueeze(-1) * experts).sum(dim=1)
        return self.norm(fused), router_weights


class _DirectedEdgeAttention(nn.Module):
    def __init__(self, config: CHiGERConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.heads = config.num_heads
        self.head_dim = dim // config.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.edge_key = nn.Linear(dim, dim, bias=False)
        self.edge_value = nn.Linear(dim, dim, bias=False)
        self.dropout = config.attention_dropout

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        node_count = nodes.shape[0]
        source, target = edge_index
        query = self.query(nodes).reshape(node_count, self.heads, self.head_dim)
        key = self.key(nodes).reshape(node_count, self.heads, self.head_dim)
        value = self.value(nodes).reshape(node_count, self.heads, self.head_dim)
        edge_key = self.edge_key(edges).reshape(edges.shape[0], self.heads, self.head_dim)
        edge_value = self.edge_value(edges).reshape(edges.shape[0], self.heads, self.head_dim)

        logits = (query[target] * (key[source] + edge_key)).sum(dim=-1) * self.scale
        attention = _segment_softmax(logits, target, node_count)
        if self.training and self.dropout > 0.0:
            attention = F.dropout(attention, p=self.dropout)
        messages = attention.unsqueeze(-1) * (value[source] + edge_value)
        output = torch.zeros(
            (node_count, self.heads, self.head_dim),
            dtype=nodes.dtype,
            device=nodes.device,
        )
        output.index_add_(0, target, messages.to(output.dtype))
        return output.flatten(1)


class _CHiGERBlock(nn.Module):
    def __init__(self, config: CHiGERConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.config = config
        self.attention = _DirectedEdgeAttention(config)
        self.node_norm1 = nn.LayerNorm(dim)
        self.node_norm2 = nn.LayerNorm(dim)
        self.edge_norm1 = nn.LayerNorm(dim)
        self.edge_norm2 = nn.LayerNorm(dim)
        self.node_ffn = _MLP(dim, dim * 2, dim, dropout=config.dropout)
        self.edge_update = _MLP(dim * 3, dim * 2, dim, dropout=config.dropout)
        self.edge_ffn = _MLP(dim, dim * 2, dim, dropout=config.dropout)
        self.edge_gate = nn.Linear(dim * 3, dim)
        self.reverse_update = _MLP(dim * 3, dim, dim, dropout=config.dropout)
        self.reverse_gate = nn.Linear(dim * 3, dim)
        self.hierarchy = _HierarchyExchange(dim, config.dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_index: torch.Tensor,
        parent_index: torch.Tensor | None,
        reverse_edge_index: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_delta = self.attention(nodes, edges, edge_index)
        nodes = self.node_norm1(nodes + node_delta)
        nodes = self.node_norm2(nodes + self.node_ffn(nodes))
        if self.config.use_hierarchy:
            nodes = self.hierarchy(nodes, parent_index)

        source, target = edge_index
        edge_input = torch.cat([nodes[source], nodes[target], edges], dim=-1)
        edge_delta = self.edge_update(edge_input)
        edges = self.edge_norm1(edges + torch.sigmoid(self.edge_gate(edge_input)) * edge_delta)

        if self.config.use_reverse_coupling and reverse_edge_index is not None:
            if reverse_edge_index.shape != (edges.shape[0],):
                raise ValueError(
                    f"reverse_edge_index must have shape {(edges.shape[0],)}, got {tuple(reverse_edge_index.shape)}"
                )
            valid = (reverse_edge_index >= 0) & (reverse_edge_index < edges.shape[0])
            if bool(valid.any()):
                reverse = edges[reverse_edge_index.clamp_min(0)]
                symmetric = 0.5 * (edges + reverse)
                antisymmetric = 0.5 * (edges - reverse)
                reverse_input = torch.cat([edges, symmetric, antisymmetric], dim=-1)
                reverse_delta = self.reverse_update(reverse_input)
                reverse_gate = torch.sigmoid(self.reverse_gate(reverse_input))
                edges = edges + valid.to(edges.dtype).unsqueeze(-1) * reverse_gate * reverse_delta

        edges = self.edge_norm2(edges + self.edge_ffn(edges))
        return nodes, edges


class CHiGERRelationTransformer(nn.Module):
    """Open-vocabulary directed relation predictor with hierarchy and view evidence."""

    def __init__(self, config: CHiGERConfig | None = None) -> None:
        super().__init__()
        self.config = config or CHiGERConfig()
        self.node_encoder = _CrossViewNodeEncoder(self.config)
        self.initial_hierarchy = _HierarchyExchange(self.config.hidden_dim, self.config.dropout)
        self.edge_encoder = _EvidenceRoutedEdgeEncoder(self.config)
        self.blocks = nn.ModuleList([_CHiGERBlock(self.config) for _ in range(self.config.num_layers)])
        if self.config.use_local_context_fusion:
            # Keep direct pairwise evidence available after graph propagation.
            # This combats over-smoothing while allowing context to correct an
            # ambiguous local prediction on a per-edge basis.
            self.local_context_gate = _MLP(
                self.config.hidden_dim * 3,
                self.config.hidden_dim,
                self.config.hidden_dim,
                dropout=self.config.dropout,
            )
            self.local_context_norm = nn.LayerNorm(self.config.hidden_dim)
        self.relation_projection = nn.Linear(
            self.config.hidden_dim,
            self.config.relation_embedding_dim,
        )
        if self.config.use_geometry_relation_adapter:
            # A bounded residual adapter specializes the frozen source-domain
            # graph representation to predicted AABB geometry.  Its final
            # layer starts at zero, so enabling the adapter is initially an
            # exact identity transformation of the pretrained model.
            self.geometry_relation_adapter = _MLP(
                self.config.hidden_dim + self.config.edge_geometry_dim,
                self.config.relation_adapter_hidden_dim,
                self.config.relation_embedding_dim,
                dropout=self.config.dropout,
            )
            final = self.geometry_relation_adapter.layers[3]
            if not isinstance(final, nn.Linear):
                raise TypeError("geometry relation adapter must end in a linear layer")
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
            initial_fraction = self.config.relation_adapter_initial_scale / self.config.relation_adapter_max_scale
            initial_logit = math.log(initial_fraction / (1.0 - initial_fraction))
            self.relation_adapter_scale = nn.Parameter(torch.tensor(initial_logit))
        self.existence_head = nn.Linear(self.config.hidden_dim, 1)
        self.family_head = nn.Linear(self.config.hidden_dim, self.config.num_relation_families)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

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
    ) -> CHiGEROutput:
        _validate_graph_inputs(
            self.config,
            edge_index,
            node_semantic,
            node_geometry,
            edge_geometry,
        )
        nodes, reliability, reliability_prior = self.node_encoder(
            node_semantic,
            node_geometry,
            node_view_stats,
        )
        if self.config.use_hierarchy:
            nodes = self.initial_hierarchy(nodes, parent_index)
        edges, router_weights = self.edge_encoder(
            nodes,
            edge_index,
            edge_geometry,
            reliability,
            parent_index,
        )
        local_edges = edges
        for block in self.blocks:
            nodes, edges = block(nodes, edges, edge_index, parent_index, reverse_edge_index)
        if self.config.use_local_context_fusion:
            gate_input = torch.cat([local_edges, edges, edges - local_edges], dim=-1)
            context_gate = torch.sigmoid(self.local_context_gate(gate_input))
            edges = self.local_context_norm(local_edges + context_gate * (edges - local_edges))

        projected_relations = self.relation_projection(edges)
        if self.config.use_geometry_relation_adapter:
            correction = self.geometry_relation_adapter(torch.cat([edges, edge_geometry], dim=-1))
            correction = torch.tanh(correction) / math.sqrt(self.config.relation_embedding_dim)
            correction_scale = self.config.relation_adapter_max_scale * torch.sigmoid(
                self.relation_adapter_scale
            )
            projected_relations = projected_relations + correction_scale * correction
        relation_embeddings = F.normalize(projected_relations, dim=-1)
        family_logits = self.family_head(edges)
        relation_logits: torch.Tensor | None = None
        if relation_text_embeddings is not None:
            if relation_text_embeddings.ndim != 2:
                raise ValueError("relation_text_embeddings must be a [R, D] matrix")
            if relation_text_embeddings.shape[1] != self.config.relation_embedding_dim:
                raise ValueError(
                    "Relation embedding dimension mismatch: "
                    f"expected {self.config.relation_embedding_dim}, got {relation_text_embeddings.shape[1]}"
                )
            bank = F.normalize(relation_text_embeddings.float(), dim=-1)
            scale = self.logit_scale.clamp(math.log(1.0), math.log(100.0)).exp()
            relation_logits = scale * (relation_embeddings @ bank.T)
            if relation_family_index is not None:
                if relation_family_index.shape != (bank.shape[0],):
                    raise ValueError(
                        f"relation_family_index must have shape {(bank.shape[0],)}, "
                        f"got {tuple(relation_family_index.shape)}"
                    )
                if bool(((relation_family_index < 0) | (relation_family_index >= family_logits.shape[1])).any()):
                    raise ValueError("relation_family_index contains an invalid family id")
                relation_logits = relation_logits + self.config.family_bias_scale * family_logits[
                    :, relation_family_index.long()
                ]

        return CHiGEROutput(
            relation_embeddings=relation_embeddings,
            relation_logits=relation_logits,
            existence_logits=self.existence_head(edges).squeeze(-1),
            family_logits=family_logits,
            router_weights=router_weights,
            semantic_reliability=reliability.squeeze(-1),
            reliability_prior=reliability_prior.squeeze(-1),
            node_embeddings=nodes,
            edge_embeddings=edges,
        )


def build_reverse_edge_index(edge_index: torch.Tensor, *, node_count: int | None = None) -> torch.Tensor:
    """Return the index of ``target -> source`` for every directed edge.

    Missing reverse edges receive ``-1``. Duplicate directed edges are rejected
    because their reverse correspondence would be ambiguous.
    """

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if node_count is None:
        node_count = int(edge_index.max().item()) + 1 if edge_index.numel() else 0
    keys = edge_index[0].long() * max(node_count, 1) + edge_index[1].long()
    if len(torch.unique(keys)) != len(keys):
        raise ValueError("edge_index contains duplicate directed edges")
    key_to_index = {int(key): index for index, key in enumerate(keys.detach().cpu().tolist())}
    reverse = [
        key_to_index.get(int(target) * max(node_count, 1) + int(source), -1)
        for source, target in edge_index.T.detach().cpu().tolist()
    ]
    return torch.tensor(reverse, dtype=torch.long, device=edge_index.device)


def _segment_softmax(logits: torch.Tensor, index: torch.Tensor, groups: int) -> torch.Tensor:
    expanded = index[:, None].expand_as(logits)
    maxima = torch.full(
        (groups, logits.shape[1]),
        -torch.inf,
        dtype=logits.dtype,
        device=logits.device,
    )
    maxima.scatter_reduce_(0, expanded, logits, reduce="amax", include_self=True)
    exponent = torch.exp(logits - maxima[index])
    denominator = torch.zeros_like(maxima)
    denominator.scatter_add_(0, expanded, exponent)
    return exponent / denominator[index].clamp_min(1e-12)


def _validate_graph_inputs(
    config: CHiGERConfig,
    edge_index: torch.Tensor,
    node_semantic: torch.Tensor,
    node_geometry: torch.Tensor,
    edge_geometry: torch.Tensor,
) -> None:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    node_count = node_semantic.shape[0]
    edge_count = edge_index.shape[1]
    if node_semantic.shape != (node_count, config.semantic_dim):
        raise ValueError(
            f"node_semantic must have shape [N, {config.semantic_dim}], got {tuple(node_semantic.shape)}"
        )
    if node_geometry.shape != (node_count, config.node_geometry_dim):
        raise ValueError(
            f"node_geometry must have shape [N, {config.node_geometry_dim}], got {tuple(node_geometry.shape)}"
        )
    if edge_geometry.shape != (edge_count, config.edge_geometry_dim):
        raise ValueError(
            f"edge_geometry must have shape [E, {config.edge_geometry_dim}], got {tuple(edge_geometry.shape)}"
        )
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count):
        raise ValueError("edge_index references a node outside node tensors")
