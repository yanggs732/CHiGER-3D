from __future__ import annotations

import numpy as np
import torch

from funfact.relation_gnn.data import (
    build_cross_view_statistics,
    collate_relation_graphs,
    packed_sample_to_graph,
)
from funfact.relation_gnn.losses import RelationLossConfig, compute_relation_loss
from funfact.relation_gnn.model import CHiGERConfig, CHiGERRelationTransformer, build_reverse_edge_index


def _tiny_inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(4)
    edge_index = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]], dtype=torch.long)
    return {
        "edge_index": edge_index,
        "node_semantic": torch.randn(3, 12),
        "node_geometry": torch.randn(3, 7),
        "edge_geometry": torch.randn(4, 9),
        "node_view_stats": torch.rand(3, 6),
        "parent_index": torch.tensor([-1, 0, -1]),
        "reverse_edge_index": build_reverse_edge_index(edge_index, node_count=3),
        "relation_bank": torch.randn(5, 16),
        "family_index": torch.tensor([0, 0, 1, 2, 3]),
    }


def test_chiger_forward_exposes_all_ablation_signals() -> None:
    data = _tiny_inputs()
    config = CHiGERConfig(
        semantic_dim=12,
        node_geometry_dim=7,
        edge_geometry_dim=9,
        relation_embedding_dim=16,
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
        attention_dropout=0.0,
    )
    model = CHiGERRelationTransformer(config).eval()
    output = model(
        data["edge_index"],
        data["node_semantic"],
        data["node_geometry"],
        data["edge_geometry"],
        relation_text_embeddings=data["relation_bank"],
        relation_family_index=data["family_index"],
        node_view_stats=data["node_view_stats"],
        parent_index=data["parent_index"],
        reverse_edge_index=data["reverse_edge_index"],
    )
    assert output.relation_embeddings.shape == (4, 16)
    assert output.relation_logits is not None and output.relation_logits.shape == (4, 5)
    assert output.existence_logits.shape == (4,)
    assert output.family_logits.shape == (4, 4)
    assert output.router_weights.shape == (4, 3)
    assert torch.allclose(output.router_weights.sum(dim=1), torch.ones(4), atol=1e-6)
    assert bool(((output.semantic_reliability >= 0) & (output.semantic_reliability <= 1)).all())
    assert torch.allclose(output.relation_embeddings.norm(dim=1), torch.ones(4), atol=1e-5)


def test_zero_initialized_geometry_adapter_preserves_pretrained_predictions() -> None:
    data = _tiny_inputs()
    common = dict(
        semantic_dim=12,
        node_geometry_dim=7,
        edge_geometry_dim=9,
        relation_embedding_dim=16,
        hidden_dim=32,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
        attention_dropout=0.0,
    )
    baseline = CHiGERRelationTransformer(CHiGERConfig(**common)).eval()
    adapted = CHiGERRelationTransformer(
        CHiGERConfig(
            **common,
            use_geometry_relation_adapter=True,
            relation_adapter_hidden_dim=8,
        )
    ).eval()
    incompatible = adapted.load_state_dict(baseline.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert all(
        name.startswith(("geometry_relation_adapter.", "relation_adapter_scale"))
        for name in incompatible.missing_keys
    )
    arguments = (
        data["edge_index"],
        data["node_semantic"],
        data["node_geometry"],
        data["edge_geometry"],
    )
    keywords = {
        "relation_text_embeddings": data["relation_bank"],
        "relation_family_index": data["family_index"],
        "node_view_stats": data["node_view_stats"],
        "parent_index": data["parent_index"],
        "reverse_edge_index": data["reverse_edge_index"],
    }
    baseline_output = baseline(*arguments, **keywords)
    adapted_output = adapted(*arguments, **keywords)
    assert torch.equal(baseline_output.relation_embeddings, adapted_output.relation_embeddings)
    assert baseline_output.relation_logits is not None
    assert adapted_output.relation_logits is not None
    assert torch.equal(baseline_output.relation_logits, adapted_output.relation_logits)


def test_logic_aware_loss_is_finite_and_backpropagates() -> None:
    data = _tiny_inputs()
    config = CHiGERConfig(
        semantic_dim=12,
        node_geometry_dim=7,
        edge_geometry_dim=9,
        relation_embedding_dim=16,
        hidden_dim=32,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
        attention_dropout=0.0,
    )
    model = CHiGERRelationTransformer(config)
    output = model(
        data["edge_index"],
        data["node_semantic"],
        data["node_geometry"],
        data["edge_geometry"],
        relation_text_embeddings=data["relation_bank"],
        relation_family_index=data["family_index"],
        node_view_stats=data["node_view_stats"],
        parent_index=data["parent_index"],
        reverse_edge_index=data["reverse_edge_index"],
    )
    targets = torch.zeros(4, 5)
    targets[0, 0] = 1
    targets[1, 1] = 1
    targets[2, 2] = 1
    inverse = torch.tensor([1, 0, 2, -1, -1])
    loss, terms = compute_relation_loss(
        output,
        targets,
        data["relation_bank"],
        data["family_index"],
        reverse_edge_index=data["reverse_edge_index"],
        inverse_relation_index=inverse,
        mutually_exclusive_groups=((0, 1),),
        config=RelationLossConfig(),
    )
    assert torch.isfinite(loss)
    assert set(terms) == {
        "relation",
        "ranking",
        "alignment",
        "existence",
        "family",
        "inverse",
        "exclusivity",
        "reliability",
        "router_balance",
        "total",
    }
    loss.backward()
    assert model.relation_projection.weight.grad is not None
    assert torch.isfinite(model.relation_projection.weight.grad).all()


def test_hard_negative_ranking_loss_accepts_class_balancing() -> None:
    data = _tiny_inputs()
    config = CHiGERConfig(
        semantic_dim=12,
        node_geometry_dim=7,
        edge_geometry_dim=9,
        relation_embedding_dim=16,
        hidden_dim=32,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
        attention_dropout=0.0,
        use_local_context_fusion=True,
    )
    model = CHiGERRelationTransformer(config)
    output = model(
        data["edge_index"],
        data["node_semantic"],
        data["node_geometry"],
        data["edge_geometry"],
        relation_text_embeddings=data["relation_bank"],
        relation_family_index=data["family_index"],
        node_view_stats=data["node_view_stats"],
        parent_index=data["parent_index"],
        reverse_edge_index=data["reverse_edge_index"],
    )
    targets = torch.zeros(4, 5)
    targets[0, 0] = 1
    targets[0, 2] = 1
    targets[2, 4] = 1
    loss, terms = compute_relation_loss(
        output,
        targets,
        data["relation_bank"],
        data["family_index"],
        relation_class_weights=torch.tensor([1.0, 1.0, 2.0, 1.0, 3.0]),
        config=RelationLossConfig(relation_weight=0.0, ranking_weight=1.0),
    )
    assert torch.isfinite(loss)
    assert float(terms["ranking"]) > 0.0
    loss.backward()
    assert model.local_context_gate.layers[0].weight.grad is not None


def test_reverse_index_handles_missing_reverse_and_rejects_duplicates() -> None:
    edges = torch.tensor([[0, 1, 1], [1, 0, 2]])
    assert build_reverse_edge_index(edges, node_count=3).tolist() == [1, 0, -1]
    duplicate = torch.tensor([[0, 0], [1, 1]])
    try:
        build_reverse_edge_index(duplicate, node_count=2)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("Duplicate edges must be rejected")


def test_cross_view_statistics_reward_consistent_multiview_support() -> None:
    feature = torch.tensor([1.0, 0.0, 0.0])
    source = {
        1: {"pixel_nums": np.array([100, 100, 100]), "feats": torch.stack([feature, feature, feature])},
        2: {"pixel_nums": np.array([100]), "feats": torch.tensor([[0.0, 1.0, 0.0]])},
    }
    stats = build_cross_view_statistics(source, ["1", "2", "3"])
    assert stats.shape == (3, 6)
    assert stats[0, 0] > stats[1, 0] > stats[2, 0]
    assert stats[0, 4] >= stats[1, 4] > stats[2, 4]
    assert bool(((stats >= 0) & (stats <= 1)).all())


def test_packed_adapter_does_not_leak_part_of_ground_truth_into_parent_index() -> None:
    sample = {
        "node_id": [10, 20],
        "node_clip_feat": torch.randn(2, 8),
        "node_geo_feat": torch.randn(2, 19),
        "neighbor_edge_index": [[0, 1], [1, 0]],
        "obbs": [np.zeros((2, 3)), np.stack([np.eye(3), np.eye(3)]), np.ones((2, 3))],
        "rel_gt": [[10, 20, 0, "part of"]],
    }
    graph = packed_sample_to_graph(sample, "scene", ["none", "part of"])
    assert graph.parent_index.tolist() == [-1, -1]
    assert graph.relation_targets[:, 1].tolist() == [1.0, 0.0]


def test_packed_adapter_can_use_label_clip_bank_for_domain_matched_training() -> None:
    sample = {
        "node_id": [10, 20],
        "node_gt": {10: "chair", 20: "table"},
        "node_clip_feat": torch.zeros(2, 3),
        "node_geo_feat": torch.randn(2, 19),
        "neighbor_edge_index": [[0, 1], [1, 0]],
        "obbs": [np.zeros((2, 3)), np.stack([np.eye(3), np.eye(3)]), np.ones((2, 3))],
        "rel_gt": [],
    }
    bank = {
        "chair": torch.tensor([1.0, 0.0, 0.0]),
        "table": torch.tensor([0.0, 1.0, 0.0]),
    }

    graph = packed_sample_to_graph(
        sample,
        "scene",
        ["none"],
        semantic_feature_source="node_label_clip",
        semantic_feature_bank=bank,
    )

    assert torch.equal(graph.node_semantic, torch.stack([bank["chair"], bank["table"]]))


def test_packed_adapter_preserves_explicit_predicted_node_view_statistics() -> None:
    explicit = torch.tensor(
        [[0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.8, 0.7, 0.6, 0.5, 0.4, 0.3]]
    )
    sample = {
        "node_id": ["prediction_a", "prediction_b"],
        "node_clip_feat": torch.randn(2, 8),
        "node_geo_feat": torch.randn(2, 19),
        "neighbor_edge_index": [[0, 1], [1, 0]],
        "obbs": [np.zeros((2, 3)), np.stack([np.eye(3), np.eye(3)]), np.ones((2, 3))],
        "rel_gt": [],
        "node_view_stats": explicit,
    }

    graph = packed_sample_to_graph(sample, "predicted_scene", ["none"])

    assert torch.equal(graph.node_view_stats, explicit)


def test_packed_adapter_aabb_mode_matches_orientation_free_inference_boxes() -> None:
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    sample = {
        "node_id": [10, 20],
        "node_clip_feat": torch.randn(2, 8),
        "node_geo_feat": torch.randn(2, 19),
        "neighbor_edge_index": [[0, 1], [1, 0]],
        "obbs": [
            np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            np.stack([quarter_turn, np.eye(3)]),
            np.array([[2.0, 4.0, 1.0], [1.0, 1.0, 1.0]]),
        ],
        "rel_gt": [],
    }

    graph = packed_sample_to_graph(sample, "scene", ["none"], geometry_feature_mode="aabb_identity")

    # A 90-degree Z rotation swaps the first box's X/Y AABB extents.  The
    # orientation channels become identity, exactly as for predicted AABBs.
    assert torch.allclose(graph.node_geometry[0, 3:6], torch.tensor([4.0, 2.0, 1.0]))
    assert torch.allclose(graph.node_geometry[0, 13:19], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))


def test_collate_offsets_parent_and_reverse_indices_per_scene() -> None:
    sample = {
        "node_id": [1, 2],
        "node_clip_feat": torch.randn(2, 8),
        "node_geo_feat": torch.randn(2, 19),
        "neighbor_edge_index": [[0, 1], [1, 0]],
        "obbs": [np.zeros((2, 3)), np.stack([np.eye(3), np.eye(3)]), np.ones((2, 3))],
        "rel_gt": [],
        "parent_index": [-1, 0],
    }
    first = packed_sample_to_graph(sample, "a", ["none"])
    second = packed_sample_to_graph(sample, "b", ["none"])
    batch = collate_relation_graphs([first, second])
    assert batch.edge_index.tolist() == [[0, 1, 2, 3], [1, 0, 3, 2]]
    assert batch.parent_index.tolist() == [-1, 0, -1, 2]
    assert batch.reverse_edge_index.tolist() == [1, 0, 3, 2]
