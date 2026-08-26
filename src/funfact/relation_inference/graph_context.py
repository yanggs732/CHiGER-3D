"""Frozen ReLaGS graph-transformer context for 3D relation proposals.

This module reimplements the checkpoint-compatible ReLaGS inference graph
with native PyTorch scatter operations.  It intentionally does not import the
ReLaGS training dataset, which loads a large Jina model on CUDA at import time,
and it does not require ``torch_geometric`` or ``torch_scatter``.

The graph output is a non-authoritative prior: deterministic geometric facts
remain protected by :mod:`consistency_checker`, while structural predictions
can support or re-rank Qwen proposals.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .candidate_pairing import CandidatePair
from .config import GraphContextConfig
from .geometry_rules import GEOMETRIC_RELATIONS
from .types import CoordinateSystem, RelationEvidence, UnifiedInstance, normalize_relation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawGraphPrediction:
    """One vocabulary candidate emitted by a graph backend."""

    subject_id: str
    object_id: str
    relation: str
    similarity: float
    posterior: float
    rank: int
    ranking_score: float | None = None


class GraphContextBackend(Protocol):
    def predict(
        self,
        instances: list[UnifiedInstance],
        pairs: list[CandidatePair],
        coordinate_system: CoordinateSystem,
        *,
        directed_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[list[RawGraphPrediction], dict[str, Any]]:
        """Predict ranked relations for all directed candidate edges."""


class GraphContextRunner:
    """Validate and convert frozen graph predictions to relation evidence."""

    def __init__(
        self,
        config: GraphContextConfig,
        *,
        output_dir: str | Path | None = None,
        backend: GraphContextBackend | None = None,
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.backend = backend

    def infer(
        self,
        instances: list[UnifiedInstance],
        pairs: list[CandidatePair],
        coordinate_system: CoordinateSystem,
        *,
        directed_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[list[RelationEvidence], dict[str, Any]]:
        if not self.config.enabled:
            return [], {"status": "disabled", "num_relations": 0}
        if not pairs:
            return [], {"status": "empty_candidate_graph", "num_relations": 0}

        backend = self.backend or self._build_backend()
        try:
            raw_predictions, backend_debug = backend.predict(
                instances,
                pairs,
                coordinate_system,
                directed_edges=directed_edges,
            )
        except Exception as exc:  # one failed optional prior must not abort a scene
            if self.config.fail_on_error:
                raise
            logger.warning("Graph-context inference skipped: %s", exc)
            return [], {
                "status": "backend_error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "num_relations": 0,
            }

        if not raw_predictions and backend_debug.get("status") not in {None, "ok"}:
            return [], {
                "status": str(backend_debug.get("status")),
                "backend": self.config.backend,
                "num_relations": 0,
                "backend_debug": backend_debug,
            }

        grouped: dict[tuple[str, str], list[RawGraphPrediction]] = {}
        for prediction in raw_predictions:
            grouped.setdefault((prediction.subject_id, prediction.object_id), []).append(prediction)
        for values in grouped.values():
            values.sort(key=lambda item: (item.rank, -item.similarity, item.relation))

        relations: list[RelationEvidence] = []
        edge_debug: list[dict[str, Any]] = []
        for edge, candidates in sorted(grouped.items()):
            accepted, diagnostic = self._filter_edge(edge, candidates)
            relations.extend(accepted)
            edge_debug.append(diagnostic)
        return relations, {
            "status": "ok",
            "backend": self.config.backend,
            "num_directed_edges": len(grouped),
            "num_raw_predictions": len(raw_predictions),
            "num_relations": len(relations),
            "thresholds": {
                "top_k": self.config.top_k,
                "max_relations_per_edge": self.config.max_relations_per_edge,
                "min_similarity": self.config.min_similarity,
                "min_top1_margin": self.config.min_top1_margin,
                "none_blocks_edge": self.config.none_blocks_edge,
            },
            "backend_debug": backend_debug,
            "edges": edge_debug,
        }

    def _build_backend(self) -> GraphContextBackend:
        if self.config.backend == "relags_pretrained":
            return RelagsPretrainedGraphBackend(self.config, output_dir=self.output_dir)
        if self.config.backend == "chiger":
            return CHiGERGraphBackend(self.config, output_dir=self.output_dir)
        if self.config.backend == "chiger_relags_fusion":
            return CHiGERRelagsFusionBackend(self.config, output_dir=self.output_dir)
        raise ValueError(f"Unsupported graph-context backend: {self.config.backend}")

    def _filter_edge(
        self,
        edge: tuple[str, str],
        candidates: list[RawGraphPrediction],
    ) -> tuple[list[RelationEvidence], dict[str, Any]]:
        summary = {
            "subject_id": edge[0],
            "object_id": edge[1],
            "candidates": [_raw_prediction_dict(item) for item in candidates],
            "accepted": [],
        }
        if not candidates or self.config.max_relations_per_edge <= 0:
            summary["status"] = "empty_or_output_disabled"
            return [], summary

        top = candidates[0]
        second_similarity = candidates[1].similarity if len(candidates) > 1 else -1.0
        top_margin = float(top.similarity - second_similarity)
        top_mapping = _canonical_relation(top.relation, self.config.relation_map)
        summary["top1_margin"] = top_margin
        if self.config.none_blocks_edge and top_mapping is None:
            summary["status"] = "rejected_none_top1"
            return [], summary
        if top.similarity < self.config.min_similarity:
            summary["status"] = "rejected_low_similarity"
            return [], summary
        if top_margin < self.config.min_top1_margin:
            summary["status"] = "rejected_low_margin"
            return [], summary

        result: list[RelationEvidence] = []
        seen: set[str] = set()
        allowed = {normalize_relation(value) for value in self.config.allowed_relations}
        for candidate in candidates[: self.config.top_k]:
            relation = _canonical_relation(candidate.relation, self.config.relation_map)
            if relation is None or relation in seen:
                continue
            if allowed and relation not in allowed:
                continue
            if candidate.similarity < self.config.min_similarity:
                continue
            seen.add(relation)
            confidence = _calibrated_confidence(
                candidate.similarity,
                top_margin,
                self.config,
            )
            evidence = {
                "raw_relation": candidate.relation,
                "cosine_similarity": float(candidate.similarity),
                "vocabulary_posterior": float(candidate.posterior),
                "rank": int(candidate.rank),
                "ranking_score": candidate.ranking_score,
                "top1_margin": top_margin,
                "checkpoint": self.config.checkpoint_path,
                "authoritative": False,
            }
            source = {
                "chiger": "chiger_gnn",
                "chiger_relags_fusion": "chiger_relags_fusion",
            }.get(self.config.backend, "relags_gnn")
            proposal = RelationEvidence(
                subject_id=candidate.subject_id,
                relation=relation,
                object_id=candidate.object_id,
                relation_type=_relation_type(relation),
                confidence=confidence,
                source=source,
                evidence=evidence,
                reason=(
                    "Validation-calibrated ReLaGS/CHiGER reciprocal-rank prior"
                    if source == "chiger_relags_fusion"
                    else (
                        "Cross-view hierarchical geometry-evidence graph prior"
                        if source == "chiger_gnn"
                        else "Frozen edge-aware graph transformer prior"
                    )
                ),
            )
            result.append(proposal)
            summary["accepted"].append(proposal.to_dict())
            if len(result) >= self.config.max_relations_per_edge:
                break
        summary["status"] = "accepted" if result else "rejected_no_mapped_relation"
        return result, summary


class RelagsPretrainedGraphBackend:
    """Checkpoint-compatible frozen ReLaGS graph-transformer backend."""

    def __init__(self, config: GraphContextConfig, *, output_dir: Path | None = None) -> None:
        self.config = config
        self.output_dir = output_dir

    @torch.inference_mode()
    def predict(
        self,
        instances: list[UnifiedInstance],
        pairs: list[CandidatePair],
        coordinate_system: CoordinateSystem,
        *,
        directed_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[list[RawGraphPrediction], dict[str, Any]]:
        device = _resolve_device(self.config.device)
        node_ids = [instance.instance_id for instance in instances]
        node_index = {instance_id: index for index, instance_id in enumerate(node_ids)}
        edge_ids = _directed_edge_ids(pairs, directed_edges)
        edge_ids = [edge for edge in edge_ids if edge[0] in node_index and edge[1] in node_index]
        if not edge_ids:
            return [], {"status": "no_valid_directed_edges"}

        semantic, semantic_debug = self._semantic_features(instances, device)
        if semantic is None:
            return [], {
                "status": "insufficient_semantic_features",
                "semantic_features": semantic_debug,
            }
        centers, rotations, extents = _node_obb_tensors(
            instances,
            coordinate_system,
            center_geometry=self.config.center_node_geometry,
        )
        edge_index = torch.tensor(
            [[node_index[source] for source, _ in edge_ids], [node_index[target] for _, target in edge_ids]],
            dtype=torch.long,
            device=device,
        )
        centers = centers.to(device)
        rotations = rotations.to(device)
        extents = extents.to(device)
        node_geometry = _build_legacy_node_geometry(centers, rotations, extents)
        edge_geometry = _build_legacy_edge_geometry(centers, rotations, extents, edge_index)

        relation_names, relation_embeddings = self._relationship_embeddings(device)
        model, checkpoint_debug = self._load_model(device)
        edge_init = torch.zeros((edge_index.shape[1], 512), dtype=torch.float32, device=device)
        edge_embeddings = model(
            edge_index,
            edge_init,
            edge_geometry,
            semantic,
            node_geometry,
        )
        similarities = F.normalize(edge_embeddings.float(), dim=-1) @ F.normalize(relation_embeddings.float(), dim=-1).T
        count = min(max(self.config.top_k, 2), len(relation_names))
        values, indices = torch.topk(similarities, k=count, dim=1)
        posteriors = torch.softmax(
            similarities / self.config.confidence_temperature,
            dim=1,
        )

        predictions: list[RawGraphPrediction] = []
        for edge_number, (subject_id, object_id) in enumerate(edge_ids):
            for rank in range(count):
                relation_index = int(indices[edge_number, rank])
                predictions.append(
                    RawGraphPrediction(
                        subject_id=subject_id,
                        object_id=object_id,
                        relation=relation_names[relation_index],
                        similarity=float(values[edge_number, rank]),
                        posterior=float(posteriors[edge_number, relation_index]),
                        rank=rank + 1,
                        ranking_score=float(similarities[edge_number, relation_index]),
                    )
                )
        return predictions, {
            "status": "ok",
            "device": str(device),
            "num_nodes": len(instances),
            "num_directed_edges": len(edge_ids),
            "node_geometry_shape": list(node_geometry.shape),
            "edge_geometry_shape": list(edge_geometry.shape),
            "semantic_features": semantic_debug,
            "checkpoint": checkpoint_debug,
            "relationship_vocabulary_size": len(relation_names),
            "geometry_compatibility": (
                "ReLaGS checkpoint convention: Open3D full extents are retained in features "
                "although the original helper describes them as half extents"
            ),
        }

    def _semantic_features(
        self,
        instances: list[UnifiedInstance],
        device: torch.device,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        dimension = self.config.semantic_feature_dim
        vectors: list[np.ndarray | None] = []
        sources: list[str] = []
        for instance in instances:
            vector = _compatible_feature(instance, dimension)
            vectors.append(vector)
            sources.append("instance_feature" if vector is not None else "missing")
        compatible = sum(vector is not None for vector in vectors)
        coverage = compatible / max(len(instances), 1)

        label_fallback_count = 0
        multiview_label_fallback_count = 0
        fallback_mode = self.config.semantic_feature_source
        if compatible < len(instances) and fallback_mode in {
            "compatible_or_label_clip",
            "compatible_or_multiview_label_clip",
        }:
            missing_indices = [index for index, vector in enumerate(vectors) if vector is None]
            if fallback_mode == "compatible_or_multiview_label_clip":
                label_vectors = self._encode_multiview_names(
                    [instances[index] for index in missing_indices], device
                )
                fallback_source = "multiview_label_clip_fallback"
            else:
                label_vectors = self._encode_labels(
                    [instances[index].label for index in missing_indices], device
                )
                fallback_source = "label_clip_fallback"
            if label_vectors.shape != (len(missing_indices), dimension):
                raise ValueError(
                    "Label CLIP feature shape mismatch: "
                    f"expected {(len(missing_indices), dimension)}, got {tuple(label_vectors.shape)}"
                )
            for index, vector in zip(missing_indices, label_vectors, strict=True):
                vectors[index] = vector
                sources[index] = fallback_source
                label_fallback_count += 1
                if fallback_mode == "compatible_or_multiview_label_clip":
                    multiview_label_fallback_count += 1
            coverage = 1.0

        debug = {
            "required_dimension": dimension,
            "compatible_instance_features": compatible,
            "label_clip_fallbacks": label_fallback_count,
            "multiview_label_clip_fallbacks": multiview_label_fallback_count,
            "total_nodes": len(instances),
            "coverage": coverage,
            "source_by_node": {
                instance.instance_id: source for instance, source in zip(instances, sources, strict=True)
            },
        }
        if coverage < self.config.minimum_feature_coverage:
            message = (
                f"Compatible semantic feature coverage {coverage:.3f} is below "
                f"{self.config.minimum_feature_coverage:.3f}"
            )
            if self.config.missing_feature_policy == "error":
                raise ValueError(message)
            if self.config.missing_feature_policy == "skip_scene":
                debug["reason"] = message
                return None, debug
        if any(vector is None for vector in vectors):
            if self.config.missing_feature_policy != "zero_fill":
                debug["reason"] = "Missing node features remain after configured adapters"
                return None, debug
            vectors = [np.zeros(dimension, dtype=np.float32) if vector is None else vector for vector in vectors]
            debug["zero_filled_nodes"] = sum(source == "missing" for source in sources)
        matrix = np.stack(vectors).astype(np.float32, copy=False)
        tensor = F.normalize(torch.from_numpy(matrix).to(device), dim=-1)
        return tensor, debug

    def _encode_labels(self, labels: list[str], device: torch.device) -> np.ndarray:
        if not labels:
            return np.zeros((0, self.config.semantic_feature_dim), dtype=np.float32)
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError("semantic_feature_source=compatible_or_label_clip requires open-clip-torch") from exc
        pretrained = self.config.label_clip_checkpoint_path or self.config.label_clip_pretrained
        precision = "fp16" if device.type == "cuda" else "fp32"
        model, _, _ = open_clip.create_model_and_transforms(
            self.config.label_clip_model,
            pretrained=pretrained,
            precision=precision,
            device=str(device),
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(self.config.label_clip_model)
        templates = self.config.label_prompt_templates or ("{}",)
        prompts = [template.format(label) for label in labels for template in templates]
        chunks: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(prompts), 64):
                tokens = tokenizer(prompts[start : start + 64]).to(device)
                chunks.append(F.normalize(model.encode_text(tokens).float(), dim=-1))
        features = F.normalize(
            torch.cat(chunks, dim=0).reshape(len(labels), len(templates), -1).mean(dim=1),
            dim=-1,
        )
        return features.cpu().numpy().astype(np.float32)

    def _encode_multiview_names(
        self,
        instances: list[UnifiedInstance],
        device: torch.device,
    ) -> np.ndarray:
        """Average CLIP embeddings of deterministic multi-view instance names.

        Upstream Qwen observations often retain the correct category in
        ``all_names`` even when the final majority label is generic or wrong.
        Encoding every unique observed name separately and averaging their
        normalized vectors preserves that evidence without using GT labels or
        a learned test-time projection.
        """

        if not instances:
            return np.zeros((0, self.config.semantic_feature_dim), dtype=np.float32)
        groups: list[list[str]] = []
        flattened: list[str] = []
        for instance in instances:
            names: list[str] = []
            for value in (instance.label, *instance.all_names):
                normalized = " ".join(str(value).strip().lower().replace("_", " ").split())
                if normalized and normalized not in names:
                    names.append(normalized)
            names = names[:8] or ["unknown"]
            groups.append(names)
            flattened.extend(names)

        encoded = self._encode_labels(flattened, device)
        rows: list[np.ndarray] = []
        offset = 0
        for names in groups:
            group = encoded[offset : offset + len(names)]
            offset += len(names)
            mean = np.mean(group, axis=0)
            norm = float(np.linalg.norm(mean))
            rows.append(mean / max(norm, 1e-12))
        return np.stack(rows).astype(np.float32, copy=False)

    def _relationship_embeddings(self, device: torch.device) -> tuple[list[str], torch.Tensor]:
        names = list(self.config.relationship_vocabulary)
        cache_path = Path(self.config.relationship_embeddings_cache)
        if self.output_dir is not None and not cache_path.is_absolute():
            cache_path = self.output_dir / cache_path
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as data:
                cached_names = [str(value) for value in data["relationship_names"].tolist()]
                features = np.asarray(data["features"], dtype=np.float32)
            if cached_names == names and features.shape == (len(names), 512):
                return names, F.normalize(torch.from_numpy(features).to(device), dim=-1)
            logger.warning("Ignoring incompatible graph relationship embedding cache: %s", cache_path)

        _ensure_ptxas_on_path()
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(
            self.config.relationship_encoder_model,
            trust_remote_code=True,
            local_files_only=self.config.relationship_encoder_local_files_only,
        )
        encoder = encoder.to(torch.bfloat16).to(device) if device.type == "cuda" else encoder.to(device)
        encoder.eval()
        encoded = encoder.encode(names, task="text-matching", truncate_dim=512)
        features = np.asarray(encoded, dtype=np.float32)
        if features.shape != (len(names), 512):
            raise ValueError(f"Jina relationship feature shape is {features.shape}, expected {(len(names), 512)}")
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            relationship_names=np.asarray(names, dtype=str),
            features=features,
            encoder_model=np.asarray(self.config.relationship_encoder_model),
            encoder_task=np.asarray("text-matching"),
        )
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return names, torch.from_numpy(features).to(device)

    def _load_model(self, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
        checkpoint_path = Path(self.config.checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"ReLaGS graph checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Unsupported graph checkpoint object: {type(checkpoint)!r}")
        state = checkpoint.get("model_state", checkpoint.get("model_state_dict", checkpoint))
        layer_indices = {
            int(key.split(".")[1])
            for key in state
            if key.startswith("graph_transformer_layers.") and key.split(".")[1].isdigit()
        }
        layers = max(layer_indices) + 1 if layer_indices else 1
        model = _SceneGraphEdgeNet(layers=layers, node_feature_dim=self.config.semantic_feature_dim)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint architecture mismatch: missing={list(missing)}, unexpected={list(unexpected)}"
            )
        model = model.to(device).eval()
        return model, {
            "path": str(checkpoint_path),
            "epoch": checkpoint.get("epoch"),
            "layers": layers,
            "state_tensors": len(state),
        }


class CHiGERGraphBackend:
    """Inference adapter for a trained CHiGER research checkpoint."""

    def __init__(self, config: GraphContextConfig, *, output_dir: Path | None = None) -> None:
        self.config = config
        self.output_dir = output_dir

    @torch.inference_mode()
    def predict(
        self,
        instances: list[UnifiedInstance],
        pairs: list[CandidatePair],
        coordinate_system: CoordinateSystem,
        *,
        directed_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[list[RawGraphPrediction], dict[str, Any]]:
        from funfact.relation_gnn.model import CHiGERConfig, CHiGERRelationTransformer, build_reverse_edge_index

        device = _resolve_device(self.config.device)
        node_ids = [instance.instance_id for instance in instances]
        node_index = {instance_id: index for index, instance_id in enumerate(node_ids)}
        edge_ids = _directed_edge_ids(pairs, directed_edges)
        edge_ids = [edge for edge in edge_ids if edge[0] in node_index and edge[1] in node_index]
        if not edge_ids:
            return [], {"status": "no_valid_directed_edges"}

        semantic_backend = RelagsPretrainedGraphBackend(self.config, output_dir=self.output_dir)
        semantic, semantic_debug = semantic_backend._semantic_features(instances, device)
        if semantic is None:
            return [], {
                "status": "insufficient_semantic_features",
                "semantic_features": semantic_debug,
            }
        centers, rotations, extents = _node_obb_tensors(
            instances,
            coordinate_system,
            center_geometry=self.config.center_node_geometry,
        )
        edge_index = torch.tensor(
            [
                [node_index[source] for source, _ in edge_ids],
                [node_index[target] for _, target in edge_ids],
            ],
            dtype=torch.long,
            device=device,
        )
        centers = centers.to(device)
        rotations = rotations.to(device)
        extents = extents.to(device)
        node_geometry = _build_legacy_node_geometry(centers, rotations, extents)
        edge_geometry = _build_legacy_edge_geometry(centers, rotations, extents, edge_index)
        reverse_edge_index = build_reverse_edge_index(edge_index, node_count=len(instances))
        parent_index = _chiger_parent_index(instances, node_index, device)
        view_stats = _chiger_view_stats(instances, device)

        checkpoint_path = Path(self.config.checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"CHiGER graph checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture") != "CHiGER":
            raise ValueError(f"Checkpoint is not a CHiGER model: {checkpoint_path}")
        model_config = CHiGERConfig(**checkpoint["model_config"])
        if model_config.semantic_dim != semantic.shape[1]:
            raise ValueError(
                f"CHiGER semantic dimension {model_config.semantic_dim} does not match input {semantic.shape[1]}"
            )
        model = CHiGERRelationTransformer(model_config)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model = model.to(device).eval()
        relation_names = [str(value) for value in checkpoint["relation_names"]]
        relation_embeddings = F.normalize(
            torch.as_tensor(checkpoint["relation_text_embeddings"], dtype=torch.float32, device=device),
            dim=-1,
        )
        relation_family_index = torch.as_tensor(
            checkpoint["relation_family_index"],
            dtype=torch.long,
            device=device,
        )
        output = model(
            edge_index,
            semantic,
            node_geometry,
            edge_geometry,
            relation_text_embeddings=relation_embeddings,
            relation_family_index=relation_family_index,
            node_view_stats=view_stats,
            parent_index=parent_index,
            reverse_edge_index=reverse_edge_index,
        )
        assert output.relation_logits is not None
        cosine_similarities = output.relation_embeddings @ relation_embeddings.T
        ranking_scores = output.relation_logits
        count = min(max(self.config.top_k, 2), len(relation_names))
        _, indices = torch.topk(ranking_scores, k=count, dim=1)
        posteriors = torch.softmax(ranking_scores / self.config.confidence_temperature, dim=1)

        predictions: list[RawGraphPrediction] = []
        for edge_number, (subject_id, object_id) in enumerate(edge_ids):
            for rank in range(count):
                relation_index = int(indices[edge_number, rank])
                predictions.append(
                    RawGraphPrediction(
                        subject_id=subject_id,
                        object_id=object_id,
                        relation=relation_names[relation_index],
                        similarity=float(cosine_similarities[edge_number, relation_index]),
                        posterior=float(posteriors[edge_number, relation_index]),
                        rank=rank + 1,
                        ranking_score=float(ranking_scores[edge_number, relation_index]),
                    )
                )
        return predictions, {
            "status": "ok",
            "device": str(device),
            "num_nodes": len(instances),
            "num_directed_edges": len(edge_ids),
            "checkpoint": {
                "path": str(checkpoint_path),
                "epoch": checkpoint.get("epoch"),
                "architecture": checkpoint.get("architecture"),
                "model_config": model_config.to_dict(),
            },
            "semantic_features": semantic_debug,
            "cross_view": {
                "mean_reliability": float(output.semantic_reliability.mean()),
                "mean_prior": float(output.reliability_prior.mean()),
            },
            "router_mean": [float(value) for value in output.router_weights.mean(dim=0)],
            "hierarchy_edges": int((parent_index >= 0).sum()),
            "reverse_edge_coverage": float((reverse_edge_index >= 0).float().mean()),
            "relationship_vocabulary_size": len(relation_names),
        }


class CHiGERRelagsFusionBackend:
    """Fuse frozen ReLaGS and CHiGER rankings with validation-selected weights."""

    def __init__(self, config: GraphContextConfig, *, output_dir: Path | None = None) -> None:
        self.config = config
        self.output_dir = output_dir

    @torch.inference_mode()
    def predict(
        self,
        instances: list[UnifiedInstance],
        pairs: list[CandidatePair],
        coordinate_system: CoordinateSystem,
        *,
        directed_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[list[RawGraphPrediction], dict[str, Any]]:
        vocabulary_size = len(self.config.relationship_vocabulary)
        common = {
            "top_k": vocabulary_size,
            "max_relations_per_edge": vocabulary_size,
            "min_similarity": -1.0,
            "min_top1_margin": 0.0,
            "none_blocks_edge": False,
            "allowed_relations": (),
        }
        relags_config = replace(
            self.config,
            backend="relags_pretrained",
            checkpoint_path=self.config.relags_checkpoint_path,
            **common,
        )
        chiger_config = replace(self.config, backend="chiger", **common)
        relags_predictions, relags_debug = RelagsPretrainedGraphBackend(
            relags_config, output_dir=self.output_dir
        ).predict(instances, pairs, coordinate_system, directed_edges=directed_edges)
        chiger_predictions, chiger_debug = CHiGERGraphBackend(
            chiger_config, output_dir=self.output_dir
        ).predict(instances, pairs, coordinate_system, directed_edges=directed_edges)
        if relags_debug.get("status") != "ok" or chiger_debug.get("status") != "ok":
            return [], {
                "status": "component_error",
                "relags": relags_debug,
                "chiger": chiger_debug,
            }

        relags_by_edge = _predictions_by_edge(relags_predictions)
        chiger_by_edge = _predictions_by_edge(chiger_predictions)
        weight = self.config.fusion_chiger_weight
        constant = self.config.fusion_rrf_constant
        method = self.config.fusion_method
        predictions: list[RawGraphPrediction] = []
        common_edges = sorted(set(relags_by_edge) & set(chiger_by_edge))
        for edge in common_edges:
            relags = {item.relation: item for item in relags_by_edge[edge]}
            chiger = {item.relation: item for item in chiger_by_edge[edge]}
            names = sorted(set(relags) & set(chiger))
            if method == "rrf":
                fused = {
                    name: (1.0 - weight) / (constant + relags[name].rank)
                    + weight / (constant + chiger[name].rank)
                    for name in names
                }
            elif method == "zscore":
                relags_scores = torch.tensor(
                    [relags[name].ranking_score for name in names], dtype=torch.float32
                )
                chiger_scores = torch.tensor(
                    [chiger[name].ranking_score for name in names], dtype=torch.float32
                )

                def standardize(values: torch.Tensor) -> torch.Tensor:
                    return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)

                fused_values = (1.0 - weight) * standardize(relags_scores) + weight * standardize(
                    chiger_scores
                )
                fused = {
                    name: float(value)
                    for name, value in zip(names, fused_values.tolist(), strict=True)
                }
            else:  # Protected by configuration validation; retained for direct construction.
                raise ValueError(f"Unsupported graph fusion method: {method!r}")
            ordered = sorted(names, key=lambda name: (-fused[name], name))
            maximum = max((abs(fused[name]) for name in ordered), default=1.0)
            logits = torch.tensor([fused[name] for name in ordered], dtype=torch.float32)
            posteriors = torch.softmax(logits / self.config.confidence_temperature, dim=0)
            for rank, name in enumerate(ordered[: self.config.top_k], start=1):
                predictions.append(
                    RawGraphPrediction(
                        subject_id=edge[0],
                        object_id=edge[1],
                        relation=name,
                        similarity=float(fused[name] / max(maximum, 1e-12)),
                        posterior=float(posteriors[rank - 1]),
                        rank=rank,
                        ranking_score=float(fused[name]),
                    )
                )
        return predictions, {
            "status": "ok",
            "method": "reciprocal_rank_fusion" if method == "rrf" else "standardized_score_fusion",
            "chiger_weight": weight,
            "relags_weight": 1.0 - weight,
            "rrf_constant": constant,
            "num_directed_edges": len(common_edges),
            "relags": relags_debug,
            "chiger": chiger_debug,
        }


class _NodeEncoder(nn.Module):
    def __init__(self, geo_dim: int = 19, clip_dim: int = 768, out_dim: int = 512) -> None:
        super().__init__()
        self.geo_mlp = nn.Sequential(nn.Linear(geo_dim, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU())
        self.txt_proj = nn.Sequential(
            nn.Linear(clip_dim, clip_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(clip_dim, clip_dim),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(64 + clip_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, geometry: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.txt_proj(semantic), self.geo_mlp(geometry)], dim=-1))


class _EdgeEncoder(nn.Module):
    def __init__(self, geo_dim: int = 19, node_dim: int = 768, out_dim: int = 512) -> None:
        super().__init__()
        self.geo_proj = nn.Sequential(nn.Linear(geo_dim, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64))
        self.txt_proj = nn.Sequential(
            nn.Linear(node_dim * 2, out_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(out_dim, out_dim),
        )
        self.fuse = nn.Sequential(nn.Linear(out_dim + 64, out_dim), nn.Sigmoid())

    def forward(
        self,
        geometry: torch.Tensor,
        node_semantic: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source, target = edge_index
        node_pair = torch.cat([node_semantic[source], node_semantic[target]], dim=-1)
        semantic = self.txt_proj(node_pair)
        fused = self.fuse(torch.cat([semantic, self.geo_proj(geometry)], dim=-1))
        return F.normalize(fused, dim=-1), semantic


class _MultiHeadAttentionLayerWithEdge(nn.Module):
    def __init__(self, in_dim: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = in_dim // num_heads
        self.Q = nn.Linear(in_dim, in_dim, bias=False)
        self.K = nn.Linear(in_dim, in_dim, bias=False)
        self.V = nn.Linear(in_dim, in_dim, bias=False)
        self.proj_e = nn.Linear(in_dim, in_dim, bias=False)
        self.edge_mlp = nn.Sequential(nn.Linear(in_dim * 3, in_dim), nn.ReLU(), nn.Linear(in_dim, in_dim))
        self.edge_gate = nn.Linear(in_dim, in_dim)
        self.edge_ln = nn.LayerNorm(in_dim)
        self.scale = 1.0 / math.sqrt(self.out_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_count = nodes.shape[0]
        edge_count = edges.shape[0]
        source, target = edge_index
        query = self.Q(nodes).reshape(node_count, self.num_heads, self.out_dim)
        key = self.K(nodes).reshape(node_count, self.num_heads, self.out_dim)
        value = self.V(nodes).reshape(node_count, self.num_heads, self.out_dim)
        projected_edge = self.proj_e(edges).reshape(edge_count, self.num_heads, self.out_dim)
        logits = (query[target] * key[source]).sum(-1) * self.scale
        logits += (projected_edge * key[source]).sum(-1) * self.scale
        attention = _segment_softmax(logits, target, node_count)
        messages = attention.unsqueeze(-1) * value[source]
        node_output = torch.zeros(
            (node_count, self.num_heads, self.out_dim),
            dtype=messages.dtype,
            device=messages.device,
        )
        node_output.index_add_(0, target, messages)
        denominator = torch.zeros((node_count, self.num_heads), dtype=attention.dtype, device=attention.device)
        denominator.index_add_(0, target, attention)
        node_output = node_output / (denominator.unsqueeze(-1) + 1e-6)

        edge_delta = self.edge_mlp(torch.cat([nodes[source], nodes[target], edges], dim=-1))
        updated_edges = edges + torch.sigmoid(self.edge_gate(edges)) * edge_delta
        updated_edges = F.normalize(self.edge_ln(updated_edges), dim=-1)
        return node_output, updated_edges.reshape(edge_count, self.num_heads, self.out_dim)


class _FeedForward(nn.Module):
    def __init__(self, dimension: int = 512, hidden: int = 1024) -> None:
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(dimension, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, dimension))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.ff(value)


class _EdgeAwareGraphBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _MultiHeadAttentionLayerWithEdge()
        self.norm1_node = nn.LayerNorm(512)
        self.norm1_edge = nn.LayerNorm(512)
        self.norm2_node = nn.LayerNorm(512)
        self.norm2_edge = nn.LayerNorm(512)
        self.ffn_node = _FeedForward()
        self.ffn_edge = _FeedForward()
        self.edge_gate1 = nn.Linear(512, 512)
        self.edge_gate2 = nn.Linear(512, 512)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_attention, edge_attention = self.attn(nodes, edge_index, edges)
        node_attention = node_attention.reshape(nodes.shape[0], -1)
        edge_attention = edge_attention.reshape(edges.shape[0], -1)
        nodes = self.norm1_node(nodes + node_attention)
        nodes = self.norm2_node(nodes + self.ffn_node(nodes))
        edges = self.norm1_edge(edges + torch.sigmoid(self.edge_gate1(edges)) * edge_attention)
        edges = self.norm2_edge(edges + torch.sigmoid(self.edge_gate2(edges)) * self.ffn_edge(edges))
        return nodes, F.normalize(edges, dim=-1)


class _SceneGraphEdgeNet(nn.Module):
    def __init__(self, *, layers: int = 1, node_feature_dim: int = 768) -> None:
        super().__init__()
        self.edge_encoder = _EdgeEncoder(node_dim=node_feature_dim)
        self.node_encoder = _NodeEncoder(clip_dim=node_feature_dim)
        self.graph_transformer_layers = nn.ModuleList([_EdgeAwareGraphBlock() for _ in range(layers)])

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_init: torch.Tensor,
        edge_geometry: torch.Tensor,
        node_semantic: torch.Tensor,
        node_geometry: torch.Tensor,
    ) -> torch.Tensor:
        del edge_init  # ReLaGS' released checkpoint defines this input but never consumes it.
        nodes = self.node_encoder(node_geometry, node_semantic)
        edges, _ = self.edge_encoder(edge_geometry, node_semantic, edge_index)
        for layer in self.graph_transformer_layers:
            nodes, edges = layer(nodes, edges, edge_index)
        return edges


def _segment_softmax(logits: torch.Tensor, index: torch.Tensor, groups: int) -> torch.Tensor:
    """Numerically stable softmax over incoming edges for every target node/head."""

    expanded_index = index[:, None].expand_as(logits)
    maxima = torch.full(
        (groups, logits.shape[1]),
        -torch.inf,
        dtype=logits.dtype,
        device=logits.device,
    )
    maxima.scatter_reduce_(0, expanded_index, logits, reduce="amax", include_self=True)
    exponent = torch.exp(logits - maxima[index])
    denominator = torch.zeros_like(maxima)
    denominator.scatter_add_(0, expanded_index, exponent)
    return exponent / (denominator[index] + 1e-12)


def _build_legacy_node_geometry(
    centers: torch.Tensor,
    rotations: torch.Tensor,
    extents: torch.Tensor,
) -> torch.Tensor:
    log_extents = torch.log(extents.clamp_min(1e-6))
    ratios = torch.stack(
        [
            extents[:, 0] / (extents[:, 1] + 1e-6),
            extents[:, 1] / (extents[:, 2] + 1e-6),
            extents[:, 0] / (extents[:, 2] + 1e-6),
        ],
        dim=-1,
    )
    # Preserve the released checkpoint's feature convention. Open3D returns
    # full extents, while the original helper multiplied their product by 8.
    volume = 8.0 * extents.prod(dim=-1, keepdim=True)
    orientation = torch.cat([rotations[:, :, 0], rotations[:, :, 1]], dim=-1)
    return torch.cat([centers, extents, log_extents, ratios, volume, orientation], dim=-1)


def _build_legacy_edge_geometry(
    centers: torch.Tensor,
    rotations: torch.Tensor,
    extents: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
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
    volume_difference = (torch.log(target_extent.prod(-1) + 1e-6) - torch.log(source_extent.prod(-1) + 1e-6)).unsqueeze(
        -1
    )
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


def _node_obb_tensors(
    instances: list[UnifiedInstance],
    coordinate_system: CoordinateSystem,
    *,
    center_geometry: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    transform = _world_to_semantic_matrix(coordinate_system)
    centers: list[np.ndarray] = []
    rotations: list[np.ndarray] = []
    extents: list[np.ndarray] = []
    for instance in instances:
        if not instance.has_geometry:
            raise ValueError(f"Graph-context node {instance.instance_id!r} has no finite 3D geometry")
        center = _metadata_array(instance, "packed_obb_center", (3,))
        rotation = _metadata_array(instance, "packed_obb_rotation", (3, 3))
        extent = _metadata_array(instance, "packed_obb_extent", (3,))
        if center is None:
            center = np.asarray(instance.center, dtype=np.float32)
        if rotation is None:
            rotation = np.eye(3, dtype=np.float32)
        if extent is None:
            extent = np.asarray(instance.size, dtype=np.float32)
            # Generic instances use an AABB. Axis signs/permutations are
            # applied to the size while preserving positive full lengths.
            extent = np.abs(transform) @ extent
            rotation = np.eye(3, dtype=np.float32)
        else:
            rotation = transform @ rotation
        centers.append(transform @ center)
        rotations.append(rotation)
        extents.append(np.maximum(extent, 1e-6))
    center_array = np.stack(centers).astype(np.float32)
    if center_geometry:
        center_array -= center_array.mean(axis=0, keepdims=True)
    return (
        torch.from_numpy(center_array),
        torch.from_numpy(np.stack(rotations).astype(np.float32)),
        torch.from_numpy(np.stack(extents).astype(np.float32)),
    )


def _world_to_semantic_matrix(coordinate_system: CoordinateSystem) -> np.ndarray:
    columns = [coordinate_system.world_to_semantic(np.eye(3, dtype=np.float32)[axis]) for axis in range(3)]
    return np.stack(columns, axis=1).astype(np.float32)


def _metadata_array(
    instance: UnifiedInstance,
    key: str,
    shape: tuple[int, ...],
) -> np.ndarray | None:
    value = instance.metadata.get(key)
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if array.shape != shape or not np.isfinite(array).all():
        return None
    return array


def _chiger_parent_index(
    instances: list[UnifiedInstance],
    node_index: dict[str, int],
    device: torch.device,
) -> torch.Tensor:
    """Convert upstream object-part links to indices without using GT predicates."""

    values = [
        node_index.get(instance.parent_id, -1) if instance.parent_id is not None else -1
        for instance in instances
    ]
    return torch.tensor(values, dtype=torch.long, device=device)


def _chiger_view_stats(instances: list[UnifiedInstance], device: torch.device) -> torch.Tensor:
    """Read six normalized cross-view summaries, with conservative fallbacks."""

    rows: list[list[float]] = []
    for instance in instances:
        explicit = instance.metadata.get("cross_view_stats")
        if explicit is not None:
            try:
                array = np.asarray(explicit, dtype=np.float32).reshape(6)
            except (TypeError, ValueError):
                array = np.zeros(6, dtype=np.float32)
            if np.isfinite(array).all():
                rows.append(np.clip(array, 0.0, 1.0).tolist())
                continue
        view_count = max(0.0, float(instance.metadata.get("visible_view_count", 0.0) or 0.0))
        count_score = min(1.0, math.log1p(view_count) / math.log(65.0))
        confidence = float(np.clip(instance.confidence, 0.0, 1.0))
        # Unknown view distributions must not be presented as high-quality
        # evidence. Semantic confidence supplies only the consistency slot.
        rows.append([count_score, 0.0, 1.0, 0.0, confidence, 1.0 - confidence])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def _compatible_feature(instance: UnifiedInstance, dimension: int) -> np.ndarray | None:
    for value in (instance.clip_feature, instance.metadata.get("semantic_feature_vector")):
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            array = value.detach().float().cpu().numpy()
        else:
            try:
                array = np.asarray(value, dtype=np.float32)
            except (TypeError, ValueError):
                continue
        array = array.reshape(-1)
        if array.size == dimension and np.isfinite(array).all() and np.linalg.norm(array) > 1e-12:
            return array
    return None


def _directed_edge_ids(
    pairs: list[CandidatePair],
    directed_edges: set[tuple[str, str]] | None,
) -> list[tuple[str, str]]:
    pair_keys = {pair.key for pair in pairs}
    if directed_edges is not None:
        return sorted(
            (str(source), str(target))
            for source, target in directed_edges
            if tuple(sorted((str(source), str(target)))) in pair_keys and source != target
        )
    result: set[tuple[str, str]] = set()
    for pair in pairs:
        result.add((pair.first.instance_id, pair.second.instance_id))
        result.add((pair.second.instance_id, pair.first.instance_id))
    return sorted(result)


def _canonical_relation(relation: str, relation_map: dict[str, str | None]) -> str | None:
    raw = " ".join(str(relation).strip().lower().replace("_", " ").split())
    normalized_map = {
        " ".join(str(key).strip().lower().replace("_", " ").split()): value for key, value in relation_map.items()
    }
    if raw in normalized_map:
        value = normalized_map[raw]
        return None if value is None else normalize_relation(value)
    return normalize_relation(raw)


def _relation_type(relation: str) -> str:
    if relation in GEOMETRIC_RELATIONS or relation in {"bigger_than", "smaller_than", "same_symmetry_as"}:
        return "spatial"
    return "structural"


def _calibrated_confidence(
    similarity: float,
    margin: float,
    config: GraphContextConfig,
) -> float:
    score_confidence = 1.0 / (1.0 + math.exp(-(similarity - config.min_similarity) / config.confidence_temperature))
    margin_confidence = 1.0 / (1.0 + math.exp(-(margin - config.min_top1_margin) / config.confidence_temperature))
    return float(np.clip(score_confidence * (0.5 + 0.5 * margin_confidence), 0.0, 1.0))


def _raw_prediction_dict(prediction: RawGraphPrediction) -> dict[str, Any]:
    return {
        "relation": prediction.relation,
        "similarity": float(prediction.similarity),
        "posterior": float(prediction.posterior),
        "rank": int(prediction.rank),
        "ranking_score": prediction.ranking_score,
    }


def _predictions_by_edge(
    predictions: list[RawGraphPrediction],
) -> dict[tuple[str, str], list[RawGraphPrediction]]:
    grouped: dict[tuple[str, str], list[RawGraphPrediction]] = {}
    for prediction in predictions:
        grouped.setdefault((prediction.subject_id, prediction.object_id), []).append(prediction)
    return grouped


def _resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("graph_context.device requests CUDA, but torch.cuda.is_available() is false")
    return device


def _ensure_ptxas_on_path() -> None:
    """Make Jina's FlashAttention/Triton encoder find the active env ptxas."""

    binary_dir = str(Path(sys.executable).resolve().parent)
    ptxas = Path(binary_dir) / "ptxas"
    if ptxas.exists() and binary_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = binary_dir + os.pathsep + os.environ.get("PATH", "")
