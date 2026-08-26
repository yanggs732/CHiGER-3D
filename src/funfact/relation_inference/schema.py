"""Pydantic schema for exported scene-graph documents."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CoordinateSystemModel(BaseModel):
    right_axis: str
    front_axis: str
    up_axis: str
    unit: str


class SceneGraphNodeModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    functional_labels: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    part_ids: list[str] = Field(default_factory=list)


class SceneGraphEdgeModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    subject_id: str
    relation: str
    object_id: str
    relation_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


class SceneGraphDocumentModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    scene_id: str
    coordinate_system: CoordinateSystemModel
    nodes: list[SceneGraphNodeModel]
    edges: list[SceneGraphEdgeModel]


def validate_scene_graph(document: dict[str, Any]) -> SceneGraphDocumentModel:
    """Validate an exported document before it is written to disk."""
    return SceneGraphDocumentModel.model_validate(document)
