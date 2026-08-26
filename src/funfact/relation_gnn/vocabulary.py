"""Relation-family and logic metadata derived from a text vocabulary."""

from __future__ import annotations

import torch

from .data import normalize_relation_name

_DIRECTIONAL = {
    "left",
    "right",
    "front",
    "behind",
    "higher than",
    "lower than",
}
_METRIC = {"close by", "bigger than", "smaller than", "same symmetry as", "same as"}
_TOPOLOGY_SUPPORT = {
    "supported by",
    "inside",
    "attached to",
    "standing on",
    "lying on",
    "hanging on",
    "connected to",
    "leaning against",
    "build in",
    "standing in",
    "cover",
    "lying in",
    "hanging in",
}

_INVERSE = {
    "left": "right",
    "right": "left",
    "front": "behind",
    "behind": "front",
    "higher than": "lower than",
    "lower than": "higher than",
    "bigger than": "smaller than",
    "smaller than": "bigger than",
    "close by": "close by",
    "same symmetry as": "same symmetry as",
    "same as": "same as",
    "attached to": "attached to",
    "connected to": "connected to",
}

_EXCLUSIVE_GROUPS = (
    ("left", "right"),
    ("front", "behind"),
    ("higher than", "lower than"),
    ("bigger than", "smaller than"),
)


def relation_family_indices(names: list[str]) -> torch.Tensor:
    """Map vocabulary entries to direction/metric/topology/structural IDs."""

    result: list[int] = []
    for name in names:
        normalized = normalize_relation_name(name)
        if normalized in _DIRECTIONAL:
            result.append(0)
        elif normalized in _METRIC:
            result.append(1)
        elif normalized in _TOPOLOGY_SUPPORT:
            result.append(2)
        else:
            result.append(3)
    return torch.tensor(result, dtype=torch.long)


def inverse_relation_indices(names: list[str]) -> torch.Tensor:
    lookup = {normalize_relation_name(name): index for index, name in enumerate(names)}
    return torch.tensor(
        [lookup.get(_INVERSE.get(normalize_relation_name(name), ""), -1) for name in names],
        dtype=torch.long,
    )


def mutually_exclusive_indices(names: list[str]) -> tuple[tuple[int, ...], ...]:
    lookup = {normalize_relation_name(name): index for index, name in enumerate(names)}
    result: list[tuple[int, ...]] = []
    for group in _EXCLUSIVE_GROUPS:
        indices = tuple(lookup[name] for name in group if name in lookup)
        if len(indices) > 1:
            result.append(indices)
    return tuple(result)
