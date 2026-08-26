"""Trainable relation GNNs for open-vocabulary 3D scene graphs.

The package is intentionally separate from :mod:`funfact.relation_inference`:
the latter remains a training-free geometry/LLM pipeline, while this package
contains research models that must be trained and evaluated with an explicit
dataset split.
"""

from .losses import RelationLossConfig, compute_relation_loss
from .model import CHiGERConfig, CHiGEROutput, CHiGERRelationTransformer

__all__ = [
    "CHiGERConfig",
    "CHiGEROutput",
    "CHiGERRelationTransformer",
    "RelationLossConfig",
    "compute_relation_loss",
]
