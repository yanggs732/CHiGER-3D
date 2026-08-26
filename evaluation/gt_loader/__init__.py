"""Ground truth data loaders for different datasets."""

from .base_loader import BaseGTLoader, GTObject, GTRelation
from .fungraph3d_loader import FunGraph3DGroundTruthLoader
from .funthor_loader import FunThorGroundTruthLoader
from .scenefun3d_loader import SceneFun3DGroundTruthLoader

__all__ = [
    "BaseGTLoader",
    "GTObject",
    "GTRelation",
    "FunGraph3DGroundTruthLoader",
    "FunThorGroundTruthLoader",
    "SceneFun3DGroundTruthLoader",
]
