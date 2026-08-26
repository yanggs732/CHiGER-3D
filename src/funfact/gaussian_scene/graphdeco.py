"""Compatibility loader for frozen GraphDECO/ReferSplat RGB checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .model import GaussianScene, inverse_sigmoid


_SH_C0 = 0.28209479177387814


def load_graphdeco_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str,
) -> tuple[GaussianScene, dict[str, Any]]:
    """Load the RGB Gaussian tensors from a GraphDECO-style checkpoint.

    Ref-LERF checkpoints store ``(captured_model, iteration)``.  Only frozen
    geometry, opacity and degree-zero color are needed by the sidecar
    referring field; optimizer state and higher-order spherical harmonics are
    deliberately not copied.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise ValueError("Expected a GraphDECO (captured_model, iteration) checkpoint")
    captured, iteration = payload
    if not isinstance(captured, (tuple, list)) or len(captured) < 7:
        raise ValueError("Unsupported GraphDECO captured-model layout")
    active_sh_degree = int(captured[0])
    xyz = captured[1].float()
    features_dc = captured[2].float()
    log_scales = captured[4].float()
    rotations = captured[5].float()
    opacity_logits = captured[6].float()
    if features_dc.ndim != 3 or features_dc.shape[1:] != (1, 3):
        raise ValueError(f"Unexpected degree-zero SH shape: {tuple(features_dc.shape)}")
    if log_scales.shape != xyz.shape or rotations.shape != (xyz.shape[0], 4):
        raise ValueError("Checkpoint Gaussian tensor shapes are inconsistent")
    rgb = (features_dc[:, 0, :] * _SH_C0 + 0.5).clamp(1e-4, 1.0 - 1e-4)
    model = GaussianScene(xyz, rgb, scales=log_scales.exp()[:, 0], opacity=0.5)
    with torch.no_grad():
        model.rgb_logits.copy_(inverse_sigmoid(rgb))
        model.log_scales.copy_(log_scales)
        model.rotation.copy_(torch.nn.functional.normalize(rotations, dim=1))
        model.opacity_logits.copy_(opacity_logits)
    model = model.to(device)
    model.freeze_geometry_and_rgb()
    model.eval()
    return model, {
        "source_checkpoint": str(path),
        "source_iteration": int(iteration),
        "active_sh_degree": active_sh_degree,
        "num_gaussians": model.num_gaussians,
        "color_representation": "degree_zero_spherical_harmonics",
    }
