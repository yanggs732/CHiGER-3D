"""Gaussian parameters and the camera-conditioned referring field."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .camera import CameraView, camera_code
from .rasterizer import RasterResult, rasterize_gaussians


def inverse_sigmoid(value: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    value = value.clamp(eps, 1.0 - eps)
    return torch.log(value) - torch.log1p(-value)


class GaussianScene(nn.Module):
    """A compact RGB Gaussian scene initialized directly from RGB-D points.

    The model stores the usual 3DGS attributes (position, scale, rotation,
    opacity and color).  The reference PyTorch rasterizer uses isotropic scale
    for projected footprints and keeps quaternion rotation in the checkpoint;
    the optional native GraphDECO-style backend consumes the same attributes.
    """

    def __init__(
        self,
        xyz: torch.Tensor,
        rgb: torch.Tensor,
        scales: torch.Tensor | float = 0.01,
        *,
        opacity: float = 0.7,
    ) -> None:
        super().__init__()
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("xyz must have shape [N, 3]")
        if rgb.shape != xyz.shape:
            raise ValueError("rgb must have shape [N, 3]")
        if isinstance(scales, torch.Tensor):
            scales_tensor = scales.to(xyz).reshape(-1, 1)
            if scales_tensor.shape[0] == 1:
                scales_tensor = scales_tensor.expand(xyz.shape[0], 1)
        else:
            scales_tensor = torch.full((xyz.shape[0], 1), float(scales), dtype=xyz.dtype, device=xyz.device)
        scales_tensor = scales_tensor.expand(-1, 3).clamp_min(1e-4)
        self.xyz = nn.Parameter(xyz)
        self.log_scales = nn.Parameter(scales_tensor.log())
        self.rotation = nn.Parameter(
            torch.cat(
                [torch.ones(xyz.shape[0], 1, dtype=xyz.dtype, device=xyz.device),
                 torch.zeros(xyz.shape[0], 3, dtype=xyz.dtype, device=xyz.device)],
                dim=1,
            )
        )
        opacity_logit = float(inverse_sigmoid(torch.tensor(opacity)))
        self.opacity_logits = nn.Parameter(
            torch.full((xyz.shape[0], 1), opacity_logit, dtype=xyz.dtype, device=xyz.device)
        )
        self.rgb_logits = nn.Parameter(inverse_sigmoid(rgb))

    @property
    def num_gaussians(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def rgb(self) -> torch.Tensor:
        return self.rgb_logits.sigmoid()

    @property
    def opacity(self) -> torch.Tensor:
        return self.opacity_logits.sigmoid()

    @property
    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()

    @torch.no_grad()
    def freeze_geometry_and_rgb(self) -> None:
        for parameter in (self.xyz, self.log_scales, self.rotation, self.opacity_logits, self.rgb_logits):
            parameter.requires_grad_(False)

    def render(self, camera: CameraView, *, background: torch.Tensor | None = None, **kwargs: Any) -> RasterResult:
        return rasterize_gaussians(
            self.xyz,
            self.log_scales,
            self.opacity_logits,
            camera,
            features=self.rgb,
            rotations=self.rotation,
            background=background,
            feature_kind="rgb",
            **kwargs,
        )

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "num_gaussians": self.num_gaussians,
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, *, device: torch.device | str) -> tuple[GaussianScene, dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        state = payload.get("state_dict", payload)
        xyz = state["xyz"].to(device)
        rgb = state["rgb_logits"].sigmoid().to(device)
        scales = state["log_scales"].exp().to(device)
        model = cls(xyz, rgb, scales=scales[:, 0], opacity=float(state["opacity_logits"].sigmoid().mean()))
        model.load_state_dict(state)
        return model, payload.get("metadata", {})


class CameraEncoder(nn.Module):
    def __init__(self, output_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(13, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        return self.network(code)


class ReferringField(nn.Module):
    """Per-Gaussian semantic vectors fused with an encoded camera.

    ``clip_head`` predicts CLIP's 512-D image embedding per Gaussian.  It is
    never rasterized as a 512-channel image: training pools it with projected
    Gaussian visibility weights, and query rendering rasterizes only one scalar
    text-similarity channel.
    """

    def __init__(
        self,
        num_gaussians: int,
        num_instances: int,
        semantic_dim: int = 128,
        clip_dim: int = 512,
        use_camera_conditioning: bool = True,
        camera_residual_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= camera_residual_weight <= 1.0:
            raise ValueError("camera_residual_weight must be in [0, 1]")
        self.semantic_features = nn.Parameter(torch.zeros(num_gaussians, semantic_dim))
        nn.init.normal_(self.semantic_features, std=0.02)
        self.camera_encoder = CameraEncoder(semantic_dim)
        self.fusion = nn.Sequential(
            nn.Linear(semantic_dim * 2, semantic_dim),
            nn.LayerNorm(semantic_dim),
            nn.GELU(),
            nn.Linear(semantic_dim, semantic_dim),
        )
        self.mask_head = nn.Linear(semantic_dim, num_instances)
        self.clip_head = nn.Sequential(
            nn.Linear(semantic_dim, semantic_dim),
            nn.GELU(),
            nn.Linear(semantic_dim, clip_dim),
        )
        self.semantic_dim = semantic_dim
        self.clip_dim = clip_dim
        self.num_instances = num_instances
        self.use_camera_conditioning = bool(use_camera_conditioning)
        self.camera_residual_weight = float(camera_residual_weight)

    def forward(
        self,
        camera: CameraView,
        *,
        scene_center: torch.Tensor,
        scene_scale: float,
        camera_conditioning_scale: float = 1.0,
    ) -> torch.Tensor:
        if self.use_camera_conditioning:
            code = camera_code(camera, scene_center=scene_center, scene_scale=scene_scale).unsqueeze(0)
            camera_feature = self.camera_encoder(code)
            camera_feature = camera_feature.mul(float(camera_conditioning_scale))
            camera_feature = camera_feature.expand(self.semantic_features.shape[0], -1)
            conditioned = self.fusion(torch.cat((self.semantic_features, camera_feature), dim=1))
            if self.camera_residual_weight < 1.0:
                base = self.fusion(
                    torch.cat((self.semantic_features, torch.zeros_like(self.semantic_features)), dim=1)
                )
                return base.lerp(conditioned, self.camera_residual_weight)
            return conditioned
        else:
            # Preserve the fusion architecture and nominal parameter count,
            # but remove every camera-dependent input for the ablation.
            camera_feature = torch.zeros_like(self.semantic_features)
        return self.fusion(torch.cat((self.semantic_features, camera_feature), dim=1))

    def mask_logits(
        self, fused_features: torch.Tensor, channels: torch.Tensor | list[int] | None = None
    ) -> torch.Tensor:
        logits = self.mask_head(fused_features)
        if channels is not None:
            logits = logits[:, channels]
        return logits

    def clip_embeddings(self, fused_features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip_head(fused_features), dim=-1)

    def query_scores(self, fused_features: torch.Tensor, text_feature: torch.Tensor) -> torch.Tensor:
        text_feature = F.normalize(text_feature.reshape(1, -1), dim=-1)
        return self.clip_embeddings(fused_features) @ text_feature.transpose(0, 1)

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "semantic_dim": self.semantic_dim,
                "clip_dim": self.clip_dim,
                "num_instances": self.num_instances,
                "use_camera_conditioning": self.use_camera_conditioning,
                "camera_residual_weight": self.camera_residual_weight,
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, *, device: torch.device | str) -> tuple[ReferringField, dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            payload["state_dict"]["semantic_features"].shape[0],
            payload["num_instances"],
            semantic_dim=payload.get("semantic_dim", 128),
            clip_dim=payload.get("clip_dim", 512),
            use_camera_conditioning=payload.get(
                "use_camera_conditioning",
                payload.get("metadata", {}).get("use_camera_conditioning", True),
            ),
            camera_residual_weight=payload.get(
                "camera_residual_weight",
                payload.get("metadata", {}).get("camera_residual_weight", 1.0),
            ),
        ).to(device)
        model.load_state_dict(payload["state_dict"])
        return model, payload.get("metadata", {})
