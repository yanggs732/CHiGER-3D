"""Optional wrapper for the locally built ReLaGS CUDA semantic rasterizer."""

from __future__ import annotations

import torch

from .camera import CameraView
from .rasterizer import Projection, RasterResult, project_gaussians


def available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import diff_surfel_rasterization_trace  # noqa: F401
    except ImportError:
        return False
    return True


def _projection_matrix(camera: CameraView, znear: float = 0.01, zfar: float = 100.0) -> torch.Tensor:
    """Build the transposed GraphDECO-style projection matrix."""
    K = camera.intrinsics
    width, height = float(camera.width), float(camera.height)
    matrix = torch.zeros((4, 4), dtype=K.dtype, device=K.device)
    matrix[0, 0] = 2.0 * K[0, 0] / width
    matrix[1, 1] = 2.0 * K[1, 1] / height
    matrix[0, 2] = 2.0 * K[0, 2] / width - 1.0
    matrix[1, 2] = 2.0 * K[1, 2] / height - 1.0
    matrix[3, 2] = 1.0
    matrix[2, 2] = zfar / (zfar - znear)
    matrix[2, 3] = -(zfar * znear) / (zfar - znear)
    return matrix.transpose(0, 1)


def rasterize_native(
    xyz: torch.Tensor,
    log_scales: torch.Tensor,
    opacity_logits: torch.Tensor,
    camera: CameraView,
    features: torch.Tensor,
    *,
    rotations: torch.Tensor | None = None,
    background: torch.Tensor | None = None,
    feature_kind: str = "semantic",
) -> RasterResult:
    if not available():
        raise RuntimeError("The optional CUDA Gaussian rasterizer is not available")
    if features.shape[1] > 20:
        raise ValueError("The compiled ReLaGS semantic rasterizer supports at most 20 channels")
    if feature_kind not in {"rgb", "semantic"}:
        raise ValueError("feature_kind must be rgb or semantic")
    from diff_surfel_rasterization_trace import GaussianRasterizationSettings, GaussianRasterizer

    device = xyz.device
    channels = features.shape[1]
    settings = GaussianRasterizationSettings(
        image_height=camera.height,
        image_width=camera.width,
        tanfovx=float(camera.width / (2.0 * camera.intrinsics[0, 0])),
        tanfovy=float(camera.height / (2.0 * camera.intrinsics[1, 1])),
        bg=(background if background is not None else torch.zeros(3, device=device)).to(device),
        scale_modifier=1.0,
        viewmatrix=camera.world_to_camera.transpose(0, 1).contiguous(),
        projmatrix=(camera.world_to_camera.transpose(0, 1) @ _projection_matrix(camera)).contiguous(),
        sh_degree=0,
        campos=camera.center.contiguous(),
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(settings)
    means2d = torch.zeros_like(xyz, requires_grad=True)
    semantic_padding = torch.zeros((xyz.shape[0], 20 - channels), dtype=xyz.dtype, device=device)
    semantics = torch.cat((features, semantic_padding), dim=1)
    # For semantic/query renders, RGB=1 turns the native RGB accumulation into
    # a cheap alpha image.  It prevents empty pixels from becoming a neutral
    # sigmoid score at query time.
    colors = torch.ones((xyz.shape[0], 3), dtype=xyz.dtype, device=device)
    if feature_kind == "rgb":
        colors = features
    if rotations is None:
        rotations = torch.cat((torch.ones_like(xyz[:, :1]), torch.zeros_like(xyz)), dim=1)
    if rotations.shape != (xyz.shape[0], 4):
        raise ValueError("rotations must have shape [N, 4]")
    rendered_rgb, rendered_semantics, _, allmap, max_contribution = rasterizer(
        means3D=xyz,
        means2D=means2d,
        opacities=opacity_logits.sigmoid(),
        colors_precomp=colors,
        semantics=semantics,
        # ReLaGS is a surfel rasterizer: its CUDA ABI consumes a 2D scale
        # (``glm::vec2``), although the scene model keeps a conventional 3D
        # Gaussian scale.  Slicing here keeps the autograd connection to the
        # model and leaves the third scale component unused by this backend.
        scales=log_scales.exp()[..., :2].contiguous(),
        rotations=torch.nn.functional.normalize(rotations, dim=1),
    )
    projection: Projection = project_gaussians(xyz, log_scales, camera)
    image = rendered_rgb if feature_kind == "rgb" else rendered_semantics[:channels]
    return RasterResult(
        image=image,
        alpha=rendered_rgb.mean(dim=0) if feature_kind == "semantic" else allmap[1],
        depth=allmap[0],
        projection=projection,
        per_gaussian_weight=max_contribution,
    )
