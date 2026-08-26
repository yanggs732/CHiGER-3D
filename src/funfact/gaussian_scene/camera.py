"""Camera utilities shared by RGB and semantic Gaussian stages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class CameraView:
    """A camera-to-world view with pinhole intrinsics."""

    intrinsics: torch.Tensor
    camera_to_world: torch.Tensor
    width: int
    height: int

    @classmethod
    def from_frame(
        cls,
        frame: dict[str, np.ndarray],
        *,
        device: torch.device | str,
        max_width: int | None = None,
    ) -> CameraView:
        color = frame["color"]
        height, width = color.shape[:2]
        K = np.asarray(frame["intrinsics"], dtype=np.float32).copy()
        if max_width is not None and width > max_width:
            scale = float(max_width) / float(width)
            new_width = int(round(width * scale))
            new_height = int(round(height * scale))
            K[0, :] *= scale
            K[1, :] *= scale
            width, height = new_width, new_height
        return cls(
            intrinsics=torch.as_tensor(K, dtype=torch.float32, device=device),
            camera_to_world=torch.as_tensor(frame["pose"], dtype=torch.float32, device=device),
            width=width,
            height=height,
        )

    @property
    def world_to_camera(self) -> torch.Tensor:
        return torch.linalg.inv(self.camera_to_world)

    @property
    def center(self) -> torch.Tensor:
        return self.camera_to_world[:3, 3]


def camera_code(
    camera: CameraView,
    *,
    scene_center: torch.Tensor | None = None,
    scene_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Return the agreed camera input ``R6D + t3 + normalized K4``.

    The rotation is camera-to-world and uses the first two columns (a standard
    continuous 6D representation).  Translation is normalized by the scene
    extent, while focal lengths and principal point are normalized by image
    width/height.  No language feature enters this encoder.
    """
    R = camera.camera_to_world[:3, :3]
    r6d = R[:, :2].transpose(0, 1).reshape(-1)
    t = camera.center
    if scene_center is not None:
        t = t - scene_center.to(t)
    if scene_scale is not None:
        scale = torch.as_tensor(scene_scale, dtype=t.dtype, device=t.device).clamp_min(1e-4)
        t = t / scale
    K = camera.intrinsics
    intrinsics = torch.stack(
        [K[0, 0] / max(camera.width, 1), K[1, 1] / max(camera.height, 1),
         K[0, 2] / max(camera.width, 1), K[1, 2] / max(camera.height, 1)]
    )
    return torch.cat((r6d, t, intrinsics), dim=0)
