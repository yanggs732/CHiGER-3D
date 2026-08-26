from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class DatasetLoader(Protocol):
    """Sequence of posed RGB-D frames.

    A loader behaves like a read-only sequence: ``len(loader)`` gives the number of
    frames and ``loader[i]`` returns a single frame as a dict with the keys:

    - ``"color"``: RGB image, shape ``(H, W, 3)``, ``uint8``.
    - ``"depth"``: depth image in meters, shape ``(H, W)``, ``float32``.
    - ``"intrinsics"``: camera intrinsics matrix, shape ``(3, 3)``, ``float32``.
    - ``"pose"``: camera-to-world transform, shape ``(4, 4)``, ``float32``.
    """

    #: Short identifier of the dataset this loader reads (e.g. ``"funthor"``).
    dataset_type: str

    def __len__(self) -> int:
        """Return the number of frames in the sequence."""
        ...

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        """Return the frame at ``idx`` as a dict of ``color``/``depth``/``intrinsics``/``pose``."""
        ...

    def get_scene_metadata(self) -> dict[str, Any]:
        """Return the info needed to locate this input scene.

        At minimum the returned mapping contains ``"dataset_type"``, ``"root_path"`` and
        ``"scene"``; loaders may add dataset-specific keys (e.g. ``"video"``).
        """
        ...
