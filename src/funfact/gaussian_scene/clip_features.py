"""Frozen CLIP crop targets and open-vocabulary text embeddings."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from ..semantic_dataset import SemanticSceneDataset

logger = logging.getLogger(__name__)


def masked_expanded_crop(
    color: np.ndarray,
    mask: np.ndarray,
    bbox: np.ndarray,
    *,
    margin: float = 0.2,
) -> Image.Image:
    """Make a tight expanded crop while retaining all pixels inside the mask.

    For an object channel the input mask is the original full object mask, not
    the mapper's part-subtracted mask.  Child parts therefore remain visible in
    object-level CLIP crops.
    """
    height, width = color.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox]
    box_width, box_height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    x1 = max(0, int(np.floor(x1 - margin * box_width)))
    y1 = max(0, int(np.floor(y1 - margin * box_height)))
    x2 = min(width, int(np.ceil(x2 + margin * box_width)))
    y2 = min(height, int(np.ceil(y2 + margin * box_height)))
    if x2 <= x1 or y2 <= y1:
        return Image.fromarray(color.astype(np.uint8), mode="RGB")
    crop = color[y1:y2, x1:x2].copy().astype(np.uint8)
    crop_mask = mask[y1:y2, x1:x2].astype(bool)
    if np.any(crop_mask):
        fill = crop[crop_mask].astype(np.float32).mean(axis=0).round().astype(np.uint8)
        crop[~crop_mask] = fill
    return Image.fromarray(crop, mode="RGB")


class CLIPFeatureExtractor:
    def __init__(self, model_name_or_path: str, *, device: torch.device | str, local_files_only: bool = True) -> None:
        self.device = torch.device(device)
        self.processor = CLIPProcessor.from_pretrained(model_name_or_path, local_files_only=local_files_only)
        self.model = (
            CLIPModel.from_pretrained(model_name_or_path, local_files_only=local_files_only)
            .to(self.device)
            .eval()
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def image_features(self, crops: list[Image.Image]) -> torch.Tensor:
        if not crops:
            return torch.zeros((0, self.model.config.projection_dim), device=self.device)
        inputs = self.processor(images=crops, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        features = self.model.get_image_features(**inputs)
        return F.normalize(features.float(), dim=-1)

    @torch.inference_mode()
    def text_features(self, texts: list[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        features = self.model.get_text_features(**inputs)
        return F.normalize(features.float(), dim=-1)


def extract_clip_targets(
    dataset_root: str | Path,
    model_name_or_path: str,
    *,
    device: torch.device | str = "cuda",
    crop_margin: float = 0.2,
    local_files_only: bool = True,
    output_dir_name: str = "clip_features",
) -> Path:
    """Extract one FP16 512-D feature per instance-view crop."""
    dataset = SemanticSceneDataset(dataset_root, split="all")
    output_dir = Path(dataset_root) / output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    extractor = CLIPFeatureExtractor(model_name_or_path, device=device, local_files_only=local_files_only)
    global_sum: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros(512))
    global_count: dict[str, int] = defaultdict(int)
    for frame_index in dataset.frame_indices:
        frame = dataset.frame(frame_index)
        ids = [str(value) for value in frame["global_instance_ids"].tolist()]
        crops = [
            masked_expanded_crop(frame["color"], frame["masks"][index], frame["boxes"][index], margin=crop_margin)
            for index in range(len(ids))
        ]
        features = extractor.image_features(crops).cpu()
        valid = np.ones(len(ids), dtype=bool)
        np.savez_compressed(
            output_dir / f"frame_{frame_index:06d}.npz",
            features=features.numpy().astype(np.float16),
            global_instance_ids=np.asarray(ids, dtype=str),
            valid=valid,
        )
        for instance_id, feature in zip(ids, features, strict=True):
            global_sum[instance_id] += feature
            global_count[instance_id] += 1
    ids = sorted(global_sum)
    means = []
    for instance_id in ids:
        means.append(F.normalize(global_sum[instance_id] / max(global_count[instance_id], 1), dim=0).numpy())
    np.savez_compressed(
        output_dir / "global_means.npz",
        global_instance_ids=np.asarray(ids, dtype=str),
        features=np.asarray(means, dtype=np.float16) if means else np.zeros((0, 512), dtype=np.float16),
        counts=np.asarray([global_count[instance_id] for instance_id in ids], dtype=np.int32),
    )
    logger.info("Wrote CLIP targets for %d instance-view crops to %s", sum(global_count.values()), output_dir)
    return output_dir


class CLIPFeatureStore:
    def __init__(self, dataset_root: str | Path, feature_dir: str = "clip_features") -> None:
        """Read frozen per-view targets from a selectable feature directory.

        The default directory contains the local 512-D HuggingFace CLIP crop
        targets.  ReLaGS-aligned experiments can point this store at a second
        directory containing its 768-D OpenSeg targets without changing the
        semantic dataset or mask format.
        """
        self.root = Path(dataset_root) / feature_dir

    def has_frame(self, frame_index: int) -> bool:
        return (self.root / f"frame_{frame_index:06d}.npz").exists()

    def frame(self, frame_index: int) -> dict[str, np.ndarray] | None:
        path = self.root / f"frame_{frame_index:06d}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def global_means(self) -> dict[str, np.ndarray]:
        path = self.root / "global_means.npz"
        if not path.exists():
            return {}
        with np.load(path, allow_pickle=False) as data:
            return {
                str(instance_id): feature
                for instance_id, feature in zip(data["global_instance_ids"], data["features"], strict=True)
            }


def prompt_ensemble(query: str, *, raw: bool = False) -> list[str]:
    if raw:
        return [query]
    return [f"a photo of {query}", f"a photo of a {query}", f"an image of {query}"]


@torch.inference_mode()
def encode_text_query(
    model_name_or_path: str,
    query: str,
    *,
    device: torch.device | str = "cuda",
    raw: bool = False,
    local_files_only: bool = True,
) -> torch.Tensor:
    extractor = CLIPFeatureExtractor(model_name_or_path, device=device, local_files_only=local_files_only)
    features = extractor.text_features(prompt_ensemble(query, raw=raw)).mean(dim=0, keepdim=True)
    return F.normalize(features, dim=-1).squeeze(0)
