"""Export and load the multi-label semantic supervision used by the GS stages.

The scene-graph mapper intentionally subtracts contained part masks from their
parent object masks.  That is useful for the mapper, but it is not the label
contract needed by the referring field: a pixel can belong to both an object
and one of its parts.  This module therefore serializes the raw masks before
the mapper mutates them and keeps the semantic data path independent.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _as_bool_mask(mask: np.ndarray | None, height: int, width: int) -> np.ndarray:
    if mask is None:
        return np.zeros((height, width), dtype=bool)
    mask = np.asarray(mask)
    if mask.shape != (height, width):
        raise ValueError(f"Expected mask {(height, width)}, got {mask.shape}")
    return mask.astype(bool, copy=False)


def _detection_value(data: Any, key: str, index: int, default: Any) -> Any:
    """Read a supervision Detections.data entry without assuming its dtype."""
    if data is None or key not in data:
        return default
    value = data[key][index]
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass
class _FrameRecord:
    index: int
    path: Path
    detections: list[dict[str, Any]]


class SemanticDatasetExporter:
    """Write raw multi-label masks and resolve persistent global instance IDs.

    The exporter is deliberately a small sidecar.  It receives the output of
    the unchanged GroundingDINO/SAM path and never changes the detections passed
    to ``NodesConstructor``.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        validation_ratio: float = 0.2,
        split_seed: int = 0,
        match_voxel_size: float = 0.03,
        max_match_points: int = 4096,
    ) -> None:
        if not 0.0 <= validation_ratio < 1.0:
            raise ValueError("validation_ratio must be in [0, 1)")
        self.root = Path(root)
        self.frames_dir = self.root / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.validation_ratio = float(validation_ratio)
        self.split_seed = int(split_seed)
        self.match_voxel_size = float(match_voxel_size)
        self.max_match_points = int(max_match_points)
        self._records: list[_FrameRecord] = []
        self._finalized = False

    def add_frame(
        self,
        frame_index: int,
        color: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        pose: np.ndarray,
        object_detections: Any,
        part_detections: Any,
    ) -> Path:
        """Serialize one frame using the *raw* object and part masks.

        ``masks`` has shape ``[K, H, W]``.  It is intentionally not converted
        to a single class map, so parent and child labels may overlap.
        ``valid_mask`` marks pixels covered by at least one semantic label; the
        training losses use it to ignore unlabeled background pixels.
        """
        color = np.asarray(color)
        depth = np.asarray(depth, dtype=np.float32)
        intrinsics = np.asarray(intrinsics, dtype=np.float32)
        pose = np.asarray(pose, dtype=np.float32)
        if color.ndim != 3 or color.shape[-1] != 3:
            raise ValueError(f"color must be HxWx3, got {color.shape}")
        height, width = color.shape[:2]
        if depth.shape != (height, width):
            raise ValueError(f"depth shape {depth.shape} does not match color {(height, width)}")
        if intrinsics.shape != (3, 3) or pose.shape != (4, 4):
            raise ValueError("intrinsics must be 3x3 and pose must be 4x4")

        masks: list[np.ndarray] = []
        kinds: list[int] = []
        names: list[str] = []
        vlm_object_ids: list[int] = []
        boxes: list[np.ndarray] = []
        detections: list[dict[str, Any]] = []

        for is_object, source in ((1, object_detections), (0, part_detections)):
            if source is None:
                continue
            source_masks = getattr(source, "mask", None)
            if source_masks is None:
                continue
            for local_index in range(len(source)):
                mask = _as_bool_mask(source_masks[local_index], height, width)
                if not np.any(mask):
                    continue
                name = str(_detection_value(getattr(source, "data", None), "obj_name", local_index, "unknown"))
                vlm_id = int(_detection_value(getattr(source, "data", None), "vlm_object_id", local_index, -1))
                bbox = np.asarray(source.xyxy[local_index], dtype=np.float32)
                channel_index = len(masks)
                masks.append(mask)
                kinds.append(is_object)
                names.append(name)
                vlm_object_ids.append(vlm_id)
                boxes.append(bbox)
                detections.append(
                    {
                        "channel_index": channel_index,
                        "is_object": bool(is_object),
                        "name": name,
                        "vlm_object_id": vlm_id,
                        "local_detection_index": local_index,
                        "global_instance_id": None,
                        "parent_global_instance_id": None,
                    }
                )

        mask_array = np.stack(masks, axis=0) if masks else np.zeros((0, height, width), dtype=bool)
        valid_mask = mask_array.any(axis=0)
        frame_path = self.frames_dir / f"frame_{int(frame_index):06d}.npz"
        np.savez_compressed(
            frame_path,
            color=color.astype(np.uint8, copy=False),
            depth=depth,
            intrinsics=intrinsics,
            pose=pose,
            masks=mask_array,
            valid_mask=valid_mask,
            is_object=np.asarray(kinds, dtype=np.uint8),
            names=np.asarray(names, dtype=str),
            vlm_object_ids=np.asarray(vlm_object_ids, dtype=np.int64),
            boxes=np.stack(boxes, axis=0) if boxes else np.zeros((0, 4), dtype=np.float32),
            global_instance_ids=np.asarray(["" for _ in masks], dtype=str),
            parent_global_instance_ids=np.asarray(["" for _ in masks], dtype=str),
        )
        self._records.append(_FrameRecord(int(frame_index), frame_path, detections))
        return frame_path

    @staticmethod
    def _sample_world_points(frame: dict[str, np.ndarray], mask: np.ndarray, max_points: int) -> np.ndarray:
        depth = frame["depth"]
        ys, xs = np.nonzero(mask & np.isfinite(depth) & (depth > 1e-5))
        if len(xs) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if len(xs) > max_points:
            # Deterministic sampling makes the global-ID pass reproducible.
            chosen = np.linspace(0, len(xs) - 1, max_points, dtype=np.int64)
            xs, ys = xs[chosen], ys[chosen]
        K = frame["intrinsics"]
        z = depth[ys, xs].astype(np.float32)
        camera_points = np.stack(
            [(xs.astype(np.float32) - K[0, 2]) * z / max(K[0, 0], 1e-6),
             (ys.astype(np.float32) - K[1, 2]) * z / max(K[1, 1], 1e-6),
             z],
            axis=1,
        )
        pose = frame["pose"]
        return (camera_points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize harmless punctuation differences without merging synonyms."""
        return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())

    @classmethod
    def _name_score(cls, name: str, candidate: dict[str, Any]) -> float:
        """Prefer the candidate's canonical name over noisy historical aliases."""
        normalized = cls._normalize_name(name)
        canonical = cls._normalize_name(candidate["name"])
        if normalized == canonical:
            return 1.0
        canonical_score = SequenceMatcher(None, normalized, canonical).ratio()
        aliases = [cls._normalize_name(alias) for alias in candidate.get("all_names", [])]
        alias_score = max((SequenceMatcher(None, normalized, alias).ratio() for alias in aliases), default=0.0)
        return 0.85 * canonical_score + 0.15 * alias_score

    def _prepare_final_objects(self, scene_objects: Iterable[Any]) -> list[dict[str, Any]]:
        prepared = []
        for index, obj in enumerate(scene_objects):
            points = np.asarray(obj["pcd"].points, dtype=np.float32)
            if len(points) > self.max_match_points:
                chosen = np.linspace(0, len(points) - 1, self.max_match_points, dtype=np.int64)
                points = points[chosen]
            names = [str(name) for name in obj.get("all_names", [obj.get("name", "unknown")])]
            prepared.append(
                {
                    "global_instance_id": f"instance_{index:06d}",
                    "is_object": bool(obj.get("is_object", 1)),
                    "name": str(obj.get("name", "unknown")),
                    "all_names": names,
                    "points": points,
                    "centroid": points.mean(axis=0) if len(points) else np.zeros(3, dtype=np.float32),
                }
            )
        return prepared

    def _spatial_match_score(self, points: np.ndarray, candidate: dict[str, Any], name: str) -> float:
        if len(points) == 0:
            return 0.0
        candidate_points = candidate["points"]
        if len(candidate_points) == 0:
            overlap = 0.0
        else:
            cell = max(self.match_voxel_size, 1e-4)
            candidate_voxels = {tuple(np.floor(p / cell).astype(np.int64)) for p in candidate_points}
            sampled = points
            raw_voxels = np.floor(sampled / cell).astype(np.int64)
            overlap = float(np.mean([tuple(v) in candidate_voxels for v in raw_voxels]))
        centroid = points.mean(axis=0)
        distance = float(np.linalg.norm(centroid - candidate["centroid"]))
        distance_score = math.exp(-distance / max(3.0 * self.match_voxel_size, 0.05))
        name_score = self._name_score(name, candidate)
        return 0.65 * overlap + 0.2 * name_score + 0.15 * distance_score

    def _resolve_ids(self, scene_objects: Iterable[Any]) -> tuple[list[dict[str, Any]], dict[int, dict[int, str]]]:
        candidates = self._prepare_final_objects(scene_objects)
        frame_instance_ids: dict[int, dict[int, str]] = {}
        unmatched_counter = 0
        unmatched_tracks: list[dict[str, Any]] = []
        for record in self._records:
            with np.load(record.path, allow_pickle=False) as frame_npz:
                frame = {key: frame_npz[key] for key in frame_npz.files}
                # Close the zip handle before replacing the same compressed
                # frame file with the resolved global IDs.
                frame_npz.close()
                detections = list(record.detections)
                local_to_global: dict[int, str] = {}
                object_by_vlm: dict[int, str] = {}
                used_candidate_ids: set[str] = set()
                for detection in detections:
                    channel = detection["channel_index"]
                    points = self._sample_world_points(frame, frame["masks"][channel], self.max_match_points)
                    possible = [c for c in candidates if c["is_object"] == detection["is_object"]]
                    normalized_name = self._normalize_name(detection["name"])
                    exact_name = [
                        candidate
                        for candidate in possible
                        if self._normalize_name(candidate["name"]) == normalized_name
                    ]
                    if exact_name:
                        # A candidate's accumulated aliases can contain a
                        # wrong semantic noun after map merging (for example,
                        # bathtub + sink).  Never let that alias outrank a
                        # candidate whose canonical name is an exact match.
                        possible = exact_name
                    else:
                        alias_name = [
                            candidate
                            for candidate in possible
                            if normalized_name in {
                                self._normalize_name(alias) for alias in candidate.get("all_names", [])
                            }
                        ]
                        if alias_name:
                            possible = alias_name
                    ranked = sorted(
                        ((self._spatial_match_score(points, c, detection["name"]), c) for c in possible),
                        key=lambda pair: pair[0],
                        reverse=True,
                    )
                    unused_ranked = [pair for pair in ranked if pair[1]["global_instance_id"] not in used_candidate_ids]
                    if unused_ranked and unused_ranked[0][0] >= 0.12:
                        global_id = unused_ranked[0][1]["global_instance_id"]
                        used_candidate_ids.add(global_id)
                    elif ranked and ranked[0][0] >= 0.12:
                        # A final map can contain one object represented by
                        # multiple raw channels in one frame.  Reusing its ID
                        # is preferable to inventing a second instance.
                        global_id = ranked[0][1]["global_instance_id"]
                    else:
                        centroid = points.mean(axis=0) if len(points) else np.zeros(3, dtype=np.float32)
                        track_candidates = []
                        for track in unmatched_tracks:
                            if track["is_object"] != detection["is_object"]:
                                continue
                            name_score = SequenceMatcher(
                                None,
                                self._normalize_name(detection["name"]),
                                self._normalize_name(track["name"]),
                            ).ratio()
                            distance = float(np.linalg.norm(centroid - track["centroid"]))
                            track_candidates.append((0.7 * name_score + 0.3 * math.exp(-distance / 0.15), track))
                        track_candidates.sort(key=lambda pair: pair[0], reverse=True)
                        if track_candidates and track_candidates[0][0] >= 0.55:
                            global_id = track_candidates[0][1]["global_instance_id"]
                            track_candidates[0][1]["centroid"] = centroid
                        else:
                            kind = "object" if detection["is_object"] else "part"
                            global_id = f"unmatched_{kind}_{unmatched_counter:06d}"
                            unmatched_counter += 1
                            unmatched_tracks.append(
                                {
                                    "global_instance_id": global_id,
                                    "is_object": detection["is_object"],
                                    "name": detection["name"],
                                    "centroid": centroid,
                                }
                            )
                    detection["global_instance_id"] = global_id
                    local_to_global[channel] = global_id
                    if detection["is_object"]:
                        object_by_vlm[detection["vlm_object_id"]] = global_id

                for detection in detections:
                    if not detection["is_object"]:
                        detection["parent_global_instance_id"] = object_by_vlm.get(detection["vlm_object_id"])
                frame_instance_ids[record.index] = local_to_global

                global_ids = np.asarray([d["global_instance_id"] or "" for d in detections], dtype=str)
                parent_ids = np.asarray([d["parent_global_instance_id"] or "" for d in detections], dtype=str)
                resolved_path = record.path.with_name(record.path.stem + ".resolved.npz")
                np.savez_compressed(
                    resolved_path,
                    color=frame["color"],
                    depth=frame["depth"],
                    intrinsics=frame["intrinsics"],
                    pose=frame["pose"],
                    masks=frame["masks"],
                    valid_mask=frame["valid_mask"],
                    is_object=frame["is_object"],
                    names=frame["names"],
                    vlm_object_ids=frame["vlm_object_ids"],
                    boxes=frame["boxes"],
                    global_instance_ids=global_ids,
                    parent_global_instance_ids=parent_ids,
                )
                resolved_path.replace(record.path)
        return candidates, frame_instance_ids

    def finalize(self, scene_objects: Iterable[Any] | None = None) -> Path:
        """Write the manifest and, when available, persistent global IDs."""
        if self._finalized:
            return self.root / "manifest.json"
        candidates, _ = self._resolve_ids([] if scene_objects is None else scene_objects)

        # Unmatched raw detections are still valid semantic channels.  Keep
        # them in the catalog so a partial scene can be trained without
        # silently dropping its labels.
        catalog: dict[str, dict[str, Any]] = {
            candidate["global_instance_id"]: {
                    "global_instance_id": candidate["global_instance_id"],
                    "is_object": candidate["is_object"],
                    "name": candidate["name"],
                    "all_names": [candidate["name"]],
            }
            for candidate in candidates
        }
        for record in self._records:
            for detection in record.detections:
                global_id = detection.get("global_instance_id")
                if not global_id:
                    continue
                entry = catalog.setdefault(
                    global_id,
                    {
                        "global_instance_id": global_id,
                        "is_object": bool(detection["is_object"]),
                        "name": detection["name"],
                        "all_names": [detection["name"]],
                    },
                )
                if detection["name"] not in entry["all_names"]:
                    entry["all_names"].append(detection["name"])

        frame_indices = sorted(record.index for record in self._records)
        rng = np.random.default_rng(self.split_seed)
        shuffled = np.asarray(frame_indices, dtype=np.int64)
        rng.shuffle(shuffled)
        n_validation = 0
        if len(shuffled) > 1 and self.validation_ratio > 0:
            n_validation = min(len(shuffled) - 1, max(1, int(round(len(shuffled) * self.validation_ratio))))
        validation = sorted(int(i) for i in shuffled[:n_validation])
        validation_set = set(validation)
        train = [int(i) for i in frame_indices if i not in validation_set]
        manifest = {
            "format_version": 1,
            "multi_label_masks": True,
            "overlap_contract": "object_and_part_channels_may_both_be_true",
            "num_frames": len(frame_indices),
            "frame_indices": frame_indices,
            "train_frames": train,
            "validation_frames": validation,
            "validation_ratio": self.validation_ratio,
            "split_seed": self.split_seed,
            "match_voxel_size": self.match_voxel_size,
            "instances": list(catalog.values()),
            "frames": [
                {
                    "index": record.index,
                    "path": str(record.path.relative_to(self.root)),
                    "num_channels": len(record.detections),
                }
                for record in sorted(self._records, key=lambda item: item.index)
            ],
        }
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self._finalized = True
        logger.info("Semantic dataset written to %s", self.root)
        return manifest_path


class SemanticSceneDataset:
    """Lazy reader for the exporter format."""

    def __init__(self, root: str | os.PathLike, split: str = "train") -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if split not in {"train", "validation", "all"}:
            raise ValueError("split must be train, validation, or all")
        if split == "all":
            self.frame_indices = list(self.manifest["frame_indices"])
        else:
            self.frame_indices = list(self.manifest[f"{split}_frames"])
        self.frame_records = {int(item["index"]): item for item in self.manifest["frames"]}

    def __len__(self) -> int:
        return len(self.frame_indices)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        frame_index = self.frame_indices[index]
        relative_path = self.frame_records[frame_index]["path"]
        with np.load(self.root / relative_path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def frame(self, frame_index: int) -> dict[str, np.ndarray]:
        return self[self.frame_indices.index(frame_index)]
