"""Deterministic multi-view visual evidence for relation inference.

The relation model receives at most one image per candidate pair because the
repository's local Qwen and OpenAI-compatible adapters expose a single-image
input.  This module therefore selects the views in which both instances are
visible and packs their cropped, colour-coded masks into one JPEG montage.
No model is used for view selection or image construction.
"""

from __future__ import annotations

import base64
import io
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .candidate_pairing import CandidatePair
from .types import UnifiedInstance

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ChannelReference:
    path: Path
    channel: int
    area: int


@dataclass(frozen=True)
class _RawReference:
    """One object2image mask reference from the native ReLaGS RIO format."""

    path: Path
    mask: np.ndarray
    area: int


def build_pair_visual_evidence(
    instances: list[UnifiedInstance],
    pairs: list[CandidatePair],
    visual_root: str | Path | None,
    *,
    top_k: int = 2,
    max_side: int = 768,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], dict[str, Any]]]:
    """Build one image data URL and one summary for each pair with shared views.

    ``visual_root`` may be a semantic-dataset directory, its ``frames``
    directory, or a FunFact run directory containing ``semantic_dataset``.
    Frame files must be ``.npz`` files with ``color``, ``masks`` and
    ``global_instance_ids`` fields.  Explicit IDs in instance metadata are
    preferred; packed 3DSSG nodes additionally map to ``gt_object_XXXXXX``.
    Missing or malformed visual data is reported in the summary and never
    aborts relation inference.
    """

    summaries = {
        pair.key: {
            "available": False,
            "source": "none",
            "reason": "visual_root_not_provided",
            "candidate_views": 0,
            "selected_views": 0,
        }
        for pair in pairs
    }
    if visual_root is None:
        return {}, summaries

    frame_dir = _resolve_frames_dir(Path(visual_root))
    if frame_dir is None:
        raw_result = _build_relags_pair_visual_evidence(
            Path(visual_root),
            instances,
            pairs,
            top_k=top_k,
            max_side=max_side,
            summaries=summaries,
        )
        if raw_result is not None:
            return raw_result
        for summary in summaries.values():
            summary["reason"] = "no_npz_frame_directory"
        return {}, summaries

    try:
        index = _index_frame_channels(frame_dir)
    except (OSError, ValueError, KeyError) as error:
        LOGGER.warning("Could not index visual evidence under %s: %s", frame_dir, error)
        for summary in summaries.values():
            summary["reason"] = "frame_index_error"
        return {}, summaries

    by_id = {instance.instance_id: instance for instance in instances}
    images: dict[tuple[str, str], str] = {}
    for pair in pairs:
        subject = by_id.get(pair.first.instance_id, pair.first)
        object_instance = by_id.get(pair.second.instance_id, pair.second)
        subject_refs = _references_for_instance(subject, index)
        object_refs = _references_for_instance(object_instance, index)
        shared_paths = sorted(set(subject_refs) & set(object_refs), key=str)
        ranked = sorted(
            shared_paths,
            key=lambda path: (
                min(subject_refs[path].area, object_refs[path].area),
                subject_refs[path].area + object_refs[path].area,
            ),
            reverse=True,
        )
        selected = ranked[: max(0, int(top_k))]
        summary = summaries[pair.key]
        summary.update(
            {
                "source": "semantic_frame_pair_crop",
                "candidate_views": len(shared_paths),
                "selected_views": len(selected),
                # Keep the no-image summary stable for cache reuse.  The
                # aliases are exposed when an actual crop is selected, while
                # a pair with no shared view carries no visual evidence.
                "instance_ids": (
                    {
                        "subject": _visual_ids(subject),
                        "object": _visual_ids(object_instance),
                    }
                    if selected
                    else {"subject": [], "object": []}
                ),
                "selected_frame_names": [path.name for path in selected],
                "overlay_legend": "red=subject mask, blue=object mask, magenta=overlap",
            }
        )
        if not selected:
            summary["reason"] = "no_shared_view_for_both_instances"
            continue
        try:
            data_url = _build_montage(
                selected,
                subject_refs,
                object_refs,
                subject_label=subject.label,
                object_label=object_instance.label,
                max_side=max_side,
            )
        except (OSError, KeyError, ValueError, TypeError) as error:
            LOGGER.warning("Could not render visual evidence for %s: %s", pair.key, error)
            summary["reason"] = "image_render_error"
            continue
        if data_url:
            images[pair.key] = data_url
            summary["available"] = True
            summary["reason"] = "ok"
        else:
            summary["reason"] = "empty_image"
    return images, summaries


def _resolve_frames_dir(root: Path) -> Path | None:
    candidates: list[Path] = []
    if root.is_file():
        candidates.extend(
            [
                root.parent,
                root.parent / "frames",
                root.parent / "semantic_dataset" / "frames",
                root.parent.parent / "semantic_dataset" / "frames",
            ]
        )
    else:
        candidates.extend(
            [
                root,
                root / "frames",
                root / "semantic_dataset" / "frames",
                root / "semantic_frames",
            ]
        )
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.npz")):
            return candidate
    return None


def _build_relags_pair_visual_evidence(
    root: Path,
    instances: list[UnifiedInstance],
    pairs: list[CandidatePair],
    *,
    top_k: int,
    max_side: int,
    summaries: dict[tuple[str, str], dict[str, Any]],
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], dict[str, Any]]] | None:
    """Read native ReLaGS ``*_object2image.pkl`` masks when NPZ frames are absent.

    ReLaGS stores compressed COCO masks and RGB-D frames separately from
    FunFact's semantic ``frame_*.npz`` export.  Supporting this format keeps
    the VLM evidence path usable on the original RIO10 data without creating
    a second, potentially lossy dataset conversion.
    """

    resolved = _resolve_relags_object2image(root)
    if resolved is None:
        return None
    scene_root, object2image_path = resolved
    try:
        with object2image_path.open("rb") as handle:
            object2image = pickle.load(handle)
    except (OSError, pickle.PickleError, EOFError, ValueError) as error:
        LOGGER.warning("Could not read ReLaGS object2image file %s: %s", object2image_path, error)
        for summary in summaries.values():
            summary["reason"] = "relags_object2image_read_error"
        return {}, summaries
    if not isinstance(object2image, dict):
        for summary in summaries.values():
            summary["reason"] = "relags_object2image_not_mapping"
        return {}, summaries

    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        LOGGER.warning("pycocotools is unavailable; native ReLaGS visual evidence is disabled")
        for summary in summaries.values():
            summary["reason"] = "pycocotools_unavailable"
        return {}, summaries

    references: dict[str, dict[Path, _RawReference]] = {}
    for raw_id, entries in object2image.items():
        instance_id = str(raw_id).strip()
        if not instance_id or not isinstance(entries, (list, tuple)):
            continue
        for entry in entries:
            if not isinstance(entry, (list, tuple)) or len(entry) < 5:
                continue
            filename = str(entry[0])
            frame_path = scene_root / "sequence" / filename
            if not frame_path.is_file():
                frame_path = scene_root / filename
            if not frame_path.is_file():
                continue
            try:
                decoded = np.asarray(mask_utils.decode(entry[4]), dtype=bool)
            except (TypeError, ValueError, KeyError):
                continue
            if decoded.ndim == 3:
                decoded = decoded[..., 0]
            if decoded.ndim != 2:
                continue
            area = int(decoded.sum())
            if area <= 0:
                continue
            references.setdefault(instance_id, {})[frame_path] = _RawReference(
                path=frame_path,
                mask=decoded,
                area=area,
            )

    by_id = {instance.instance_id: instance for instance in instances}
    images: dict[tuple[str, str], str] = {}
    for pair in pairs:
        subject = by_id.get(pair.first.instance_id, pair.first)
        object_instance = by_id.get(pair.second.instance_id, pair.second)
        subject_refs = _raw_references_for_instance(subject, references)
        object_refs = _raw_references_for_instance(object_instance, references)
        shared_paths = sorted(set(subject_refs) & set(object_refs), key=str)
        ranked = sorted(
            shared_paths,
            key=lambda path: (
                min(subject_refs[path].area, object_refs[path].area),
                subject_refs[path].area + object_refs[path].area,
            ),
            reverse=True,
        )
        selected = ranked[: max(0, int(top_k))]
        summary = summaries[pair.key]
        summary.update(
            {
                "source": "relags_object2image_pair_crop",
                "candidate_views": len(shared_paths),
                "selected_views": len(selected),
                "instance_ids": {
                    "subject": _visual_ids(subject),
                    "object": _visual_ids(object_instance),
                },
                "selected_frame_names": [path.name for path in selected],
                "overlay_legend": "red=subject mask, blue=object mask, magenta=overlap",
            }
        )
        if not selected:
            summary["reason"] = "no_shared_view_for_both_instances"
            continue
        data_url = _build_raw_montage(
            selected,
            subject_refs,
            object_refs,
            subject_label=subject.label,
            object_label=object_instance.label,
            max_side=max_side,
        )
        if data_url:
            images[pair.key] = data_url
            summary["available"] = True
            summary["reason"] = "ok"
        else:
            summary["reason"] = "image_render_error"
    return images, summaries


def _resolve_relags_object2image(root: Path) -> tuple[Path, Path] | None:
    """Resolve a ReLaGS scene directory and its object-to-frame pickle."""

    if root.is_file() and root.name.endswith("_object2image.pkl"):
        scene_id = root.name[: -len("_object2image.pkl")]
        scene_root = root.parent.parent / scene_id
        return (scene_root, root) if scene_root.is_dir() else None
    if not root.is_dir() or not (root / "sequence").is_dir():
        return None
    scene_id = root.name
    candidates = [
        root / "object2image.pkl",
        root.parent / "scan3r_obj2frame_rio10" / f"{scene_id}_object2image.pkl",
        root.parent / "scan3r_obj2frame" / f"{scene_id}_object2image.pkl",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return root, candidate
    return None


def _raw_references_for_instance(
    instance: UnifiedInstance,
    references: dict[str, dict[Path, _RawReference]],
) -> dict[Path, _RawReference]:
    result: dict[Path, _RawReference] = {}
    for instance_id in _visual_ids(instance):
        result.update(references.get(instance_id, {}))
    return result


def _build_raw_montage(
    paths: list[Path],
    subject_refs: dict[Path, _RawReference],
    object_refs: dict[Path, _RawReference],
    *,
    subject_label: str,
    object_label: str,
    max_side: int,
) -> str | None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    panels = []
    for path in paths:
        try:
            color = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        except (OSError, ValueError):
            continue
        subject_mask = subject_refs[path].mask
        object_mask = object_refs[path].mask
        if color.ndim != 3 or color.shape[2] < 3 or subject_mask.shape != color.shape[:2]:
            continue
        union = subject_mask | object_mask
        ys, xs = np.nonzero(union)
        if len(xs) == 0:
            continue
        pad_x = max(8, int((xs.max() - xs.min() + 1) * 0.12))
        pad_y = max(8, int((ys.max() - ys.min() + 1) * 0.12))
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(color.shape[1], int(xs.max()) + 1 + pad_x)
        y1 = min(color.shape[0], int(ys.max()) + 1 + pad_y)
        crop = color[y0:y1, x0:x1].copy()
        local_subject = subject_mask[y0:y1, x0:x1]
        local_object = object_mask[y0:y1, x0:x1]
        overlay = crop.astype(np.float32)
        overlay[local_subject] = 0.55 * overlay[local_subject] + 0.45 * np.asarray([255, 40, 40])
        only_object = local_object & ~local_subject
        overlay[only_object] = 0.55 * overlay[only_object] + 0.45 * np.asarray([40, 100, 255])
        overlap = local_subject & local_object
        overlay[overlap] = 0.40 * overlay[overlap] + 0.60 * np.asarray([220, 40, 220])
        base = Image.fromarray(crop, mode="RGB")
        marked = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
        label_height = 28
        panel = Image.new("RGB", (base.width * 2, base.height + label_height), "white")
        panel.paste(base, (0, label_height))
        panel.paste(marked, (base.width, label_height))
        ImageDraw.Draw(panel).text(
            (6, 6),
            f"original | {subject_label} (red) + {object_label} (blue)",
            fill=(0, 0, 0),
        )
        panels.append(panel)
    if not panels:
        return None
    width = max(panel.width for panel in panels)
    height = sum(panel.height for panel in panels)
    montage = Image.new("RGB", (width, height), "white")
    offset = 0
    for panel in panels:
        montage.paste(panel, (0, offset))
        offset += panel.height
    scale = min(1.0, max(64, int(max_side)) / max(montage.width, montage.height))
    if scale < 1.0:
        montage = montage.resize(
            (max(1, int(round(montage.width * scale))), max(1, int(round(montage.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    output = io.BytesIO()
    montage.save(output, format="JPEG", quality=84, optimize=True)
    return f"data:image/jpeg;base64,{base64.b64encode(output.getvalue()).decode('ascii')}"


def _index_frame_channels(frame_dir: Path) -> dict[str, dict[Path, _ChannelReference]]:
    index: dict[str, dict[Path, _ChannelReference]] = {}
    for path in sorted(frame_dir.glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                if "masks" not in data or "global_instance_ids" not in data:
                    continue
                masks = np.asarray(data["masks"])
                ids = np.asarray(data["global_instance_ids"]).reshape(-1)
                if masks.ndim != 3:
                    continue
                for channel, raw_id in enumerate(ids[: masks.shape[0]]):
                    instance_id = str(raw_id).strip()
                    if not instance_id:
                        continue
                    area = int(np.asarray(masks[channel], dtype=bool).sum())
                    if area <= 0:
                        continue
                    index.setdefault(instance_id, {})[path] = _ChannelReference(path, channel, area)
        except (OSError, ValueError, KeyError) as error:
            LOGGER.debug("Skipping malformed visual frame %s: %s", path, error)
    return index


def _references_for_instance(
    instance: UnifiedInstance,
    index: dict[str, dict[Path, _ChannelReference]],
) -> dict[Path, _ChannelReference]:
    references: dict[Path, _ChannelReference] = {}
    for instance_id in _visual_ids(instance):
        references.update(index.get(instance_id, {}))
    return references


def _visual_ids(instance: UnifiedInstance) -> list[str]:
    values: list[Any] = []
    metadata = instance.metadata or {}
    for key in ("visual_instance_id", "global_instance_id", "visual_instance_ids"):
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple, set, np.ndarray)):
            values.extend(np.asarray(list(value), dtype=object).reshape(-1).tolist())
        else:
            values.append(value)
    packed_node_id = metadata.get("packed_node_id")
    if packed_node_id is not None:
        try:
            # Native ReLaGS object2image keys are the decimal 3DSSG node ID;
            # FunFact semantic NPZ exports conventionally use the prefixed
            # form.  Keep both aliases so the same instance works with both
            # visual stores.
            values.append(str(int(packed_node_id)))
            values.append(f"gt_object_{int(packed_node_id):06d}")
        except (TypeError, ValueError):
            pass
    # The current FunFact semantic-dataset exporter assigns the persistent
    # channel ID ``instance_{final_object_index:06d}`` during its global-ID
    # pass.  Historical object maps do not store that ID in each object
    # record, but the relation adapter preserves the stable raw list index.
    # Recovering this deterministic alias enables visual evidence from the
    # *predicted* semantic masks without importing GT IDs or masks.
    raw_index = metadata.get("raw_index")
    try:
        index = int(raw_index)
    except (TypeError, ValueError):
        index = -1
    if index >= 0:
        values.append(f"instance_{index:06d}")
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def _build_montage(
    paths: list[Path],
    subject_refs: dict[Path, _ChannelReference],
    object_refs: dict[Path, _ChannelReference],
    *,
    subject_label: str,
    object_label: str,
    max_side: int,
) -> str | None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        LOGGER.warning("Pillow is unavailable; visual evidence is disabled")
        return None

    panels = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            color = np.asarray(data["color"])
            masks = np.asarray(data["masks"])
            subject_mask = np.asarray(masks[subject_refs[path].channel], dtype=bool)
            object_mask = np.asarray(masks[object_refs[path].channel], dtype=bool)
        if color.ndim != 3 or color.shape[2] < 3 or subject_mask.shape != color.shape[:2]:
            continue
        color = np.asarray(color[..., :3], dtype=np.uint8)
        union = subject_mask | object_mask
        ys, xs = np.nonzero(union)
        if len(xs) == 0:
            continue
        pad_x = max(8, int((xs.max() - xs.min() + 1) * 0.12))
        pad_y = max(8, int((ys.max() - ys.min() + 1) * 0.12))
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(color.shape[1], int(xs.max()) + 1 + pad_x)
        y1 = min(color.shape[0], int(ys.max()) + 1 + pad_y)
        crop = color[y0:y1, x0:x1].copy()
        local_subject = subject_mask[y0:y1, x0:x1]
        local_object = object_mask[y0:y1, x0:x1]
        overlay = crop.astype(np.float32)
        overlay[local_subject] = 0.55 * overlay[local_subject] + 0.45 * np.asarray([255, 40, 40])
        only_object = local_object & ~local_subject
        overlay[only_object] = 0.55 * overlay[only_object] + 0.45 * np.asarray([40, 100, 255])
        overlap = local_subject & local_object
        overlay[overlap] = 0.40 * overlay[overlap] + 0.60 * np.asarray([220, 40, 220])
        base = Image.fromarray(crop, mode="RGB")
        marked = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
        label_height = 28
        panel = Image.new("RGB", (base.width * 2, base.height + label_height), "white")
        panel.paste(base, (0, label_height))
        panel.paste(marked, (base.width, label_height))
        draw = ImageDraw.Draw(panel)
        draw.text((6, 6), f"original | {subject_label} (red) + {object_label} (blue)", fill=(0, 0, 0))
        panels.append(panel)

    if not panels:
        return None
    width = max(panel.width for panel in panels)
    height = sum(panel.height for panel in panels)
    montage = Image.new("RGB", (width, height), "white")
    offset = 0
    for panel in panels:
        montage.paste(panel, (0, offset))
        offset += panel.height
    max_side = max(64, int(max_side))
    scale = min(1.0, max_side / max(montage.width, montage.height))
    if scale < 1.0:
        montage = montage.resize(
            (max(1, int(round(montage.width * scale))), max(1, int(round(montage.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    output = io.BytesIO()
    montage.save(output, format="JPEG", quality=84, optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
