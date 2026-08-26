"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

import logging
import re
from collections import Counter

import numpy as np

from .objects import (
    compute_overlap_matrix,
    get_bounding_box,
    merge_obj2_into_obj1,
    merge_objects,
    process_pcd,
)
from .structures import MapObjectList

logger = logging.getLogger(__name__)


def _description_preferred_name(obj):
    """Choose an observed object label explicitly mentioned in its description.

    The frequency/embedding vote can prefer a child-like label (``drawer``)
    over the parent label (``dresser``) when the detector alternates between
    them across views.  The VLM description is already attached to the map
    node and gives a deterministic, non-GT semantic tie breaker.  Parts have
    empty descriptions and are intentionally left unchanged.
    """
    if obj.get("is_object", 1) != 1:
        return None
    description = " ".join(str(obj.get("description", "")).lower().replace("_", " ").split())
    if not description:
        return None

    names = []
    for name in [obj.get("name", ""), *obj.get("all_names", [])]:
        normalized = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
        if normalized and normalized not in names:
            names.append(normalized)

    candidates = []
    for name in names:
        tokens = name.split()
        # Allow ordinary English plurals in the description (drawer/drawers,
        # cabinet/cabinets) without accepting arbitrary substrings.
        token_pattern = r"\s+".join(rf"{re.escape(token)}(?:s|es)?" for token in tokens)
        matches = re.findall(rf"(?<![a-z]){token_pattern}(?![a-z])", description)
        if matches:
            candidates.append((len(matches), len(tokens), len(name), name))

    if not candidates:
        return None
    return max(candidates)[-1]


def prefer_description_labels(objects: MapObjectList) -> MapObjectList:
    """Apply the description tie breaker to object nodes only."""
    for obj in objects:
        selected = _description_preferred_name(obj)
        if selected and selected != obj.get("name"):
            logger.debug("Description label override: %s -> %s", obj.get("name"), selected)
            obj["name"] = selected
    return objects


def apply_output_label_aliases(objects: MapObjectList, alias_config) -> MapObjectList:
    """Apply explicit final-label aliases while retaining observed names.

    Detection and 3D association remain open-vocabulary.  This deterministic
    export step only makes equivalent phrases share a stable CLIP neighborhood
    for a dataset whose evaluation vocabulary is known.  The original labels
    remain in ``all_names`` for traceability.
    """
    if not isinstance(alias_config, dict) or not alias_config:
        return objects

    def normalize(value) -> str:
        return " ".join(str(value or "").lower().replace("_", " ").replace("-", " ").split())

    if any(key in alias_config for key in ("all", "objects", "parts")):
        common = alias_config.get("all", {})
        object_aliases = alias_config.get("objects", {})
        part_aliases = alias_config.get("parts", {})
    else:
        common = alias_config
        object_aliases = {}
        part_aliases = {}

    def normalized_mapping(mapping) -> dict[str, str]:
        if not isinstance(mapping, dict):
            return {}
        return {
            normalize(source): str(target).strip()
            for source, target in mapping.items()
            if normalize(source) and str(target).strip()
        }

    common_mapping = normalized_mapping(common)
    object_mapping = normalized_mapping(object_aliases)
    part_mapping = normalized_mapping(part_aliases)
    for obj in objects:
        source = normalize(obj.get("name", ""))
        scoped_mapping = part_mapping if obj.get("is_object", 1) == 0 else object_mapping
        target = scoped_mapping.get(source, common_mapping.get(source))
        if target and target != obj.get("name"):
            logger.debug("Output label alias: %s -> %s", obj.get("name"), target)
            obj["name"] = target
    return objects


def fuse_multiview_node_names(
    objects: MapObjectList,
    alias_config,
    *,
    max_names: int = 2,
    only_on_disagreement: bool = True,
    include_parent: bool = False,
    parent_overlap_threshold: float = 0.5,
    parent_context_names: list[str] | tuple[str, ...] = (),
    fusion_node_types: list[str] | tuple[str, ...] = ("object", "part"),
    minimum_majority_fraction: dict[str, float] | None = None,
    parent_part_aliases: dict[str, dict[str, str]] | None = None,
) -> MapObjectList:
    """Fuse stored multi-view names into a deterministic open-vocabulary label.

    Fusion is evidence based: it uses only names already observed for the 3D
    node. When ``only_on_disagreement`` is enabled, a stable canonical name is
    retained and fusion is applied only when the multi-view majority disagrees.
    Selected ambiguous part names may additionally receive the name of their
    most-overlapping reconstructed parent object.
    """
    if max_names < 1:
        raise ValueError("max_names must be at least one")

    def normalize(value) -> str:
        return " ".join(str(value or "").lower().replace("_", " ").replace("-", " ").split())

    if any(key in alias_config for key in ("all", "objects", "parts")):
        common_aliases = alias_config.get("all", {})
        object_aliases = alias_config.get("objects", {})
        part_aliases = alias_config.get("parts", {})
    else:
        common_aliases, object_aliases, part_aliases = alias_config, {}, {}

    def normalized_mapping(values) -> dict[str, str]:
        if not isinstance(values, dict):
            return {}
        return {
            normalize(source): str(target).strip()
            for source, target in values.items()
            if normalize(source) and str(target).strip()
        }

    common_aliases = normalized_mapping(common_aliases)
    object_aliases = normalized_mapping(object_aliases)
    part_aliases = normalized_mapping(part_aliases)

    def alias_name(value, *, is_object: bool) -> str:
        source = normalize(value)
        scoped = object_aliases if is_object else part_aliases
        return scoped.get(source, common_aliases.get(source, str(value or "").strip()))

    enabled_node_types = {normalize(node_type) for node_type in fusion_node_types}
    invalid_node_types = enabled_node_types - {"object", "part"}
    if invalid_node_types:
        raise ValueError(f"Unsupported fusion node types: {sorted(invalid_node_types)}")
    majority_thresholds = {"object": 0.0, "part": 0.0}
    for node_type, value in (minimum_majority_fraction or {}).items():
        normalized_type = normalize(node_type)
        if normalized_type not in majority_thresholds:
            raise ValueError(f"Unsupported majority-threshold node type: {node_type}")
        threshold = float(value)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Majority threshold must be in [0, 1], got {threshold}")
        majority_thresholds[normalized_type] = threshold

    fused_names: list[str] = []
    for obj in objects:
        is_object = bool(obj.get("is_object", True))
        node_type = "object" if is_object else "part"
        canonical_name = str(obj.get("name", "")).strip()
        if node_type not in enabled_node_types:
            fused_names.append(canonical_name)
            continue
        raw_names = list(obj.get("all_names", [])) or [obj.get("name", "")]
        observed_names = [
            alias_name(value, is_object=is_object)
            for value in raw_names
            if normalize(value)
        ]
        if not observed_names:
            observed_names = [alias_name(obj.get("name", "unknown"), is_object=is_object)]
        counts = Counter(observed_names)
        first_index = {name: observed_names.index(name) for name in counts}
        ranked = sorted(counts, key=lambda name: (-counts[name], first_index[name]))
        majority_fraction = counts[ranked[0]] / len(observed_names)
        if majority_fraction < majority_thresholds[node_type]:
            fused_names.append(canonical_name)
            continue
        if only_on_disagreement and normalize(ranked[0]) == normalize(canonical_name):
            fused_names.append(canonical_name)
        else:
            fused_names.append(" / ".join(ranked[:max_names]))

    allowed_parent_names = {normalize(name) for name in parent_context_names if normalize(name)}
    if include_parent:
        object_indices = [index for index, obj in enumerate(objects) if bool(obj.get("is_object", True))]
        object_boxes = {
            index: objects[index]["pcd"].get_axis_aligned_bounding_box()
            for index in object_indices
        }

        def overlap_and_volume(part_box, parent_box) -> tuple[float, float]:
            part_min, part_max = np.asarray(part_box.get_min_bound()), np.asarray(part_box.get_max_bound())
            parent_min, parent_max = np.asarray(parent_box.get_min_bound()), np.asarray(parent_box.get_max_bound())
            intersection = np.maximum(np.minimum(part_max, parent_max) - np.maximum(part_min, parent_min), 0.0)
            intersection_volume = float(np.prod(intersection))
            part_volume = float(np.prod(np.maximum(part_max - part_min, 0.0)))
            parent_volume = float(np.prod(np.maximum(parent_max - parent_min, 0.0)))
            if intersection_volume <= 0.0 or part_volume <= 0.0 or parent_volume <= 0.0:
                return 0.0, parent_volume
            return max(intersection_volume / part_volume, intersection_volume / parent_volume), parent_volume

        for index, obj in enumerate(objects):
            if bool(obj.get("is_object", True)):
                continue
            primary_name = normalize(fused_names[index].split(" / ", maxsplit=1)[0])
            if allowed_parent_names and primary_name not in allowed_parent_names:
                continue
            part_box = obj["pcd"].get_axis_aligned_bounding_box()
            candidates = []
            for parent_index in object_indices:
                overlap, parent_volume = overlap_and_volume(part_box, object_boxes[parent_index])
                candidates.append((overlap, -parent_volume, -parent_index, parent_index))
            if not candidates:
                continue
            overlap, _, _, parent_index = max(candidates)
            if overlap > parent_overlap_threshold:
                parent_name = fused_names[parent_index].split(" / ", maxsplit=1)[0]
                existing_names = {normalize(name) for name in fused_names[index].split(" / ")}
                if normalize(parent_name) not in existing_names:
                    fused_names[index] = f"{fused_names[index]} / {parent_name}"

    contextual_aliases = {
        normalize(parent_name): {
            normalize(part_name): str(target).strip()
            for part_name, target in part_mapping.items()
            if normalize(part_name) and str(target).strip()
        }
        for parent_name, part_mapping in (parent_part_aliases or {}).items()
        if normalize(parent_name) and isinstance(part_mapping, dict)
    }
    if contextual_aliases:
        parent_by_group: dict[tuple[object, object], int] = {}
        for index, obj in enumerate(objects):
            if not bool(obj.get("is_object", True)):
                continue
            group = (obj.get("group_id_major"), obj.get("group_id_minor"))
            if group != (None, None):
                parent_by_group.setdefault(group, index)
        for index, obj in enumerate(objects):
            if bool(obj.get("is_object", True)):
                continue
            group = (obj.get("group_id_major"), obj.get("group_id_minor"))
            parent_index = parent_by_group.get(group)
            if parent_index is None:
                continue
            parent_names = {
                normalize(value)
                for value in fused_names[parent_index].split(" / ")
                if normalize(value)
            }
            part_names = {
                normalize(value)
                for value in fused_names[index].split(" / ")
                if normalize(value)
            }
            target = next(
                (
                    contextual_aliases[parent_name][part_name]
                    for parent_name in sorted(parent_names)
                    if parent_name in contextual_aliases
                    for part_name in sorted(part_names)
                    if part_name in contextual_aliases[parent_name]
                ),
                None,
            )
            if target:
                fused_names[index] = target

    for obj, fused_name in zip(objects, fused_names, strict=True):
        obj["name"] = fused_name
    return objects


def merge_objects_postprocessing(objects: MapObjectList, bool_matrix, downsample_voxel_size):
    x, y = bool_matrix.nonzero()
    bool_matrix = bool_matrix[bool_matrix]

    kept_objects = np.ones(len(objects), dtype=bool)
    for i, j, ratio in zip(x, y, bool_matrix, strict=True):
        if ratio:
            if kept_objects[j]:
                objects[j] = merge_obj2_into_obj1(objects[j], objects[i], downsample_voxel_size, are_objects=True)
                kept_objects[i] = False
        else:
            break

    # Remove the objects that have been merged
    new_objects = [obj for obj, keep in zip(objects, kept_objects, strict=True) if keep]
    objects = MapObjectList(new_objects)
    return objects


def _descriptiveness_score(name: str):
    # More words -> more descriptive; tie-break by length
    words = re.findall(r"[^ \t\n\r\-_\\/]+", name)
    return (len(words), len(name.strip()))


def _choose_best_name(names: list[str], sentence_model, sim_threshold=0.7):
    if not names:
        raise RuntimeError("Cannot choose best name from an empty list")
    num_names = len(names)
    if num_names == 1:
        return names[0]
    elif num_names == 2:
        return names[0] if _descriptiveness_score(names[0]) >= _descriptiveness_score(names[1]) else names[1]
    else:
        # For more than two names, use semantic similarity to choose the best one
        embeddings = sentence_model.encode(names)
        similarities = sentence_model.similarity(embeddings, embeddings)
        scores = (similarities >= sim_threshold).sum(axis=1)
        composited_scores = [
            (score.item(), _descriptiveness_score(name), name) for score, name in zip(scores, names, strict=True)
        ]
        best_name = max(composited_scores, key=lambda x: (x[0], x[1]))[2]
        return best_name


def canonicalize_object_names(objects: MapObjectList, sentence_model=None) -> MapObjectList:
    """Choose one stable label from the names observed for each map node.

    During multi-view association, a node can accumulate slightly different
    VLM labels (for example, ``fridge`` and ``refrigerator``).  The merge code
    keeps all of them in ``all_names`` but historically selected the raw
    frequency winner as ``name``.  That makes the final label depend on the
    order and number of visible frames.  Use the existing semantic consensus
    helper after all geometric merges so the serialized scene graph exposes a
    more stable open-vocabulary label for downstream CLIP matching.
    """
    if sentence_model is None:
        return objects

    for obj in objects:
        names = [name for name in dict.fromkeys(obj.get("all_names", [])) if isinstance(name, str) and name.strip()]
        if len(names) <= 1:
            continue
        obj["name"] = _choose_best_name(names, sentence_model=sentence_model)
    return objects


def merge_parts_postprocessing(
    objects: MapObjectList, bool_matrix, downsample_voxel_size, sentence_model=None
) -> tuple[MapObjectList, np.ndarray]:
    """
    Merge parts based on an upper-triangular overlap matrix (zero diagonal).
    Process from the last row upward so newly merged objects can continue merging with previous ones.
    Track all composing names and pick the best name by semantic majority vote; tie => most descriptive.
    """
    # Identify part indices
    kept = np.ones(len(objects), dtype=bool)

    part_indices = [i for i, part in enumerate(objects) if part["is_object"] == 0]
    if not part_indices:
        return objects, kept

    # # Ensure each part starts with a _all_names list
    # for idx in part_indices:
    #     objects[idx]["_all_names"] = [objects[idx]["name"]]

    for start_idx, i_idx in reversed(list(enumerate(part_indices[:-1]))):  # start from second to last
        for j_idx in part_indices[-1:start_idx:-1]:
            if not kept[j_idx]:
                continue
            if bool_matrix[i_idx, j_idx]:
                objects[i_idx] = merge_obj2_into_obj1(
                    objects[i_idx], objects[j_idx], downsample_voxel_size, are_objects=True
                )
                kept[j_idx] = False

    # # Choose best name from merged parts
    # for idx in part_indices:
    #     if kept[idx]:
    #         objects[idx]["name"] = _choose_best_name(objects[idx]["_all_names"], sentence_model=sentence_model)
    #     del objects[idx]["_all_names"]  # Clean up after voting

    # Remove merged parts
    new_objects = [obj for obj, keep in zip(objects, kept, strict=True) if keep]
    objects = MapObjectList(new_objects)
    return objects, kept


def denoise_objects(
    objects: MapObjectList,
    downsample_voxel_size,
    dbscan_remove_noise,
    dbscan_eps,
    dbscan_min_points,
    part_dbscan_remove_noise=None,
    part_dbscan_eps=None,
    part_dbscan_min_points=None,
    part_min_points=None,
):
    """Denoise reconstructed nodes while preserving thin part geometry.

    Interactive elements often contain only a few depth pixels.  Applying the
    furniture-sized DBSCAN settings to those points can remove the entire
    handle/knob track.  Part-specific settings are optional so the legacy
    single-label configuration remains unchanged.
    """
    part_dbscan_remove_noise = (
        dbscan_remove_noise if part_dbscan_remove_noise is None else bool(part_dbscan_remove_noise)
    )
    part_dbscan_eps = dbscan_eps if part_dbscan_eps is None else part_dbscan_eps
    part_dbscan_min_points = dbscan_min_points if part_dbscan_min_points is None else part_dbscan_min_points
    part_min_points = 20 if part_min_points is None else int(part_min_points)

    for i in range(len(objects)):
        og_object_pcd = objects[i]["pcd"]
        is_part = objects[i].get("is_object", 1) == 0
        processed = process_pcd(
            objects[i]["pcd"],
            downsample_voxel_size,
            part_dbscan_remove_noise if is_part else dbscan_remove_noise,
            part_dbscan_eps if is_part else dbscan_eps,
            part_dbscan_min_points if is_part else dbscan_min_points,
            run_dbscan=True,
        )
        objects[i]["pcd"] = processed[0] if isinstance(processed, tuple) else processed
        min_valid_points = part_min_points if is_part else 20
        if len(objects[i]["pcd"].points) < min_valid_points:
            objects[i]["pcd"] = og_object_pcd
            continue
        objects[i]["bbox"] = get_bounding_box(objects[i]["pcd"])
        objects[i]["bbox"].color = [0, 1, 0]
    return objects


def postprocessing(objects, config, sentence_model=None):
    logger.info(f"Before postprocessing: {len(objects)} objects")

    logger.debug("Start denoising")
    logger.debug(f"Before: {len(objects)}")
    objects = denoise_objects(
        objects,
        config["detections_assembler"]["downsample_voxel_size"],
        config["detections_assembler"].get("dbscan_remove_noise", True),
        config["detections_assembler"]["dbscan_eps"],
        config["detections_assembler"]["dbscan_min_points"],
        part_dbscan_remove_noise=config["detections_assembler"].get("part_dbscan_remove_noise"),
        part_dbscan_eps=config["detections_assembler"].get("part_dbscan_eps"),
        part_dbscan_min_points=config["detections_assembler"].get("part_dbscan_min_points"),
        part_min_points=config["detections_assembler"].get("part_postprocess_min_points"),
    )
    logger.debug(f"After: {len(objects)}")

    logger.debug("Start merging")
    logger.debug(f"Before: {len(objects)}")
    _objects_count = 0
    is_kept = np.ones(len(objects), dtype=bool)
    while _objects_count != len(objects):
        if _objects_count != 0:
            logger.debug("Repeating merging step")
        _objects_count = len(objects)
        objects, _is_kept = merge_objects(
            objects,
            merge_overlap_thresh=config["objects_associator"]["merge_objects_overlap_thresh"],
            merge_visual_sim_thresh=config["objects_associator"]["merge_objects_visual_sim_thresh"],
            merge_semantic_sim_thresh=config["objects_associator"]["merge_objects_semantic_sim_thresh"],
            downsample_voxel_size=config["detections_assembler"]["downsample_voxel_size"],
            sentence_model=sentence_model,
            require_name_compatibility=config["objects_associator"].get("require_name_compatibility", True),
            name_compatibility_threshold=config["objects_associator"].get("name_compatibility_threshold", 0.8),
            name_alias_groups=config["objects_associator"].get("name_alias_groups", []),
        )
        is_kept[is_kept] = _is_kept
    logger.debug(f"After: {len(objects)}")

    logger.debug("Start spatial merging part postprocess")
    overlap_matrix = compute_overlap_matrix(objects, config["detections_assembler"]["downsample_voxel_size"])
    matrix_bool = overlap_matrix > 0.5
    matrix_bool = matrix_bool * matrix_bool.T
    logger.debug(f"Before: {len(objects)}")
    objects, _is_kept = merge_parts_postprocessing(
        objects, matrix_bool, config["detections_assembler"]["downsample_voxel_size"], sentence_model=sentence_model
    )
    is_kept[is_kept] = _is_kept
    logger.debug(f"After: {len(objects)}")

    logger.debug("Canonicalizing multi-view node names")
    objects = canonicalize_object_names(objects, sentence_model=sentence_model)
    if config["objects_associator"].get("prefer_description_label", False):
        logger.debug("Applying description-based object label tie breaker")
        objects = prefer_description_labels(objects)
    output_label_aliases = config["objects_associator"].get("output_label_aliases", {})
    if output_label_aliases:
        logger.debug("Applying configured final output label aliases")
        objects = apply_output_label_aliases(objects, output_label_aliases)
    name_fusion = config["objects_associator"].get("multi_view_name_fusion", {})
    if name_fusion.get("enabled", False):
        logger.debug("Applying multi-view node-name fusion")
        parent_context = name_fusion.get("parent_context", {})
        objects = fuse_multiview_node_names(
            objects,
            output_label_aliases,
            max_names=int(name_fusion.get("max_names", 2)),
            only_on_disagreement=bool(name_fusion.get("only_on_disagreement", True)),
            include_parent=bool(parent_context.get("enabled", False)),
            parent_overlap_threshold=float(parent_context.get("overlap_threshold", 0.5)),
            parent_context_names=parent_context.get("part_names", []),
            fusion_node_types=name_fusion.get("node_types", ["object", "part"]),
            minimum_majority_fraction=name_fusion.get("minimum_majority_fraction", {}),
            parent_part_aliases=parent_context.get("part_aliases_by_parent", {}),
        )

    logger.info(f"After postprocessing: {len(objects)} objects")
    return objects, is_kept
