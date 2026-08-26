from __future__ import annotations

import datetime
import json
import logging
import os
import time
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
import open3d as o3d
import supervision as sv
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .config import get_default_config, load_config_file
from .dataset_loaders.dataset_loader import DatasetLoader
from .reconstruction.detection import ItemDetector, associate_detections
from .reconstruction.object_mapping import NodesConstructor
from .reconstruction.scene_analysis import GPTAgent, QwenAgent, SceneObject
from .semantic_dataset import SemanticDatasetExporter
from .utils import (
    Profile,
    annotate_bounding_boxes,
    annotate_masks,
    annotate_scene_proposals,
    merge_object_part_detections,
)

logger = logging.getLogger(__name__)


class FunFactPipeline:
    """Reconstruct persistent object--part nodes from RGB-D observations.

    Args:
        experiment_name: Name used to label the timestamped output directory.
        dataset_loader: An already-constructed dataset loader.
        config_path: Path to a YAML config. If None, defaults will be used (see config/default_config.yaml).
        load_response_cache_log_dir: Path to a log directory containing cached responses for the GPT agent.
    """

    def __init__(
        self,
        experiment_name: str,
        dataset_loader: DatasetLoader,
        config_path: str | os.PathLike | None = None,
        load_response_cache_log_dir: str | None = None,
        forced_object_classes: list[str] | None = None,
    ):
        self.experiment_name = experiment_name
        self.dataset_loader = dataset_loader
        self.forced_object_classes = list(dict.fromkeys(
            str(name).strip().lower() for name in (forced_object_classes or []) if str(name).strip()
        )) or None
        self.console = Console()

        if config_path is None:
            self.config: dict[str, Any] = get_default_config()
        else:
            self.config = load_config_file(config_path)

        self.dataset_type = str(getattr(dataset_loader, "dataset_type", "")).lower()
        # Resolve optional dataset-scoped aliases once. Detection and 3D
        # association still use the original open-vocabulary names; the
        # aliases are applied only to the final serialized label.
        objects_associator_config = self.config.get("nodes_constructor", {}).get("objects_associator", {})
        raw_output_aliases = objects_associator_config.get("output_label_aliases", {})
        if isinstance(raw_output_aliases, Mapping) and (
            self.dataset_type in raw_output_aliases or "default" in raw_output_aliases
        ):
            self.config["nodes_constructor"]["objects_associator"]["output_label_aliases"] = raw_output_aliases.get(
                self.dataset_type, raw_output_aliases.get("default", {})
            )
        elif not isinstance(raw_output_aliases, Mapping):
            self.config["nodes_constructor"]["objects_associator"]["output_label_aliases"] = {}
        raw_name_fusion = objects_associator_config.get("multi_view_name_fusion", {})
        if isinstance(raw_name_fusion, Mapping) and (
            self.dataset_type in raw_name_fusion or "default" in raw_name_fusion
        ):
            self.config["nodes_constructor"]["objects_associator"]["multi_view_name_fusion"] = (
                raw_name_fusion.get(self.dataset_type, raw_name_fusion.get("default", {}))
            )
        elif not isinstance(raw_name_fusion, Mapping):
            self.config["nodes_constructor"]["objects_associator"]["multi_view_name_fusion"] = {}

        self.pipeline_config = self.config["pipeline"]
        self.viz_image_width = self.pipeline_config["viz_image_width"]
        item_detector_config = self.config["item_detector"]
        configured_supplemental_objects = item_detector_config.get("supplemental_object_classes", [])
        if isinstance(configured_supplemental_objects, Mapping):
            configured_supplemental_objects = configured_supplemental_objects.get(self.dataset_type, [])
        if isinstance(configured_supplemental_objects, Mapping):
            scene_name = str(getattr(dataset_loader, "scene_name", "")).lower()
            room_key = next(
                (key for key in configured_supplemental_objects if str(key).lower() in scene_name),
                "default",
            )
            configured_supplemental_objects = configured_supplemental_objects.get(
                room_key, configured_supplemental_objects.get("default", [])
            )
        self.supplemental_object_classes = list(dict.fromkeys(
            str(name).strip().lower()
            for name in configured_supplemental_objects
            if str(name).strip()
        ))
        self.supplemental_box_threshold = item_detector_config.get("supplemental_box_threshold")
        self.supplemental_object_thresholds = {
            str(name).strip().lower(): float(value)
            for name, value in item_detector_config.get("supplemental_object_thresholds", {}).items()
        }
        self.supplemental_context_rules = {
            str(name).strip().lower(): [str(trigger).strip().lower() for trigger in triggers if str(trigger).strip()]
            for name, triggers in item_detector_config.get("supplemental_context_rules", {}).items()
        }
        self.use_vlm_bbox_fallback = bool(item_detector_config.get("vlm_bbox_fallback", False))
        self.vlm_bbox_fallback_max_area_ratio = float(
            item_detector_config.get("vlm_bbox_fallback_max_area_ratio", 0.75)
        )
        self.vlm_bbox_retry_threshold = item_detector_config.get("vlm_bbox_retry_threshold")
        self.part_bbox_enlarge_factor = float(item_detector_config.get("part_bbox_enlarge_factor", 0.3))
        configured_part_probes = item_detector_config.get("supplemental_part_classes", [])
        if isinstance(configured_part_probes, Mapping):
            self.supplemental_part_classes = {
                str(trigger).strip().lower(): [
                    str(name).strip().lower()
                    for name in (names if isinstance(names, list) else [names])
                    if str(name).strip()
                ]
                for trigger, names in configured_part_probes.items()
                if str(trigger).strip()
            }
        else:
            self.supplemental_part_classes = [
                str(name).strip().lower()
                for name in configured_part_probes
                if str(name).strip()
            ]

        timestamp = datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        base_output_dir = self.pipeline_config["output_dir"]
        self.output_dir = os.path.join(base_output_dir, f"{timestamp}-{experiment_name}")
        for sub in ("detection", "filtered", "parts_detection", "point_cloud", "time_stats_step"):
            os.makedirs(os.path.join(self.output_dir, sub), exist_ok=True)
        gaussian_config = self.config.get("gaussian_scene", {})
        self.semantic_exporter = None
        if gaussian_config.get("export_semantic_dataset", False):
            semantic_root = gaussian_config.get("semantic_dataset_dir", "semantic_dataset")
            semantic_root = os.path.join(self.output_dir, semantic_root)
            self.semantic_exporter = SemanticDatasetExporter(
                semantic_root,
                validation_ratio=gaussian_config.get("validation_ratio", 0.2),
                split_seed=gaussian_config.get("split_seed", 0),
                match_voxel_size=gaussian_config.get("match_voxel_size", 0.03),
                max_match_points=gaussian_config.get("max_match_points", 4096),
            )
        logger.info("Pipeline output directory: %s", self.output_dir)

        self._setup_file_logging()
        self._write_metadata()

        scene_analyzer_config = self.config["scene_analyzer"]
        scene_analyzer_backend = scene_analyzer_config.get("backend", "openai")
        scene_analyzer_class = {
            "openai": GPTAgent,
            "qwen": QwenAgent,
        }.get(scene_analyzer_backend)
        if scene_analyzer_class is None:
            raise ValueError(f"Unsupported scene analyzer backend: {scene_analyzer_backend}")

        self.scene_analyzer = scene_analyzer_class(
            scene_analyzer_config,
            log_dir=self.output_dir,
            load_response_cache_log_dir=load_response_cache_log_dir,
        )
        self.item_detector = ItemDetector(self.config["item_detector"])
        self.nodes_constructor = NodesConstructor(self.config["nodes_constructor"], log_dir=self.output_dir)
        self.profilers = {
            "scene_analysis": Profile(),
            "object_recognition": Profile(),
            "segmentation": Profile(),
            "parts_detection": Profile(),
            "integration": Profile(),
        }

    @staticmethod
    def _build_forced_object_detections(
        grounding_detections: sv.Detections,
        object_classes: list[str],
        image_width: int,
        image_height: int,
    ) -> tuple[sv.Detections, list[SceneObject]]:
        """Make synthetic VLM objects for the oracle-category ablation.

        GroundingDINO, SAM, RGB-D backprojection, DINO association, and the
        3D mapper remain unchanged. Only the Qwen category/bbox proposal is
        replaced by externally supplied category prompts.
        """
        if len(grounding_detections) == 0:
            grounding_detections.data["obj_name"] = []
            grounding_detections.data["vlm_object_id"] = np.asarray([], dtype=int)
            return grounding_detections, []
        class_ids = np.asarray(grounding_detections.class_id).reshape(-1)
        if len(class_ids) != len(grounding_detections):
            raise ValueError(
                "GroundingDINO did not return one class_id per forced-category detection: "
                f"{len(class_ids)} vs {len(grounding_detections)}"
            )

        names: list[str] = []
        objects: list[SceneObject] = []
        for bbox, class_id in zip(grounding_detections.xyxy, class_ids, strict=True):
            class_index = int(class_id)
            if class_index < 0 or class_index >= len(object_classes):
                raise ValueError(f"Invalid GroundingDINO class_id {class_index} for forced categories")
            name = object_classes[class_index]
            names.append(name)
            x1, y1, x2, y2 = [float(value) for value in bbox]
            objects.append(
                SceneObject(
                    name=name,
                    description="forced category prompt ablation",
                    functional_parts=[],
                    bounding_box=[
                        max(0.0, min(1.0, x1 / max(image_width, 1))),
                        max(0.0, min(1.0, y1 / max(image_height, 1))),
                        max(0.0, min(1.0, x2 / max(image_width, 1))),
                        max(0.0, min(1.0, y2 / max(image_height, 1))),
                    ],
                )
            )

        grounding_detections.data["obj_name"] = names
        grounding_detections.data["vlm_object_id"] = np.arange(len(objects), dtype=int)
        return grounding_detections, objects

    @staticmethod
    def _build_supplemental_object_detections(
        grounding_detections: sv.Detections,
        object_classes: list[str],
        vlm_object_id_offset: int,
        image_width: int,
        image_height: int,
    ) -> tuple[sv.Detections, list[SceneObject]]:
        """Turn extra context-category detections into ordinary object proposals.

        Supplemental categories are independent of Qwen: they provide recall
        for common room structure and fixed equipment while the main path
        remains open-vocabulary. Their IDs start after the Qwen objects so
        parts and masks keep a valid parent reference.
        """
        if len(grounding_detections) == 0:
            grounding_detections.data["obj_name"] = []
            grounding_detections.data["vlm_object_id"] = np.asarray([], dtype=int)
            return grounding_detections, []

        class_ids = np.asarray(grounding_detections.class_id).reshape(-1)
        if len(class_ids) != len(grounding_detections):
            raise ValueError(
                "GroundingDINO did not return one class_id per supplemental detection: "
                f"{len(class_ids)} vs {len(grounding_detections)}"
            )

        names: list[str] = []
        objects: list[SceneObject] = []
        for bbox, class_id in zip(grounding_detections.xyxy, class_ids, strict=True):
            class_index = int(class_id)
            if class_index < 0 or class_index >= len(object_classes):
                raise ValueError(f"Invalid supplemental GroundingDINO class_id {class_index}")
            name = object_classes[class_index]
            names.append(name)
            x1, y1, x2, y2 = [float(value) for value in bbox]
            objects.append(
                SceneObject(
                    name=name,
                    description="supplemental scene-context category proposal",
                    functional_parts=[],
                    bounding_box=[
                        max(0.0, min(1.0, x1 / max(image_width, 1))),
                        max(0.0, min(1.0, y1 / max(image_height, 1))),
                        max(0.0, min(1.0, x2 / max(image_width, 1))),
                        max(0.0, min(1.0, y2 / max(image_height, 1))),
                    ],
                )
            )

        grounding_detections.data["obj_name"] = names
        grounding_detections.data["vlm_object_id"] = np.arange(
            vlm_object_id_offset,
            vlm_object_id_offset + len(objects),
            dtype=int,
        )
        return grounding_detections, objects

    @staticmethod
    def _build_vlm_bbox_fallback_detections(
        vlm_objects: list[SceneObject],
        matched_vlm_ids: set[int],
        image_width: int,
        image_height: int,
        max_area_ratio: float,
    ) -> sv.Detections:
        """Create SAM prompts for valid VLM boxes missed by GroundingDINO.

        GroundingDINO remains the primary detector. This fallback only adds an
        object when no DINO detection was associated with its VLM proposal, so
        a detector miss cannot remove a useful Qwen object before 3D
        back-projection. The fallback is object-only and preserves the normal
        ``vlm_object_id`` contract.
        """
        xyxy: list[list[float]] = []
        names: list[str] = []
        vlm_ids: list[int] = []
        image_area = max(float(image_width * image_height), 1.0)

        for vlm_id, obj in enumerate(vlm_objects):
            if vlm_id in matched_vlm_ids or len(obj.bounding_box) != 4:
                continue
            x1, y1, x2, y2 = [float(value) for value in obj.bounding_box]
            x1 = max(0.0, min(1.0, x1)) * image_width
            y1 = max(0.0, min(1.0, y1)) * image_height
            x2 = max(0.0, min(1.0, x2)) * image_width
            y2 = max(0.0, min(1.0, y2)) * image_height
            if x2 <= x1 or y2 <= y1:
                continue
            if (x2 - x1) * (y2 - y1) > max_area_ratio * image_area:
                continue
            xyxy.append([x1, y1, x2, y2])
            names.append(obj.name)
            vlm_ids.append(vlm_id)

        if not xyxy:
            detections = sv.Detections.empty()
            detections.data["obj_name"] = []
            detections.data["vlm_object_id"] = np.asarray([], dtype=int)
            return detections

        return sv.Detections(
            xyxy=np.asarray(xyxy, dtype=float),
            confidence=np.ones(len(xyxy), dtype=float),
            class_id=np.full(len(xyxy), -1, dtype=int),
            data={
                "obj_name": names,
                "vlm_object_id": np.asarray(vlm_ids, dtype=int),
            },
        )

    def _write_metadata(self) -> None:
        """Write metadata to ``metadata.json`` in the log root."""
        metadata = dict(self.dataset_loader.get_scene_metadata())
        metadata["experiment_name"] = self.experiment_name
        if self.forced_object_classes is not None:
            metadata["forced_object_classes"] = self.forced_object_classes
        if self.supplemental_object_classes:
            metadata["supplemental_object_classes"] = self.supplemental_object_classes
        metadata["vlm_bbox_fallback"] = self.use_vlm_bbox_fallback
        metadata["vlm_bbox_fallback_max_area_ratio"] = self.vlm_bbox_fallback_max_area_ratio
        metadata["vlm_bbox_retry_threshold"] = self.vlm_bbox_retry_threshold
        metadata["supplemental_object_thresholds"] = self.supplemental_object_thresholds
        metadata["supplemental_context_rules"] = self.supplemental_context_rules
        metadata["part_bbox_enlarge_factor"] = self.part_bbox_enlarge_factor
        metadata["supplemental_part_classes"] = self.supplemental_part_classes
        metadata["output_label_aliases"] = self.config["nodes_constructor"]["objects_associator"].get(
            "output_label_aliases", {}
        )
        metadata["multi_view_name_fusion"] = self.config["nodes_constructor"]["objects_associator"].get(
            "multi_view_name_fusion", {}
        )

        metadata_path = os.path.join(self.output_dir, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    def _setup_file_logging(self) -> None:
        os.makedirs(os.path.join(self.output_dir, "log"), exist_ok=True)
        log_path = os.path.join(self.output_dir, "log", "funfact.log")
        package_logger = logging.getLogger(__name__.split(".")[0])

        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.WARNING)
        file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        package_logger.addHandler(file_handler)

        self._log_file_handler = file_handler
        logger.info("Writing WARNING+ logs to %s", log_path)

    def construct(self):
        """Run multi-view object--part reconstruction."""
        num_frames = len(self.dataset_loader)

        self.console.print(f"Starting scene graph generation with [bold green]{num_frames}[/bold green] steps ")

        progress = Progress(
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            console=self.console,
            refresh_per_second=1,
        )
        with progress:
            task = progress.add_task("[cyan]Processing steps...", total=num_frames)
            for step in range(num_frames):
                components, step_total_time = self._reconstruct_step(step)
                self._print_performance_table(progress.console, step, components, step_total_time)
                progress.update(task, advance=1)

        # Final processing: merge/postprocess objects, log, and dump LLM-ready JSON.
        self.nodes_constructor.postprocessing(save_postprocessed=True)

        if self.semantic_exporter is not None:
            self.semantic_exporter.finalize(self.nodes_constructor.objects)

        objects = self.nodes_constructor.objects
        with open(os.path.join(self.output_dir, "serialized_objects_step_final.json"), "w") as f:
            json.dump(objects.serialize_for_llm(), f, indent=2)

        self._export_pointcloud(objects, "final")

        self.console.print(f"[bold green]Done.[/bold green] Outputs in [bold]{self.output_dir}[/bold] ")

    def _reconstruct_step(self, step: int) -> tuple[dict[str, float], float]:
        """Run reconstruction for one frame."""
        step_start = time.perf_counter()

        data = self.dataset_loader[step]
        rgb_image = data["color"]
        depth_image = data["depth"]
        camera_intrinsics = data["intrinsics"]
        camera_pose = data["pose"]
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        img_height, img_width = rgb_image.shape[:2]

        # Scene analysis. The forced-category branch is an explicit ablation
        # that bypasses Qwen and supplies categories externally.
        with self.profilers["scene_analysis"]:
            scene_analysis = None if self.forced_object_classes is not None else self.scene_analyzer.analyze_image(
                rgb_image, step_idx=step
            )

        # Try to generate bounding boxes for the objects detected by the scene analyzer.
        with self.profilers["object_recognition"]:
            classes = self.forced_object_classes or [obj.name for obj in scene_analysis.objects]
            # Preserve VLM order while removing repeated category proposals;
            # set() made caption/class-id assignment nondeterministic.
            qwen_classes = list(dict.fromkeys(str(name).strip() for name in classes if str(name).strip()))
            if self.forced_object_classes is not None:
                supplemental_classes: list[str] = []
            else:
                qwen_class_keys = {name.lower() for name in qwen_classes}
                supplemental_classes = [
                    name for name in self.supplemental_object_classes if name not in qwen_class_keys
                ]
                qwen_context = " ".join(
                    [
                        str(obj.name).lower()
                        + " "
                        + str(obj.description).lower()
                        + " "
                        + " ".join(str(part).lower() for part in obj.functional_parts)
                        for obj in scene_analysis.objects
                    ]
                )
                for name, triggers in self.supplemental_context_rules.items():
                    if name not in qwen_class_keys and any(trigger in qwen_context for trigger in triggers):
                        supplemental_classes.append(name)
                supplemental_classes = list(dict.fromkeys(supplemental_classes))

            grounding_detections = self.item_detector.generate_bounding_boxes(bgr_image, qwen_classes)
            supplemental_raw_detections = sv.Detections.empty()
            if supplemental_classes:
                supplemental_thresholds = {
                    name: self.supplemental_object_thresholds.get(
                        name,
                        float(self.supplemental_box_threshold)
                        if self.supplemental_box_threshold is not None
                        else float(self.item_detector.box_threshold),
                    )
                    for name in supplemental_classes
                }
                supplemental_raw_detections = self.item_detector.generate_bounding_boxes(
                    bgr_image,
                    supplemental_classes,
                    box_threshold=min(supplemental_thresholds.values()),
                    class_thresholds=supplemental_thresholds,
                )

        if self.forced_object_classes is not None:
            grounded_object_detections, scene_objects = self._build_forced_object_detections(
                grounding_detections,
                qwen_classes,
                img_width,
                img_height,
            )
        else:
            # Associate VLM objects with detections. Filter out objects without detections.
            grounded_object_detections, associations = associate_detections(
                vlm_objects=scene_analysis.objects,
                grounding_detections=grounding_detections,
                img_width=img_width,
                img_height=img_height,
            )
            scene_objects = list(scene_analysis.objects)
            if self.vlm_bbox_retry_threshold is not None:
                unmatched_vlm_ids = [
                    index for index in range(len(scene_objects)) if index not in associations
                ]
                retry_classes = list(dict.fromkeys(
                    scene_objects[index].name for index in unmatched_vlm_ids
                ))
                if retry_classes:
                    retry_detections = self.item_detector.generate_bounding_boxes(
                        bgr_image,
                        retry_classes,
                        box_threshold=float(self.vlm_bbox_retry_threshold),
                    )
                    retry_objects = [scene_objects[index] for index in unmatched_vlm_ids]
                    retry_grounded, retry_associations = associate_detections(
                        vlm_objects=retry_objects,
                        grounding_detections=retry_detections,
                        img_width=img_width,
                        img_height=img_height,
                    )
                    if len(retry_grounded) > 0:
                        local_ids = np.asarray(
                            retry_grounded.data["vlm_object_id"], dtype=int
                        )
                        retry_grounded.data["vlm_object_id"] = np.asarray(
                            [unmatched_vlm_ids[local_id] for local_id in local_ids], dtype=int
                        )
                        grounded_object_detections = sv.Detections.merge(
                            [grounded_object_detections, retry_grounded]
                        )
                        associations.update(
                            {
                                unmatched_vlm_ids[local_id]: detection_id
                                for local_id, detection_id in retry_associations.items()
                            }
                        )
            if self.use_vlm_bbox_fallback:
                fallback_detections = self._build_vlm_bbox_fallback_detections(
                    scene_objects,
                    matched_vlm_ids=set(associations),
                    image_width=img_width,
                    image_height=img_height,
                    max_area_ratio=self.vlm_bbox_fallback_max_area_ratio,
                )
                if len(fallback_detections) > 0:
                    grounded_object_detections = sv.Detections.merge(
                        [grounded_object_detections, fallback_detections]
                    )
            if supplemental_classes:
                supplemental_detections, supplemental_objects = self._build_supplemental_object_detections(
                    supplemental_raw_detections,
                    supplemental_classes,
                    vlm_object_id_offset=len(scene_objects),
                    image_width=img_width,
                    image_height=img_height,
                )
                if len(supplemental_detections) > 0:
                    grounded_object_detections = sv.Detections.merge(
                        [grounded_object_detections, supplemental_detections]
                    )
                    scene_objects.extend(supplemental_objects)

        # Object masks (SAM).
        with self.profilers["segmentation"]:
            object_mask_detections = self.item_detector.generate_masks(bgr_image, grounded_object_detections)

        # Functional part detection + masks. The forced-category ablation is
        # object-only so it does not reintroduce Qwen-derived part proposals.
        with self.profilers["parts_detection"]:
            if self.forced_object_classes is not None:
                part_detections = sv.Detections.empty()
                part_detections.data["vlm_object_id"] = np.asarray([], dtype=int)
                part_detections.data["obj_name"] = []
                part_mask_detections = part_detections
            else:
                part_detections = self.item_detector.detect_parts(
                    bgr_image,
                    scene_objects,
                    object_mask_detections,
                    bbox_enlarge_factor=self.part_bbox_enlarge_factor,
                    supplemental_part_classes=self.supplemental_part_classes,
                )
                part_mask_detections = self.item_detector.generate_masks(bgr_image, part_detections)

        grounded_detections = merge_object_part_detections(object_mask_detections, part_mask_detections)

        # Keep a raw multi-label sidecar before the object mapper subtracts
        # contained part masks.  This does not alter ``grounded_detections``
        # and therefore leaves the existing scene-graph path unchanged.
        if self.semantic_exporter is not None:
            self.semantic_exporter.add_frame(
                frame_index=step,
                color=rgb_image,
                depth=depth_image,
                intrinsics=camera_intrinsics,
                pose=camera_pose,
                object_detections=object_mask_detections,
                part_detections=part_mask_detections,
            )

        # Integrate into the 3D object map (also saves the per-step object pickle).
        with self.profilers["integration"]:
            self.nodes_constructor.integrate(
                step_idx=step,
                rgb_img=rgb_image,
                depth_img=depth_image,
                camera_intrinsics=camera_intrinsics,
                camera_pose=camera_pose,
                grounded_detections=grounded_detections,
                vlm_objects=scene_objects,
            )

        self._save_annotated_images(
            step,
            bgr_image=bgr_image,
            scene_objects=scene_objects,
            grounding_detections=grounding_detections,
            object_mask_detections=object_mask_detections,
            part_mask_detections=part_mask_detections,
        )
        self.nodes_constructor.log_objects(step_idx=step)
        self._export_pointcloud(self.nodes_constructor.objects, step)

        # Per-step timing (last_dt) and running averages across steps (average_dt).
        components = {name: prof.last_dt for name, prof in self.profilers.items()}
        average_components = {name: prof.average_dt for name, prof in self.profilers.items()}
        step_total_time = time.perf_counter() - step_start
        with open(os.path.join(self.output_dir, "time_stats_step", f"step_{step}.json"), "w") as f:
            json.dump(
                {
                    "step": step,
                    "components": components,
                    "average_components": average_components,
                    "total_time": step_total_time,
                },
                f,
                indent=2,
            )

        return components, step_total_time

    @staticmethod
    def _print_performance_table(
        console: Console, step: int, components: dict[str, float], step_total_time: float
    ) -> None:
        """Print a rich performance breakdown table for a step."""
        table = Table(title=f"Step {step} Performance Breakdown")
        table.add_column("Component", style="cyan", no_wrap=True)
        table.add_column("Time (s)", style="magenta")
        table.add_column("Percentage (%)", style="green")

        for name, time_taken in components.items():
            percentage = (time_taken / step_total_time * 100) if step_total_time > 0 else 0.0
            table.add_row(name, f"{time_taken:.3f}", f"{percentage:.1f}")

        table.add_row("", "", "", style="dim")  # separator
        table.add_row("Total Step Time", f"{step_total_time:.3f}", "100.0", style="bold")

        console.print(table)

    def _save_annotated_images(
        self,
        step: int,
        bgr_image: np.ndarray,
        scene_objects: list[SceneObject],
        grounding_detections: sv.Detections,
        object_mask_detections: sv.Detections,
        part_mask_detections: sv.Detections,
    ) -> None:
        """Write annotated detection/segmentation debug images for the step."""
        width = self.viz_image_width

        proposal_img = annotate_scene_proposals(bgr_image, scene_objects, target_width=width)
        grounding_img = annotate_bounding_boxes(bgr_image, grounding_detections, target_width=width)
        detection_img = cv2.hconcat([proposal_img, grounding_img])
        cv2.imwrite(os.path.join(self.output_dir, "detection", f"detections_step_{step}.png"), detection_img)

        filtered_bbox_img = annotate_bounding_boxes(bgr_image, object_mask_detections, target_width=width)
        filtered_img = annotate_masks(filtered_bbox_img, object_mask_detections, target_width=width)
        cv2.imwrite(os.path.join(self.output_dir, "filtered", f"filtered_detections_step_{step}.png"), filtered_img)

        part_bbox_img = annotate_bounding_boxes(bgr_image, part_mask_detections, target_width=width)
        part_img = annotate_masks(part_bbox_img, part_mask_detections, target_width=width)
        cv2.imwrite(os.path.join(self.output_dir, "parts_detection", f"parts_detections_step_{step}.png"), part_img)

    def _export_pointcloud(self, objects, step_label: int | str) -> str:
        """Combine per-object point clouds into one and write a single .ply for the given step."""
        combined = o3d.geometry.PointCloud()
        for obj in objects:
            combined += obj["pcd"]
        pointcloud_path = os.path.join(self.output_dir, "point_cloud", f"point_cloud_step_{step_label}.ply")
        o3d.io.write_point_cloud(pointcloud_path, combined)
        logger.info("Wrote point cloud for step %s to %s", step_label, pointcloud_path)
        return pointcloud_path
