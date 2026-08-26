from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import supervision as sv
import torch
from groundingdino.config import GroundingDINO_SwinT_OGC
from groundingdino.util.inference import Model
from thefuzz import fuzz
from ultralytics import SAM

if TYPE_CHECKING:
    from funfact.reconstruction.scene_analysis import SceneObject

logger = logging.getLogger(__name__)


def select_functional_part_queries(
    vlm_object: Any,
    supplemental_part_classes: list[str] | Mapping[str, list[str]] | None,
) -> list[str]:
    """Build a conservative, parent-conditioned functional-part query list.

    VLM inventories occasionally recognise an interactive parent (for example,
    a microwave or toaster) while leaving ``functional_parts`` empty.  Requiring
    a VLM part proposal before consulting the configured parent vocabulary then
    prevents the detector from ever looking for the missing control.  A mapping
    is safe to use without that prerequisite because its entries are activated
    only by an exact predicted parent/part name.  An unconditioned list retains
    the previous conservative behaviour and is used only when the VLM already
    proposed at least one functional part.

    The function depends exclusively on predicted VLM semantics and configured
    public vocabulary; it does not inspect ground truth, geometry or relations.
    """

    def normalise(value: Any) -> str:
        return " ".join(
            str(value).lower().replace("_", " ").replace("-", " ").split()
        )

    part_classes = list(
        dict.fromkeys(
            normalise(name)
            for name in getattr(vlm_object, "functional_parts", [])
            if normalise(name)
        )
    )
    if not supplemental_part_classes:
        return part_classes

    if isinstance(supplemental_part_classes, Mapping):
        parent_name = normalise(getattr(vlm_object, "name", ""))
        functional_names = set(part_classes)
        supplemental_names: list[str] = []
        for trigger, candidates in supplemental_part_classes.items():
            trigger_name = normalise(trigger)
            if not trigger_name:
                continue
            if trigger_name != parent_name and trigger_name not in functional_names:
                continue
            values = [candidates] if isinstance(candidates, str) else candidates
            supplemental_names.extend(
                normalise(name) for name in values if normalise(name)
            )
        return list(dict.fromkeys(part_classes + supplemental_names))

    if not part_classes:
        return part_classes
    return list(
        dict.fromkeys(
            part_classes
            + [
                normalise(name)
                for name in supplemental_part_classes
                if normalise(name)
            ]
        )
    )


class ItemDetector:
    def __init__(self, item_detector_config: Mapping[str, Any]):
        if not item_detector_config:
            raise ValueError("Invalid config: missing item_detector configuration")

        self.config = item_detector_config

        device = self.config["device"]
        self.device = torch.device(device)

        logger.info("Loading Ultralytics SAM2.1 model...")
        self.sam_model = SAM("sam2.1_b.pt")
        self.sam_model.to(self.device)

        logger.info("Loading GroundingDINO model...")
        grounding_config = GroundingDINO_SwinT_OGC.__file__
        grounding_checkpoint = self.config.get("grounding_dino_checkpoint")
        self.grounding_dino = Model(
            model_config_path=grounding_config,
            model_checkpoint_path=grounding_checkpoint,
            device=device,
        )

        # self.box_threshold = self.config.get("box_threshold", 0.365)
        # self.text_threshold = self.config.get("text_threshold", 0.25)
        self.box_threshold = self.config["box_threshold"]
        self.text_threshold = self.config["text_threshold"]
        # Functional parts are usually much smaller than their parent object.
        # Keep their detector thresholds and geometric filters independent from
        # the ordinary-object path so a small knob/handle is not discarded by
        # thresholds tuned for furniture.
        self.part_box_threshold = float(self.config.get("part_box_threshold", self.box_threshold))
        self.part_text_threshold = float(self.config.get("part_text_threshold", self.text_threshold))
        self.part_min_area_pixels = int(self.config.get("part_min_area_pixels", 4))
        self.part_max_bbox_overlap_ratio = float(self.config.get("part_max_bbox_overlap_ratio", 0.7))
        self.part_min_mask_overlap_ratio = float(self.config.get("part_min_mask_overlap_ratio", 0.3))

    def generate_bounding_boxes(
        self,
        bgr_image: np.ndarray,
        classes: list[str],
        box_threshold: float | None = None,
        class_thresholds: Mapping[str, float] | None = None,
        text_threshold: float | None = None,
        apply_nmm: bool = True,
        nmm_threshold: float = 0.5,
        nmm_class_agnostic: bool = False,
    ) -> sv.Detections:
        # Use GroundingDINO to get box predictions
        def empty_detections():
            """Create an empty Detections object with the required structure."""
            empty_detections = sv.Detections.empty()
            empty_detections.data["obj_name"] = []
            return empty_detections

        if len(classes) == 0:
            logger.warning("No classes provided for bounding box generation.")
            return empty_detections()
        if bgr_image.size == 0 or min(bgr_image.shape[:2]) < 4:
            logger.debug("Skipping GroundingDINO query on an empty/tiny crop: shape=%s", bgr_image.shape)
            return empty_detections()

        caption = ". ".join(classes)
        requested_threshold = box_threshold if box_threshold is not None else self.box_threshold
        if class_thresholds:
            requested_threshold = min(
                float(requested_threshold),
                *(float(value) for value in class_thresholds.values()),
            )
        try:
            detections, phrases = self.grounding_dino.predict_with_caption(
                image=bgr_image,
                caption=caption,
                box_threshold=requested_threshold,
                text_threshold=self.text_threshold if text_threshold is None else float(text_threshold),
            )
        except RuntimeError as exc:
            # GroundingDINO can raise ``selected index k out of range`` for a
            # very small crop whose feature map has fewer proposals than its
            # internal top-k. One malformed part query must not discard the
            # complete frame or sequence, so treat it as an empty detection.
            logger.warning("GroundingDINO query failed for %s; returning no detections: %s", classes, exc)
            return empty_detections()

        # For grouping detections and nmm post-processing
        class_ids = []
        canonical_names = []
        for phrase in phrases:
            # Use fuzzy matching to find the best class match
            best_match = max(classes, key=lambda c: fuzz.ratio(phrase.lower(), c.lower()))
            class_ids.append(classes.index(best_match))
            canonical_names.append(best_match)
        detections.class_id = np.array(class_ids, dtype=int)
        # GroundingDINO may return tokenized strings such as ``coffee _ table``.
        # Keep the requested class spelling so downstream association and CLIP
        # queries receive a stable open-vocabulary label.
        detections.data["obj_name"] = canonical_names

        if class_thresholds:
            keep = np.asarray(
                [
                    float(confidence) >= float(class_thresholds.get(name, requested_threshold))
                    for name, confidence in zip(canonical_names, detections.confidence, strict=True)
                ],
                dtype=bool,
            )
            detections = detections[keep]

        if apply_nmm:
            detections = detections.with_nmm(
                threshold=nmm_threshold,
                class_agnostic=nmm_class_agnostic,
            )  # Apply non-maximum merging

        return detections

    def generate_masks(self, bgr_image: np.ndarray, bbox_detections: sv.Detections) -> sv.Detections:
        if len(bbox_detections) == 0:
            return bbox_detections

        # Convert BGR to RGB for Ultralytics
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        bboxes = bbox_detections.xyxy.tolist()

        result = self.sam_model.predict(rgb_image, stream=False, bboxes=bboxes, verbose=False, save=False)[0]

        detections = sv.Detections.merge([bbox_detections])  # Create a copy
        if result.masks is not None:
            detections.mask = result.masks.data.cpu().numpy()

        return detections

    def _filter_part_detections(
        self, part_detections: sv.Detections, object_bbox: np.ndarray, object_mask: np.ndarray, object_name: str
    ) -> list[int]:
        """Filter part detections based on containment within object bbox and mask overlap.

        Args:
            part_detections: Part detections to filter
            object_bbox: [x1, y1, x2, y2] of the object
            object_mask: Binary mask of the object
            object_name: Name of the object for debug output

        Returns:
            List of valid part detection indices
        """
        valid_indices = []
        ox1, oy1, ox2, oy2 = map(int, object_bbox)
        object_area = (ox2 - ox1) * (oy2 - oy1)
        image_height, image_width = object_mask.shape[:2]

        for j, part_bbox in enumerate(part_detections.xyxy):
            part_name = part_detections.data["obj_name"][j]
            raw_px1, raw_py1, raw_px2, raw_py2 = map(int, part_bbox)
            px1 = max(0, min(image_width, raw_px1))
            py1 = max(0, min(image_height, raw_py1))
            px2 = max(0, min(image_width, raw_px2))
            py2 = max(0, min(image_height, raw_py2))

            # Calculate areas
            part_area = (px2 - px1) * (py2 - py1)

            if part_area < self.part_min_area_pixels or object_area < 16:
                logger.debug(
                    f"Invalid part or object area for part '{part_name}' in object '{object_name}': part_area={part_area}, object_area={object_area}"
                )
                continue

            # Calculate intersection area with object bbox
            intersection_x1 = max(px1, ox1)
            intersection_y1 = max(py1, oy1)
            intersection_x2 = min(px2, ox2)
            intersection_y2 = min(py2, oy2)
            intersection_area = max(0, intersection_x2 - intersection_x1) * max(0, intersection_y2 - intersection_y1)

            # If the part occupies a large portion of the object, probably not a valid part
            ratio = intersection_area / object_area
            if ratio >= self.part_max_bbox_overlap_ratio:
                logger.debug(f"Part '{part_name}' occupies too much of object '{object_name}': ratio={ratio:.2f}")
                continue

            # Extract the part region from the mask
            part_mask_region = object_mask[py1:py2, px1:px2]
            # Calculate overlap ratio: how much of the part region is covered by the object mask
            mask_overlap_area = np.sum(part_mask_region > 0)
            part_region_area = part_mask_region.size
            overlap_ratio = mask_overlap_area / part_region_area
            if overlap_ratio <= self.part_min_mask_overlap_ratio:
                logger.debug(
                    f"Part '{part_name}' has insufficient mask overlap with object '{object_name}': {overlap_ratio:.2f}"
                )
                continue

            valid_indices.append(j)

        return valid_indices

    def detect_parts(
        self,
        bgr_image: np.ndarray,
        vlm_objects: list[SceneObject],
        grounded_detections: sv.Detections,
        bbox_enlarge_factor: float = 0.3,
        supplemental_part_classes: list[str] | Mapping[str, list[str]] | None = None,
    ) -> sv.Detections:
        """Detect functional parts within detected objects.

        Args:
            bgr_image: Original BGR image
            vlm_objects: List of VLM detected objects
            grounded_detections: Object detections with vlm_object_id in data
            bbox_enlarge_factor: Factor to enlarge bounding boxes for part detection

        Returns:
            Aggregated detections of all functional parts with vlm_object_id
        """

        def empty_detections():
            """Create an empty Detections object with the required structure."""
            empty_detections = sv.Detections.empty()
            empty_detections.data["vlm_object_id"] = np.array([], dtype=int)
            empty_detections.data["obj_name"] = []
            return empty_detections

        if len(grounded_detections) == 0:
            logger.warning("No grounded detections provided for part detection.")
            return empty_detections()

        img_height, img_width = bgr_image.shape[:2]
        aggregated_part_detections = []

        for i, bbox in enumerate(grounded_detections.xyxy):
            # Get corresponding VLM object
            vlm_obj_id = grounded_detections.data["vlm_object_id"][i]
            vlm_obj = vlm_objects[vlm_obj_id]

            # Detect parts in cropped image - parts are detected one by one to avoid mutual interference
            part_classes = select_functional_part_queries(
                vlm_obj, supplemental_part_classes
            )

            # Skip if no functional parts
            if not part_classes:
                continue

            # Enlarge bounding box
            x1, y1, x2, y2 = bbox
            width, height = x2 - x1, y2 - y1

            x1_enlarged = max(0, int(x1 - width * bbox_enlarge_factor / 2.0))
            y1_enlarged = max(0, int(y1 - height * bbox_enlarge_factor / 2.0))
            x2_enlarged = min(img_width, int(x2 + width * bbox_enlarge_factor / 2.0))
            y2_enlarged = min(img_height, int(y2 + height * bbox_enlarge_factor / 2.0))

            # Crop the image
            cropped_img = bgr_image[y1_enlarged:y2_enlarged, x1_enlarged:x2_enlarged]

            if cropped_img.size == 0:
                continue

            part_detections = []
            for part_name in part_classes:
                # GroundingDINO handles natural-language phrases better than
                # hyphenated detector tokens.  Keep the normalized phrase as
                # the exported label so CLIP receives a readable name.
                part_name = " ".join(str(part_name).lower().replace("_", " ").replace("-", " ").split())
                part_detection = self.generate_bounding_boxes(
                    cropped_img,
                    [part_name],
                    box_threshold=self.part_box_threshold,
                    text_threshold=self.part_text_threshold,
                    apply_nmm=True,
                    nmm_threshold=0.8,
                    nmm_class_agnostic=True,
                )
                part_detection.data["obj_name"] = [part_name] * len(part_detection)
                part_detections.append(part_detection)

            # Merge all part detections
            part_detections = sv.Detections.merge(part_detections)

            if len(part_detections) == 0:
                logger.warning(f"No functional parts detected for object {vlm_obj.name} (ID: {vlm_obj_id})")
                continue

            # Convert part coordinates back to original image space
            part_detections.xyxy += np.array([x1_enlarged, y1_enlarged, x1_enlarged, y1_enlarged])
            part_detections.data["vlm_object_id"] = np.full(len(part_detections), vlm_obj_id, dtype=int)

            # ######## For visualization, adjust coordinates to cropped image space ######## noqa: E266
            # part_detections_vis = sv.Detections.merge([part_detections])  # Create a copy for visualization
            # part_detections_vis.xyxy -= np.array([x1_enlarged, y1_enlarged, x1_enlarged, y1_enlarged])
            # annotated_part_image = self.annotate_bounding_boxes(cropped_img, part_detections_vis)
            # cv2.imshow("Annotated Part Image", annotated_part_image)

            # # Convert boolean mask to BGR image for visualization
            # mask_bgr = np.zeros((cropped_img.shape[0], cropped_img.shape[1], 3), dtype=np.uint8)
            # object_mask_cropped = grounded_detections.mask[i][y1_enlarged:y2_enlarged, x1_enlarged:x2_enlarged]
            # mask_bgr[object_mask_cropped] = [255, 255, 255]  # White for mask area
            # annotated_part_mask = self.annotate_masks(mask_bgr, part_detections_vis)
            # cv2.imshow("Annotated Part Mask", annotated_part_mask)
            # cv2.waitKey(0)
            # ###############################################################################

            valid_part_indices = self._filter_part_detections(
                part_detections,
                bbox,
                grounded_detections.mask[i],
                grounded_detections.data["obj_name"][i],
            )

            if len(valid_part_indices) == 0:
                continue

            valid_detections = part_detections[valid_part_indices]

            # ######## For visualization, adjust coordinates to cropped image space ######## noqa: E266
            # part_detections_valid_vis = part_detections_vis[valid_part_indices]
            # annotated_part_image = self.annotate_bounding_boxes(cropped_img, part_detections_valid_vis)
            # cv2.imshow("Annotated Part Image filtered", annotated_part_image)
            # cv2.waitKey(0)
            # ###############################################################################

            aggregated_part_detections.append(valid_detections)

        aggregated_part_detections = sv.Detections.merge(aggregated_part_detections)

        # If no valid part detections were found, i.e. aggregated_part_detections is empty,
        # sv.Detections.merge won't create keys in sv.Detections.data with empty arrays, which can lead to invalid key issues later.
        # Therefore, we need to ensure that the structure is maintained.
        if len(aggregated_part_detections) == 0:
            logger.warning("No valid part detections found after filtering.")
            return empty_detections()

        return aggregated_part_detections
