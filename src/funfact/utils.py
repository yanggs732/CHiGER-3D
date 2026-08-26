import contextlib
import time

import cv2
import numpy as np
import supervision as sv


class Profile(contextlib.ContextDecorator):
    def __init__(self, t: float = 0.0):
        self.t = t
        self.counter = 0
        self.dt = 0.0

    def __enter__(self):
        """Start timing."""
        self.start = self.time()
        return self

    def __exit__(self, type, value, traceback):
        """Stop timing."""
        self.dt = self.time() - self.start
        self.t += self.dt
        self.counter += 1

    @property
    def average_dt(self):
        if self.counter == 0:
            return 0.0
        return self.t / self.counter

    @property
    def last_dt(self):
        return self.dt

    def __str__(self):
        return f"Last elapsed time is {self.last_dt} s"

    def time(self):
        return time.perf_counter()


def resize_detections(detections: sv.Detections, old_wh: tuple[int, int], new_wh: tuple[int, int]) -> sv.Detections:
    if old_wh == new_wh or len(detections) == 0:
        return detections

    old_w, old_h = old_wh
    new_w, new_h = new_wh
    scale_w, scale_h = new_w / old_w, new_h / old_h

    resized_detections = sv.Detections.merge([detections])  # Create a copy
    resized_detections.xyxy = resized_detections.xyxy.astype(np.float64)
    resized_detections.xyxy[:, [0, 2]] *= scale_w
    resized_detections.xyxy[:, [1, 3]] *= scale_h

    if resized_detections.mask is not None:
        resized_masks = []
        for mask in resized_detections.mask:
            mask = cv2.resize(mask.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            resized_masks.append(mask.astype(bool))
        resized_detections.mask = np.array(resized_masks)
    return resized_detections


def annotate_bounding_boxes(
    bgr_image: np.ndarray, detections: sv.Detections, target_width: int | None = None
) -> np.ndarray:
    """Annotate bounding boxes on the image"""
    original_height, original_width = bgr_image.shape[:2]
    target_width = original_width if target_width is None else target_width
    target_height = int(original_height * (target_width / original_width))

    annotated_image = bgr_image.copy()

    if original_width != target_width:
        # Resize image
        annotated_image = cv2.resize(annotated_image, (target_width, target_height))

        # Resize detections
        detections = resize_detections(
            detections,
            old_wh=(original_width, original_height),
            new_wh=(target_width, target_height),
        )

    bbox_annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
    label_annotator = sv.LabelAnnotator(
        color_lookup=sv.ColorLookup.INDEX, text_scale=0.4, text_padding=5, smart_position=True
    )
    annotated_image = bbox_annotator.annotate(scene=annotated_image, detections=detections)

    labels = [
        f"{label} {confidence:.2f}"
        for label, confidence in zip(detections.data["obj_name"], detections.confidence, strict=True)
    ]
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)
    return annotated_image


def annotate_scene_proposals(bgr_image: np.ndarray, scene_objects: list, target_width: int | None = None) -> np.ndarray:
    """Annotate the VLM scene analyzer's bounding-box proposals on the image."""
    original_height, original_width = bgr_image.shape[:2]

    if scene_objects:
        xyxy = np.array(
            [
                [
                    obj.bounding_box[0] * original_width,
                    obj.bounding_box[1] * original_height,
                    obj.bounding_box[2] * original_width,
                    obj.bounding_box[3] * original_height,
                ]
                for obj in scene_objects
            ],
            dtype=float,
        )
    else:
        xyxy = np.empty((0, 4), dtype=float)

    detections = sv.Detections(
        xyxy=xyxy,
        # dummy confidence values since we don't have actual confidence scores for scene proposals
        confidence=np.zeros(len(scene_objects), dtype=float),
        data={"obj_name": np.array([obj.name for obj in scene_objects])},
    )
    return annotate_bounding_boxes(bgr_image, detections, target_width=target_width)


def annotate_masks(bgr_image: np.ndarray, detections: sv.Detections, target_width: int | None = None) -> np.ndarray:
    """Annotate the mask on the image"""
    original_height, original_width = bgr_image.shape[:2]
    target_width = original_width if target_width is None else target_width
    target_height = int(original_height * (target_width / original_width))

    annotated_image = bgr_image.copy()

    # Handle image resizing if target_width is specified
    if original_width != target_width:
        # Resize image
        annotated_image = cv2.resize(annotated_image, (target_width, target_height))

    if detections.mask is not None and detections.mask.shape[2] != target_width:
        # Use helper function to resize detections
        detections = resize_detections(
            detections,
            old_wh=(detections.mask.shape[2], detections.mask.shape[1]),
            new_wh=(target_width, target_height),
        )

    mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
    annotated_image = mask_annotator.annotate(scene=annotated_image, detections=detections)
    return annotated_image


def merge_object_part_detections(object_detections: sv.Detections, part_detections: sv.Detections) -> sv.Detections:
    """Merge object and part detections into a single Detections object."""
    object_detections.data["is_object"] = np.ones(len(object_detections), dtype=bool)
    part_detections.data["is_object"] = np.zeros(len(part_detections), dtype=bool)

    merged_detections = sv.Detections.merge([object_detections, part_detections])
    return merged_detections
