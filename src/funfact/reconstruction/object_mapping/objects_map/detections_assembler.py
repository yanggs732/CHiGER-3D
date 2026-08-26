"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

import logging

import cv2
import numpy as np
import open3d as o3d
import supervision as sv
import torch
import torch.nn.functional as F

from .utils import DetectionList, get_bounding_box, process_pcd


def from_intrinsics_matrix(K):
    fx = to_scalar(K[0, 0])
    fy = to_scalar(K[1, 1])
    cx = to_scalar(K[0, 2])
    cy = to_scalar(K[1, 2])
    return fx, fy, cx, cy


def to_scalar(d):
    if isinstance(d, float):
        return d

    elif "numpy" in str(type(d)):
        assert d.size == 1
        return d.item()
    elif isinstance(d, torch.Tensor):
        assert d.numel() == 1
        return d.item()
    else:
        raise TypeError(f"Invalid type for conversion: {type(d)}")


class DetectionsAssembler:
    def __init__(
        self,
        mask_conf_threshold,
        mask_area_threshold,
        max_bbox_area_ratio,
        min_points_threshold,
        downsample_voxel_size,
        dbscan_remove_noise,
        dbscan_eps,
        dbscan_min_points,
        preserve_multilabel_masks=False,
        part_mask_area_threshold=None,
        part_min_points_threshold=None,
        part_dbscan_remove_noise=None,
        part_dbscan_eps=None,
        part_dbscan_min_points=None,
        **kwargs,
    ):
        self.mask_conf_threshold = mask_conf_threshold
        self.mask_area_threshold = mask_area_threshold
        self.max_bbox_area_ratio = max_bbox_area_ratio
        self.min_points_threshold = min_points_threshold
        self.downsample_voxel_size = downsample_voxel_size
        self.dbscan_remove_noise = dbscan_remove_noise
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_points = dbscan_min_points
        self.preserve_multilabel_masks = bool(preserve_multilabel_masks)
        self.part_mask_area_threshold = (
            int(part_mask_area_threshold) if part_mask_area_threshold is not None else int(mask_area_threshold)
        )
        self.part_min_points_threshold = (
            int(part_min_points_threshold) if part_min_points_threshold is not None else int(min_points_threshold)
        )
        self.part_dbscan_remove_noise = (
            bool(part_dbscan_remove_noise) if part_dbscan_remove_noise is not None else bool(dbscan_remove_noise)
        )
        self.part_dbscan_eps = float(part_dbscan_eps) if part_dbscan_eps is not None else dbscan_eps
        self.part_dbscan_min_points = (
            int(part_dbscan_min_points) if part_dbscan_min_points is not None else int(dbscan_min_points)
        )

        self.logger = logging.getLogger(__name__)

    def __call__(
        self,
        step_idx,
        color,
        depth,
        intrinsics,
        pose,
        grounded_detections: sv.Detections,
        descriptors,
        vlm_objects,
    ):
        detection_list = DetectionList()

        if len(grounded_detections) == 0:
            self.logger.warning("No grounded detections found.")
            return detection_list

        image_height, image_width = color.shape[:2]
        image_area = image_height * image_width

        # Object and part masks are semantically multi-label: a pixel may
        # belong to both a parent object and its interactive part.  The old
        # single-label subtraction removed the part footprint from the parent,
        # shrinking its 3D box and making both mapping categories unstable.
        # Retain the legacy subtraction as an explicit opt-in for experiments
        # that need a mutually exclusive point cloud.
        if not self.preserve_multilabel_masks:
            grounded_detections.mask = self.mask_subtract_contained(
                grounded_detections.xyxy, grounded_detections.mask
            )

        # iterate over detections
        discarded_group_ids = set()
        n_detection = len(grounded_detections.xyxy)
        for detection_idx in range(n_detection):
            mask = grounded_detections.mask[detection_idx]
            vlm_object_id: int = grounded_detections.data["vlm_object_id"][detection_idx].item()
            vlm_object = vlm_objects[vlm_object_id]
            detection_name = grounded_detections.data["obj_name"][detection_idx]
            is_object = bool(grounded_detections.data["is_object"][detection_idx])
            min_mask_area = self.mask_area_threshold if is_object else self.part_mask_area_threshold
            min_points = self.min_points_threshold if is_object else self.part_min_points_threshold
            dbscan_remove_noise = self.dbscan_remove_noise if is_object else self.part_dbscan_remove_noise
            dbscan_eps = self.dbscan_eps if is_object else self.part_dbscan_eps
            dbscan_min_points = self.dbscan_min_points if is_object else self.part_dbscan_min_points

            # skip part if its parent object is already discarded
            if not is_object and vlm_object_id in discarded_group_ids:
                self.logger.debug(
                    f"[red]Skipping[/red]: part '{detection_name}' of '{vlm_object.name}' "
                    f"because its parent object is already discarded",
                    extra={"markup": True},
                )
                continue

            # skip small masks
            if mask.sum() < max(min_mask_area, 1):
                self.logger.debug(
                    f"[red]Skipping[/red]: mask is too small. "
                    f"idx = {detection_idx} vlm_id = {vlm_object_id} ({detection_name})",
                    extra={"markup": True},
                )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue

            # skip large masks
            x1, y1, x2, y2 = grounded_detections.xyxy[detection_idx]
            bbox_area = (x2 - x1) * (y2 - y1)
            if bbox_area > self.max_bbox_area_ratio * image_area:
                self.logger.debug(
                    f"[red]Skipping[/red] object with area {bbox_area} > {self.max_bbox_area_ratio} * {image_area}. "
                    f"idx = {detection_idx} vlm_id = {vlm_object_id} ({detection_name})",
                    extra={"markup": True},
                )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue

            # create object pcd
            camera_object_pcd = self.create_object_pcd(color, mask, depth, intrinsics)
            if len(camera_object_pcd.points) < max(min_points, 1):
                self.logger.debug(
                    f"[red]Skipping[/red]: num points {len(camera_object_pcd.points)} "
                    f"< min points {max(min_points, 1)} "
                    f"for idx = {detection_idx} vlm_id = {vlm_object_id} name = {detection_name}",
                    extra={"markup": True},
                )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue
            elif len(camera_object_pcd.points) < max(2 * min_points, 5):
                self.logger.warning(
                    f"[yellow]Warning[/yellow]: few points number for {detection_idx} - less than 2 * MIN_POINTS_THRESHOLD. "
                    f"idx = {detection_idx} vlm_id = {vlm_object_id} ({detection_name})",
                    extra={"markup": True},
                )
            global_object_pcd = camera_object_pcd.transform(pose)

            # filter noise
            processed_pcd = process_pcd(
                global_object_pcd,
                self.downsample_voxel_size,
                dbscan_remove_noise,
                dbscan_eps,
                dbscan_min_points,
                run_dbscan=True,
            )
            if isinstance(processed_pcd, tuple):
                # Kept for compatibility with custom process_pcd backends.
                global_object_pcd, perc_preserve = processed_pcd
            elif isinstance(processed_pcd, o3d.geometry.PointCloud):
                # ``process_pcd`` returns only a point cloud when DBSCAN is
                # disabled, which is useful for thin parts whose valid pixels
                # are too sparse for a large-cluster test.
                global_object_pcd = processed_pcd
                perc_preserve = 1.0
            else:
                perc_preserve = 0.0
            if not perc_preserve:
                self.logger.debug(
                    f"[red]Skipping[/red]: dbscan find only noise. "
                    f"idx = {detection_idx} vlm_id = {vlm_object_id} ({detection_name})",
                    extra={"markup": True},
                )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue
            elif dbscan_remove_noise and perc_preserve <= 0.5:
                self.logger.debug(
                    f"[red]Skipping[/red]: dbscan most common cluster is not a dominant with {perc_preserve}% "
                    f"idx = {detection_idx} vlm_id = {vlm_object_id} ({detection_name})",
                    extra={"markup": True},
                )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue

            # filter small volumes
            pcd_bbox = get_bounding_box(global_object_pcd)
            pcd_bbox.color = [0, 1, 0]
            if pcd_bbox.volume() < 1e-6:
                self.logger.debug(
                    "[red]Skipping[/red]: bbox volume after downsample is very low",
                    extra={"markup": True},
                )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue

            # calculate object descriptor
            local_mask = grounded_detections.mask[detection_idx]
            local_mask = torch.tensor(local_mask)
            local_mask = (
                F.interpolate(
                    local_mask.unsqueeze(0).unsqueeze(0).float(),
                    size=(descriptors.shape[0], descriptors.shape[1]),
                    mode="nearest",
                )
                .squeeze(0)
                .squeeze(0)
                .bool()
            )
            loc_descriptor = descriptors[local_mask].mean(dim=0, keepdim=True)
            if torch.any(torch.isnan(loc_descriptor)):
                self.logger.debug(
                    f"[red]Skipping[/red]: descriptor contains NaN values idx = {detection_idx} ({detection_name}) vlm_name = {vlm_object.name}",
                    extra={"markup": True},
                )
                if not torch.any(local_mask):
                    self.logger.debug(
                        f"Downsampled mask does not contain any True values idx = {detection_idx} ({detection_name}) vlm_name = {vlm_object.name}"
                    )
                if is_object:
                    discarded_group_ids.add(vlm_object_id)
                continue

            # form object dict
            detected_object = {
                "pcd": global_object_pcd,  # pointcloud
                "bbox": pcd_bbox,  # bbox
                "descriptor": loc_descriptor,  # descriptor  # [1, d]
                "description": vlm_object.description if is_object else "",  # object description
                "is_object": is_object,  # is object or part
                "name": grounded_detections.data["obj_name"][detection_idx],  # object name
                "all_names": [grounded_detections.data["obj_name"][detection_idx]],  # all observed names
                "all_descriptions": [vlm_object.description if is_object else ""],  # all observed descriptions
                "group_id_minor": vlm_object_id,  # object and its parts have the same group id in the current step
                "group_id_major": step_idx,  # Combine *_major and *_minor will form a unique group id in the global map
                "num_detections": 1,  # number of detections (for filtering)
                "id": {step_idx},  # detection frame idx (for projection)
            }
            detection_list.append(detected_object)

        return detection_list

    def mask_subtract_contained(self, xyxy, mask, th1=0.8, th2=0.7):
        """
        Compute the containing relationship between all pair of bounding boxes.
        For each mask, subtract the mask of bounding boxes that are contained by it.

        Args:
            xyxy: (N, 4), in (x1, y1, x2, y2) format
            mask: (N, H, W), binary mask
            th1: float, threshold for computing intersection over box1
            th2: float, threshold for computing intersection over box2

        Returns:
            mask_sub: (N, H, W), binary mask
        """

        # Get areas of each xyxy
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])  # (N,)

        # Compute intersection boxes
        lt = np.maximum(xyxy[:, None, :2], xyxy[None, :, :2])  # left-top points (N, N, 2)
        rb = np.minimum(xyxy[:, None, 2:], xyxy[None, :, 2:])  # right-bottom points (N, N, 2)
        inter = (rb - lt).clip(min=0)  # intersection sizes (dx, dy), if no overlap, clamp to zero (N, N, 2)

        # Compute areas of intersection boxes
        inter_areas = inter[:, :, 0] * inter[:, :, 1]  # (N, N)
        inter_over_box1 = inter_areas / areas[:, None]  # (N, N)

        # inter_over_box2 = inter_areas / areas[None, :] # (N, N)
        inter_over_box2 = inter_over_box1.T  # (N, N)

        # if the intersection area is smaller than th2 of the area of box1,
        # and the intersection area is larger than th1 of the area of box2,
        # then box2 is considered contained by box1
        contained = (inter_over_box1 < th2) & (inter_over_box2 > th1)  # (N, N)
        contained_idx = contained.nonzero()  # (num_contained, 2)
        mask_sub = mask.copy()  # (N, H, W)

        kernel = np.ones((5, 5), np.uint8)
        for i in range(len(contained_idx[0])):
            mask_sub[contained_idx[0][i]] = mask_sub[contained_idx[0][i]] & (~mask_sub[contained_idx[1][i]])
            ### remove edge noise after substraction
            mask_ = cv2.numpy.asmatrix(mask_sub[contained_idx[0][i]].astype(np.uint8))
            mask_ = cv2.erode(mask_, kernel, iterations=2)
            mask_ = cv2.dilate(mask_, kernel, iterations=2)
            mask_sub[contained_idx[0][i]] = np.asarray(mask_, bool)
        return mask_sub

    def create_object_pcd(self, color, mask, depth_array, cam_K):
        # Also remove points with invalid depth values
        mask = np.logical_and(mask, depth_array > 0)

        if mask.sum() == 0:
            pcd = o3d.geometry.PointCloud()
            return pcd

        fx, fy, cx, cy = from_intrinsics_matrix(cam_K)
        height, width = depth_array.shape
        x = np.array(np.arange(0, width, 1.0))
        y = np.array(np.arange(0, height, 1.0))
        u, v = np.meshgrid(x, y)

        # Apply the mask, and unprojection is done only on the valid points
        masked_depth = depth_array[mask]  # (N, )
        u = u[mask]  # (N, )
        v = v[mask]  # (N, )

        # Convert to 3D coordinates
        x = (u - cx) * masked_depth / fx
        y = (v - cy) * masked_depth / fy
        z = masked_depth

        # Stack x, y, z coordinates into a 3D point cloud
        points = np.stack((x, y, z), axis=-1)
        points = points.reshape(-1, 3)

        # Perturb the points a bit to avoid colinearity
        points += np.random.normal(0, 4e-3, points.shape)

        if points.shape[0] == 0:
            raise RuntimeError("zero points pcd")

        # Create an Open3D PointCloud object
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        # colors = color[mask] / 255.0
        obj_color = np.random.rand(3)
        colors = np.full(points.shape, obj_color)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        return pcd
