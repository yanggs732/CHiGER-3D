"""
Adapted from BeyondBareQueries (BBQ): https://github.com/linukc/BeyondBareQueries
Portions of the code are copied or modified from that project.

Reference: Linok et al., "Beyond Bare Queries: Open-Vocabulary Object Grounding
with 3D Scene Graph", ICRA 2025 (arXiv:2406.07113).
"""

import logging
from collections import Counter

import faiss
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

try:
    from cuml import DBSCAN as cumlDBSCAN
except Exception:  # pragma: no cover - depends on the local RAPIDS install
    cumlDBSCAN = None
from scipy.spatial import ConvexHull

from .structures import MapObjectList
from .name_compatibility import object_names_compatible

logger = logging.getLogger(__name__)
_DBSCAN_FALLBACK_WARNED = False


def to_tensor(numpy_array, device=None):
    if isinstance(numpy_array, torch.Tensor):
        return numpy_array
    if device is None:
        return torch.from_numpy(numpy_array)
    else:
        return torch.from_numpy(numpy_array).to(device)


def get_bounding_box(pcd, axis_aligned=False):
    """
    Compute a z-rotation-only (yaw-only) minimum-area bounding box using
    scipy.spatial.ConvexHull for the XY convex hull, then rotating calipers.
    """
    if axis_aligned:
        return pcd.get_axis_aligned_bounding_box()

    try:
        pts = np.asarray(pcd.points)
        if pts.shape[0] == 0:
            return o3d.geometry.AxisAlignedBoundingBox()
        if pts.shape[0] < 3:
            return pcd.get_axis_aligned_bounding_box()

        z_min = float(pts[:, 2].min())
        z_max = float(pts[:, 2].max())
        z_extent = max(1e-9, z_max - z_min)

        xy = pts[:, :2]
        xy_unique = np.unique(xy, axis=0)
        if xy_unique.shape[0] < 3:
            return pcd.get_axis_aligned_bounding_box()

        # Build convex hull
        hull = ConvexHull(xy_unique)
        hull_pts = xy_unique[hull.vertices]  # CCW order

        best = {
            "area": np.inf,
            "width": None,
            "height": None,
            "u_min": None,
            "u_max": None,
            "v_min": None,
            "v_max": None,
            "axis_u": None,
            "axis_v": None,
        }

        for p0, p1 in zip(hull_pts, np.roll(hull_pts, -1, axis=0)):
            edge = p1 - p0
            norm = np.linalg.norm(edge)
            if norm < 1e-6:
                continue
            axis_u = edge / norm
            axis_v = np.array([-axis_u[1], axis_u[0]])
            u = hull_pts @ axis_u
            v = hull_pts @ axis_v
            u_min, u_max = u.min(), u.max()
            v_min, v_max = v.min(), v.max()
            width = u_max - u_min
            height = v_max - v_min
            area = width * height
            if area + 1e-12 < best["area"]:
                best.update(
                    dict(
                        area=area,
                        width=width,
                        height=height,
                        u_min=u_min,
                        u_max=u_max,
                        v_min=v_min,
                        v_max=v_max,
                        axis_u=axis_u,
                        axis_v=axis_v,
                    )
                )

        if not np.isfinite(best["area"]):
            logger.warning("Bounding box area is not finite, returning axis-aligned bounding box.")
            return pcd.get_axis_aligned_bounding_box()

        axis_u = best["axis_u"]
        axis_v = best["axis_v"]
        width = best["width"]
        height = best["height"]
        u_center = 0.5 * (best["u_min"] + best["u_max"])
        v_center = 0.5 * (best["v_min"] + best["v_max"])
        center_xy = axis_u * u_center + axis_v * v_center
        center = np.array([center_xy[0], center_xy[1], 0.5 * (z_min + z_max)], dtype=np.float64)

        R = np.array(
            [
                [axis_u[0], axis_v[0], 0.0],
                [axis_u[1], axis_v[1], 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        extent = np.array([max(width, 1e-12), max(height, 1e-12), z_extent], dtype=np.float64)
        return o3d.geometry.OrientedBoundingBox(center, R, extent)
    except Exception as e:
        logger.debug(f"get_bounding_box failed with {e}, using axis aligned fallback.")
        return pcd.get_axis_aligned_bounding_box()


def process_pcd(
    pcd, downsample_voxel_size, dbscan_remove_noise=None, dbscan_eps=None, dbscan_min_points=None, run_dbscan=True
):
    pcd = pcd.voxel_down_sample(voxel_size=downsample_voxel_size)

    if dbscan_remove_noise and run_dbscan:
        pcd, perc_preserve = pcd_denoise_dbscan(pcd, eps=dbscan_eps, min_points=dbscan_min_points)
        return pcd, perc_preserve

    return pcd


def pcd_denoise_dbscan(pcd, eps=0.02, min_points=10):
    """Keep the largest DBSCAN component with a safe CPU fallback.

    The original implementation assumed that cuML could JIT-compile CuPy
    kernels at runtime.  On machines with a PyTorch CUDA runtime but without
    the CUDA toolkit headers, that assumption raises from inside cuML and
    aborts the whole reconstruction.  Try cuML first, then scikit-learn, and
    finally preserve the input cloud if neither backend is usable.
    """
    global _DBSCAN_FALLBACK_WARNED

    obj_points = np.asarray(pcd.points)
    obj_colors = np.asarray(pcd.colors)

    if len(obj_points) == 0:
        return pcd, 0.0
    if len(obj_points) < max(int(min_points), 2):
        return pcd, 1.0

    pcd_clusters = None
    if cumlDBSCAN is not None:
        try:
            cuml_dbscan = cumlDBSCAN(eps=eps, min_samples=min_points)
            trained_DBSCAN = cuml_dbscan.fit(obj_points)
            pcd_clusters = np.asarray(trained_DBSCAN.labels_)
        except Exception as exc:  # pragma: no cover - hardware/runtime dependent
            if not _DBSCAN_FALLBACK_WARNED:
                logger.warning(
                    "cuML DBSCAN failed (%s); falling back to CPU DBSCAN for this run.",
                    exc,
                )
                _DBSCAN_FALLBACK_WARNED = True

    if pcd_clusters is None:
        try:
            from sklearn.cluster import DBSCAN as sklearnDBSCAN

            pcd_clusters = sklearnDBSCAN(
                eps=float(eps), min_samples=int(min_points), n_jobs=-1
            ).fit_predict(obj_points)
        except Exception as exc:  # pragma: no cover - optional dependency
            if not _DBSCAN_FALLBACK_WARNED:
                logger.warning(
                    "CPU DBSCAN is unavailable (%s); preserving the original point cloud.",
                    exc,
                )
                _DBSCAN_FALLBACK_WARNED = True
            return pcd, 1.0

    # Count all labels in the cluster
    counter = Counter(pcd_clusters)

    # Remove the noise label
    if counter and (-1 in counter):
        del counter[-1]

    perc_to_preserve = None
    if counter:
        # Find the label of the largest cluster
        most_common_label, _ = counter.most_common(1)[0]

        # Create mask for points in the largest cluster
        largest_mask = pcd_clusters == most_common_label

        # Apply mask
        largest_cluster_points = obj_points[largest_mask]
        largest_cluster_colors = obj_colors[largest_mask]

        # If the largest cluster is too small, return the original point cloud
        if len(largest_cluster_points) < 5:
            logger.debug("point cloud is too small")
            return pcd

        # Create a new PointCloud object
        largest_cluster_pcd = o3d.geometry.PointCloud()
        largest_cluster_pcd.points = o3d.utility.Vector3dVector(largest_cluster_points)
        largest_cluster_pcd.colors = o3d.utility.Vector3dVector(largest_cluster_colors)

        pcd = largest_cluster_pcd

        perc_to_preserve = len(largest_cluster_points) / len(obj_points)

    return pcd, perc_to_preserve


def compute_overlap_matrix(objects, downsample_voxel_size):
    """
    compute pairwise overlapping between objects in terms of point nearest neighbor.
    Suppose we have a list of n point cloud, each of which is a o3d.geometry.PointCloud object.
    Now we want to construct a matrix of size n x n, where the (i, j) entry is the ratio of points in point cloud i
    that are within a distance threshold of any point in point cloud j.
    """
    n = len(objects)
    overlap_matrix = np.zeros((n, n))

    # Convert the point clouds into numpy arrays and then into FAISS indices for efficient search
    point_arrays = [np.asarray(obj["pcd"].points, dtype=np.float32) for obj in objects]
    indices = [faiss.IndexFlatL2(arr.shape[1]) for arr in point_arrays]

    # Add the points from the numpy arrays to the corresponding FAISS indices
    for index, arr in zip(indices, point_arrays):
        index.add(arr)

    # Compute the pairwise overlaps
    for i in range(n):
        for j in range(n):
            if i != j:  # Skip diagonal elements
                box_i = objects[i]["bbox"]
                box_j = objects[j]["bbox"]

                # Skip if the boxes do not overlap at all (saves computation)
                iou = compute_3d_iou(box_i, box_j)
                if iou <= 1e-6:
                    continue

                D, I = indices[j].search(point_arrays[i], 1)

                overlap = (D < downsample_voxel_size**2).sum()  # D is the squared distance

                # Calculate the ratio of points within the threshold
                overlap_matrix[i, j] = overlap / len(point_arrays[i])

    return overlap_matrix


def compute_3d_iou(bbox1, bbox2, padding=0, use_iou=True):
    # Get the coordinates of the first bounding box
    bbox1_min = np.asarray(bbox1.get_min_bound()) - padding
    bbox1_max = np.asarray(bbox1.get_max_bound()) + padding

    # Get the coordinates of the second bounding box
    bbox2_min = np.asarray(bbox2.get_min_bound()) - padding
    bbox2_max = np.asarray(bbox2.get_max_bound()) + padding

    # Compute the overlap between the two bounding boxes
    overlap_min = np.maximum(bbox1_min, bbox2_min)
    overlap_max = np.minimum(bbox1_max, bbox2_max)
    overlap_size = np.maximum(overlap_max - overlap_min, 0.0)

    overlap_volume = np.prod(overlap_size)
    bbox1_volume = np.prod(bbox1_max - bbox1_min)
    bbox2_volume = np.prod(bbox2_max - bbox2_min)

    obj_1_overlap = overlap_volume / bbox1_volume
    obj_2_overlap = overlap_volume / bbox2_volume
    max_overlap = max(obj_1_overlap, obj_2_overlap)

    iou = overlap_volume / (bbox1_volume + bbox2_volume - overlap_volume)

    if use_iou:
        return iou
    else:
        return max_overlap


def compute_semantic_similarity(model, objects: MapObjectList):
    embeddings = model.encode([obj["name"] for obj in objects])
    similarities = model.similarity(embeddings, embeddings)
    return similarities


def merge_overlap_objects(
    objects,
    overlap_matrix,
    semantic_similarity_matrix,
    merge_overlap_thresh,
    merge_visual_sim_thresh,
    merge_semantic_sim_thresh,
    downsample_voxel_size,
    require_name_compatibility=True,
    name_compatibility_threshold=0.8,
    name_alias_groups=None,
):
    """
    Merge overlapping objects and parts using point-cloud overlap (NN within a voxel threshold)
    and visual similarity, in two stages:

    1) Object-object stage (is_object == 1):
       - Consider pairs in descending overlap ratio (taken from overlap_matrix), gated by 3D IoU > 0.
       - Require cosine similarity >= merge_visual_sim_thresh.
       - Merge i into j via merge_obj2_into_obj1 and mark i as removed.
       - Propagate the winner's (j) group_id_major/minor to all parts that belonged to i.

    2) Part-part stage (is_object == 0):
       - Consider pairs in descending overlap ratio (from overlap_matrix), also gated by IoU and visual similarity.
       - Merge i into j. If their parent object group ids differ, reassign the merged part to the
         parent object that has higher overlap with the merged part.
    """

    # Helper: cosine similarity between two descriptors
    def _visual_sim(a_desc, b_desc):
        sim_ = F.cosine_similarity(a_desc.cuda(), b_desc.cuda(), dim=-1).cpu()
        return sim_.item()

    # Helper: compute overlap ratio between two items (A->B) using NN threshold, with IoU gate
    def _pair_overlap_ratio(item_a, item_b):
        pts_a = np.asarray(item_a["pcd"].points, dtype=np.float32)
        pts_b = np.asarray(item_b["pcd"].points, dtype=np.float32)
        if pts_a.size == 0 or pts_b.size == 0:
            return 0.0
        iou = compute_3d_iou(item_a["bbox"], item_b["bbox"])
        if iou <= 1e-6:
            return 0.0
        index = faiss.IndexFlatL2(pts_b.shape[1])
        index.add(pts_b)
        D, _ = index.search(pts_a, 1)
        return float((D < (downsample_voxel_size**2)).sum()) / float(len(pts_a))

    # Helper: update all parts' group ids when an object (old_gid) merges into target (new_gid)
    def _update_parts_group_ids(objs_list, old_major, old_minor, new_major, new_minor):
        for it in objs_list:
            if it["is_object"] == 0 and it["group_id_major"] == old_major and it["group_id_minor"] == old_minor:
                it["group_id_major"] = new_major
                it["group_id_minor"] = new_minor

    def _find_parent_object(gid_tuple):
        all_items = [
            o for o in objects if o["is_object"] == 1 and (o["group_id_major"], o["group_id_minor"]) == gid_tuple
        ]
        if len(all_items) != 1:
            raise RuntimeError(
                f"[merge_overlap_objects] Expected exactly one parent object for {gid_tuple}, found {len(all_items)}."
            )
        return all_items[0]

    # -------- Stage 1: merge objects (is_object == 1) --------
    object_indexes = [i for i, obj in enumerate(objects) if obj["is_object"] == 1]
    kept = np.ones(len(objects), dtype=bool)

    if len(object_indexes) > 1:
        # Subselect object-object overlap from the provided overlap_matrix
        obj_overlap = overlap_matrix[np.ix_(object_indexes, object_indexes)]
        ox, oy = np.nonzero(obj_overlap)
        ratios = obj_overlap[ox, oy]

        # map local indices back to global indices
        gx = [object_indexes[i] for i in ox]
        gy = [object_indexes[j] for j in oy]

        order = np.argsort(ratios)[::-1]
        gx = np.array(gx)[order]
        gy = np.array(gy)[order]
        ratios = ratios[order]

        for i_idx, j_idx, ratio in zip(gx, gy, ratios, strict=True):
            if i_idx == j_idx:
                continue
            if ratio <= merge_overlap_thresh:
                break  # ratios is sorted in descending order. If it is below threshold, no further pairs will be above it
            if not (kept[i_idx] and kept[j_idx]):
                continue

            if require_name_compatibility and not object_names_compatible(
                objects[i_idx],
                objects[j_idx],
                similarity_threshold=name_compatibility_threshold,
                alias_groups=name_alias_groups,
            ):
                continue

            vis = _visual_sim(objects[i_idx]["descriptor"], objects[j_idx]["descriptor"])
            if vis <= merge_visual_sim_thresh:
                continue

            semantic_similarity = semantic_similarity_matrix[i_idx, j_idx]
            if semantic_similarity < merge_semantic_sim_thresh:
                logger.debug(
                    f"Skipping merge between objects {i_idx} and {j_idx} due to low semantic similarity: {semantic_similarity}"
                )
                continue

            # Capture old/new group ids
            old_major = objects[i_idx]["group_id_major"]
            old_minor = objects[i_idx]["group_id_minor"]

            # Merge i into j
            objects[j_idx] = merge_obj2_into_obj1(
                objects[j_idx], objects[i_idx], downsample_voxel_size, run_dbscan=False, are_objects=True
            )
            kept[i_idx] = False

            new_major = objects[j_idx]["group_id_major"]
            new_minor = objects[j_idx]["group_id_minor"]

            # Update all parts that belonged to the merged-out object (match by both major and minor)
            _update_parts_group_ids(objects, old_major, old_minor, new_major, new_minor)

    # -------- Stage 2: merge parts (is_object == 0) --------
    part_indexes = [i for i, part in enumerate(objects) if part["is_object"] == 0]

    if len(part_indexes) > 1:
        # Use the provided overlap_matrix; select parts-only submatrix based on original indices
        parts_overlap = overlap_matrix[np.ix_(part_indexes, part_indexes)]
        px, py = np.nonzero(parts_overlap)
        part_ratios = parts_overlap[px, py]

        # map local indices back to global indices
        px = [part_indexes[i] for i in px]
        py = [part_indexes[j] for j in py]

        order = np.argsort(part_ratios)[::-1]
        px = np.asarray(px)[order]
        py = np.asarray(py)[order]
        part_ratios = part_ratios[order]

        for i_idx, j_idx, ratio in zip(px, py, part_ratios, strict=True):
            if i_idx == j_idx:
                continue
            if ratio <= merge_overlap_thresh:
                break
            if not (kept[i_idx] and kept[j_idx]):
                continue

            # Visual similarity gate
            vis = _visual_sim(objects[i_idx]["descriptor"], objects[j_idx]["descriptor"])
            if vis <= merge_visual_sim_thresh:
                continue

            # Semantic similarity gate
            semantic_similarity = semantic_similarity_matrix[i_idx, j_idx]
            if semantic_similarity < merge_semantic_sim_thresh:
                logger.debug(
                    f"Skipping merge between parts {i_idx} and {j_idx} due to low semantic similarity: {semantic_similarity}"
                )
                continue

            # Keep track of group ids before merge (tuples)
            gi_gid_before = (objects[i_idx]["group_id_major"], objects[i_idx]["group_id_minor"])
            gj_gid_before = (objects[j_idx]["group_id_major"], objects[j_idx]["group_id_minor"])

            # Merge part i into part j
            objects[j_idx] = merge_obj2_into_obj1(
                objects[j_idx], objects[i_idx], downsample_voxel_size, run_dbscan=False, are_objects=False
            )
            kept[i_idx] = False

            # If group ids differ, reassign merged part to object with higher overlap
            if gi_gid_before != gj_gid_before:
                logger.warning(
                    f"Merging parts from different objects: "
                    f"part{gi_gid_before}  -> part{gj_gid_before}. "
                    "Reassigning merged part to the object with higher overlap."
                )

                # Locate parent objects in the current list (match by both major and minor)
                parent_i = _find_parent_object(gi_gid_before)
                parent_j = _find_parent_object(gj_gid_before)

                new_major = objects[j_idx]["group_id_major"]
                new_minor = objects[j_idx]["group_id_minor"]

                over_i = _pair_overlap_ratio(objects[j_idx], parent_i)
                over_j = _pair_overlap_ratio(objects[j_idx], parent_j)
                choose_parent = parent_i if over_i >= over_j else parent_j
                new_major = choose_parent["group_id_major"]
                new_minor = choose_parent["group_id_minor"]

                objects[j_idx]["group_id_major"] = new_major
                objects[j_idx]["group_id_minor"] = new_minor

    # Remove the objects that have been merged
    new_objects = [obj for obj, keep in zip(objects, kept, strict=True) if keep]
    objects = MapObjectList(new_objects)
    return objects, kept


def merge_obj2_into_obj1(obj1, obj2, downsample_voxel_size, run_dbscan=False, are_objects=True):
    """
    Merge the new object to the old object
    This operation is done in-place
    """

    for k in obj1:
        if k not in [
            "pcd",
            "bbox",
            "descriptor",
            "description",
            "is_object",
            "name",
            "group_id_minor",
            "group_id_major",
            "id",
        ]:
            if isinstance(obj1[k], (list, int)):
                obj1[k] += obj2[k]  # num detections and all_names, all_descriptions
            else:
                # TODO: handle other types if needed in the future
                raise NotImplementedError
        else:  # pcd, bbox, descriptor, id are handled below
            continue

    # merge pcd and bbox
    color = np.array(obj1["pcd"].colors)[0]
    obj1["pcd"] += obj2["pcd"]
    obj1["pcd"] = process_pcd(obj1["pcd"], downsample_voxel_size, run_dbscan=run_dbscan)

    colors = np.full((len(obj1["pcd"].points), 3), color)
    obj1["pcd"].colors = o3d.utility.Vector3dVector(colors)
    obj1["bbox"] = get_bounding_box(obj1["pcd"])
    obj1["bbox"].color = [0, 1, 0]

    # Update name & description
    obj1["name"] = Counter(obj1["all_names"]).most_common(1)[0][0]
    desc_for_label = [
        desc for label, desc in zip(obj1["all_names"], obj1["all_descriptions"], strict=True) if label == obj1["name"]
    ]
    obj1["description"] = max(desc_for_label, key=len)

    # merge descriptors
    if not are_objects:
        obj1["descriptor"] = obj1["descriptor"] * 0.2 + obj2["descriptor"] * 0.8
    else:
        obj1["descriptor"] = (obj1["descriptor"] + obj2["descriptor"]) / 2

    # update id list
    obj1["id"].update(obj2["id"])

    return obj1


def merge_objects(
    objects,
    merge_overlap_thresh,
    merge_visual_sim_thresh,
    merge_semantic_sim_thresh,
    downsample_voxel_size,
    sentence_model=None,
    require_name_compatibility=True,
    name_compatibility_threshold=0.8,
    name_alias_groups=None,
) -> tuple[MapObjectList, np.ndarray]:
    is_kept = np.ones(len(objects), dtype=bool)

    if merge_overlap_thresh > 0:
        # Merge one object into another if the former is contained in the latter
        logger.debug("Start merging")
        logger.debug(f"Before merging: {len(objects)}")
        overlap_matrix = compute_overlap_matrix(objects, downsample_voxel_size)
        semantic_similarity_matrix = compute_semantic_similarity(sentence_model, objects)
        objects, is_kept = merge_overlap_objects(
            objects,
            overlap_matrix,
            semantic_similarity_matrix,
            merge_overlap_thresh,
            merge_visual_sim_thresh,
            merge_semantic_sim_thresh,
            downsample_voxel_size,
            require_name_compatibility=require_name_compatibility,
            name_compatibility_threshold=name_compatibility_threshold,
            name_alias_groups=name_alias_groups,
        )
        logger.debug(f"After merging: {len(objects)}")

    return objects, is_kept
