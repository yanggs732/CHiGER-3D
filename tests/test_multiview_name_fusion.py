import numpy as np
import open3d as o3d

from funfact.reconstruction.object_mapping.objects_map.utils.postprocessing import (
    apply_output_label_aliases,
    fuse_multiview_node_names,
)
from funfact.reconstruction.object_mapping.objects_map.utils.structures import MapObjectList


def _point_cloud(minimum, maximum):
    points = np.asarray([minimum, maximum], dtype=float)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def _node(
    name,
    all_names,
    *,
    is_object,
    minimum=(0, 0, 0),
    maximum=(1, 1, 1),
    group=(None, None),
):
    return {
        "name": name,
        "all_names": list(all_names),
        "is_object": is_object,
        "pcd": _point_cloud(minimum, maximum),
        "group_id_major": group[0],
        "group_id_minor": group[1],
    }


ALIASES = {"parts": {"control panel": "switch panel"}}


def test_fusion_corrects_canonical_name_when_multiview_majority_disagrees():
    objects = MapObjectList(
        [
            _node(
                "ceiling light fixture",
                ["radiator", "light fixture", "radiator", "light fixture", "radiator"],
                is_object=True,
            )
        ]
    )

    fused = fuse_multiview_node_names(objects, ALIASES, max_names=2, only_on_disagreement=True)

    assert fused[0]["name"] == "radiator / light fixture"


def test_fusion_keeps_stable_canonical_name():
    objects = MapObjectList(
        [_node("cabinet", ["cabinet", "cabinet", "door"], is_object=True)]
    )

    fused = fuse_multiview_node_names(objects, ALIASES, max_names=2, only_on_disagreement=True)

    assert fused[0]["name"] == "cabinet"


def test_ambiguous_part_receives_smallest_overlapping_parent_context():
    objects = MapObjectList(
        [
            _node("room fixture", ["room fixture"], is_object=True, maximum=(4, 4, 4)),
            _node("dishwasher", ["dishwasher"], is_object=True, maximum=(2, 2, 2)),
            _node("control panel", ["control panel"], is_object=False, maximum=(1, 1, 1)),
        ]
    )
    apply_output_label_aliases(objects, ALIASES)

    fused = fuse_multiview_node_names(
        objects,
        ALIASES,
        max_names=2,
        only_on_disagreement=True,
        include_parent=True,
        parent_overlap_threshold=0.5,
        parent_context_names=["switch panel"],
        fusion_node_types=["object"],
    )

    assert fused[2]["name"] == "switch panel / dishwasher"


def test_part_alias_uses_predicted_parent_group_without_geometry_or_gt():
    objects = MapObjectList(
        [
            _node("stove", ["stove"], is_object=True, group=(4, 0)),
            _node("button", ["button"], is_object=False, group=(4, 0)),
            _node("button", ["button"], is_object=False, group=(8, 1)),
        ]
    )

    fused = fuse_multiview_node_names(
        objects,
        ALIASES,
        parent_part_aliases={"stove": {"button": "stove knob"}},
    )

    assert fused[1]["name"] == "stove knob"
    assert fused[2]["name"] == "button"


def test_fusion_can_leave_part_majority_names_unchanged():
    objects = MapObjectList(
        [_node("handle", ["faucet", "faucet", "handle"], is_object=False)]
    )

    fused = fuse_multiview_node_names(
        objects,
        ALIASES,
        max_names=2,
        only_on_disagreement=True,
        fusion_node_types=["object"],
    )

    assert fused[0]["name"] == "handle"


def test_part_fusion_requires_configured_majority_support():
    objects = MapObjectList(
        [
            _node(
                "cabinet",
                ["handle", "handle", "handle", "knob", "cabinet"],
                is_object=False,
            ),
            _node("lampshade", ["light", "light", "lampshade", "drawer"], is_object=False),
        ]
    )

    fused = fuse_multiview_node_names(
        objects,
        ALIASES,
        max_names=2,
        only_on_disagreement=True,
        fusion_node_types=["part"],
        minimum_majority_fraction={"part": 0.6},
    )

    assert fused[0]["name"] == "handle / knob"
    assert fused[1]["name"] == "lampshade"
