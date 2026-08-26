import pytest
import torch

from funfact.gaussian_scene.cross_view_metrics import paired_gaussian_metrics


def test_identical_logits_have_perfect_cross_view_agreement():
    logits = torch.tensor([[0.1], [0.4], [0.2], [0.8]])
    visible = torch.ones(4, dtype=torch.bool)
    result = paired_gaussian_metrics(
        logits,
        logits.clone(),
        visible,
        visible,
        channels=[0],
        top_fractions=[0.5],
        minimum_common=1,
    )
    assert result is not None
    assert result["rho"].item() == pytest.approx(1.0)
    assert result["gv_iou"]["0.5"].item() == pytest.approx(1.0)
    assert result["top_k"]["0.5"] == 2


def test_reversed_logits_have_disjoint_top_half_and_negative_correlation():
    left = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    right = left.flip(0)
    visible = torch.ones(4, dtype=torch.bool)
    result = paired_gaussian_metrics(
        left,
        right,
        visible,
        visible,
        channels=[0],
        top_fractions=[0.5],
        minimum_common=1,
    )
    assert result is not None
    assert result["rho"].item() == pytest.approx(-1.0)
    assert result["gv_iou"]["0.5"].item() == pytest.approx(0.0)


def test_metric_uses_only_jointly_visible_gaussians():
    left = torch.tensor([[0.0], [1.0], [100.0], [200.0]])
    right = torch.tensor([[0.0], [1.0], [-100.0], [-200.0]])
    visible_a = torch.tensor([True, True, True, False])
    visible_b = torch.tensor([True, True, False, True])
    result = paired_gaussian_metrics(
        left,
        right,
        visible_a,
        visible_b,
        channels=[0],
        top_fractions=[0.5],
        minimum_common=2,
    )
    assert result is not None
    assert result["common_visible"] == 2
    assert result["rho"].item() == pytest.approx(1.0)
    assert result["gv_iou"]["0.5"].item() == pytest.approx(1.0)


def test_constant_logits_are_marked_as_invalid_for_pearson():
    logits = torch.ones((8, 1))
    visible = torch.ones(8, dtype=torch.bool)
    result = paired_gaussian_metrics(
        logits,
        logits,
        visible,
        visible,
        channels=[0],
        top_fractions=[0.25],
        minimum_common=1,
    )
    assert result is not None
    assert not result["rho_valid"].item()


def test_insufficient_joint_visibility_returns_none():
    logits = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    visible = torch.tensor([True, False, False, False])
    assert paired_gaussian_metrics(
        logits,
        logits,
        visible,
        visible,
        channels=[0, 1],
        top_fractions=[0.1],
        minimum_common=2,
    ) is None
