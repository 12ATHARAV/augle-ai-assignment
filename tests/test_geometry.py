"""Unit tests verifying OpenCV letterbox & affine bounding-box geometry."""

from __future__ import annotations

import numpy as np
import pytest

from dataset import (
    build_affine_matrix,
    letterbox_image,
    transform_bboxes_affine,
)


def test_identity_transform_preserves_boxes() -> None:
    boxes = np.array(
        [[20.0, 40.0, 140.0, 200.0], [180.0, 50.0, 290.0, 260.0]], dtype=np.float32
    )
    labels = np.array([0, 2], dtype=np.int64)
    affine_m = build_affine_matrix(width=320, height=320)

    out_boxes, out_labels = transform_bboxes_affine(boxes, labels, affine_m, 320, 320)
    assert out_boxes.shape == boxes.shape
    assert np.allclose(out_boxes, boxes, atol=1e-4)
    assert np.array_equal(out_labels, labels)


def test_horizontal_flip_reflects_x_coordinates() -> None:
    width, height = 320, 320
    boxes = np.array([[30.0, 50.0, 110.0, 170.0]], dtype=np.float32)
    labels = np.array([1], dtype=np.int64)
    affine_m = build_affine_matrix(width=width, height=height, hflip=True)

    out_boxes, out_labels = transform_bboxes_affine(boxes, labels, affine_m, width, height)
    expected = np.array([[width - 110.0, 50.0, width - 30.0, 170.0]], dtype=np.float32)
    assert np.allclose(out_boxes, expected, atol=1e-4)
    assert np.array_equal(out_labels, labels)


def test_known_90deg_rotation_and_half_scale() -> None:
    width, height = 200, 200
    # Box centered at (150, 100), size 40x20; relative to center (100,100): dx [30,70], dy [-10,10]
    boxes = np.array([[130.0, 90.0, 170.0, 110.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)

    # First test pure 0.5 scale around center (100, 100):
    # dx' in [15, 35] -> x in [115, 135], dy' in [-5, 5] -> y in [95, 105]
    m_scale = build_affine_matrix(width=width, height=height, scale=0.5)
    out_scale, _ = transform_bboxes_affine(boxes, labels, m_scale, width, height)
    assert np.allclose(out_scale, [[115.0, 95.0, 135.0, 105.0]], atol=1e-4)

    # Now 90 deg rotation + 0.5 scale:
    # (dx, dy) -> (-dy*0.5, dx*0.5) => x in [95, 105], y in [115, 135]
    m_rot_scale = build_affine_matrix(width=width, height=height, angle_deg=90.0, scale=0.5)
    out_rs, _ = transform_bboxes_affine(boxes, labels, m_rot_scale, width, height)
    assert np.allclose(out_rs, [[95.0, 115.0, 105.0, 135.0]], atol=1e-3)


def test_clipping_keeps_partially_visible_box_inside_bounds() -> None:
    width, height = 320, 320
    # Shift +40px right: [240, 100, 310, 200] -> [280, 100, 350, 200] -> [280, 100, 320, 200]
    # Clipped width=40 out of 70 (~57% visible >= 0.25)
    boxes = np.array([[240.0, 100.0, 310.0, 200.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)
    affine_m = build_affine_matrix(width=width, height=height, tx_px=40.0)

    out_boxes, out_labels = transform_bboxes_affine(
        boxes, labels, affine_m, width, height, min_visibility=0.25
    )
    assert np.allclose(out_boxes, [[280.0, 100.0, 320.0, 200.0]], atol=1e-4)
    assert len(out_labels) == 1


def test_degenerate_and_mostly_clipped_boxes_are_dropped() -> None:
    width, height = 320, 320
    boxes = np.array(
        [
            [
                290.0,
                50.0,
                318.0,
                150.0,
            ],  # Shifted +25px -> only 3px inside (vis < 0.25) -> DROP
            [100.0, 100.0, 102.0, 150.0],  # Only 2px wide (< min_pixels=4) -> DROP
            [50.0, 50.0, 50.0, 100.0],  # Zero-width degenerate -> DROP
            [80.0, 80.0, 160.0, 160.0],  # Valid box -> KEEP
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 1, 2, 1], dtype=np.int64)
    affine_m = build_affine_matrix(width=width, height=height, tx_px=25.0)

    out_boxes, out_labels = transform_bboxes_affine(
        boxes, labels, affine_m, width, height, min_visibility=0.25, min_pixels=4.0
    )
    assert out_boxes.shape == (1, 4)
    assert np.allclose(out_boxes, [[105.0, 80.0, 185.0, 160.0]], atol=1e-4)
    assert out_labels.tolist() == [1]


def test_letterbox_landscape_and_portrait() -> None:
    # Landscape 640x320 -> scale=0.5 -> 320x160 -> pad_top=80, pad_left=0
    img = np.zeros((320, 640, 3), dtype=np.uint8)
    boxes = np.array([[100.0, 40.0, 300.0, 240.0]], dtype=np.float32)
    lb_img, lb_boxes, (scale, pad_left, pad_top) = letterbox_image(img, boxes, target_size=320)

    assert lb_img.shape == (320, 320, 3)
    assert scale == pytest.approx(0.5)
    assert pad_left == 0
    assert pad_top == 80
    assert np.allclose(lb_boxes, [[50.0, 100.0, 150.0, 200.0]], atol=1e-4)
