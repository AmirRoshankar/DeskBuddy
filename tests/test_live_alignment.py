from copy import deepcopy

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deskbuddy.live_alignment import LiveAlignment, PaperTracker  # noqa: E402


def scene():
    image = np.full((480, 640, 3), 230, np.uint8)
    world = np.array(
        [
            [-0.105, -0.1485, 0],
            [0.105, -0.1485, 0],
            [0.105, 0.1485, 0],
            [-0.105, 0.1485, 0],
        ]
    )
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[2, 3] = 0.6
    k = dict(fx=500, fy=500, ppx=320, ppy=240)
    pixels = np.c_[world[:, 0] * 500 / 0.6 + 320, -world[:, 1] * 500 / 0.6 + 240]
    rng = np.random.default_rng(77)
    for xy in rng.uniform([245, 130], [395, 350], (80, 2)):
        cv2.rectangle(
            image, tuple(xy.astype(int)), tuple(xy.astype(int) + 3), (10, 30, 100), -1
        )
    return image, world, transform, k, pixels


def test_rgb_tracking_recovers_small_camera_shift_without_depth():
    image, world, transform, k, pixels = scene()
    tracker = PaperTracker(image, pixels, world, transform, k)
    moved = cv2.warpAffine(
        image,
        np.float32([[1, 0, 3], [0, 1, 0]]),
        (640, 480),
        borderValue=(230, 230, 230),
    )
    for _ in range(3):
        report = tracker.update(moved)
    assert report["accepted"]
    fitted = np.asarray(report["T_base_camera"])
    assert abs(fitted[0, 3] + 0.0036) < 0.0005
    assert np.linalg.norm(fitted[:3, 3] - transform[:3, 3]) < 0.005


def test_busy_alignment_never_changes_config_and_blank_image_is_rejected():
    image, world, transform, k, pixels = scene()
    config = dict(
        test_bed=dict(corners_base_m=world.tolist(), corner_pixels=pixels.tolist()),
        T_base_camera=transform.tolist(),
    )
    before = deepcopy(config)
    alignment = LiveAlignment()
    for stamp in range(4):
        result = alignment.update(config, dict(primary=(image, stamp, k)), idle=False)
    assert not result["changed"] and config == before
    tracker = PaperTracker(image, pixels, world, transform, k)
    assert not tracker.update(np.full_like(image, 230))["accepted"]
