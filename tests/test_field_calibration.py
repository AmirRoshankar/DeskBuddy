from copy import deepcopy

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deskbuddy.field_calibration import _joint_fit, _project, apply_result  # noqa: E402
from deskbuddy.field_detection import HEIGHT, HEIGHTS, PLANE, WIDTH, paper_hypotheses  # noqa: E402


def camera(position, look=(0.105, 0.1485, 0)):
    forward = np.asarray(look) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, down, forward])
    pose[:3, 3] = position
    return pose


def test_joint_rgb_fit_recovers_known_3d_scene_with_offset_columns():
    rng = np.random.default_rng(42)
    first = camera(np.array([0.12, -0.30, 0.50]))
    second = camera(np.array([0.48, 0.32, 0.45]))
    k1 = np.array([[615.0, 0, 320], [0, 614.0, 240], [0, 0, 1]])
    k2 = np.array([[1100.0, 0, 645], [0, 1080.0, 355], [0, 0, 1]])
    metric = PLANE.copy()
    metric[:, 0] = 0.003 + metric[:, 0] * (WIDTH - 0.006) / WIDTH
    metric[:, 1] = 0.004 + metric[:, 1] * (HEIGHT - 0.008) / HEIGHT
    paper = np.c_[metric, np.zeros(9)]
    a = dict(
        indices=np.arange(9),
        object_xy=metric,
        pixels=_project(paper, first, k1) + rng.normal(0, 0.1, (9, 2)),
        outline=_project(np.c_[PLANE[:4], np.zeros(4)], first, k1),
    )
    b = dict(
        indices=np.arange(9),
        object_xy=metric,
        pixels=_project(paper, second, k2) + rng.normal(0, 0.1, (9, 2)),
    )
    columns = np.array(
        [[-0.018, -0.027, HEIGHTS[0]], [WIDTH + 0.023, HEIGHT + 0.035, HEIGHTS[1]]]
    )
    caps = [
        dict(
            corner=corner,
            height_m=HEIGHTS[i],
            point=point + np.array([0.003, -0.002, 0]),
            pixel=_project([point], first, k1)[0],
        )
        for i, (point, corner) in enumerate(zip(columns, [0, 2]))
    ]
    other = [dict(pixel=_project([point], second, k2)[0]) for point in columns]
    initial = k2.copy()
    initial[0, 0] *= 0.9
    initial[1, 1] *= 0.9
    initial[0, 2], initial[1, 2] = 640, 360
    p1, p2, intrinsics, e1, e2, elevated, ec = _joint_fit(
        a, b, first, second, k1, initial, caps, other, (1280, 720)
    )
    assert max(e1.max(), e2.max(), ec.max()) < 1
    np.testing.assert_allclose(p1[:3, 3], first[:3, 3], atol=0.003)
    np.testing.assert_allclose(p2[:3, 3], second[:3, 3], atol=0.015)
    np.testing.assert_allclose(elevated, columns, atol=0.003)
    assert abs(intrinsics[0, 0] / k2[0, 0] - 1) < 0.03


@pytest.mark.parametrize("tinted", [False, True])
def test_hand_drawn_grid_detection_without_manual_image_points(tinted):
    image = np.full((480, 640, 3), (95, 65, 40), np.uint8)
    quad = np.float32([[160, 70], [485, 100], [510, 425], [100, 390]])
    cv2.fillConvexPoly(image, quad.astype(int), (230, 232, 225))
    h = cv2.getPerspectiveTransform(PLANE[:4].astype(np.float32), quad)
    metric = PLANE.copy()
    metric[:, 0] = 0.004 + metric[:, 0] * (WIDTH - 0.008) / WIDTH
    metric[:, 1] = 0.004 + metric[:, 1] * (HEIGHT - 0.008) / HEIGHT
    for index, p in enumerate(metric):
        directions = []
        if index < 4:
            directions = [
                np.array([1 if p[0] < WIDTH / 2 else -1, 0]),
                np.array([0, 1 if p[1] < HEIGHT / 2 else -1]),
            ]
        elif index < 8:
            directions = [np.array(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            directions = [
                v
                for v in directions
                if (
                    0 <= p[0] + v[0] * 0.01 <= WIDTH
                    and 0 <= p[1] + v[1] * 0.01 <= HEIGHT
                )
            ]
        else:
            directions = [np.array(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        origin = cv2.perspectiveTransform(np.float32([[p]]), h)[0, 0]
        for v in directions:
            end = cv2.perspectiveTransform(np.float32([[p + v * 0.007]]), h)[0, 0]
            cv2.line(
                image,
                tuple(origin.astype(int)),
                tuple(end.astype(int)),
                (30, 65, 160),
                2,
                cv2.LINE_AA,
            )
    if tinted:
        image = np.uint8(image * np.array([0.80, 1.0, 0.68]))
    found = paper_hypotheses(image)
    assert max(len(row["indices"]) for row in found) >= 8


def test_failed_fit_cannot_overwrite_saved_calibration_or_certify_robot():
    config = dict(
        T_base_camera=np.eye(4).tolist(), calibration_verified=False, test_bed=None
    )
    before = deepcopy(config)
    with pytest.raises(ValueError):
        apply_result(
            config, dict(validation_passed=False, pose_validation="Marker mismatch")
        )
    assert config == before
    result = dict(
        validation_passed=True,
        primary_camera_refinement=dict(T_base_camera=np.eye(4).tolist()),
        primary_bed={"corners_base_m": []},
    )
    updated = apply_result(config, result)
    assert not updated["calibration_verified"] and config == before
