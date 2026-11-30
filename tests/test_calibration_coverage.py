import pytest

from deskbuddy.calibration_coverage import CaptureGuide, coverage, direction_hint


def test_flat_points_give_height_guidance_and_never_finish_at_eight():
    guide = CaptureGuide()
    for x, y in (
        (0, 0),
        (0.05, 0),
        (0.10, 0),
        (0, 0.05),
        (0.05, 0.05),
        (0.10, 0.05),
        (0, 0.10),
        (0.10, 0.10),
    ):
        result = guide.record([x, y, 0.1])
    assert not result["complete"] and guide.fit_count is None
    assert "higher" in result["message"]
    assert "adds little 3D spread" in guide.feedback([0.05, 0.075, 0.1])


def test_extra_height_samples_unlock_two_checks_without_discarding_earlier_pairs():
    guide = CaptureGuide()
    for point in (
        [0, 0, 0.1],
        [0.1, 0, 0.1],
        [0, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.05, 0, 0.1],
        [0, 0.05, 0.1],
        [0.1, 0.05, 0.1],
        [0.05, 0.1, 0.1],
    ):
        guide.record(point)
    assert guide.fit_count is None
    result = guide.record([0.05, 0.05, 0.18])
    assert guide.fit_count == 9 and not result["complete"]
    assert "Check pose 1/2" in result["message"]
    assert not guide.record([0.025, 0.025, 0.12])["complete"]
    assert guide.record([0.075, 0.075, 0.14])["complete"]


def test_duplicate_and_extrapolated_check_have_actionable_directions():
    guide = CaptureGuide()
    for point in (
        [0, 0, 0.1],
        [0.1, 0, 0.1],
        [0, 0.1, 0.1],
        [0.1, 0.1, 0.18],
        [0.05, 0, 0.16],
        [0, 0.05, 0.18],
    ):
        guide.record(point)
    assert coverage(guide.points)["ready"]
    with pytest.raises(ValueError, match="Too close"):
        guide.check([0, 0, 0.1])
    with pytest.raises(ValueError, match="lower"):
        guide.check([0.05, 0.05, 0.30])


def test_vertical_plane_requests_forward_back_in_base_axes():
    points = [[0.2, y, z] for y in (0, 0.1) for z in (0.1, 0.2)]
    assert "(+X)" in direction_hint(points) or "(-X)" in direction_hint(points)
