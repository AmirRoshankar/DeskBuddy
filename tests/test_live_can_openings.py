from types import SimpleNamespace

import numpy as np

from deskbuddy.trajectory.can_opening import select_can_opening
from deskbuddy.trajectory.yolo_perception import YoloService, scene_can_openings


def test_each_fresh_can_detection_refreshes_hole_from_webcam_only(monkeypatch):
    from deskbuddy import can_discard
    from deskbuddy.trajectory import can_opening

    webcam = np.full((20, 20, 3), 42, np.uint8)
    seen = []
    monkeypatch.setattr(
        can_discard, "detect_can", lambda boxes, config: dict(center_m=boxes[0])
    )

    def detect(image, config, can):
        assert image is webcam
        seen.append(can["center_m"])
        return dict(
            center_m=[can["center_m"][0], 0, 0.116],
            lid_center_m=can["center_m"],
            confidence=0.8,
        )

    monkeypatch.setattr(can_opening, "detect_webcam_opening", detect)
    config = dict(task_mode="can_discard")
    first, _ = scene_can_openings([[0.2, 0, 0]], config, (webcam, 10), now=10)
    second, _ = scene_can_openings([[0.3, 0, 0]], config, (webcam, 10), now=10)
    missing, _ = scene_can_openings([], config, (webcam, 10), now=10)
    assert seen == [[0.2, 0, 0], [0.3, 0, 0]]
    assert first[0]["center_m"][0] == 0.2 and second[0]["center_m"][0] == 0.3
    assert missing == []


def test_occluded_hole_and_stale_webcam_clear_estimate_without_losing_can_box(
    monkeypatch,
):
    from deskbuddy import can_discard
    from deskbuddy.trajectory import can_opening

    monkeypatch.setattr(
        can_discard, "detect_can", lambda *args: dict(center_m=[0.2, 0, 0])
    )

    def unavailable(*args):
        raise ValueError("hole occluded")

    monkeypatch.setattr(can_opening, "detect_webcam_opening", unavailable)
    frame = (np.zeros((20, 20, 3), np.uint8), 10)
    assert (
        scene_can_openings([object()], dict(task_mode="can_discard"), frame, now=10)[0]
        == []
    )
    assert (
        scene_can_openings([object()], dict(task_mode="can_discard"), frame, now=20)[1]
        == "webcam stale"
    )


def test_detection_worker_returns_can_and_hole_in_one_report(monkeypatch):
    from deskbuddy.trajectory import yolo_perception

    box = object()
    service = object.__new__(YoloService)
    service.detector = SimpleNamespace(
        detect=lambda *args, **kwargs: ([box], dict(model="test"))
    )
    monkeypatch.setattr(
        yolo_perception,
        "scene_can_openings",
        lambda boxes, config, secondary, **kwargs: (
            [dict(center_m=[0.2, 0, 0.12])],
            "detected",
        ),
    )
    boxes, report = service.detect_frame(None, None, None, {})
    assert boxes == [box] and report["can_openings"][0]["center_m"] == [0.2, 0, 0.12]
    assert report["hole_detection"] == "detected"


def test_grasp_uses_hole_associated_with_current_can():
    openings = [dict(lid_center_m=[0.2, 0, 0.12]), dict(lid_center_m=[0.4, 0, 0.12])]
    assert select_can_opening(openings, dict(center_m=[0.39, 0, 0])) is openings[1]
    assert select_can_opening(openings, dict(center_m=[0.7, 0, 0])) is None


def test_brief_geometry_hold_requires_current_webcam_evidence_and_expires(monkeypatch):
    from deskbuddy.trajectory import yolo_perception

    service = object.__new__(YoloService)
    detected = iter([[object()], [], []])
    service.detector = SimpleNamespace(
        detect=lambda *a, **k: (
            next(detected),
            dict(secondary_view=dict(detections=[dict(roi=[0, 0, 20, 40])])),
        )
    )
    times = iter([10.0, 10.4, 11.0])
    monkeypatch.setattr(yolo_perception.time, "time", lambda: next(times))
    sizes = []

    def holes(boxes, config, secondary, **kwargs):
        sizes.append(len(boxes))
        return [], "test"

    monkeypatch.setattr(yolo_perception, "scene_can_openings", holes)
    for _ in range(3):
        service.detect_frame(None, None, None, {})
    assert sizes == [1, 1, 0]


def test_missing_webcam_can_never_keeps_an_old_hole(monkeypatch):
    from deskbuddy.trajectory import yolo_perception

    service = object.__new__(YoloService)
    service.last_can_seen = 10.0
    service.last_can_boxes = [object()]
    service.detector = SimpleNamespace(
        detect=lambda *a, **k: ([], dict(secondary_view=dict(detections=[])))
    )
    monkeypatch.setattr(yolo_perception.time, "time", lambda: 10.1)
    sizes = []
    monkeypatch.setattr(
        yolo_perception,
        "scene_can_openings",
        lambda boxes, *a, **k: (sizes.append(len(boxes)) or [], "test"),
    )
    service.detect_frame(None, None, None, {})
    assert sizes == [0]
