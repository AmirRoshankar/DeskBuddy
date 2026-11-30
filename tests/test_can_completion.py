from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from deskbuddy.can_discard import return_home_after_discard
from deskbuddy.config import DEFAULT
from deskbuddy.kinematics import JOINTS
from deskbuddy.overlays import draw_can_estimates, visible_hole


def test_marker_disappears_when_its_can_is_removed_or_moved():
    hole = [0.30, 0.02, 0.116]
    box = SimpleNamespace(
        low=np.array([0.26, -0.03, 0]), high=np.array([0.326, 0.036, 0.122])
    )
    assert visible_hole(hole, [box]) == hole
    assert visible_hole(hole, []) is None
    moved = SimpleNamespace(low=box.low + [0.1, 0, 0], high=box.high + [0.1, 0, 0])
    assert visible_hole(hole, [moved]) is None
    raw = dict(low_m=box.low.tolist(), high_m=box.high.tolist())
    assert visible_hole(hole, [raw]) == hole
    image = Image.new("RGB", (100, 100), "black")
    draw_can_estimates(image, lambda p: (50, 50), [], hole)
    assert not np.asarray(image).any()


def test_home_reads_current_pose_and_uses_the_existing_home_executor(monkeypatch):
    from deskbuddy import homing

    pose = np.array([0.1, -0.2, 0.3, 0.4, 0.5])
    bus = SimpleNamespace(sync_read=lambda *a, **k: dict(zip(JOINTS, np.rad2deg(pose))))
    config = dict(DEFAULT, home_pose_deg=[0, -40, 70, 10, 0])
    chosen = object()
    calls = []

    def plan(arm, start, cfg, boxes, revision):
        np.testing.assert_allclose(start, pose)
        assert cfg["home_pose_deg"] == config["home_pose_deg"]
        calls.append("plan")
        return chosen, cfg

    def execute(bus_, selected, cfg, stopped, publish, **kwargs):
        assert bus_ is bus and selected is chosen
        calls.append("execute")
        return chosen, dict(home_completed=True)

    monkeypatch.setattr(homing, "plan_home", plan)
    monkeypatch.setattr(homing, "execute_home", execute)
    _, result = return_home_after_discard(
        bus, object(), config, lambda: False, lambda report: None
    )
    assert result["home_completed"] and calls == ["plan", "execute"]


@pytest.mark.parametrize("stop_during_planning", [False, True])
def test_stop_prevents_return_home_commands(monkeypatch, stop_during_planning):
    from deskbuddy import homing

    stopped = [not stop_during_planning]
    bus = SimpleNamespace(sync_read=lambda *a, **k: dict(zip(JOINTS, [0] * 5)))

    def plan(*args):
        stopped[0] = True
        return object(), dict(DEFAULT)

    monkeypatch.setattr(homing, "plan_home", plan)
    monkeypatch.setattr(
        homing,
        "execute_home",
        lambda *a, **k: pytest.fail("Home must not execute after Stop"),
    )
    with pytest.raises(RuntimeError, match="return Home stopped"):
        return_home_after_discard(
            bus, object(), dict(DEFAULT), lambda: stopped[0], lambda report: None
        )
