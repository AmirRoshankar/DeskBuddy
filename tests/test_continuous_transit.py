import json
from types import SimpleNamespace

import numpy as np
import pytest

from deskbuddy.chunk_control import transit
from deskbuddy.continuous_transit import continuous_plan, main, travel_limit


def test_spacing_tapers_continuously_without_a_threshold_jump():
    values = np.array([travel_limit(x) for x in np.linspace(0, 0.2, 1001)])
    assert values[0] == pytest.approx(0.004)
    assert values[-1] == pytest.approx(0.04)
    assert np.diff(values).min() >= 0
    assert abs(np.diff(values)).max() < 0.0002


def test_act_route_can_be_assembled_without_executing_each_prediction():
    current = [np.zeros(3)]
    planned = []

    def plan_step(target):
        planned.append(target.copy())
        current[0] = target
        return target

    result = transit(
        lambda: current[0],
        lambda s: np.r_[s["phase_goal_m"], 0.07],
        plan_step,
        lambda: False,
        [0.25, 0, 0],
        {},
        0,
        step_limit=travel_limit,
    )
    assert result["complete"]
    lengths = np.array([r["commanded_m"] for r in result["trace"]])
    assert lengths[0] > 0.03 and lengths[-1] < 0.005
    assert len(planned) < 25


def test_smoothed_reference_respects_speed_acceleration_and_validates_geometry(
    monkeypatch,
):
    from deskbuddy import continuous_transit as module

    checks = []
    monkeypatch.setattr(
        module, "validate_plan", lambda *args: checks.append("limits/table")
    )
    monkeypatch.setattr(
        "deskbuddy.trajectory.execution.check_swept_obstacles",
        lambda *args: checks.append("obstacles"),
    )
    monkeypatch.setattr(
        "deskbuddy.trajectory.joint_planner.check_self_collision_path",
        lambda *args: checks.append("self"),
    )
    arm = SimpleNamespace(fk=lambda q: np.array([q[0], q[1], 0.2]))
    path = np.deg2rad(
        [[0, 0, 0, 0, 0], [5, 3, 0, 0, 0], [12, 3, 1, 0, 0], [15, 1, 2, 0, 0]]
    )
    plan = continuous_plan(
        arm,
        path,
        arm.fk(path[-1]),
        dict(max_joint_speed_deg_s=24),
        dict(obstacles_m=[]),
    )
    dt = np.diff(plan.time_s)
    velocity = np.diff(plan.joints_rad, axis=0) / dt[:, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None]
    assert np.rad2deg(abs(velocity)).max() <= 24
    assert np.rad2deg(abs(acceleration)).max() <= 90
    np.testing.assert_allclose(plan.joints_rad[[0, -1]], path[[0, -1]], atol=1e-12)
    assert checks == ["limits/table", "obstacles", "self"]
    assert plan.planner_info[0]["intermediate_settles"] == 0


def test_collision_in_smoothed_path_is_rejected(monkeypatch):
    from deskbuddy import continuous_transit as module

    def reject(*args):
        raise ValueError("table collision")

    monkeypatch.setattr(module, "validate_plan", reject)
    arm = SimpleNamespace(fk=lambda q: np.array([q[0], 0, 0.2]))
    with pytest.raises(ValueError, match="table collision"):
        continuous_plan(
            arm,
            np.array([[0] * 5, [0.1] * 5]),
            [0.1, 0, 0.2],
            dict(max_joint_speed_deg_s=24),
            {},
        )


def test_rollback_switch_preserves_other_settings_and_never_opens_hardware(
    tmp_path, monkeypatch
):
    path = tmp_path / "local.json"
    settings = dict(
        robot_port="COM5", max_joint_speed_deg_s=24, can_continuous_transit=True
    )
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(
        "sys.argv", ["continuous_transit", "--config", str(path), "--legacy"]
    )
    main()
    saved = json.loads(path.read_text())
    assert saved == dict(settings, can_continuous_transit=False)
    assert (
        json.loads(path.with_suffix(".json.before-transit-switch").read_text())
        == settings
    )


def test_approach_rollback_preserves_continuous_dropoff():
    from deskbuddy.continuous_transit import enabled_for_phase

    config = dict(can_continuous_transit=True, can_continuous_approach=False)
    assert not enabled_for_phase(config, 0)
    assert enabled_for_phase(config, 3)
    assert not enabled_for_phase(config, 1)
    assert not enabled_for_phase(config, 2)
    assert not enabled_for_phase(
        {}, 0
    )  # Existing UI snapshots use the rollback default.
    assert enabled_for_phase(dict(config, can_continuous_approach=True), 0)
    assert not enabled_for_phase(dict(config, can_continuous_transit=False), 3)
