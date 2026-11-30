from deskbuddy import passive_arm


def test_missing_motor_feedback_allows_camera_mode_without_retry_or_writes(monkeypatch):
    calls = []

    def unavailable(config):
        calls.append(config["robot_port"])
        raise RuntimeError("Motor IDs not responding")

    monkeypatch.setattr(passive_arm, "PassiveArm", unavailable)
    monitor, error = passive_arm.optional_monitor({"robot_port": "COM5"})
    assert monitor is None and error == "Motor IDs not responding"
    assert calls == ["COM5"]


def test_camera_only_start_does_not_touch_the_motor_adapter(monkeypatch):
    def forbidden(config):
        raise AssertionError("Camera mode must not connect the arm")

    monkeypatch.setattr(passive_arm, "PassiveArm", forbidden)
    assert passive_arm.optional_monitor({}, requested=False) == (None, None)
