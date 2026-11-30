from types import SimpleNamespace

import pytest

from deskbuddy.port_handoff import acknowledge, wait_for_release


def test_ack_only_after_disconnect_and_matches_current_request(tmp_path):
    (tmp_path / "pause_robot").write_text("worker-1")
    calls = []
    arm = SimpleNamespace(
        close=lambda: calls.append("close"), resume=lambda: calls.append("resume")
    )
    state = dict(robot_io_paused=False, motor={})
    acknowledge(arm, state, tmp_path)
    wait_for_release(timeout=0.1, control=tmp_path)
    assert calls == ["close"] and state["robot_io_paused"]
    (tmp_path / "pause_robot").write_text("worker-2")
    with pytest.raises(RuntimeError, match="no motor commands sent"):
        wait_for_release(timeout=0.01, control=tmp_path)
    acknowledge(arm, state, tmp_path)
    assert calls == ["close"]
    wait_for_release(timeout=0.1, control=tmp_path)
    (tmp_path / "pause_robot").unlink()
    acknowledge(arm, state, tmp_path)
    assert calls == ["close", "resume"] and not state["robot_io_paused"]
    assert not (tmp_path / "port_released.json").exists()


def test_failed_close_never_acknowledges(tmp_path):
    (tmp_path / "pause_robot").write_text("worker")

    def fail():
        raise OSError("port close failed")

    state = dict(robot_io_paused=False)
    with pytest.raises(OSError):
        acknowledge(SimpleNamespace(close=fail), state, tmp_path)
    assert not state["robot_io_paused"]
    assert not (tmp_path / "port_released.json").exists()
