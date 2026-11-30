import json

import numpy as np

from deskbuddy import live_snapshot


def test_snapshot_write_and_locked_destination(tmp_path, monkeypatch):
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.ones((4, 4))
    assert live_snapshot.publish(tmp_path, rgb, depth, {"tick": 1}) == {}
    assert json.loads((tmp_path / "state.json").read_text()) == {"tick": 1}
    replace = live_snapshot.os.replace

    def locked(source, destination):
        if destination.name == "state.json":
            raise PermissionError("simulated Windows sharing lock")
        return replace(source, destination)

    monkeypatch.setattr(live_snapshot.os, "replace", locked)
    errors = live_snapshot.publish(tmp_path, rgb, depth, {"tick": 2})
    assert list(errors) == ["state.json"]
    assert json.loads((tmp_path / "state.json").read_text()) == {"tick": 1}
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_numpy_diagnostics_are_serializable(tmp_path):
    report = dict(
        valid=np.bool_(True),
        score=np.float32(0.5),
        count=np.int64(2),
        point=np.array([1, 2]),
    )
    assert (
        live_snapshot.publish(
            tmp_path, np.zeros((2, 2, 3), np.uint8), np.ones((2, 2)), report
        )
        == {}
    )
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved == dict(valid=True, score=0.5, count=2, point=[1, 2])
