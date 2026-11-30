"""Serial ownership acknowledgement independent of camera diagnostics."""

import json
import time
from pathlib import Path

from .live_snapshot import atomic_bytes


def acknowledge(passive, state, control=Path("runs/control")):
    request = control / "pause_robot"
    ack = control / "port_released.json"
    if request.exists():
        token = request.read_text(encoding="utf-8")
        if not state.get("robot_io_paused"):
            if passive is not None:
                passive.close()  # Disconnect only; never changes torque.
            state["robot_io_paused"] = True
            state["motor"] = None
            state["history"] = []
        atomic_bytes(
            ack, json.dumps(dict(token=token, unix_time_s=time.time())).encode()
        )
    else:
        ack.unlink(missing_ok=True)
        if state.get("robot_io_paused"):
            if passive is not None:
                passive.resume()
            state["robot_io_paused"] = False
            state["last_state_read"] = 0.0


def wait_for_release(timeout=8, control=Path("runs/control")):
    token = (control / "pause_robot").read_text(encoding="utf-8")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            ack = json.loads(
                (control / "port_released.json").read_text(encoding="utf-8")
            )
            age = time.time() - ack["unix_time_s"]
            if ack["token"] == token and 0 <= age < 2:
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.05)
    raise RuntimeError("Viewer did not release the motor port; no motor commands sent")
