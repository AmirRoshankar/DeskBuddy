"""Double-click entry point; read-only startup, with no torque restoration."""

import ctypes
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

from .cli import main


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        if self.terminal is not None:
            self.terminal.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        if self.terminal is not None:
            self.terminal.flush()
        self.log.flush()


def process_running(pid):
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return (
                bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code)))
                and code.value == 259
            )
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def launch():
    marker = Path("runs/live/process_id.txt")
    if marker.exists():
        try:
            previous = int(marker.read_text(encoding="utf-8-sig").strip())
            if previous != os.getpid() and process_running(previous):
                print(
                    "DeskBuddy is already running. Use the open SO-101 window.",
                    flush=True,
                )
                return 0
        except (ValueError, OSError):
            pass
    if not Path("configs/local.json").is_file():
        raise RuntimeError("Local configuration missing: configs/local.json")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(os.getpid()), encoding="utf-8")
    sys.argv = [
        "deskbuddy",
        "camera",
        "--config",
        "configs/local.json",
        "--robot-state",
    ]
    print(
        "Opening DeskBuddy. Startup reads camera and encoders; it does not enable torque or move the arm.",
        flush=True,
    )
    try:
        with (marker.parent / "startup.log").open("a", encoding="utf-8") as log:
            log.write(
                f"\n{datetime.now().isoformat(timespec='seconds')} · DeskBuddy startup\n"
            )
            with (
                redirect_stdout(Tee(sys.stdout, log)),
                redirect_stderr(Tee(sys.stderr, log)),
            ):
                try:
                    return int(main() or 0)
                except Exception:
                    traceback.print_exc()
                    return 1
    finally:
        if marker.exists() and marker.read_text(encoding="utf-8").strip() == str(
            os.getpid()
        ):
            marker.unlink()


if __name__ == "__main__":
    raise SystemExit(launch())
