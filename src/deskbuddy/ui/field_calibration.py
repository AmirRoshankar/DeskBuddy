"""One-action RGB field calibration; captures, fits, checks and saves.

No robot, serial, hold or motor imports. Tk updates stay on the UI thread.
"""

import queue
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from ..calibration_session import write_json
from ..field_calibration import calibrate, debug_image


class AutomaticCameras:
    def __init__(self, root, frames, config, executor, publish, complete):
        self.root, self.frames, self.config = root, frames, deepcopy(config)
        self.executor, self.publish, self.complete = executor, publish, complete
        self.samples, self.messages = [], queue.SimpleQueue()
        self.deadline, self.last_stamp = time.monotonic() + 8, -np.inf
        self.active = True
        self.pending = None
        self.future = None
        self.folder = Path("runs/deskbuddy/field-calibration") / time.strftime(
            "%Y%m%d-%H%M%S"
        )

    def start(self):
        self.publish("Auto cameras: collecting fresh RGB frames; arm stays still")
        self.capture()

    def capture(self):
        if not self.active:
            return
        frame = self.frames()
        if frame is not None:
            primary, secondary, intrinsics, stamp = frame
            if stamp > self.last_stamp and min(np.std(primary), np.std(secondary)) > 5:
                self.samples.append((primary.copy(), secondary.copy(), intrinsics))
                self.last_stamp = stamp
        if len(self.samples) < 3:
            if time.monotonic() > self.deadline:
                self.finish(
                    None,
                    "Auto cameras: fresh images unavailable or black; check camera exposure and view",
                )
                return
            self.pending = self.root.after(100, self.capture)
            return
        self.images = [
            np.median(np.stack([s[i] for s in self.samples]), axis=0).astype(np.uint8)
            for i in range(2)
        ]
        self.future = self.executor.submit(
            calibrate, *self.images, self.samples[-1][2], self.config, self.messages.put
        )
        self.poll()

    def poll(self):
        if not self.active:
            return
        while not self.messages.empty():
            self.publish("Auto cameras: " + self.messages.get())
        if not self.future.done():
            self.pending = self.root.after(100, self.poll)
            return
        try:
            result = self.future.result()
            write_json(self.folder / "candidate.json", result)
            for index, image in enumerate(self.images):
                annotated = debug_image(image, result, index)
                cv2.imwrite(
                    str(self.folder / f"detected-{index}.png"),
                    cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
                )
            if not result["validation_passed"]:
                details = result["pose_validation"]
                self.finish(
                    result,
                    f"Auto cameras needs a clearer reference: {details}; annotated result saved",
                )
                return
            self.finish(result, None)
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            self.finish(None, f"Auto cameras: {exc}")

    def finish(self, result, error):
        self.active = False
        self.complete(result, error)

    def cancel(self):
        self.active = False
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        if self.future is not None:
            self.future.cancel()
