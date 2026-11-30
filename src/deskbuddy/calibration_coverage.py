"""Pose diversity checks shared by capture guidance and RGB fitting."""

import numpy as np

MIN_3D_SPREAD_M = 0.012
MIN_SPAN_M = 0.10


def coverage(points):
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return dict(ready=False, span_m=[0.0, 0.0, 0.0], spread_m=0.0)
    span = np.ptp(points, axis=0)
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    spread = float(singular[-1]) if len(points) >= 4 else 0.0
    return dict(
        ready=bool(
            len(points) >= 6
            and spread >= MIN_3D_SPREAD_M
            and np.linalg.norm(span) >= MIN_SPAN_M
        ),
        span_m=span.tolist(),
        spread_m=spread,
    )


def direction_hint(points, current=None):
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return "Start with the tip at a comfortable height above the paper."
    center = points.mean(axis=0)
    here = points[-1] if current is None else np.asarray(current, float)
    if len(points) >= 3:
        _, _, vectors = np.linalg.svd(points - center, full_matrices=True)
        direction = vectors[-1]
    else:
        direction = np.eye(3)[int(np.argmin(np.ptp(points, axis=0)))]
    # Prefer raising for the height direction; no suggestion asks for a pose
    # beneath the observed calibration volume. These are hints, not motor goals.
    if direction[2] < 0:
        direction = -direction
    targets = [center + direction * 0.07, center - direction * 0.07]
    targets = [p for p in targets if p[2] >= points[:, 2].min() - 0.005]
    target = min(targets, key=lambda p: np.linalg.norm(p - here))
    delta = target - here
    axis = int(np.argmax(np.abs(delta)))
    positive = delta[axis] >= 0
    words = (
        ("forward (+X)", "back (-X)"),
        ("left (+Y)", "right (-Y)"),
        ("higher", "lower"),
    )
    word = words[axis][0 if positive else 1]
    distance = max(3, int(np.ceil(abs(delta[axis]) * 100)))
    return f"Move {word} about {distance} cm for more 3D spread."


class CaptureGuide:
    """Collect a diverse fitting set before asking for two independent checks."""

    def __init__(self):
        self.points = []
        self.fit_count = None

    def feedback(self, current=None):
        result = coverage(self.points)
        spans = " / ".join(f"{v * 100:.1f}" for v in result["span_m"])
        prefix = f"Model span X/Y/Z: {spans} cm. "
        if self.fit_count is not None:
            checks = len(self.points) - self.fit_count
            return (
                prefix
                + f"Spread ready. Check pose {min(checks + 1, 2)}/2: choose a new point inside the sampled volume."
            )
        if current is not None and len(self.points) >= 4:
            future = coverage([*self.points, np.asarray(current, float)])
            if (
                future["spread_m"] < MIN_3D_SPREAD_M
                and future["spread_m"] <= result["spread_m"] + 0.001
            ):
                prefix += "This pose adds little 3D spread. "
        return prefix + direction_hint(self.points, current)

    def check(self, point):
        point = np.asarray(point, float)
        if self.points and min(np.linalg.norm(point - p) for p in self.points) < 0.025:
            raise ValueError("Too close to an earlier pose. " + self.feedback(point))
        if self.fit_count is not None:
            fit = np.asarray(self.points[: self.fit_count])
            outside = np.maximum(np.maximum(fit.min(0) - point, point - fit.max(0)), 0)
            if np.linalg.norm(outside) > 0.03:
                delta = np.clip(point, fit.min(0), fit.max(0)) - point
                axis = int(np.argmax(abs(delta)))
                words = (
                    ("forward (+X)", "back (-X)"),
                    ("left (+Y)", "right (-Y)"),
                    ("higher", "lower"),
                )
                word = words[axis][0 if delta[axis] >= 0 else 1]
                raise ValueError(
                    f"Check pose outside sampled volume. Move {word} about {int(np.ceil(abs(delta[axis]) * 100))} cm."
                )

    def record(self, point):
        self.points.append(np.asarray(point, float).copy())
        if self.fit_count is None and coverage(self.points)["ready"]:
            self.fit_count = len(self.points)
        return dict(
            complete=self.fit_count is not None
            and len(self.points) >= self.fit_count + 2,
            message=self.feedback(),
        )
