"""Build a checked ACT proposal into one continuous, distance-paced reach.

ACT rollout uses model-predicted states during planning, never labels them as
measured feedback. Physical execution still uses the encoder feedback loop.
"""

import numpy as np

from .planning import Plan, validate_plan


def enabled_for_phase(config, index):
    """Approach stays on the legacy executor unless explicitly opted in."""
    return bool(config.get("can_continuous_transit", True)) and (
        index == 3
        or (index == 0 and bool(config.get("can_continuous_approach", False)))
    )


def travel_limit(distance):
    """Smoothly taper proposal spacing from 40 mm to 4 mm near the goal."""
    fraction = float(np.clip((distance - 0.02) / 0.10, 0, 1))
    smooth = fraction * fraction * (3 - 2 * fraction)
    return 0.004 + 0.036 * smooth


def continuous_plan(arm, path, target, config, info):
    from scipy.interpolate import PchipInterpolator

    from .trajectory.execution import check_swept_obstacles
    from .trajectory.joint_planner import check_self_collision_path

    path = np.asarray(path, float)
    if (
        path.ndim != 2
        or path.shape[1] != 5
        or len(path) < 2
        or not np.isfinite(path).all()
    ):
        raise ValueError("Invalid continuous transit path")
    distances = np.r_[0.0, np.cumsum(np.max(abs(np.diff(path, axis=0)), axis=1))]
    keep = np.r_[True, np.diff(distances) > 1e-9]
    path, distances = path[keep], distances[keep]
    if len(path) < 2:
        raise ValueError("Continuous transit has no movement")
    tool = np.array([arm.fk(q) for q in path])
    near = np.clip(1 - np.linalg.norm(tool - tool[-1], axis=1) / 0.06, 0, 1)
    weights = 1 + 1.5 * near * near * (3 - 2 * near)
    parameter = np.r_[
        0.0, np.cumsum(np.diff(distances) * (weights[:-1] + weights[1:]) / 2)
    ]
    speed = np.deg2rad(config["max_joint_speed_deg_s"])
    duration = max(0.5, 1.875 * parameter[-1] / speed)
    times = np.linspace(0.0, duration, max(101, int(duration * 100) + 1))
    fraction = times / duration
    progress = (10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5) * parameter[-1]
    q = PchipInterpolator(parameter, path, axis=0)(progress)
    velocity = np.diff(q, axis=0) / np.diff(times)[:, None]
    acceleration = (
        np.diff(velocity, axis=0)
        / ((np.diff(times)[1:] + np.diff(times)[:-1]) / 2)[:, None]
    )
    # Time scaling preserves the checked geometry; limits are software settings,
    # not claims about the hardware's measured acceleration capability.
    scale = max(
        1.0,
        float(abs(velocity).max() / speed),
        float(np.sqrt(abs(acceleration).max() / np.deg2rad(90.0))),
    )
    times *= scale * 1.001
    metadata = dict(
        info,
        continuous_transit=True,
        transit_acceleration_limit_deg_s2=90.0,
        transit_spacing="4–40 mm, distance tapered",
        intermediate_settles=0,
    )
    plan = Plan(times, q, np.asarray(target), 0.0, planner_info=[metadata])
    validate_plan(arm, plan, config)
    check_swept_obstacles(arm, q, info.get("obstacles_m", []))
    check_self_collision_path(arm, q)
    return plan


def main():
    """Switch executors without issuing hardware commands."""
    import argparse
    import json
    from pathlib import Path

    from .live_snapshot import atomic_bytes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--legacy", action="store_true")
    mode.add_argument("--enable", action="store_true")
    args = parser.parse_args()
    path = Path(args.config)
    data = path.read_bytes()
    config = json.loads(data.decode("utf-8"))
    config["can_continuous_transit"] = not args.legacy
    atomic_bytes(path.with_suffix(path.suffix + ".before-transit-switch"), data)
    atomic_bytes(path, (json.dumps(config, indent=2) + "\n").encode("utf-8"))
    print(
        "Legacy stop-and-go selected."
        if args.legacy
        else "Continuous transit selected."
    )
    print("Restart DeskBuddy to load the setting. No hardware commands sent.")


if __name__ == "__main__":
    main()
