"""Receding-horizon task-space transit; callbacks own checked motor I/O."""

import numpy as np


def transit(
    observe, predict, move, stopped, goal, context, phase, max_steps=80, step_limit=None
):
    """Use fresh state every iteration and keep a validated fallback possible.

    Only free-space transit belongs here. Closing, insertion, pickup decisions
    and release remain phase-machine actions. ``move`` must validate the whole
    arm and held can, and return actual achieved position.
    """
    goal = np.asarray(goal, float)
    trace = []
    previous = None
    for index in range(max_steps):
        if stopped():
            return dict(
                complete=False, stopped=True, reason="operator stopped", trace=trace
            )
        current = np.asarray(observe(), float)
        distance = float(np.linalg.norm(goal - current))
        if distance <= 0.003:
            return dict(complete=True, stopped=False, trace=trace)
        if previous is not None and distance >= previous - 0.0001:
            return dict(
                complete=False,
                stopped=False,
                reason="ACT transit made no measured progress",
                trace=trace,
            )
        sample = dict(context, hand_m=current, phase_goal_m=goal, phase=phase)
        action = np.asarray(predict(sample), float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("Invalid ACT transit output")
        delta = action[:3] - current
        length = float(np.linalg.norm(delta))
        limit = 0.008 if step_limit is None else float(step_limit(distance))
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid transit step limit")
        delta *= min(1, limit / max(length, 1e-12), distance / max(length, 1e-12))
        if delta @ (goal - current) <= 0 or length < 0.0001:
            return dict(
                complete=False,
                stopped=False,
                reason="ACT proposal did not advance toward the phase goal",
                trace=trace,
            )
        # Do not issue an action if Stop arrived during inference/validation.
        if stopped():
            return dict(
                complete=False, stopped=True, reason="operator stopped", trace=trace
            )
        achieved = np.asarray(move(current + delta), float)
        if achieved.shape != (3,) or not np.isfinite(achieved).all():
            raise ValueError("Invalid measured ACT motion feedback")
        trace.append(
            dict(
                iteration=index,
                remaining_m=distance,
                commanded_m=float(np.linalg.norm(delta)),
                achieved_m=float(np.linalg.norm(achieved - current)),
            )
        )
        previous = distance
    return dict(
        complete=False,
        stopped=False,
        reason="ACT transit iteration budget",
        trace=trace,
    )
