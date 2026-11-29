"""Offline robust grasp ranking under genuine grasp-to-can pose errors.

GraspTwin-inspired Monte Carlo evaluation, not its Bayesian optimizer.
Every candidate sees the same randomised mass/friction/force/error trials.
This sandbox uses a free gripper; an SO-101 route still needs IK validation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .can_physics import BODY_FINGER, BODY_TRAVEL, rollout


def compare(output, trials=50, uncertainty=0.003, seed=111):
    rng = np.random.default_rng(seed)
    cases = [
        dict(
            mass=float(rng.uniform(0.015, 0.4)),
            friction=float(rng.uniform(0.45, 1.1)),
            force=float(rng.uniform(2.5, 5.0)),
            error=rng.normal(0, [uncertainty, uncertainty, uncertainty / 2]).tolist(),
        )
        for _ in range(trials)
    ]
    candidates = []
    for fraction in (0.45, 0.55, 0.65):
        outcomes = []
        for case in cases:
            offset = (
                np.array([0, 0, fraction * 0.12222 - BODY_FINGER[2]]) + case["error"]
            )
            result = rollout(
                0.066,
                0.12222,
                offset,
                [0, 1, 0, 0],
                0.074,
                mass=case["mass"],
                friction=case["friction"],
                force=case["force"],
                finger=BODY_FINGER,
                travel=BODY_TRAVEL,
                approach=0.12222 - offset[2] + 0.03,
            )
            outcomes.append(result)
        successes = sum(o["success"] for o in outcomes)
        # Wilson lower bound avoids promoting a pose on one lucky sample.
        n, z = len(outcomes), 1.96
        rate = successes / n
        lower = (
            rate
            + z * z / (2 * n)
            - z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
        ) / (1 + z * z / n)
        candidates.append(
            dict(
                height_fraction=fraction,
                successes=successes,
                trials=n,
                lower_95_wilson=float(lower),
                outcomes=outcomes,
            )
        )
    report = dict(
        seed=seed,
        uncertainty_std_m=uncertainty,
        cases=cases,
        candidates=candidates,
        selected_height_fraction=max(candidates, key=lambda c: c["lower_95_wilson"])[
            "height_fraction"
        ],
        paired_randomization=True,
        full_robot_simulated=False,
        motor_io=False,
        real_robot_tested=False,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            dict(
                selected=report["selected_height_fraction"],
                candidates=[
                    {k: v for k, v in c.items() if k != "outcomes"} for c in candidates
                ],
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/deskbuddy/robust-can/comparison.json")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--uncertainty", type=float, default=0.003)
    args = parser.parse_args()
    if args.trials < 2 or not 0 <= args.uncertainty <= 0.02:
        parser.error("Use at least two trials and uncertainty in [0, 0.02] metres")
    compare(args.output, args.trials, args.uncertainty)


if __name__ == "__main__":
    main()
