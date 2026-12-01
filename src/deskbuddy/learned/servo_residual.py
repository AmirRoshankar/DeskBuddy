"""Learn a bounded pose-dependent servo bias prior from real encoder telemetry.

Pure NumPy inference; no robot API and no dependency on Torch at execution.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "deskbuddy-servo-residual-v1"
MAX_CORRECTION_DEG = 2.0


def mapping_signature(config):
    payload = [config.get("joint_signs"), config.get("joint_offsets_deg")]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def features(q):
    q = np.asarray(q, float)
    if q.shape[-1] != 5 or not np.isfinite(q).all():
        raise ValueError("Servo prior needs five finite joint angles")
    return np.concatenate([np.sin(q), np.cos(q)], axis=-1)


class ServoResidual:
    def __init__(self, weights):
        self.weights = np.asarray(weights, float)
        if self.weights.shape != (10, 5) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid learned servo weights")

    @classmethod
    def load(cls, path, config):
        if str(path) == "bundled":
            path = Path("runs/deskbuddy/servo-residual-v1/servo_residual.npz")
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != FORMAT:
                raise ValueError("Unknown servo model format")
            if str(data["mapping_sha256"]) != mapping_signature(config):
                raise ValueError("Servo model uses a different joint calibration")
            return cls(data["weights_deg"])

    def correction(self, reference, initial_reference):
        # Anchor at the measured starting hold: no initial target jump.
        degrees = (features(reference) - features(initial_reference)) @ self.weights
        return np.deg2rad(np.clip(degrees, -MAX_CORRECTION_DEG, MAX_CORRECTION_DEG))


def job_mae(error, groups, selected):
    return float(
        np.mean(
            [error[groups == group, :4].mean() for group in np.unique(groups[selected])]
        )
    )


def train(data, output):
    """Chronological whole-job split; alpha chosen on validation jobs only."""
    q, start, target, groups = (
        np.asarray(data[k]) for k in ("pose_rad", "start_rad", "delta_deg", "group")
    )
    count = int(groups.max()) + 1
    if count < 20:
        raise ValueError(
            "Need at least 20 independent jobs for chronological validation"
        )
    first, second = int(count * 0.7), int(count * 0.85)
    training, validation, test = (
        groups < first,
        (groups >= first) & (groups < second),
        groups >= second,
    )
    x = features(q) - features(start)
    baseline = abs(target)
    candidates = []
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        weights = np.linalg.solve(
            x[training].T @ x[training] + alpha * np.eye(10),
            x[training].T @ target[training],
        )
        error = abs(
            np.clip(x @ weights, -MAX_CORRECTION_DEG, MAX_CORRECTION_DEG) - target
        )
        candidates.append((job_mae(error, groups, validation), alpha, weights))
    validation_mae, alpha, weights = min(candidates, key=lambda row: row[0])
    error = abs(np.clip(x @ weights, -MAX_CORRECTION_DEG, MAX_CORRECTION_DEG) - target)
    heldout = np.unique(groups[test])
    differences = np.array(
        [
            (baseline[groups == group, :4] - error[groups == group, :4]).mean()
            for group in heldout
        ]
    )
    draws = np.random.default_rng(101).integers(
        len(differences), size=(10000, len(differences))
    )
    interval = np.percentile(differences[draws].mean(axis=1), [2.5, 97.5])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        format=np.array(FORMAT),
        weights_deg=weights,
        mapping_sha256=data["mapping_sha256"],
    )
    before, after = job_mae(baseline, groups, test), job_mae(error, groups, test)
    return dict(
        task="pose-dependent servo bias-change prediction",
        model="ridge on sine/cosine joint features",
        learned_parameters=50,
        stable_windows=len(q),
        independent_jobs=count,
        split=dict(
            training_jobs=first,
            validation_jobs=second - first,
            test_jobs=count - second,
            method="chronological whole jobs; no frame-level split",
        ),
        regularization=alpha,
        validation_mae_deg=validation_mae,
        heldout_baseline_mae_deg=before,
        heldout_model_mae_deg=after,
        relative_mae_reduction_percent=100 * (before - after) / before,
        job_bootstrap_improvement_95ci_deg=interval.tolist(),
        bootstrap_resamples=10000,
        metric="equal weight per job; MAE over four positioning joints",
        heldout_per_joint_baseline_deg=baseline[test].mean(axis=0).tolist(),
        heldout_per_joint_model_deg=error[test].mean(axis=0).tolist(),
        correction_bound_deg=MAX_CORRECTION_DEG,
        limitation="Retrospective prediction on recorded holds, not a causal hardware test or measured task-success improvement",
        motor_io=False,
    )


def main():
    """Configure the opt-in prior; never opens a motor port."""
    import argparse

    from ..live_snapshot import atomic_bytes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enable", "disable", "status"))
    parser.add_argument("--config", default="configs/local.json")
    args = parser.parse_args()
    path = Path(args.config)
    original = path.read_bytes()
    config = json.loads(original.decode("utf-8"))
    if args.action != "disable":
        cls_model = ServoResidual.load(
            config.get(
                "servo_residual_checkpoint",
                "runs/deskbuddy/servo-residual-v1/servo_residual.npz",
            ),
            config,
        )
        assert cls_model.weights.shape == (10, 5)
    if args.action != "status":
        config["learned_servo_compensation"] = args.action == "enable"
        atomic_bytes(path.with_suffix(path.suffix + ".before-servo-switch"), original)
        atomic_bytes(path, (json.dumps(config, indent=2) + "\n").encode())
    print(
        "Learned servo compensation: "
        + ("ON" if config.get("learned_servo_compensation") else "OFF")
    )
    print(
        "2 degree bound, 3 degrees/second prior slew; existing feedback and checks remain active."
    )
    print("Configuration only; no hardware commands. Restart the UI after a change.")


if __name__ == "__main__":
    main()
