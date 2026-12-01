"""Extract stationary hardware telemetry or reproduce the released residual fit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deskbuddy.learned.servo_residual import mapping_signature, train


def extract(jobs, config):
    poses, starts, deltas, groups = [], [], [], []
    count = 0
    signature = mapping_signature(config)
    for path in sorted(
        Path(jobs).glob("*/result.json"), key=lambda p: p.stat().st_mtime
    ):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            cfg = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
            if (
                not cfg.get("joint_mapping_verified")
                or mapping_signature(cfg) != signature
            ):
                continue
            trace = result.get("trace", [])
            if len(trace) < 20 or "initial_load_bias_deg" not in result:
                continue
            command = np.array([r["commanded_rad"] for r in trace])
            measured = np.array([r["observed_rad"] for r in trace])
            times = np.array([r["time_s"] for r in trace])
            initial = -np.asarray(result["initial_load_bias_deg"])
            if command.shape[1:] != (5,) or not np.isfinite(command).all():
                continue
            used = False
            for began in np.arange(0, max(times[-1] - 0.5, 0), 0.5):
                mask = (times >= began) & (times < began + 0.5)
                if mask.sum() < 10:
                    continue
                if (
                    np.rad2deg(np.ptp(command[mask], axis=0)).max() > 0.25
                    or np.rad2deg(np.ptp(measured[mask], axis=0)).max() > 0.4
                ):
                    continue
                bias = np.rad2deg(np.median(command[mask] - measured[mask], axis=0))
                if abs(bias).max() > 8 or abs(initial).max() > 8:
                    continue
                poses.append(np.median(measured[mask], axis=0))
                starts.append(measured[0])
                deltas.append(bias - initial)
                groups.append(count)
                used = True
            count += int(used)
        except (KeyError, ValueError, TypeError):
            continue
    if not count:
        raise ValueError("No usable stationary telemetry for this calibration")
    return dict(
        pose_rad=np.asarray(poses),
        start_rad=np.asarray(starts),
        delta_deg=np.asarray(deltas),
        group=np.asarray(groups),
        mapping_sha256=np.array(signature),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="runs/deskbuddy/servo-residual-v1/derived-data.npz"
    )
    parser.add_argument("--output", default="runs/deskbuddy/servo-residual-v1")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--jobs", default="runs/control/jobs")
    parser.add_argument("--config", default="configs/local.json")
    args = parser.parse_args()
    dataset = Path(args.dataset)
    if args.extract:
        if dataset.exists():
            raise ValueError("Use a fresh dataset path; existing data are preserved")
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        data = extract(args.jobs, config)
        dataset.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dataset, **data)
    if not dataset.exists():
        raise ValueError(
            "No local telemetry dataset. Run with --extract after collecting robot jobs, or supply --dataset."
        )
    with np.load(dataset, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    output = Path(args.output)
    report = train(data, output / "servo_residual.npz")
    report["dataset_sha256"] = hashlib.sha256(dataset.read_bytes()).hexdigest()
    report["checkpoint_sha256"] = hashlib.sha256(
        (output / "servo_residual.npz").read_bytes()
    ).hexdigest()
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
