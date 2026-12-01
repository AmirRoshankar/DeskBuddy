"""Paired physical can trials: scheduling and observed-outcome reporting only.

This module never imports a robot driver or issues a motion command.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import DEFAULT
from .live_snapshot import atomic_bytes

CALIBRATION_KEYS = (
    "T_base_camera",
    "secondary_camera_calibration",
    "joint_offsets_deg",
    "joint_signs",
    "tool_offset_m",
    "table_z_m",
    "test_bed",
)


def calibration_digest(config):
    payload = {key: config.get(key) for key in CALIBRATION_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def controller_digest(config):
    keys = (
        "can_act_enabled",
        "can_continuous_transit",
        "can_continuous_approach",
        "max_joint_speed_deg_s",
        "control_hz",
        "discard_zone",
        "model_joint_limits_deg",
    )
    values = {key: config.get(key, DEFAULT.get(key)) for key in keys}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def save(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


def create_session(path, config, seed=20261130, paired=False):
    path = Path(path)
    if path.exists():
        raise ValueError("Session already exists; existing observations were preserved")
    orders = [True, False] * 3
    np.random.default_rng(seed).shuffle(orders)
    trials = []
    for pair, first in enumerate(orders):
        settings = (
            (first, not first)
            if paired
            else (bool(config.get("can_pregrasp_visual_alignment", True)),) * 2
        )
        for enabled in settings:
            trials.append(
                dict(
                    trial=len(trials) + 1,
                    pair=pair + 1,
                    position="ABC"[pair // 2],
                    fine_alignment=bool(enabled),
                    observed_outcome=None,
                )
            )
    session = dict(
        protocol="paired-pregrasp-alignment-v1"
        if paired
        else "observational-can-transfers-v1",
        seed=seed,
        planned_trials=12,
        calibration_sha256=calibration_digest(config),
        controller_sha256=controller_digest(config),
        success_definition="Observer confirms can lifted and released inside discard zone",
        timing_definition="Can-task worker start through return Home; excludes initial UI preview planning",
        fixed_controls=[
            "same can and opening orientation",
            "fixed cameras/calibration",
            "fixed discard zone",
            "same ACT/transit settings",
            "camera-pose tracking off",
            "up to five attempts",
        ],
        trials=trials,
    )
    save(path, session)
    return session


def record_trial(path, number, job, outcome, attempts=None, seconds=None, note=""):
    path, job = Path(path), Path(job)
    session = json.loads(path.read_text(encoding="utf-8"))
    trial = next((t for t in session["trials"] if t["trial"] == number), None)
    if trial is None:
        raise ValueError("Unknown trial number")
    if trial["observed_outcome"] is not None:
        raise ValueError("Trial already recorded; observation was preserved")
    if outcome not in ("success", "failure", "interrupted"):
        raise ValueError("Outcome must be observed success, failure, or interrupted")
    config_path = job / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not config.get("can_request"):
        raise ValueError("Selected job is not a can task")
    if calibration_digest(config) != session["calibration_sha256"]:
        raise ValueError("Calibration changed; start a new session")
    if controller_digest(config) != session["controller_sha256"]:
        raise ValueError(
            "Controller settings changed; keep the paired conditions fixed"
        )
    enabled = bool(config.get("can_pregrasp_visual_alignment", True))
    if session["protocol"].startswith("paired-") and enabled != trial["fine_alignment"]:
        raise ValueError("Job alignment setting does not match the scheduled condition")
    if config.get("live_paper_alignment"):
        raise ValueError("Turn off camera-pose tracking to keep calibration fixed")
    job_id = job.resolve().name
    if any(t.get("job_id") == job_id for t in session["trials"]):
        raise ValueError("Job already used by another trial")
    result_path = job / "result.json"
    result = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.exists()
        else {}
    )
    attempts = result.get("can_attempts") if attempts is None else attempts
    seconds = result.get("can_task_duration_s") if seconds is None else seconds
    if attempts is None and outcome == "success":
        raise ValueError("Provide the observed attempt count for a successful trial")
    if attempts is not None and (
        not isinstance(attempts, int) or not 0 <= attempts <= 5
    ):
        raise ValueError(
            "Attempt count must be from 0 to 5, or unknown for a failed trial"
        )
    if outcome == "success" and attempts == 0:
        raise ValueError("A successful pickup needs at least one attempt")
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("Elapsed time must be positive")
    trial.update(
        condition_verified=True,
        observed_outcome=outcome,
        attempts=attempts,
        elapsed_s=seconds,
        job_id=job_id,
        job_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        controller_reported_discard=bool(result.get("can_discard_completed")),
        home_completed=bool(result.get("home_completed")),
        alignment_evidence=result.get("pregrasp_alignment_evidence", []),
        note=note,
    )
    save(path, session)
    return session


def record_unlaunched(path, number, outcome, note):
    """Retain planning/launch failures instead of silently dropping them."""
    if outcome == "success" or not note.strip():
        raise ValueError(
            "An unlaunched trial needs a failure/interruption and a reason"
        )
    path = Path(path)
    session = json.loads(path.read_text(encoding="utf-8"))
    trial = next((t for t in session["trials"] if t["trial"] == number), None)
    if trial is None or trial["observed_outcome"] is not None:
        raise ValueError("Unknown or already recorded trial")
    trial.update(
        observed_outcome=outcome,
        attempts=0,
        elapsed_s=None,
        job_id=None,
        condition_verified=False,
        launch_failed=True,
        note=note,
    )
    save(path, session)
    return session


def summarize(session, include_conditions=False):
    conditions = {}
    for enabled in (False, True):
        trials = [
            t
            for t in session["trials"]
            if t["fine_alignment"] == enabled and t["observed_outcome"] is not None
        ]
        durations = [
            t["elapsed_s"]
            for t in trials
            if t["observed_outcome"] == "success" and t.get("elapsed_s") is not None
        ]
        successes = sum(t["observed_outcome"] == "success" for t in trials)
        conditions["alignment_on" if enabled else "alignment_off"] = dict(
            observed_trials=len(trials),
            successes=successes,
            success_rate=None if not trials else successes / len(trials),
            first_attempt_success_rate=None
            if not trials
            else sum(
                t["observed_outcome"] == "success" and t["attempts"] == 1
                for t in trials
            )
            / len(trials),
            first_attempt_successes=sum(
                t["observed_outcome"] == "success" and t["attempts"] == 1
                for t in trials
            ),
            interrupted=sum(t["observed_outcome"] == "interrupted" for t in trials),
            timed_successes=len(durations),
            median_successful_execution_s=None
            if not durations
            else float(np.median(durations)),
        )
    observed = sum(t["observed_outcome"] is not None for t in session["trials"])
    pairs = []
    for number in range(1, 7):
        pair = [t for t in session["trials"] if t["pair"] == number]
        if all(t["observed_outcome"] is not None for t in pair):
            pairs.append(number)
    trials = [t for t in session["trials"] if t["observed_outcome"] is not None]
    successes = sum(t["observed_outcome"] == "success" for t in trials)
    first = sum(
        t["observed_outcome"] == "success" and t["attempts"] == 1 for t in trials
    )
    durations = [
        t["elapsed_s"]
        for t in trials
        if t["observed_outcome"] == "success" and t.get("elapsed_s") is not None
    ]
    result = dict(
        protocol=session["protocol"],
        planned_trials=session["planned_trials"],
        observed_trials=observed,
        complete=observed == session["planned_trials"],
        success_definition=session["success_definition"],
        timing_definition=session["timing_definition"],
        successes=successes,
        success_rate=None if not observed else successes / observed,
        first_attempt_successes=first,
        first_attempt_success_rate=None if not observed else first / observed,
        interrupted=sum(t["observed_outcome"] == "interrupted" for t in trials),
        timed_successes=len(durations),
        median_successful_execution_s=None
        if not durations
        else float(np.median(durations)),
        note="All observed failures and interruptions remain in the denominator; no outcomes are inferred from controller completion.",
    )
    if include_conditions:
        result.update(conditions=conditions, completed_pairs=len(pairs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--session", required=True)
    init.add_argument("--config", default="configs/local.json")
    init.add_argument("--paired", action="store_true")
    record = commands.add_parser("record")
    record.add_argument("--session", required=True)
    record.add_argument("--trial", type=int, required=True)
    record.add_argument("--job")
    record.add_argument(
        "--outcome", choices=("success", "failure", "interrupted"), required=True
    )
    record.add_argument("--attempts", type=int)
    record.add_argument("--seconds", type=float)
    record.add_argument("--note", default="")
    report = commands.add_parser("report")
    report.add_argument("--session", required=True)
    report.add_argument("--output")
    report.add_argument("--by-condition", action="store_true")
    args = parser.parse_args()
    if args.command == "init":
        session = create_session(
            args.session,
            json.loads(Path(args.config).read_text(encoding="utf-8")),
            paired=args.paired,
        )
    elif args.command == "record" and args.job is None:
        session = record_unlaunched(args.session, args.trial, args.outcome, args.note)
    elif args.command == "record":
        session = record_trial(
            args.session,
            args.trial,
            args.job,
            args.outcome,
            args.attempts,
            args.seconds,
            args.note,
        )
    else:
        session = json.loads(Path(args.session).read_text(encoding="utf-8"))
    result = summarize(session, include_conditions=getattr(args, "by_condition", False))
    if args.command == "report" and args.output:
        save(args.output, result)
    print(json.dumps(result, indent=2))
    next_trial = next(
        (t for t in session["trials"] if t["observed_outcome"] is None), None
    )
    if next_trial:
        print(f"Next: trial {next_trial['trial']} | position {next_trial['position']}")


if __name__ == "__main__":
    main()
