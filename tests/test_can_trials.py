import json

import pytest

from deskbuddy.can_trials import (
    create_session,
    record_trial,
    record_unlaunched,
    summarize,
)


def fixture(tmp_path):
    path = tmp_path / "session.json"
    config = dict(
        T_base_camera=None,
        can_request={"grasp_mode": "hole"},
        live_paper_alignment=False,
    )
    session = create_session(path, config, paired=True)
    return path, config, session


def job(tmp_path, config, enabled, name="job1", result=None):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(dict(config, can_pregrasp_visual_alignment=enabled))
    )
    (folder / "result.json").write_text(
        json.dumps(
            result
            or dict(can_attempts=1, can_task_duration_s=30, can_discard_completed=True)
        )
    )
    return folder


def test_balanced_pairs_and_no_outcomes_invented(tmp_path):
    path, config, session = fixture(tmp_path)
    trials = session["trials"]
    assert len(trials) == 12 and sum(t["fine_alignment"] for t in trials) == 6
    for index in range(0, 12, 2):
        assert trials[index]["position"] == trials[index + 1]["position"]
        assert trials[index]["fine_alignment"] != trials[index + 1]["fine_alignment"]
    report = summarize(session, include_conditions=True)
    assert report["observed_trials"] == 0 and not report["complete"]
    assert report["conditions"]["alignment_on"]["success_rate"] is None
    with pytest.raises(ValueError, match="already exists"):
        create_session(path, config)


def test_human_failure_overrides_controller_success_and_duplicates_are_rejected(
    tmp_path,
):
    path, config, session = fixture(tmp_path)
    enabled = session["trials"][0]["fine_alignment"]
    folder = job(tmp_path, config, enabled)
    session = record_trial(path, 1, folder, "failure")
    trial = session["trials"][0]
    assert (
        trial["controller_reported_discard"] and trial["observed_outcome"] == "failure"
    )
    report = summarize(session, include_conditions=True)["conditions"][
        "alignment_on" if enabled else "alignment_off"
    ]
    assert report["observed_trials"] == 1 and report["success_rate"] == 0
    with pytest.raises(ValueError, match="already recorded"):
        record_trial(path, 1, folder, "success")


def test_wrong_condition_and_changed_calibration_are_rejected(tmp_path):
    path, config, session = fixture(tmp_path)
    enabled = session["trials"][0]["fine_alignment"]
    folder = job(tmp_path, config, not enabled)
    with pytest.raises(ValueError, match="setting"):
        record_trial(path, 1, folder, "success")
    changed = dict(config, table_z_m=0.02)
    folder = job(tmp_path, changed, enabled, name="job2")
    with pytest.raises(ValueError, match="Calibration changed"):
        record_trial(path, 1, folder, "success")


def test_failed_launch_counts_and_has_no_fabricated_duration(tmp_path):
    path, _, _ = fixture(tmp_path)
    session = record_unlaunched(path, 1, "failure", "No reachable preview")
    assert summarize(session, include_conditions=True)["observed_trials"] == 1
    assert session["trials"][0]["elapsed_s"] is None
    with pytest.raises(ValueError):
        record_unlaunched(path, 2, "success", "no robot job")


def test_missing_failed_worker_report_can_be_logged_with_observed_attempts(tmp_path):
    path, config, session = fixture(tmp_path)
    enabled = session["trials"][0]["fine_alignment"]
    folder = job(tmp_path, config, enabled)
    (folder / "result.json").unlink()
    session = record_trial(path, 1, folder, "interrupted", attempts=1)
    summary = summarize(session, include_conditions=True)["conditions"][
        "alignment_on" if enabled else "alignment_off"
    ]
    assert summary["interrupted"] == 1 and summary["success_rate"] == 0
    assert summary["timed_successes"] == 0


def test_overall_report_does_not_expose_condition_breakdown(tmp_path):
    path, _, _ = fixture(tmp_path)
    session = record_unlaunched(path, 1, "failure", "planning failed")
    result = summarize(session)
    assert result["observed_trials"] == 1 and result["successes"] == 0
    assert result["success_rate"] == 0 and result["first_attempt_success_rate"] == 0
    assert "conditions" not in result and "completed_pairs" not in result


def test_default_schedule_keeps_settings_constant(tmp_path):
    session = create_session(
        tmp_path / "overall.json", dict(can_pregrasp_visual_alignment=True)
    )
    assert session["protocol"] == "observational-can-transfers-v1"
    assert all(trial["fine_alignment"] for trial in session["trials"])


def test_failed_trial_can_preserve_unknown_attempts_instead_of_inventing_a_count(
    tmp_path,
):
    path, config, session = fixture(tmp_path)
    enabled = session["trials"][0]["fine_alignment"]
    folder = job(tmp_path, config, enabled)
    (folder / "result.json").unlink()
    session = record_trial(path, 1, folder, "failure")
    assert session["trials"][0]["attempts"] is None
    assert summarize(session)["observed_trials"] == 1
    assert summarize(session)["successes"] == 0
