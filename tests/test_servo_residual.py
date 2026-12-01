import numpy as np
import pytest

from deskbuddy.feedback_loop import run_feedback
from deskbuddy.learned.servo_residual import (
    FORMAT,
    ServoResidual,
    mapping_signature,
    train,
)
from deskbuddy.planning import Plan


def test_prior_is_anchored_and_bounded_and_wrong_calibration_is_rejected(tmp_path):
    model = ServoResidual(np.full((10, 5), 1000.0))
    np.testing.assert_array_equal(model.correction(np.ones(5), np.ones(5)), np.zeros(5))
    assert np.rad2deg(abs(model.correction(np.ones(5), np.zeros(5)))).max() <= 2
    config = dict(joint_signs=[1] * 5, joint_offsets_deg=[0] * 5)
    path = tmp_path / "model.npz"
    np.savez(
        path,
        format=np.array(FORMAT),
        weights_deg=np.zeros((10, 5)),
        mapping_sha256=np.array(mapping_signature(config)),
    )
    assert ServoResidual.load(path, config).weights.shape == (10, 5)
    with pytest.raises(ValueError, match="different joint calibration"):
        ServoResidual.load(path, dict(config, joint_offsets_deg=[1] * 5))


def plant(prior=None):
    time = [0.0]
    previous = [0.0]
    actual = np.zeros(5)
    goal = np.zeros(5)

    def clock():
        return time[0]

    def sleep(dt):
        time[0] += dt

    def read():
        nonlocal actual
        dt = time[0] - previous[0]
        previous[0] = time[0]
        # Pose-dependent load, with finite servo lag; no camera noise involved.
        equilibrium = goal - np.deg2rad(10 * np.sin(goal))
        actual += (equilibrium - actual) * (1 - np.exp(-dt / 0.03))
        return actual.copy()

    def write(command):
        nonlocal goal
        goal = command.copy()

    plan = Plan(
        np.array([0.0, 2.0]), np.deg2rad([[0] * 5, [4, 0, 0, 0, 0]]), np.zeros(3), 0.0
    )
    return run_feedback(
        plan,
        np.zeros(5),
        np.full(5, 10.0),
        read,
        write,
        lambda: goal.copy(),
        lambda: False,
        dict(command=np.zeros(5), reference=np.zeros(5)),
        lambda *a: None,
        250,
        clock,
        sleep,
        learned_feedforward=prior,
    )


def test_learned_feedforward_reduces_tracking_error_in_a_lagged_load_plant():
    weights = np.zeros((10, 5))
    weights[0, 0] = 10.0
    model = ServoResidual(weights)
    _, baseline, _, _ = plant()
    _, corrected, _, stats = plant(model.correction)

    def moving_error(trace):
        return np.mean(
            [
                abs(row["observed_rad"][0] - row["reference_rad"][0])
                for row in trace
                if row["time_s"] < 2
            ]
        )

    assert moving_error(corrected) < moving_error(baseline)
    prior = np.array([r["learned_feedforward_rad"] for r in corrected])
    np.testing.assert_array_equal(prior[0], np.zeros(5))
    assert np.rad2deg(abs(np.diff(prior, axis=0))).max() <= 3 / 250 + 1e-9
    assert stats["max_learned_correction_deg"] <= 2
    commands = np.array([r["commanded_rad"] for r in corrected])
    assert np.rad2deg(abs(np.diff(commands, axis=0))).max() <= 12 / 250 + 1e-9


def test_invalid_prior_falls_back_without_stopping_existing_feedback():
    _, trace, _, stats = plant(lambda *a: np.full(5, np.nan))
    assert "learned_feedforward_fallback" in stats
    assert trace and np.isfinite([r["commanded_rad"] for r in trace]).all()


def test_synthetic_training_and_whole_job_holdout_need_no_private_artifacts(tmp_path):
    rng = np.random.default_rng(17)
    q = rng.uniform(-1.0, 1.0, (100, 5))
    start = rng.uniform(-1.0, 1.0, (100, 5))
    weights = rng.normal(0, 0.2, (10, 5))
    from deskbuddy.learned.servo_residual import features

    data = dict(
        pose_rad=q,
        start_rad=start,
        delta_deg=(features(q) - features(start)) @ weights,
        group=np.repeat(np.arange(25), 4),
        mapping_sha256=np.array("synthetic"),
    )
    report = train(data, tmp_path / "synthetic.npz")
    assert report["heldout_model_mae_deg"] < report["heldout_baseline_mae_deg"]
    assert (
        sum(
            report["split"][key]
            for key in ("training_jobs", "validation_jobs", "test_jobs")
        )
        == 25
    )
