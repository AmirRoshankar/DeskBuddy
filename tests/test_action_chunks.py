import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deskbuddy.chunk_control import transit  # noqa: E402
from deskbuddy.learned.act_can import windows  # noqa: E402
from deskbuddy.learned.action_chunks import ACT, TemporalEnsemble, observation_vector  # noqa: E402


def test_chunks_align_by_time_and_never_blend_across_gripper_phases():
    ensemble = TemporalEnsemble(3)
    ensemble.add(10, np.array([[1] * 4, [2] * 4, [3] * 4]), "approach")
    ensemble.add(11, np.array([[4] * 4, [5] * 4, [6] * 4]), "approach")
    value = ensemble.at(11, "approach")
    assert np.all(value > 2) and np.all(value < 4)
    ensemble.add(12, np.full((3, 4), 0.1), "close")
    np.testing.assert_allclose(ensemble.at(12, "close"), 0.1)
    with pytest.raises(ValueError, match="expired"):
        ensemble.at(15, "close")


def test_training_windows_cannot_cross_phase_or_episode_boundaries():
    data = dict(
        actions=np.ones((5, 4)),
        observations=np.zeros((5, 20)),
        phases=np.array([0, 0, 1, 1, 1]),
        episode_id=np.array([0, 0, 0, 0, 1]),
    )
    _, mask = windows(data, 3)
    np.testing.assert_array_equal(mask[0], [True, False, False])
    np.testing.assert_array_equal(mask[2], [True, False, False])
    np.testing.assert_array_equal(mask[4], [False, False, False])


def test_act_posterior_has_gradients_and_padded_actions_are_ignored():
    torch.set_num_threads(1)
    model = ACT(horizon=3, width=32, latent=4)
    observation = torch.randn(2, 20)
    action = torch.randn(2, 3, 4)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    objective, _, _ = model.objective(observation, action, mask)
    objective.backward()
    assert torch.isfinite(objective)
    assert model.statistics.weight.grad.abs().sum() > 0
    # Prior inference is deterministic and needs no target action sequence.
    model.eval()
    with torch.inference_mode():
        a, _ = model(observation)
        b, _ = model(observation)
    torch.testing.assert_close(a, b)


def test_object_relative_observation_is_translation_invariant():
    sample = dict(
        hand_m=np.array([0.1, 0, 0.1]),
        can_m=np.array([0.05, 0, 0]),
        phase_goal_m=np.array([0.05, 0, 0.13]),
        opening_m=0.07,
        diameter_m=0.066,
        height_m=0.122,
        phase=0,
    )
    shifted = dict(sample)
    for key in ("hand_m", "can_m", "phase_goal_m"):
        shifted[key] = sample[key] + [0.25, -0.2, 0.03]
    np.testing.assert_allclose(
        observation_vector(sample), observation_vector(shifted), atol=1e-6
    )


def test_transit_reobserves_after_dropped_action_and_can_fall_back():
    reads, moves = [], []
    current = np.zeros(3)

    def observe():
        reads.append(current.copy())
        return current.copy()

    def move(target):
        moves.append(target.copy())
        return current.copy()  # command was dropped, actual state unchanged

    result = transit(
        observe,
        lambda s: np.r_[s["phase_goal_m"], 0.07],
        move,
        lambda: False,
        [0.03, 0, 0],
        {},
        0,
    )
    assert not result["complete"] and "progress" in result["reason"]
    assert len(reads) == 2 and len(moves) == 1
    assert np.linalg.norm(moves[0]) <= 0.008001


def test_stop_arriving_during_inference_prevents_a_command():
    stopped = [False]
    moves = []

    def predict(sample):
        stopped[0] = True
        return np.r_[sample["phase_goal_m"], 0.07]

    result = transit(
        lambda: np.zeros(3),
        predict,
        moves.append,
        lambda: stopped[0],
        [0.03, 0, 0],
        {},
        0,
    )
    assert result["stopped"] and not moves
