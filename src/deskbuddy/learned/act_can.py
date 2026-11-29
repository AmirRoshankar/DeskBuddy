"""Generate MuJoCo sequences, train ACT, and evaluate matched closed-loop trials.

No cameras or serial imports. Synthetic teacher sequences are demonstrations;
none are human or real-robot demonstrations. Gripper/can physics is simulated,
while full SO-101 reachability remains a separate numerical validation task.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .action_chunks import ACT, ChunkPolicy, observation_vector
from .can_physics import BODY_FINGER, BODY_TRAVEL, rollout
from .data import check_budget


def noisy_observation(sample, rng, bias):
    sample = dict(sample)
    for key in ("hand_m", "can_m", "phase_goal_m"):
        sample[key] = np.asarray(sample[key]) + bias + rng.normal(0, 0.0005, 3)
    return sample


def generate(folder, seed_data=None, episodes=600, seed=101, profile="body"):
    folder = Path(folder)
    if (folder / "sequences.npz").exists():
        raise ValueError("Use a fresh ACT output folder")
    check_budget(folder, episodes * 100_000)
    folder.mkdir(parents=True, exist_ok=True)
    if profile == "rim":
        seed_data = Path(seed_data)
        with np.load(seed_data) as source:
            contexts, poses, groups = (
                source[k].copy() for k in ("contexts", "targets", "object_id")
            )
    else:
        contexts = poses = groups = None
    rng = np.random.default_rng(seed)
    observations, actions, phases, identities, episode_ids = [], [], [], [], []
    trials = []
    for episode in range(episodes):
        index = episode % (len(poses) if poses is not None else 300)
        if profile == "rim":
            diameter, _, height = contexts[index, :3] * 0.05
            pose = poses[index]
            offset = pose[:3] * 0.05 + rng.normal(0, [0.0005, 0.0005, 0.0003])
            opening = float(pose[7] * 0.05)
            quaternion = pose[3:7].tolist()
            identity = int(groups[index])
        else:
            object_rng = np.random.default_rng(seed + index * 1009)
            diameter = object_rng.uniform(0.060, 0.074)
            height = object_rng.uniform(0.115, 0.130)
            angle = rng.uniform(-np.pi, np.pi)
            offset = np.r_[
                rng.normal(0, 0.001, 2), max(0.002, 0.55 * height - BODY_FINGER[2])
            ]
            opening = diameter + 0.006
            quaternion = [0, float(np.cos(angle / 2)), float(np.sin(angle / 2)), 0]
            identity = index
        params = dict(
            diameter=float(diameter),
            height=float(height),
            offset=offset.tolist(),
            quaternion=quaternion,
            opening=opening,
            mass=float(rng.uniform(0.015, 0.4)),
            friction=float(rng.uniform(0.45, 1.1)),
            force=float(rng.uniform(2.5, 5.0)),
            approach=float(rng.uniform(0.025, 0.055)),
        )
        if profile == "body":
            params.update(
                finger=BODY_FINGER,
                travel=BODY_TRAVEL,
                approach=float(height - offset[2] + rng.uniform(0.02, 0.05)),
                initial_hand_offset=rng.uniform(
                    [-0.04, -0.04, 0], [0.04, 0.04, 0.03]
                ).tolist(),
                transfer_delta=rng.uniform([0.08, -0.06, 0], [0.16, 0.06, 0]).tolist(),
            )
        result = rollout(**params, record=True)
        trace = result.pop("trace")
        # One rigid frame translation per episode; no camera-frame/world-frame
        # mismatch in labels. Additional observation noise mimics localisation.
        translation = rng.uniform([-0.06, -0.06, 0], [0.06, 0.06, 0])
        bias = rng.normal(0, [0.0015, 0.0015, 0.001])
        if result["success"]:
            for item in trace:
                sample = dict(item["observation"])
                for key in ("hand_m", "can_m", "phase_goal_m"):
                    sample[key] = np.asarray(sample[key]) + translation
                observed = noisy_observation(sample, rng, bias)
                action = item["action"].copy()
                action[:3] += translation + bias
                action[:3] -= observed["can_m"]
                observations.append(observation_vector(observed))
                actions.append(action / [0.2, 0.2, 0.2, 0.08])
                phases.append(item["phase"])
                identities.append(identity)
                episode_ids.append(episode)
        trials.append(
            dict(episode=episode, object_id=identity, params=params, **result)
        )
    if not observations:
        raise ValueError("No successful physics sequences; inspect rollout assumptions")
    np.savez_compressed(
        folder / "sequences.npz",
        observations=np.float32(observations),
        actions=np.float32(actions),
        phases=phases,
        object_id=identities,
        episode_id=episode_ids,
    )
    report = dict(
        seed=seed,
        episodes=episodes,
        successes=sum(t["success"] for t in trials),
        frames=len(actions),
        seed_dataset_sha256=hashlib.sha256(seed_data.read_bytes()).hexdigest()
        if seed_data
        else None,
        profile=profile,
        representation="object_relative_v2",
        synthetic_only=True,
        human_demonstrations=0,
        motor_io=False,
        full_robot_simulated=False,
        control_hz=20,
        randomization=dict(
            mass_kg=[0.015, 0.4],
            friction=[0.45, 1.1],
            force_N=[2.5, 5.0],
            frame_bias_std_m=[0.0015, 0.0015, 0.001],
            independent_noise_std_m=0.0005,
        ),
        trials=trials,
    )
    (folder / "generation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}))


def windows(data, horizon):
    count = len(data["actions"])
    indices = np.arange(count)[:, None] + 1 + np.arange(horizon)
    clipped = np.minimum(indices, count - 1)
    valid = (
        (indices < count)
        & (data["episode_id"][clipped] == data["episode_id"][:, None])
        & (data["phases"][clipped] == data["phases"][:, None])
    )
    actions = data["actions"][clipped].copy()
    actions[:, :, :3] -= data["observations"][:, None, :3]
    actions[~valid] = 0
    return actions, valid


def train(folder, steps=2500, seed=101):
    folder = Path(folder)
    if (folder / "act.pt").exists():
        raise ValueError("Existing ACT checkpoint is preserved; use a new folder")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(folder / "sequences.npz") as d:
        data = {k: d[k].copy() for k in d.files}
    actions, valid = windows(data, 8)
    has_target = valid.any(axis=1)
    test = (data["object_id"] % 5 == 0) & has_target
    training = (data["object_id"] % 5 != 0) & has_target
    if not test.any() or not training.any():
        raise ValueError("Need disjoint train and held-out object IDs")
    model = ACT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
    tensors = [
        torch.as_tensor(a, device=device)
        for a in (data["observations"], actions, valid)
    ]
    train_ids = torch.as_tensor(np.flatnonzero(training), device=device)
    best = float("inf")
    for step in range(steps):
        indices = train_ids[torch.randint(len(train_ids), (64,), device=device)]
        objective, _, _ = model.objective(*(a[indices] for a in tensors))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if (step + 1) % 250 == 0 or step == steps - 1:
            model.eval()
            with torch.inference_mode():
                ids = np.flatnonzero(test)[:2048]
                prediction, _ = model(tensors[0][ids])
                error = (
                    (prediction - tensors[1][ids]).abs().mean(-1) * tensors[2][ids]
                ).sum() / tensors[2][ids].sum()
                score = float(error)
            if score < best:
                best = score
                torch.save(
                    dict(
                        task="can_act_state_v3",
                        horizon=8,
                        width=64,
                        latent=8,
                        state_dict=model.cpu().state_dict(),
                        seed=seed,
                        step=step + 1,
                        human_demonstrations=0,
                        observation_noise=True,
                        full_robot_simulated=False,
                    ),
                    folder / "act.pt",
                )
                model.to(device)
            model.train()
            print(
                json.dumps(dict(step=step + 1, heldout_normalized_l1=score)), flush=True
            )
    report = dict(
        seed=seed,
        steps=steps,
        device=device,
        parameters=sum(p.numel() for p in model.parameters()),
        train_frames=int(training.sum()),
        test_frames=int(test.sum()),
        heldout_normalized_l1=best,
        train_objects=sorted(set(data["object_id"][training].tolist())),
        test_objects=sorted(set(data["object_id"][test].tolist())),
        dataset_sha256=hashlib.sha256(
            (folder / "sequences.npz").read_bytes()
        ).hexdigest(),
        checkpoint_sha256=hashlib.sha256((folder / "act.pt").read_bytes()).hexdigest(),
        motor_io=False,
    )
    (folder / "training.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def evaluate(folder, trials=50):
    folder = Path(folder)
    torch.set_num_threads(1)
    generated = json.loads((folder / "generation.json").read_text())
    cases = [t for t in generated["trials"] if t["object_id"] % 5 == 0][:trials]
    outcomes = []
    for i, case in enumerate(cases):
        baseline = rollout(**case["params"])
        policy = ChunkPolicy(folder / "act.pt")
        rng = np.random.default_rng(5000 + i)
        bias = rng.normal(0, [0.0015, 0.0015, 0.001])

        def observe(sample):
            # Same coordinate shift applied to output; only independent noise
            # remains. This measures camera-frame robustness, not unknown bias
            # cancellation between an encoder and a camera.
            prediction = policy(noisy_observation(sample, rng, bias))
            prediction[:3] -= bias
            return prediction

        learned = rollout(**case["params"], policy=observe)
        policy = ChunkPolicy(folder / "act.pt")
        hybrid = rollout(
            **case["params"],
            policy=observe,
            policy_phases=(0, 5),
            refine_policy_phases=True,
        )
        outcomes.append(
            dict(
                object_id=case["object_id"],
                teacher=baseline,
                act=learned,
                hybrid=hybrid,
            )
        )
    report = dict(
        trials=len(cases),
        object_ids=sorted(set(c["object_id"] for c in cases)),
        teacher_successes=sum(o["teacher"]["success"] for o in outcomes),
        act_successes=sum(o["act"]["success"] for o in outcomes),
        act_pickups=sum(o["act"]["pickup"] for o in outcomes),
        hybrid_successes=sum(o["hybrid"]["success"] for o in outcomes),
        hybrid_definition="ACT on approach/transfer, numerical endpoint refinement and scripted contact/release",
        closed_loop=True,
        control_hz=20,
        real_robot_tested=False,
        full_robot_simulated=False,
        outcomes=outcomes,
    )
    (folder / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "outcomes"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "train", "evaluate"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--seed-data", type=Path)
    parser.add_argument("--profile", choices=["body", "rim"], default="body")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    if args.action == "generate":
        if args.profile == "rim" and args.seed_data is None:
            parser.error(
                "generate needs --seed-data with successful physics seed poses"
            )
        generate(args.folder, args.seed_data, args.episodes, profile=args.profile)
    elif args.action == "train":
        train(args.folder, args.steps)
    else:
        evaluate(args.folder, args.trials)


if __name__ == "__main__":
    main()
