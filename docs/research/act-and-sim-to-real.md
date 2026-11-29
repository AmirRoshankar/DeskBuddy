# Action chunks and robust can transfer

DeskBuddy now has a compact **state-based ACT** experiment and an optional hybrid transit controller. iMF proposes grasp poses; ACT proposes short motion sequences; numerical IK and whole-arm checks connect them to the arm. Contact, pickup verification and release remain explicit task phases. No human or real-robot demonstrations are used for training.

## What changed

- iMF reachability search can continue through all 32 sampled directions within its time budget, rather than stopping after three failed approaches.
- Body grasping tries multiple contact heights when the first posture is unreachable. The observed can base stays fixed throughout that search.
- Pregrasp candidates include an extra clearance option based on a configurable position-uncertainty estimate, without expanding physical joint or workspace limits.
- **ACT transit chunks** enables an experimental approach/transfer controller. Every command starts from fresh encoder feedback, has an 8 mm maximum task-space step, and passes whole-arm and carried-can checks. Failed progress returns to a newly planned numerical route from the measured pose. It does not replay the original path from its start.
- **Track camera alignment** uses live RGB paper features to maintain small camera-pose corrections while the arm is idle. It uses no depth and does not move the arm.

Both options are off by default and appear in the can-task sidebar after restarting the UI. Enabling an option does not start a reach. Existing grasp actions still start through their normal controls. The new hardware adapter has not been physically evaluated.

## ACT formulation

This is a small transformer CVAE, following the chunk prediction idea in [ACT](https://tonyzhaozh.github.io/aloha/), rather than the full multi-image LeRobot policy. Inputs are object-relative hand position, jaw opening, phase goal, can dimensions and task phase; the canonical can-origin slots are zero. A 64-wide transformer with two encoder and two decoder layers uses an eight-dimensional latent. It has 238,228 parameters.

The decoder predicts eight future XYZ residuals and jaw openings, starting at the **next** control tick. The simulation control period is 50 ms, giving a 0.4-second horizon. Training uses masked L1 reconstruction, a KL penalty and an auxiliary prior reconstruction loss. At inference the latent is zero. Overlapping predictions for the same tick are temporally ensembled, favoring newer observations. Phase transitions clear the ensemble, so stale opening commands cannot dilute closure or release. Training windows cannot cross phases or episodes.

The live hybrid uses only the spatial proposal during free-space approach and transfer. It preserves geometric contact and gripper logic, followed by the existing visual alignment and numerical refinement. Its achieved hardware update rate depends on checked motion execution; the simulation's 20 Hz policy rate is not a measured hardware rate.

## Simulation data and results

The body-grasp run generated 1,500 MuJoCo episodes over 300 can identities. Of these, 1,483 teacher episodes completed pickup, transfer and drop; their sequences supplied 74,150 recorded frames. Failure outcomes are retained in the generation report. Whole object identities are held out: 240 for training and 60 for evaluation. Future-action masking leaves 49,770 training windows and 12,516 test windows.

Randomization covers can diameter/height, 15–400 g mass, friction 0.45–1.1, 2.5–5 N simulated finger force, start offsets, transfer destinations, observation noise and coordinate-frame translations. Common frame translations test invariance; they do not represent an unknown FK-to-camera bias. Training uses AdamW, learning rate 0.0003, batch 64 and 15,000 steps on CUDA, seed 101. No existing checkpoint is overwritten.

On 100 fixed evaluation episodes from the held-out can identities:

| Controller | Complete simulated transfers |
| --- | ---: |
| Geometric teacher | 100/100 |
| ACT controlling every phase | 4/100 |
| ACT transit + numerical refinement + scripted contact | 92/100 |

The hybrid restores much of the teacher's performance, but ACT has not improved on the teacher in this test. It remains experimental. The simulated hybrid applies endpoint refinement; the live adapter additionally enforces whole-arm geometry and can fall back to a replanned numerical transit. These are different execution systems, not a hardware success-rate estimate.

In a separate paired uncertainty test, body contacts at 45%, 55% and 65% of can height completed 93, 94 and 94 of 100 simulated transfers respectively. Every candidate used the same randomized physics and **3 mm standard-deviation grasp-position errors**. Wilson lower bounds are recorded for ranking; this is Monte Carlo robustness testing, not a guarantee. The simulator models a free gripper and rigid can, not the complete SO-101 or measured finger compliance. These body-grasp results use a different experiment from the earlier rim-grasp study.

## Live calibration support

Start with saved camera/paper alignment and a fixed sheet. The tracker follows distributed features from a reference RGB frame, checks forward/backward optical flow, fits a RANSAC homography, then estimates the camera pose from known paper coordinates. Three consistent estimates are required. Poor support, occlusion, resolution changes and large pose changes are rejected. Tiny changes are ignored to avoid repeatedly invalidating previews.

Accepted updates change session camera extrinsics and paper image coordinates only while idle; pending target previews are cleared. They do not change robot joint zeros, tool offsets or paper world coordinates. Moving the paper itself is indistinguishable from camera movement, so the sheet must remain fixed. A new camera view or an inaccurate baseline still needs **Calibrate views**. The live report is included in the snapshot's `live_alignment` field.

## Setup improvements

1. **Rigid mounts and a rigid board.** Clamp both cameras and the base. Tape the A4 sheet onto a flat board so its geometry cannot slide or curl.
2. **More distinct paper features.** With markers, draw small high-contrast squares/crosses distributed around all four edges, plus an asymmetric corner identifier. Keep most outside the can/arm's usual occlusion area. Record their measured positions if using them as absolute calibration correspondences. The live tracker can use ordinary ink features; they are not automatically encoded fiducials.
3. **Mark a rigid part of the gripper.** Put a small contrasting mark on the fixed jaw/body and measure its offset from the actual contact point. A mark on the moving jaw changes position when the gripper opens and cannot use a fixed tip offset.
4. **Check elevated geometry.** Use a rigid block of measured height with a distinct top mark to check both views above the paper plane. This checks height projection, rather than relying on a flat sheet alone.
5. **Improve capture tolerance.** Try thin, firm rubber pads for body grasps, then remeasure the jaw opening and pad geometry. Start with an empty can. Confirm the servo supply rating and voltage under load; do not substitute the controller board's voltage marking for the servo rating.

If printing becomes available, a measured [ChArUco board](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html) supports intrinsic/distortion calibration; [AprilTags](https://github.com/AprilRobotics/apriltag) provide identifiable reference markers. Hand-drawn colored marks help tracking but do not replace correctly encoded tags.

## Reproduce without hardware

```bash
python -m pip install -e ".[flow,simulation]" opencv-python
python -m deskbuddy.learned.act_can generate --folder runs/deskbuddy/act-can-body-v3 --episodes 1500
python -m deskbuddy.learned.act_can train --folder runs/deskbuddy/act-can-body-v3 --steps 15000
python -m deskbuddy.learned.act_can evaluate --folder runs/deskbuddy/act-can-body-v3 --trials 100
python -m deskbuddy.learned.robust_can --trials 100 --uncertainty 0.003
```

Choose a fresh folder when reproducing an existing run. Generation, training, evaluation and robustness testing have no camera or motor interface. Checkpoints, sequences, reports and fingerprints stay under ignored `runs/deskbuddy/`; the compact published record is [here](results/act-can-summary.json).

## Research behind the choices

- [ACT / ALOHA](https://tonyzhaozh.github.io/aloha/): transformer CVAE action chunks and temporal ensembling. [LeRobot's ACT guide](https://huggingface.co/docs/lerobot/act) is the reference for a future full image-conditioned integration.
- [GraspTwin, September 2026](https://arxiv.org/abs/2609.30543): evaluate grasp proposals under randomized physics. DeskBuddy adapts Monte Carlo evaluation; it does not implement the paper's foundation model or Bayesian optimizer.
- [Real2Worlds2Real, November 23, 2026](https://arxiv.org/abs/2611.31098): improve simulated world diversity and use execution feedback to refine data generation. This motivates varied starts, destinations and physical parameters rather than only clean successful examples.
- [SyncTwin, revised November 6, 2026](https://arxiv.org/abs/2601.09920): keep the estimated world synchronized with visual observations. DeskBuddy's paper-plane tracker is a much smaller maintenance mechanism, not a reconstruction of the full system.

The next model milestone is better closed-loop recovery from perturbed states, followed by a full-arm simulation with measured fingers and actuator dynamics. Hardware evaluation must establish whether either improves real pickup/discard success.
