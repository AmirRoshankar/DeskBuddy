# DeskBuddy

[![Tests](https://github.com/AmirRoshankar/DeskBuddy/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/AmirRoshankar/DeskBuddy/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Robot](https://img.shields.io/badge/robot-SO--101-F46D67)

**One-step flow matching for robot motion planning, tested on a desktop arm.**

Can one-step Improved MeanFlow (iMF) propose useful collision-free paths? DeskBuddy compares learned planners with RRT and connects vision, numerical IK and feedback control to an SO-101 can pickup-and-discard task.

## Demo

[![Can pickup, transfer and discard — latest successful run, 10× speed, no audio](docs/assets/success-preview.gif)](https://raw.githubusercontent.com/AmirRoshankar/DeskBuddy/master/docs/assets/success.mp4)

[Watch the latest successful transfer](https://raw.githubusercontent.com/AmirRoshankar/DeskBuddy/master/docs/assets/success.mp4) · **10× speed · 23.37 seconds**. The complete 3:53.7 recording is accelerated without cuts.

**Main findings**

- **Planning:** one-step iMF gives 86.2% valid proposals versus 69.2% for MLP on the same 500 held-out problems; four candidates reach 97.6%.
- **Control:** ACT plus numerical refinement completes 92/100 toy simulated transfers, versus 4/100 for ACT alone and 100/100 for the scripted teacher.
- **Hardware:** phase-specific feedback combines a precise incremental approach with continuous transport in the recorded can pickup and discard.

## What improved the physical result

**Separate precision approach from transit.** Short, checked feedback steps approach the can; a continuous, smoothed trajectory transports it to the discard zone. Numerical IK and whole-arm checks validate joint targets. Encoder feedback corrects tracking, and webcam alignment refines the final approach.

Can and pour-opening detection update together from fresh RGB observations; the marker clears when either is no longer visible. The grasp places the jaws across the opening and lid edge. It closes, lifts, verifies pickup, transfers, releases and returns Home; confirmed misses permit up to five attempts. This phase-specific hybrid improved observed approach behavior in live testing. The video demonstrates hardware performance; the percentages below are offline results.

I built the shared-data planner benchmark and the perception-to-control pipeline: paired-camera calibration, numerical IK, whole-arm checks and visual refinement on the SO-101. I adapted flow-matching and ACT into object-relative proposals, fitted a servo-error model from real telemetry, and used simulation and physical testing to decide which parts should be learned and which should remain explicit.

```mermaid
flowchart LR
    RGB["RGB cameras · learned detection"] --> Scene["Object and goal geometry"]
    Scene --> Learned["Learned path/action proposals"]
    Scene --> Grasp["Pour-hole grasp geometry"]
    Learned --> Check["Numerical IK + whole-arm checks"]
    Grasp --> Check
    Check --> Execute["Phase-specific controller"]
    Execute --> Arm["SO-101"]
    Arm -->|"Encoder and RGB feedback"| Execute
```


## Planning results

![Held-out planner trajectories](docs/assets/trajectory-learning.png)

All methods use **500 held-out problems** from **20 layout families**, including **245 blocked direct routes**. Training/validation: 8,000/1,000 generated RRT paths. Validity checks every segment of a 32-point tool-proxy path against inflated 2D obstacles before fallback.

| Planner | Valid path | Valid when direct route blocked | Median total planning, ms |
| --- | ---: | ---: | ---: |
| RRT-Connect | 100.0% | 100.0% | 0.94 |
| MLP | 69.2% | 37.6% | 0.71 |
| FM · 8 evaluations | 73.4% | 47.8% | 1.06 |
| MF · 1 evaluation | 81.8% | 62.9% | 0.63 |
| iMF · 1 evaluation | 86.2% | 72.7% | 0.64 |

Four iMF candidates reach **97.6%** valid paths. iMF exceeds MF by **4.4 percentage points**; the paired layout-family bootstrap gives a **95% interval of 2.8–6.2 pp** over 10,000 resamples. Three fresh training seeds give **85.3% ± 0.2 pp** for one-candidate iMF and **69.3% ± 0.8 pp** for MLP; ± denotes sample standard deviation.

Timings use one CPU thread and include generation, checking and RRT fallback, excluding perception and actuation. These proxy results are distinct from whole-arm planning: iMF solved 0/31 blocked cases in the harder joint-space experiment. [Benchmark records](docs/research/results/planner-comparison.json) · [Training-seed records](docs/research/results/training-seeds.json).

## Training and control

**No human motion or grasp demonstrations.** Planning and grasp models use generated paths, procedural grasp geometry and MuJoCo simulation; object detection uses pretrained YOLO. The servo model below learns from automated robot telemetry. MLP directly predicts paths; FM and iMF generate paths from noise conditioned on start, goal and obstacles. Numerical IK calculates joint angles.

Separate grasp experiments train iMF on 10,000 synthetic rim examples, and ACT on eight-action sequences from **1,500 randomized MuJoCo episodes**. Simulation includes gravity, friction, contact and varied can mass. The simulator models the gripper and can, not the complete SO-101.

![Held-out ACT, hybrid control and scripted-teacher comparison](docs/assets/act-comparison.png)

The hybrid uses ACT for transit and numerical endpoint refinement with scripted contact/release. All three rows use 100 held-out toy trials. [Simulation results (JSON)](https://github.com/AmirRoshankar/DeskBuddy/blob/master/docs/research/results/act-can-summary.json).

A separate physics-trained rim checkpoint completed 6/246 simulated pick-and-drops versus 3/246 for geometric training. These experiments guide development; they are separate from the RGB pour-hole procedure in the demo. The demonstrated pour-hole grasp is geometric control, not a learned grasp policy. Learned models propose paths/actions; numerical IK, pickup verification, retry rules and release remain explicit control logic.

## Learning the arm's tracking bias

Even with accurate cameras, servo load changes with arm pose. I fitted a **50-parameter residual model** to predict that change from joint angles, anchored at the measured starting hold. Its coefficients come from encoder telemetry, not hand-written compensation values.

Training uses **908 stationary windows from 156 robot runs**, split chronologically into **109 training, 23 validation and 24 test runs**. Entire runs stay together. Regularization is chosen on validation data.

| Held-out bias-change prediction | MAE, degrees |
| --- | ---: |
| Reuse starting bias | 1.106 |
| Learned pose-dependent bias | **1.033** |

That is **6.5% lower prediction error**, weighting each run equally across four positioning joints. The whole-run bootstrap interval for the improvement is **0.023–0.128°**. This is retrospective prediction evidence, not a measured increase in grasp success.

The controller can add the prediction as a feed-forward prior, bounded to **2°** and slewed at **3°/s**. Encoder feedback and motion checks remain active. It is opt-in pending a matched physical test; `python -m deskbuddy.learned.servo_residual enable` enables it for the next UI session, and `disable` restores the existing controller.

Robot telemetry, calibration values and fitted weights remain local. The training code can fit the same model to a robot's own logged jobs; synthetic tests verify fitting and controller integration without hardware:

```bash
python scripts/train_servo_residual.py --extract
```

## Hardware

![Desktop setup](docs/assets/setup-photo.webp)

SO-101 with STS3215 servos; Logitech Brio webcam above the monitor; RealSense D435 on the left mount; marked A4 workspace. The discard zone is selected in the UI. RGB drives detection and alignment; depth provides auxiliary scene geometry.

Align the cameras to the marked paper and known-height references. **Recalibrate** then captures matching jaw-tip points across varied poses, with live spread guidance and two check poses. Accept the paired fits. **Select tip** only starts feature tracking.

## Run

Python 3.12+. Windows-first hardware UI; Linux offline experiments and Tk preview. CI covers Ubuntu and Windows; macOS is untested.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
python -m deskbuddy demo --headless --output runs/offline
python -m deskbuddy demo
```

For hardware, install `.[camera,robot,perception]`, configure a private `configs/local.json` from [the example](configs/local.example.json), then double-click **Start DeskBuddy.cmd**. Optional extras: `[flow,viz]` for learning and plots; `[simulation]` for MuJoCo.

The can approach defaults to the incremental executor (`can_continuous_approach: false`); transport uses `can_continuous_transit: true`. To restore incremental execution for both, run `python -m deskbuddy.continuous_transit --legacy` and restart the UI. Local calibration, recordings and weights stay out of Git.

Clamp the base, keep the workspace clear and support the arm before **Disable**, which releases torque. **Stop** interrupts motion while retaining hold; **Enable** holds the current pose.

## Reproduce

```bash
python -m pip install -e ".[dev,flow,simulation]" opencv-python
python scripts/build_planner_comparison.py --reproduce
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m pytest -q
```

Reproduction downloads checksummed checkpoints/data and reruns the CPU benchmark and bootstrap under `runs/deskbuddy/reproduction/`, without hardware access. Sampling seed: 1729; training seeds: 20261125–20261127. [Artifact manifest](models/manifest.json).

### Physical comparison

The physical trial series covers 12 tasks across three fixed can positions. Keep cameras, calibration, can orientation and controller settings fixed. An observer confirms pickup and release inside the discard zone. Reports show overall task success and first-attempt success; failures and interruptions stay in the denominator. Raw job records preserve the settings used for each run.

```bash
python -m deskbuddy.can_trials init --session runs/can-trials/session.json
python -m deskbuddy.can_trials record --session runs/can-trials/session.json --trial 1 --job runs/control/jobs/JOB_ID --outcome success
python -m deskbuddy.can_trials report --session runs/can-trials/session.json
```

Reports separate first-attempt success, success within five attempts and successful-task median execution time. Scheduling and reporting never command the robot.

## References

[MeanFlow](https://arxiv.org/abs/2505.13447) · [Improved MeanFlow](https://arxiv.org/abs/2512.02012) · [ACT](https://tonyzhaozh.github.io/aloha/) · [LeRobot](https://github.com/huggingface/lerobot) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [YOLOE](https://arxiv.org/abs/2503.07465) · [SORT](https://arxiv.org/abs/1602.00763) · [OMPL](https://ompl.kavrakilab.org/) · [MIT Underactuated Robotics](https://underactuated.csail.mit.edu/)

[Apache-2.0](LICENSE). Third-party model and dependency terms are retained in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
