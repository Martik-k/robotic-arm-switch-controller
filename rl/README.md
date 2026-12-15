# Robotic Arm Switch Controller — Reinforcement Learning & Closed-Loop Simulation

An autonomous control system for the 6-DOF **Indomitus** robotic arm designed for the **Maintenance Task (ERC 2026)**. It combines wrist-camera computer vision (**6-class YOLOv8n + Active 2-View Stereo Triangulation**) for 3D switch localization and **Soft Actor-Critic (SAC)** in MuJoCo for smooth, closed-loop switch manipulation.

## Approach
* **Perception:** Fine-tuned 6-class **YOLOv8n** (`../perception/models/best_sim.pt`) + active 2-view vertical wrist stereo & RANSAC wall-plane fitting (`src/perception_bridge.py`, `2.02 mm` mean 3D handle error).
* **Action:** Curriculum-trained **Cartesian SAC** specialists (`rotary`, `toggle`, `breaker`) in MuJoCo (`src/panel_env.py`), paired with `LatchedSwitchTracker` (`src/perception_wrapper.py`), minimum-jerk quintic transitions, and closed-loop YOLOv8n visual verification.

## Setup
Requirements: Linux (or WSL2 Ubuntu), Python 3.12, an NVIDIA GPU with CUDA support (for SAC training & fast YOLO rendering; evaluation also runs on CPU).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements/rl.txt   # from the repository root
pip install ultralytics opencv-python
```

All core RL versions in `requirements/rl.txt` are pinned (verified combination: metaworld 3.1.1, gymnasium 1.4.0, mujoco 3.3.0, stable-baselines3 2.9.0, torch with CUDA).

Verify the installation (from `rl/`):
```bash
python -c "import torch; print(torch.cuda.is_available())"   # expected: True
python -m scripts.check_wrapper                              # expected: "no warnings raised"
python -m scripts.check_panel_env                            # expected: "check_env ok" for every kind and stage
```

Scripts are run from the `rl/` directory as modules (`cd rl && python -m scripts.<name>`) or from the repo root (`MUJOCO_GL=egl python rl/scripts/<name>.py`). Scripts that render images or video use offscreen EGL rendering (`MUJOCO_GL=egl`).

## Usage

### Panel switch task (our arm + ERC panel)
`src/panel_env.py` is a Gymnasium environment with the team's Indomitus arm and the ERC maintenance panel, both taken from the rover repo ([indomitus-rover-core](https://github.com/UCUSpaceRobotics/indomitus-rover-core)). The agent must turn one target switch from one end of its travel to the other with the closed jaw, without moving the other switches.

```python
from src.envs import make_panel_env
env = make_panel_env(kind="toggle", stage=2, action_mode="cartesian")  # wrapped for SB3 (adds info["is_success"])
obs, info = env.reset(seed=0, options={"target": "panel_switch_4_joint"})  # target is optional
```

* **Task**: one policy per switch kind (`toggle`, `rotary`, `breaker`; `all` mixes them), trained through stages:

  | Stage | Targets | Start state | Panel pose noise | Arm start noise |
  |---|---|---|---|---|
  | 0 | one switch of the kind | fixed | none | none |
  | 1 | every switch of the kind | random end | none | ±0.03 rad |
  | 2 | every switch of the kind | random end | ±5 cm, ±0.2 rad yaw | ±0.08 rad |

* **Action** (`action_mode`):
  * `cartesian` (4, default): TCP displacement dx, dy, dz (up to 6 mm per step, 15 cm/s) and rotation about the gripper axis; damped least squares IK turns it into joint targets and keeps the gripper pointing into the panel. On the real arm this maps to MoveIt Servo (already set up in the rover repo). Learns much faster than joint actions.
  * `joint` (6): change of the 6 joint position targets.

  Commands pass through a first-order low-pass filter (applied = 0.5 × previous + 0.5 × new), like the Butterworth smoothing filter MoveIt Servo runs on the real arm (`arm_bringup/launch/arm.launch.py`). Joint targets move at most 0.04 rad per 0.04 s step (the arm's 1 rad/s command speed limit) and stay within 0.06 rad of the measured joint position: enough servo force to turn a switch, and no lag that is later made up with a lunge.
* **Observation** (34 + action size): normalized joint positions and velocities, TCP position and pointing direction, target handle position now and at the goal, switch progress, switch kind, panel normal, previous action. The layout is in the `src/panel_env.py` docstring.
* **Start**: `START_QPOS`, TCP 0.15 m in front of the panel centre with the gripper pointing into the panel (to be taught on the real arm as a "pre-panel" pose).
* **Reward**: potential-based shaping `0.99·φ(s') − φ(s)` with `φ = 10·(1 − tanh(3·d)) + 20·progress` (d: TCP to handle), + 50 on success, − penalties for action size and change, TCP acceleration (jerk), gripper twisting, motor torque relative to its limit, touching the panel body, self-collision and each newly disturbed switch (`RewardWeights`; `--action-rate-weight` and `--torque-weight` in `scripts.train_panel` raise the smoothness penalties).
* **Info**: `success`, `progress`, `distance`, `panel_contact`, `self_collision`, `disturbed`, `motor_torque` (N·m per joint, PD + gravity, as the real motors report) and `torque_ratio` (fraction of the motor limit).
* **Episode**: ends on success (switch past 90 % of its travel) or after 250 steps (10 s).
* **Workspace**: in Cartesian mode the TCP is kept in a box in front of the panel (±0.2 m across, up to 0.3 m from the face), which also suits the real arm as a safety limit.

Look at the scene in the interactive viewer (needs a display):
```bash
python -m scripts.view_scene                                    # move the arm with Control-panel sliders
python -m scripts.view_scene --mode scripted --kind all          # scripted controller flips switches
python -m scripts.view_scene --mode policy --model models/sac_cartesian_toggle_s2_smooth/best_model.zip --kind toggle
```

Train one stage (SAC on GPU), or the whole curriculum for all kinds in parallel until a deadline:
```bash
python -m scripts.train_panel --kind toggle --stage 0 --target-success 0.9
python -m scripts.train_panel --kind toggle --stage 1 --init models/sac_cartesian_toggle_s0/best_model.zip --until 07:30
python -m scripts.run_overnight --until 08:00     # progress: logs/overnight_status.json
tensorboard --logdir runs                         # rollout/success_rate, eval/success_rate
```

Evaluate a privileged model, or the scripted IK baseline, and save videos to `results/`:
```bash
python -m scripts.evaluate_panel --policy models/sac_cartesian_toggle_s2_smooth/best_model.zip --kind toggle --stage 2 --episodes 100 --video
python -m scripts.evaluate_panel --policy scripted --kind all --stage 2 --episodes 240
```

---

### Closed-Loop Perception + RL Integration & Multi-Switch Mission

To operate **without reading privileged panel or switch coordinates from MuJoCo**, we connect the onboard `"wrist"` camera directly to the Stage-2 Cartesian SAC specialists (`models/sac_cartesian_*_s2_*smooth/best_model.zip`):

1. **Active 2-View Wrist Stereo & Plane Fit (`src/perception_bridge.py`):**
   * Drives the arm between two fixed, panel-agnostic joint survey poses (`OBS_QPOS_HIGH` and `OBS_QPOS_LOW`) using a **minimum-jerk quintic trajectory** ($10\tau^3 - 15\tau^4 + 6\tau^5$, zero endpoint velocity and acceleration).
   * Runs 6-class `YOLOv8n` (`../perception/models/best_sim.pt`), triangulates 3D switch rays across the `16 cm` vertical baseline, fits a vertical wall plane via 2D $(X, Y)$ RANSAC + SVD, and computes 3D `handle_pos` and `handle_goal` for all 24 switches (`2.02 mm` mean 3D error, `0.50°` normal error).
2. **Latched Switch Tracking & Smooth Retract (`src/perception_wrapper.py`):**
   * Because the wrist camera is self-occluded when the jaw enters contact range (`< 8 cm`), `LatchedSwitchTracker` latches the stereo-triangulated 3D target and estimates lever travel progress kinematically along the switch's circular arc to populate the 38-D SAC observation vector.
   * After actuation, `safe_retract_from_panel` bleeds stored PD servo lead (`ctrl - qpos`) with a cosine ease before pulling straight out along `+panel_normal` with a cosine-bell velocity profile so the jaw never snaps or knocks flipped switches back.
3. **Autonomous Multi-Switch ERC Checklist Demo (`scripts/run_mission.py`):**
   * Scans the randomized Stage-2 panel once, automatically **SKIPS** switches already in their requested goal state, sequentially actuates mismatched Rotary and Toggle targets via their corresponding SAC specialists, performs a final 2-view YOLOv8n verification audit (with closed-loop retry capability), and records a `1.0×` real-time (`25 FPS`, `stride=1`) dual-camera HUD presentation video to [`results/videos/erc_multiswitch_mission_demo.mp4`](results/videos/erc_multiswitch_mission_demo.mp4).

```bash
# From repository root (or cd rl):
MUJOCO_GL=egl python rl/scripts/check_localization.py --episodes 25
MUJOCO_GL=egl python rl/scripts/run_closed_loop.py --episodes 20
MUJOCO_GL=egl python rl/scripts/benchmark_noise_ablation.py --episodes 30
MUJOCO_GL=egl python rl/scripts/run_mission.py
```

---

### Simulation model
`assets/indomitus/` is generated from the rover repo (MIT licence, commit in `SOURCE.txt`) and committed, so training needs neither ROS nor the rover repo. To regenerate it after the rover models change:
```bash
pip install -r ../requirements/assets.txt
python -m scripts.build_assets --rover-repo ../indomitus-rover-core   # or no argument: clones into .cache/
```
The script expands xacro to URDF, drops `ros2_control`/`gazebo` blocks and ArUco decals, decimates meshes to ≤ 8000 faces, `panel.stl` to 60k (MuJoCo's limit is 200k; `panel.stl` has 231k), and saves MJCF. `src/scene.py` then adds what the URDF does not carry or gets wrong for contact physics:

* the motor model of the real arm (rover repo `arm_macro.xacro` and `arm_hardware_interface`): PD position control with kp 500/500/500/400/400/350 and kd 5; torque limits 48 N·m (Steadywin, joints 0-2) and 18 N·m (Damiao wrist, 3-5; 9 N·m continuous); gravity compensation routed through the motors, so the reported torque includes the holding torque and the limit caps both; link and motor masses from the driver's gravity model (`kLinkMass`, `kMotorMass`) instead of the URDF placeholders; armature 0.05. The position target is ramped within each 40 ms step, like the driver's slew limiter;
* self-collision exclusions copied from the MoveIt SRDF (`indomitus_arm.srdf`);
* box collision shapes for the jaw fingertips and switch handles, measured from the STL vertices;
* explicit contact exclusions for panel/switch pairs;
* a bistable detent torque on the switches (`DETENT_TORQUE` in `src/panel_env.py`): toggle 0.3 N·m (~15 N at the handle), rotary main switch 1.0 N·m (~40 N), breaker 0.15 N·m (~10 N);
* breaker levers made usable (`[36°, 96°]` range, pivot moved 4 mm forward);
* panel placed 0.55 m in front of the arm (`−y`), 0.1 m above the mount.

Known limitations of the source models (worth fixing in the rover repo):
* switch positions on the board are placeholders (`panel_macro.xacro` says so);
* the 17 `panel_breaker_*` levers are 18 mm apart while the closed gripper jaw is 21 mm wide;
* the "toggle" switches rotate in the panel plane (joint axis = panel normal), like the rotary ones;
* the two `panel_socket_*` cylinders from the xacro are placeholders;
* arm link COMs are midpoint estimates; static holding torques measured on the real arm would calibrate them.

---

### Results

#### 0. Final evaluation: SAC vs scripted IK on the same 100 panel poses (`results/final_eval/`)

Stage 2, eval seeds 10000–10099 (not used in training), identical scene for both methods (checked per episode), deterministic SAC, 95% Wilson intervals, **1 training seed per kind** (spread between training runs not measured). Full table with McNemar tests, times and contacts: `results/final_eval/summary.md`.

| Switch kind | SAC | Scripted IK | Paired (McNemar): SAC only / IK only | Time to flip, SAC (median) |
|---|---|---|---|---|
| rotary | 100% [96–100] | 25% [18–34] | 75 / 0, p < 1e-20 | 1.62 s |
| toggle | 100% [96–100] | 49% [39–59] | 51 / 0, p < 1e-15 | 1.50 s |
| breaker | 55% [45–64] | 35% [26–45] | 33 / 13, p = 0.0045 | 2.68 s |

* **Breakers depend on direction:** SAC lifts a breaker lever in 55/56 episodes (98%) but pushes it down in 0/44; the scripted IK pushes down in 12/44 (27%), so pushing down is physically possible and the SAC policy simply never learned it. The 21 mm gripper vs 18 mm breaker pitch explains the panel contacts (59% of SAC episodes), not the whole failure.
* **Compute per 40 ms control step** (`results/final_eval/latency.json`, CPU): SAC forward pass 1.4 ms (p95 1.9 ms), Cartesian IK 0.27 ms. Camera rendering, YOLO and the full camera-to-motion loop are not included.
* **Charts** (`results/plots/`): `sac_vs_scripted.png`, `breaker_by_direction.png`, `cartesian_vs_joint.png` (toggle stage 0: 40k vs 560k env steps to ≥ 90% success, one run each), `curriculum_curves.png`.

Reproduce (from `rl/`; the curve export needs the local run folders, its output CSV is committed):

```bash
python -m scripts.final_eval                 # ~3 min: results/final_eval/episodes.csv
python -m scripts.summarize_final_eval       # summary.md / summary.json from episodes.csv only
python -m scripts.measure_step_latency       # latency.json
python -m scripts.export_training_curves --runs-dir models --runs-dir ~/rl_models_archive
python -m scripts.plot_final_eval            # results/plots/*.png
```

#### 1. Privileged Stage-2 Specialist SAC Policies vs. Scripted IK (60 episodes each, `results/overnight_summary.md`)

| Switch kind | Oracle SAC success | Closed-Loop Vision + SAC | Scripted IK (Privileged) | RL time to flip | RL TCP speed (95th pct.) |
|---|---|---|---|---|---|
| **toggle (5)** | **1.00** | **0.95** (0.00 disturb) | 0.53 | ~1.5 s | 0.22 m/s |
| **rotary (2)** | **1.00** | **1.00** (0.00 disturb) | 0.20 | ~1.6 s | 0.23 m/s |
| **breaker (17)** | **0.48** | **0.25** (with YOLO retry) | 0.42 | ~2.4 s | 0.16 m/s |

* **Motor torques** stay well inside limits (median peak ≤ 18 N·m on 48 N·m base joints and ≤ 7 N·m on 18 N·m wrist joints).
* **3D Localization Sensitivity (`results/localization_noise_ablation.json`, `results/localization_noise_vs_rl_success.png`):** Stage-2 SAC maintains **96.7% (rotary)** and **93.3% (toggle)** success at `2.0 mm` 3D error (matching our `2.02 mm` 2-view wrist stereo), dropping to `13.3%` at `15 mm` on rotary and `10.0%` at `25 mm` on toggle — explaining why monocular box-size depth (`15.5–56.1 mm` error) is insufficient without active stereo triangulation.
* **Multi-Switch ERC Mission Demo (`results/mission_summary.json`, `results/videos/erc_multiswitch_mission_demo.mp4`):** Completes `4/4` checklist goals (`Rotary #1 -> ON`, `Rotary #2 -> OFF [SKIP]`, `Toggle #2 -> ON`, `Toggle #4 -> OFF`) on a shifted/rotated Stage-2 panel with **`24/24` switches localized**, **`0` disturbed neighbor switches**, and **`13.04 mm/frame` max fingertip motion** at `25 FPS` (`1.0×` real-time).

![Closed-Loop Vision + RL Results and 3D Error Sensitivity](results/localization_noise_vs_rl_success.png)

## AI Usage
AI coding assistants (Google Gemini / Antigravity and Claude Code) were used during development to assist with:
1. Refactoring boilerplate data-generation, evaluation, and Matplotlib visualization scripts (`generate_sim_dataset.py`, `build_sim_presentation_assets.py`, `run_mission.py`).
2. Prototyping the 2-view wrist-stereo ray triangulation, RANSAC vertical-wall plane fitting, and minimum-jerk quintic trajectory smoothing utilities (`perception_bridge.py`, `perception_wrapper.py`).
3. Polishing Markdown documentation and formatting benchmark tables.

**Verification Methodology:** Every AI-assisted component was rigorously validated against ground-truth physics and held-out data: Gymnasium API compliance and torque limits were checked via `check_panel_env.py`; synthetic bounding boxes were verified directly against MuJoCo `mjOBJ_GEOM` pixel segmentation masks; 3D stereo coordinates were audited against true MuJoCo handle positions across 600 switches (`2.02 mm` mean error); and closed-loop switch actuation was verified against both held-out YOLOv8n visual audits and ground-truth MuJoCo joint angles (`qpos`) across 60 randomized Stage-2 episodes and frame-by-frame trajectory continuity checks.

## Contribution Statement
* **Marko Pasternak:** dataset collection and annotation, 2-class & 6-class YOLOv8n perception pipeline, 3D stereo perception-to-RL bridge, closed-loop mission demo and perception benchmarks.
* **Marta Kosiv:** MuJoCo Indomitus + ERC panel physics modeling, Cartesian/joint Gymnasium environment, SAC curriculum training and evaluation, documentation.
* **Solomiia Hadiichuk:** reward shaping and state/action space design, PPO/SAC robustness experiments, evaluation auditing and documentation.

All participants agree with this distribution of responsibilities.
