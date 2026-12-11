# Robotic Arm Switch Controller

An autonomous control system for a 6-DOF robotic arm designed for the Maintenance Task (ERC 2026). It combines computer vision (YOLO) for object localization and reinforcement learning (RL) for precise switch manipulation on a control panel.

## Approach
* **Perception:** YOLO family models (YOLO-MS) for bounding box detection and switch state classification.
* **Action:** RL agent (PPO/SAC) in the MuJoCo environment for continuous control of joint angles.

## Setup
Requirements: Linux, Python 3.12, an NVIDIA GPU with a driver supporting CUDA 13 (for SAC; PPO runs on CPU).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements/rl.txt   # from the repository root
```

All versions in `requirements/rl.txt` are pinned (verified combination: metaworld 3.1.1, gymnasium 1.4.0, mujoco 3.3.0, stable-baselines3 2.9.0, torch 2.14.1 with CUDA 13).

Verify the installation:
```bash
python -c "import torch; print(torch.cuda.is_available())"   # expected: True
python -m scripts.check_wrapper                              # expected: "no warnings raised"
python -m scripts.check_panel_env                            # expected: "check_env ok" for every kind and stage
```

Scripts are run from the `rl/` directory as modules (`cd rl && python -m scripts.<name>`); paths below (`models/`, `results/`, `assets/`) are relative to `rl/`. Scripts that render images or video use offscreen EGL rendering (`MUJOCO_GL=egl`).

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
* **Reward**: potential-based shaping `0.99·φ(s') − φ(s)` with `φ = 10·(1 − tanh(3·d)) + 20·progress` (d: TCP to handle), + 50 on success, − penalties for action size and change, TCP acceleration (jerk), gripper twisting, motor torque relative to its limit, touching the panel body, self-collision and each newly disturbed switch (`RewardWeights`; `--action-rate-weight` and `--torque-weight` in `scripts.train_panel` raise the smoothness penalties). Only getting closer and turning the switch pay, so hovering at the handle earns nothing and no bonus for speed is needed. Earlier versions got this wrong twice: a per-step reach reward taught the agent to hover, and a bonus per step saved taught it to lunge at the handle.
* **Info**: `success`, `progress`, `distance`, `panel_contact`, `self_collision`, `disturbed`, `motor_torque` (N·m per joint, PD + gravity, as the real motors report) and `torque_ratio` (fraction of the motor limit).
* **Episode**: ends on success (switch past 90 % of its travel) or after 250 steps (10 s).
* **Workspace**: in Cartesian mode the TCP is kept in a box in front of the panel (±0.2 m across, up to 0.3 m from the face), which also suits the real arm as a safety limit.

Look at the scene in the interactive viewer (needs a display):
```bash
python -m scripts.view_scene                                    # move the arm with Control-panel sliders
python -m scripts.view_scene --mode scripted --kind all          # scripted controller flips switches
python -m scripts.view_scene --mode policy --model models/sac_cartesian_toggle_s2/best_model.zip --kind toggle
```
Key `3` shows the collision shapes (red) and sites, key `1` hides the visual meshes. Double-click a switch handle, then Ctrl + right drag to turn it by hand.

Train one stage (SAC on GPU), or the whole curriculum for all kinds in parallel until a deadline:
```bash
python -m scripts.train_panel --kind toggle --stage 0 --target-success 0.9
python -m scripts.train_panel --kind toggle --stage 1 --init models/sac_cartesian_toggle_s0/best_model.zip --until 07:30
python -m scripts.run_overnight --until 08:00     # progress: logs/overnight_status.json
tensorboard --logdir runs                         # rollout/success_rate, eval/success_rate
```
`run_overnight` trains the toggle, rotary and breaker specialists through stages 0 → 1 → 2. It moves on early once eval success reaches 90 %, and uses higher smoothness penalties in stage 2. It also trains a joint-action run on toggle stage 0 for comparison. At the end it evaluates every specialist against the scripted baseline and writes `results/overnight_summary.md`. It also saves videos and `results/showcase_<kind>.mp4`, the smoothest successful episode of the best specialist.

Evaluate a model, or the scripted IK baseline, and save videos to `results/`:
```bash
python -m scripts.evaluate_panel --policy models/sac_cartesian_toggle_s2/best_model.zip --kind toggle --stage 2 --episodes 100 --video
python -m scripts.evaluate_panel --policy scripted --kind all --stage 2 --episodes 240
```
The report also lists the mean action change (smoothness) and the peak motor torque per joint against the motor limits.

**Scripted baseline** (`src/scripted.py`): Jacobian IK that places the jaw beside the handle and pushes it along its arc, in joint-action mode. It reads privileged simulator state, so it is a reference point rather than a solution; it shows that every switch can be flipped by the arm. Its success rates per kind are in `results/overnight_summary.md`. Its torque peaks often hit the wrist limit: most of these are the jaw pressing against the forearm (self-collision) during the approach, which the RL reward penalizes.

### Simulation model
`assets/indomitus/` is generated from the rover repo (MIT licence, commit in `SOURCE.txt`) and committed, so training needs neither ROS nor the rover repo. To regenerate it after the rover models change:
```bash
pip install -r ../requirements/assets.txt
python -m scripts.build_assets --rover-repo ../indomitus-rover-core   # or no argument: clones into .cache/
```
The script expands xacro to URDF, drops `ros2_control`/`gazebo` blocks and ArUco decals, decimates meshes to ≤ 8000 faces, `panel.stl` to 60k (MuJoCo's limit is 200k; `panel.stl` has 231k), and saves MJCF. `src/scene.py` then adds what the URDF does not carry or gets wrong for contact physics:

* the motor model of the real arm (rover repo `arm_macro.xacro` and `arm_hardware_interface`): PD position control with kp 500/500/500/400/400/350 and kd 5; torque limits 48 N·m (Steadywin, joints 0-2) and 18 N·m (Damiao wrist, 3-5; 9 N·m continuous); gravity compensation routed through the motors, so the reported torque includes the holding torque and the limit caps both; link and motor masses from the driver's gravity model (`kLinkMass`, `kMotorMass`) instead of the URDF placeholders; armature 0.05. The position target is ramped within each 40 ms step, like the driver's slew limiter;
* self-collision exclusions copied from the MoveIt SRDF (`indomitus_arm.srdf`);
* box collision shapes for the jaw fingertips and switch handles, measured from the STL vertices. Convex hulls of the curved finger meshes are much larger than the fingers and trapped the levers;
* the URDF collision geoms of the panel, switches and fingers are deleted and replaced by boxes on the visible surfaces. The URDF panel box starts 23 mm in front of the face: it would half-bury the levers in contacts and, since it is drawn in the viewer, it visually swallows the switch flanges;
* explicit contact exclusions for panel/switch pairs. The panel base is welded to the world, so MuJoCo's parent-child filter does not apply;
* a bistable detent torque on the switches: a real switch snaps to the nearer end, while the URDF has friction only. The torques are **estimates** (`DETENT_TORQUE` in `src/panel_env.py`): toggle 0.3 N·m (~15 N at the handle), rotary main switch 1.0 N·m (~40 N), breaker 0.15 N·m (~10 N). Measure the real panel and replace them;
* breaker levers made usable. `MCB_1P.stl` is only the lever; the breaker bodies are molded into `panel.stl`. With the URDF range [0°, 60°] the lever is folded inside the body for most of its travel. Here it swings ±30° around horizontal ([36°, 96°]) and the pivot is moved 4 mm forward, so the lever sticks out of its slot like a real MCB lever;
* panel placed 0.55 m in front of the arm (the arm's "front" is −y), 0.1 m above the mount: from there every switch is reachable with the gripper pointing into the panel and ≥ 0.5 rad from the joint limits (at 0.45 m the elbow hits its limit; the values from `arm_gazebo.launch.py`, 0.9 m, are at the edge of the workspace).

Known limitations of the source models (worth fixing in the rover repo):
* switch positions on the board are placeholders (`panel_macro.xacro` says so);
* the 17 `panel_breaker_*` levers are hidden in their slots with the URDF joint range (fixed here, see above);
* the "toggle" switches rotate in the panel plane (joint axis = panel normal), like the rotary ones;
* the two `panel_socket_*` cylinders from the xacro are placeholders next to the socket that is already molded into `panel.stl`;
* arm link masses and inertias in the URDF are placeholders. The driver's values used here are better, but the link COMs are midpoint estimates; static holding torques measured on the real arm in a few poses would calibrate them.

### Results
Specialist SAC policies with Cartesian actions, evaluated on stage 2 (randomized panel pose and arm start, 60 episodes each). The scripted baseline runs in the same, smoothed environment. Full numbers, learning curves and torque peaks: `results/overnight_summary.md`.

| Switch kind | RL success | Scripted IK | RL time to flip | RL TCP speed (95th pct.) |
|---|---|---|---|---|
| toggle (5) | **1.00** | 0.53 | ~1.5 s | 0.22 m/s |
| rotary (2) | **1.00** | 0.20 | ~1.6 s | 0.23 m/s |
| breaker (17) | **0.48** | 0.42 | ~2.4 s (successful episodes) | 0.16 m/s |

* Motor torques stay well inside the limits (median peak ≤ 18 N·m on the 48 N·m joints and ≤ 7 N·m on the 18 N·m wrist).
* Before the smoothing changes above, the toggle policy flipped in 0.9 s by lunging at the handle (a third of its commands at full scale). Now it takes about 1.5 s along a smooth path. `results/showcase_rotary.mp4` shows the smoothest successful episode from two cameras.
* Cartesian vs joint actions (toggle, stage 0): 90 % eval success after 40k steps with Cartesian actions and 560k with joint actions.
* What made training work: scripted demonstrations in the SAC replay buffer before training (no success in 170k steps without them, solved in 40-80k with them), the workspace box, and potential-based shaping. Breakers learned best when started from the toggle policy.
* Breakers remain the weak point. Their levers are 18 mm apart while the closed jaw is 21 mm wide, so the jaw often touches the breaker bodies (43 % of episodes) or a neighbour (20 %). A narrower pusher tool would likely help more than further training.

## AI Usage
(Describe the AI tools used for code generation, refactoring, literature search, text writing, or data generation, and how you verified the results).

## Contribution Statement
* **Marko Pasternak:** dataset collection and annotation, development of the control element recognition system.
* **Marta Kosiv:** modeling, evaluation, documentation.
* **Solomiia Hadiichuk:** modeling, evaluation, documentation.

All participants agree with this distribution of responsibilities.