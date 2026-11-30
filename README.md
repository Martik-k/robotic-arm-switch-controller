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
pip install -r requirements.txt
```

All versions in `requirements.txt` are pinned (verified combination: metaworld 3.1.1, gymnasium 1.4.0, mujoco 3.3.0, stable-baselines3 2.9.0, torch 2.14.1 with CUDA 13).

Verify the installation:
```bash
python -c "import torch; print(torch.cuda.is_available())"   # expected: True
python -m scripts.check_wrapper                              # expected: "no warnings raised"
python -m scripts.check_panel_env                            # expected: "check_env ok" for levels 0-3
```

Scripts are run from the repository root as modules (`python -m scripts.<name>`). Scripts that render images or video use offscreen EGL rendering (`MUJOCO_GL=egl`).

## Usage

### Panel switch task (our arm + ERC panel)
`src/panel_env.py` is a Gymnasium environment with the team's Indomitus arm and the ERC maintenance panel, both taken from the rover repo ([indomitus-rover-core](https://github.com/UCUSpaceRobotics/indomitus-rover-core)). The agent must turn one target switch from one end of its travel to the other with the closed jaw, without moving the other switches.

```python
from src.envs import make_panel_env
env = make_panel_env(level=2)                       # wrapped for SB3 (adds info["is_success"])
obs, info = env.reset(seed=0, options={"target": "panel_switch_4_joint"})  # target is optional
```

* **Action** (6): change of the 6 arm joint position targets, in [-1, 1] × 0.04 rad per 0.04 s step (= the 1 rad/s URDF velocity limit). The real arm is also position-controlled (`forward_position_controller`), so the action maps to hardware directly.
* **Observation** (40): normalized joint positions and velocities, TCP position and pointing direction, target handle position now and at the goal, switch progress, switch kind (toggle / rotary / breaker), panel normal, previous action. The full layout is in the `src/panel_env.py` docstring.
* **Reward**: reach (`1 - tanh(10·d)`) + 4 × progress + 20 on success − penalties for action size, jerk (action change), motor torque relative to its limit, touching the panel body, self-collision and disturbing other switches (`RewardWeights`).
* **Info**: `success`, `progress`, `distance`, `panel_contact`, `self_collision`, `disturbed`, `motor_torque` (N·m per joint, PD + gravity, as the real motors report) and `torque_ratio` (fraction of the motor limit).
* **Episode**: terminates on success (switch past 90 % of its travel); truncated after 250 steps (10 s).

Look at the scene in the interactive viewer (needs a display):
```bash
python -m scripts.view_scene                              # move the arm with Control-panel sliders
python -m scripts.view_scene --mode scripted --level 4    # watch the scripted controller flip switches
python -m scripts.view_scene --mode policy --model models/sac_level0_seed0/best_model.zip
```
Key `3` shows the collision shapes (red) and sites, key `1` hides the visual meshes. Double-click a switch handle, then Ctrl + right drag to turn it by hand.

Curriculum levels (`LEVELS` in `src/panel_env.py`):

| Level | Targets | Start state | Panel pose noise | Arm start noise |
|---|---|---|---|---|
| 0 | toggle 3 (centre) | fixed | none | none |
| 1 | toggle 3 | random end | ±4 cm, ±0.15 rad yaw | ±0.05 rad |
| 2 | 5 toggles | random end | ±4 cm, ±0.15 rad yaw | ±0.05 rad |
| 3 | 5 toggles + 2 rotary | random end | ±5 cm, ±0.2 rad yaw | ±0.08 rad |
| 4 | all 24: + 17 breakers | random end | ±5 cm, ±0.2 rad yaw | ±0.08 rad |

Train (SAC on GPU, PPO on CPU), then continue on the next level from the best model:
```bash
python -m scripts.train --algo sac --level 0 --steps 300000
python -m scripts.train --algo sac --level 1 --steps 500000 --init models/sac_level0_seed0/best_model.zip
tensorboard --logdir runs        # rollout/success_rate, eval/success_rate
```

Evaluate a model, or the scripted IK baseline, and save videos to `results/`:
```bash
python -m scripts.evaluate --policy models/sac_level1_seed0/best_model.zip --level 1 --episodes 100 --video
python -m scripts.evaluate --policy scripted --level 3 --episodes 140
```
The report also lists the peak motor torque per joint against the motor limits.

**Scripted baseline** (`src/scripted.py`): Jacobian IK that places the jaw beside the handle and pushes it along its arc. It reads privileged simulator state, so it is a reference point rather than a solution. It shows that every switch can be flipped by the arm. Success rate: level 0 1.00, level 1 0.92, level 3 0.76 (140 episodes), level 4 0.55 (240 episodes; breakers 0.46, and the jaw always touches the breaker bodies, because the 21 mm wide fingertip has to work 1 mm in front of them between levers 18 mm apart). Its torque peaks often hit the wrist limit: most of these are the jaw pressing against the forearm (self-collision) while the IK approaches, which the RL reward penalizes.

### Simulation model
`assets/indomitus/` is generated from the rover repo (MIT licence, commit in `SOURCE.txt`) and committed, so training needs neither ROS nor the rover repo. To regenerate it after the rover models change:
```bash
pip install -r requirements-assets.txt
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
* panel placed 0.45 m in front of the arm (the arm's "front" is −y). The values from `arm_gazebo.launch.py` put it at the edge of the workspace (0.9 m).

Known limitations of the source models (worth fixing in the rover repo):
* switch positions on the board are placeholders (`panel_macro.xacro` says so);
* the 17 `panel_breaker_*` levers are hidden in their slots with the URDF joint range (fixed here, see above);
* the "toggle" switches rotate in the panel plane (joint axis = panel normal), like the rotary ones;
* the two `panel_socket_*` cylinders from the xacro are placeholders next to the socket that is already molded into `panel.stl`;
* arm link masses and inertias in the URDF are placeholders. The driver's values used here are better, but the link COMs are midpoint estimates; static holding torques measured on the real arm in a few poses would calibrate them.

## AI Usage
(Describe the AI tools used for code generation, refactoring, literature search, text writing, or data generation, and how you verified the results).

## Contribution Statement
* **Marko Pasternak:** dataset collection and annotation, development of the control element recognition system.
* **Marta Kosiv:** modeling, evaluation, documentation.
* **Solomiia Hadiichuk:** modeling, evaluation, documentation.

All participants agree with this distribution of responsibilities.