# Autonomous Robotic Arm Switch Controller

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLO-v8n-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.3+-orange.svg)](https://mujoco.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.9+-green.svg)](https://github.com/DLR-RM/stable-baselines3)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end autonomous perception and control system for the 6-DOF **Indomitus** robotic arm competing in the **Maintenance Task** at the **European Rover Challenge (ERC 2026)**. The system couples real-time computer vision (**Ultralytics YOLOv8n** + **Active 2-View Wrist Stereo Triangulation**) for 3D switch localization and ON/OFF state classification with continuous deep reinforcement learning (**Cartesian Soft Actor-Critic (SAC)** in **MuJoCo**) for smooth, closed-loop multi-switch panel manipulation using **zero privileged simulator coordinates**.

> **Ukrainian Catholic University (UCU)**  
> Faculty of Applied Sciences — Department of Computer Sciences  
> Course: *Artificial Intelligence* (Semester Project, Fall 2026)  
> Team: **Marta Kosiv**, **Solomiia Hadiichuk**, **Marko Pasternak**  
> Repository: [github.com/Martik-k/robotic-arm-switch-controller](https://github.com/Martik-k/robotic-arm-switch-controller)

![Autonomous Multi-Switch ERC Maintenance Mission — Before vs. After](rl/results/mission_before_after.png)

---

## Table of Contents
1. [Motivation & Problem Statement](#1-motivation--problem-statement)
2. [Literature Review & Related Work](#2-literature-review--related-work)
3. [End-to-End System Architecture](#3-end-to-end-system-architecture)
4. [Repository Structure](#4-repository-structure)
5. [Environment Setup & Installation](#5-environment-setup--installation)
6. [Perception Module (Computer Vision & 3D Localization)](#6-perception-module-computer-vision--3d-localization)
7. [Action Module (Reinforcement Learning & Closed-Loop Mission)](#7-action-module-reinforcement-learning--closed-loop-mission)
8. [Evaluation Metrics & Final Benchmarks](#8-evaluation-metrics--final-benchmarks)
9. [Project Roadmap & Risk Management](#9-project-roadmap--risk-management)
10. [Team Contribution Statement](#10-team-contribution-statement)
11. [AI Usage](#11-ai-usage)
12. [References](#12-references)

---

## 1. Motivation & Problem Statement

The European Rover Challenge (ERC) Maintenance Task requires an autonomous rover to approach an industrial electrical panel and actuate rotary main isolators, toggle switches, and miniature circuit breakers (MCBs) using an onboard 6-DOF robotic arm equipped with a wrist camera.

### Why Classical Open-Loop Inverse Kinematics (IK) Fails
- **Mounting & Rover Pose Uncertainty:** Rover parking variations ($\pm 5\text{ cm}$ translation, $\pm 0.2\text{ rad}$ yaw) and chassis flex invalidate pre-recorded trajectories.
- **Monocular Depth Ambiguity:** Single-view bounding-box size depth estimation suffers from perspective foreshortening and lever orientation changes, producing `15–79 mm` 3D errors (`56.1 mm` mean) — far outside the `< 5 mm` tolerance required to engage small switch levers without jamming.
- **Close-Range Wrist Camera Self-Occlusion:** As the closed gripper jaw approaches within `8 cm` of a target switch to push it, the wrist camera points away from or is occluded by the gripper fingers, requiring 3D target latching and kinematic lever-arc tracking during contact.

### Our Solution: Active Wrist Stereo Perception + Specialist SAC Policies
1. **2D Multi-Class Switch Perception (`perception/`):** Fine-tuned **YOLOv8n** checkpoints for both physical rover recordings (`models/best.pt`, 2 classes, `80.6% mAP@0.50`) and the full 24-switch MuJoCo ERC panel (`models/best_sim.pt`, 6 classes across Rotary, Toggle, and Breaker ON/OFF states, **`99.5% mAP@0.50`** at **`256 FPS`**).
2. **Active 2-View Wrist Stereo & Wall-Plane RANSAC (`rl/src/perception_bridge.py`):** A vertical two-pose wrist-camera stop-and-shoot baseline triangulates all 24 switches in 3D and fits a vertical wall plane, reducing mean 3D handle error from `56.08 mm` (single-view) down to **`2.02 mm`** (`27.8×` improvement) and surface normal error to **`0.50°`**.
3. **Closed-Loop Specialist SAC Control & Visual Audit (`rl/src/perception_wrapper.py`, `rl/scripts/run_mission.py`):** `LatchedSwitchTracker` synthesizes privilege-free 38-D observations for Stage-2 Cartesian SAC specialists (`rotary`, `toggle`, `breaker`), paired with minimum-jerk quintic joint glides, cosine servo-spring relaxation, perception-driven `SKIP` logic, and post-actuation 2-view YOLOv8n verification.

---

## 2. Literature Review & Related Work

- **Marker-Based Panel Manipulation:** The Kielce ERC team (ERC 2021–2022) executed panel operations via fiducial ARTag markers [[1]](#1). However, fiducials require pre-instrumented panels and fail when markers are occluded by the manipulator.
- **RL for Robotic Switching:** Visual contrastive pre-training [[2]](#2) and Hindsight Experience Replay (HER) [[3]](#3) have demonstrated single-lever actuation, while YOLO-grounded RL has been applied to conveyor grasping [[4]](#4).
- **Our Contribution:** We combine **markerless 6-class switch state detection**, **active 2-view wrist stereo 3D triangulation**, and **curriculum-trained smooth Cartesian SAC policies** on the full 24-switch ERC maintenance panel in MuJoCo [[5]](#5) with Stable-Baselines3 [[8]](#8).

---

## 3. End-to-End System Architecture

```
+─────────────────────────────────────────────────────────────────────────────────────────+
│                        1. ACTIVE WRIST PERCEPTION & 3D STEREO BRIDGE                    │
│                                                                                         │
│  [ 2-View Wrist RGB Survey ] ──► [ 6-Class YOLOv8n ] ──► [ 3D Ray Triangulation +       │
│  (OBS_QPOS_HIGH -> OBS_QPOS_LOW) (best_sim.pt, 3.9ms)    2D (X,Y) Wall-Plane RANSAC ]  │
│                                                           - 24/24 switches localized    │
│                                                           - 2.02 mm mean 3D handle err  │
│                                                           - 0.50 deg panel normal err   │
+────────────────────────────────────────────┬────────────────────────────────────────────+
                                             │  DetectedSwitch3D (handle_pos, handle_goal, state)
                                             ▼
+─────────────────────────────────────────────────────────────────────────────────────────+
│                     2. CLOSED-LOOP SAC CONTROL & VISUAL VERIFICATION                    │
│                                                                                         │
│  [ Mission Checklist ] ──► Already in goal state? ──► [ Smart Perception SKIP ]         │
│         │                                                                               │
│         ▼ (Mismatch)                                                                    │
│  [ LatchedSwitchTracker (38-D Obs) ] ──► [ Stage-2 Cartesian SAC Specialist ]           │
│  (Kinematic arc progress during           (rotary / toggle / breaker -> MoveIt Servo IK)│
│   close-range gripper occlusion)                   │                                    │
│                                                    ▼                                    │
│  [ Cosine Servo-Lead Bleed + Safe Retract + Minimum-Jerk Quintic Glide ]                │
│         │                                                                               │
│         ▼                                                                               │
│  [ Final 2-View YOLOv8n Stereo Audit ] ──► Confirms 100% checklist completion           │
+─────────────────────────────────────────────────────────────────────────────────────────+
```

---

## 4. Repository Structure

```
robotic-arm-switch-controller/
├── .gitignore                              # Tracks checkpoints, benchmarks & results; ignores raw datasets
├── README.md                               # Master project documentation
├── requirements.txt                        # Unified dependency entry point
├── requirements/
│   ├── perception.txt                      # PyTorch, Ultralytics YOLO, OpenCV, Albumentations
│   ├── rl.txt                              # Pinned MuJoCo 3.3, Gymnasium, Stable-Baselines3 2.9
│   └── assets.txt                          # Mesh decimation & Xacro->MJCF asset build dependencies
│
├── perception/                             # Computer Vision & 3D Spatial Localization Module
│   ├── README.md                           # Detailed real-world & simulation perception documentation
│   ├── benchmarks/
│   │   ├── BoxPR_curve.png                 # Real-world validation PR curve (80.6% mAP@0.50)
│   │   ├── BoxF1_curve.png                 # Real-world F1-confidence curve
│   │   ├── confusion_matrix.png            # Real-world 2-class confusion matrix
│   │   ├── training_results.png            # Real-world 43-epoch convergence plot
│   │   ├── evaluation_summary.json         # Real-world validation metrics JSON
│   │   └── simulation/                     # Dedicated MuJoCo Simulation Perception Benchmarks
│   │       ├── per_class_detection_metrics.png       # 6-class P/R/mAP50/mAP50-95 + Real vs. Sim chart
│   │       ├── stereo_vs_monocular_3d_localization.png # 2.02 mm 2-view stereo vs. 56.1 mm monocular
│   │       ├── localization_noise_vs_rl_success.png  # Closed-loop RL & 3D noise sensitivity ablation
│   │       ├── BoxPR_curve.png             # 6-class simulation PR curve (99.5% mAP@0.50)
│   │       ├── BoxF1_curve.png             # 6-class simulation F1 curve
│   │       ├── confusion_matrix_normalized.png # 6-class normalized confusion matrix
│   │       ├── training_results.png        # 60-epoch simulation training progression
│   │       ├── evaluation_summary.json     # 4,907-instance validation & GPU latency audit
│   │       ├── localization_3d_summary.json # 600-switch Stage-2 3D stereo benchmark JSON
│   │       └── localization_noise_ablation.json # 3D error vs. SAC success rate data
│   ├── results/                            # Curated Visual Gallery of Simulated Panel Detections
│   │   ├── 01_full_panel_6class_detections.png
│   │   ├── 02_multi_angle_wrist_detections_grid.png
│   │   ├── 03_ground_truth_vs_yolov8n_comparison.png
│   │   ├── 04_arm_approach_and_switch_flip_sequence.png
│   │   ├── 05_3d_stereo_handles_and_push_vectors.png
│   │   ├── 06_stereo_vs_monocular_3d_panel_card.png
│   │   ├── 07_closed_loop_rotary_switch_flip.png
│   │   └── 08_closed_loop_toggle_switch_flip.png
│   ├── configs/
│   │   ├── switches.yaml                   # Real-world 2-class YOLO dataset config
│   │   ├── switches_sim.yaml               # Simulation 6-class YOLO dataset config
│   │   ├── switch_specs.yaml               # Real-world camera intrinsics & physical switch sizes
│   │   └── switch_specs_sim.yaml           # MuJoCo wrist-camera intrinsics (fovy=70°) & STL dimensions
│   ├── models/
│   │   ├── best.pt                         # Real-world YOLOv8n checkpoint (~6.2 MB)
│   │   ├── best_sim.pt                     # Simulation 6-class YOLOv8n checkpoint (~6.2 MB)
│   │   ├── model_metadata.json             # Real-world training metadata
│   │   └── best_sim_metadata.json          # Simulation 6-class training metadata
│   ├── scripts/
│   │   ├── build_sim_presentation_assets.py # Rebuilds simulation benchmark plots & results gallery
│   │   └── ...                             # Video frame extraction & dataset preparation utilities
│   └── src/
│       ├── train.py                        # Orientation-preserving YOLOv8n training pipeline
│       ├── evaluate.py                     # Standalone mAP & latency auditing tool
│       ├── inference.py                    # Real-time 2-class / 6-class detector & HUD overlay
│       └── spatial.py                      # Pinhole known-geometry 3D back-projection localizer
│
└── rl/                                     # Reinforcement Learning, MuJoCo Scene & Closed-Loop Control
    ├── README.md                           # MuJoCo Indomitus + ERC panel setup, SAC training & AI usage
    ├── assets/indomitus/                   # Decimated STL meshes & MJCF of Indomitus arm + ERC panel
    ├── models/                             # Trained Stage-2 Smooth Cartesian SAC Specialists
    │   ├── sac_cartesian_rotary_s2_smooth/
    │   ├── sac_cartesian_toggle_s2_smooth/
    │   └── sac_cartesian_breaker_s2_direct_smooth/
    ├── results/                            # Evaluation summaries, plots & presentation demo videos
    │   ├── mission_before_after.png        # Autonomous multi-switch mission before/after comparison
    │   ├── mission_storyboard.png          # 5-stage multi-switch mission storyboard
    │   ├── mission_summary.json            # Full checklist & trajectory smoothness audit JSON
    │   ├── localization_noise_vs_rl_success.png
    │   ├── overnight_summary.md            # Stage-2 specialist training & motor torque report
    │   └── videos/
    │       └── erc_multiswitch_mission_demo.mp4 # 38.4s 1.0x real-time dual-camera mission demo
    ├── scripts/
    │   ├── generate_sim_dataset.py         # Renders segmentation-verified 6-class YOLO dataset in MuJoCo
    │   ├── check_localization.py           # Evaluates 2-view stereo vs. monocular 3D error (600 switches)
    │   ├── run_closed_loop.py              # Closed-loop Vision+SAC vs. Privileged SAC benchmark
    │   ├── benchmark_noise_ablation.py     # 3D localization error vs. Stage-2 SAC success sweep
    │   ├── run_mission.py                  # Autonomous multi-switch ERC checklist demo & MP4 recorder
    │   ├── train_panel.py                  # Stage 0 -> 1 -> 2 SAC curriculum trainer
    │   └── evaluate_panel.py               # Privileged policy & scripted IK evaluator
    └── src/
        ├── scene.py                        # MuJoCo contact physics, motor limits & detent torques
        ├── panel_env.py                    # PanelSwitchEnv Gymnasium environment (Cartesian & Joint modes)
        ├── perception_bridge.py            # 2-view wrist stereo triangulation, RANSAC plane & quintic glides
        └── perception_wrapper.py           # LatchedSwitchTracker, cosine retract & YOLO flip verification
```

---

## 5. Environment Setup & Installation

### Prerequisites
- **Linux or WSL2 (Ubuntu 22.04/24.04)** with **Python 3.12** recommended for offscreen MuJoCo EGL rendering (`MUJOCO_GL=egl`) and CUDA GPU acceleration; Windows is also supported for perception and interactive viewing.
- NVIDIA GPU (tested on **RTX 4050 Laptop 6 GB**, CUDA) recommended; CPU fallback is supported across all scripts.

```bash
git clone https://github.com/Martik-k/robotic-arm-switch-controller.git
cd robotic-arm-switch-controller

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Perception Module (Computer Vision & 3D Localization)

### Dual-Domain YOLOv8n Switch Detection
We maintain two domain-specific checkpoints sharing the same orientation-preserving training rules (`fliplr=0.0`, `flipud=0.0`, since mirroring corrupts horizontal `ON` vs. vertical `OFF` semantics):
- **Physical Panel Checkpoint (`perception/models/best.pt`):** 2 rotary isolator states (`main_off`, `main_on`) trained on strict split-by-video rover recordings.
- **MuJoCo Simulation Checkpoint (`perception/models/best_sim.pt`):** 6 switch classes (`0: main_off`, `1: main_on`, `2: toggle_off`, `3: toggle_on`, `4: breaker_off`, `5: breaker_on`) trained on `1,200` training + `250` validation wrist-camera frames (`28,746` annotated instances) generated via exact MuJoCo geom-ID segmentation masks with `>50%` arm-occlusion filtering.

![Multi-Angle Wrist Camera Switch Detections in Simulation](perception/results/02_multi_angle_wrist_detections_grid.png)

### Reproducing Perception & 3D Localization Benchmarks
```bash
# 1. Evaluate 6-class simulation YOLOv8n on 250 validation frames (4,907 switch instances):
python perception/src/evaluate.py \
  --weights perception/models/best_sim.pt \
  --data perception/configs/switches_sim.yaml \
  --conf 0.25 --iou 0.60 --save-json

# 2. Benchmark 2-view wrist stereo vs. single-view monocular 3D localization (25 Stage-2 panels, 600 switches):
MUJOCO_GL=egl python rl/scripts/check_localization.py --episodes 25

# 3. Rebuild all presentation benchmark charts and perception/results/ visual gallery:
python perception/scripts/build_sim_presentation_assets.py
```

For full details, see [perception/README.md](perception/README.md).

---

## 7. Action Module (Reinforcement Learning & Closed-Loop Mission)

In `rl/src/panel_env.py`, each specialist **Soft Actor-Critic (SAC)** policy controls 4-D Cartesian end-effector increments $(\Delta x, \Delta y, \Delta z, \Delta \psi)$ at `25 Hz` (`0.04 s` control step), mapped to the 6-DOF Indomitus joints via damped least-squares IK and first-order low-pass command filtering matching **ROS 2 MoveIt Servo** on the physical rover. Policies are trained through a 3-stage curriculum up to **Stage 2** ($\pm 5\text{ cm}$ panel translation, $\pm 0.2\text{ rad}$ panel yaw, $\pm 0.08\text{ rad}$ arm start noise) with potential-based reward shaping and motor-torque/jerk penalties.

### Running the Closed-Loop Vision + RL Pipeline & Presentation Demo
```bash
# 1. Run the autonomous multi-switch ERC maintenance mission & record 1.0x real-time 25 FPS MP4 demo:
MUJOCO_GL=egl python rl/scripts/run_mission.py

# 2. Run the Stage-2 closed-loop Vision+SAC vs. Privileged SAC benchmark (20 episodes per kind, 60 total):
MUJOCO_GL=egl python rl/scripts/run_closed_loop.py --episodes-per-kind 20

# 3. Run 3D localization error vs. Stage-2 SAC success sensitivity ablation:
MUJOCO_GL=egl python rl/scripts/benchmark_noise_ablation.py --episodes 30
```

For full MuJoCo physics modeling, reward shaping, and motor-torque tables, see [rl/README.md](rl/README.md).

---

## 8. Evaluation Metrics & Final Benchmarks

### 8.1 Real-World Panel Perception (`perception/models/best.pt`)
Evaluated on the strict split-by-video validation set (58 frames, 66 switch instances across Videos 3 & 6; curves in [`perception/benchmarks/`](perception/benchmarks/)):

| Metric | Baseline (Video 3) | Expanded Val (Videos 3 + 6) | Target / Status |
| :--- | :---: | :---: | :---: |
| **Precision (P)** | 58.6% | **79.7%** | +21.1% Gain |
| **Recall (R)** | 63.3% | **84.8%** | +21.5% Gain |
| **mAP @ 0.50** | 48.0% | **80.6%** | Target Met ($\ge 80\%$) |
| **mAP @ 0.50:0.95** | 23.1% | **43.0%** | +19.9% Gain |
| **GPU Latency (RTX 4050)** | ~4 ms | **< 5 ms (> 200 FPS)** | Real-Time ($\ge 15\text{ FPS}$) |

---

### 8.2 Simulation 6-Class Panel Perception (`perception/models/best_sim.pt`)
Evaluated on `250` held-out randomized Stage-2 wrist-camera frames (**`4,907` switch instances**; full artifacts in [`perception/benchmarks/simulation/`](perception/benchmarks/simulation/)):

| Class ID & Name | Precision | Recall | mAP @ 0.50 | mAP @ 0.50:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| `0: main_off` (Rotary OFF) | 99.1% | 99.1% | **99.0%** | **97.1%** |
| `1: main_on` (Rotary ON) | 99.2% | 100.0% | **100.0%** | **97.0%** |
| `2: toggle_off` (Toggle OFF) | 99.6% | 100.0% | **100.0%** | **93.0%** |
| `3: toggle_on` (Toggle ON) | 99.4% | 99.6% | **99.0%** | **93.1%** |
| `4: breaker_off` (Breaker OFF) | 99.9% | 99.6% | **99.0%** | **88.4%** |
| `5: breaker_on` (Breaker ON) | 99.7% | 99.7% | **100.0%** | **84.9%** |
| **Overall (All 6 Classes)** | **99.5%** | **99.7%** | **99.5%** | **92.3%** |

- **End-to-End Frame Latency (RTX 4050):** `0.39 ms` preprocess + `3.00 ms` inference + `0.52 ms` NMS = **`3.91 ms` (`255.8 FPS`)**.

![Simulation 6-Class YOLOv8n Detection Metrics](perception/benchmarks/simulation/per_class_detection_metrics.png)

---

### 8.3 3D Spatial Localization: Active 2-View Wrist Stereo vs. Single-View Monocular
Evaluated across `25` randomized Stage-2 panels (`600` physical switches total, $\pm 5\text{ cm}$ panel offset, $\pm 0.2\text{ rad}$ yaw):

| Localization Method | Switch Recall | ON/OFF State Acc. | Surface Normal Err | Mean 3D Handle Err | 90th-Pct 3D Err |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single-View Pinhole Box Depth** | 54.8% | 79.9% | $11.21^\circ$ | $56.08\text{ mm}$ | $86.65\text{ mm}$ |
| **Active 2-View Wrist Stereo + Plane RANSAC** | **99.8%** | **100.0%** | **$0.50^\circ$** | **$2.02\text{ mm}$** | **$3.77\text{ mm}$** |

![Active 2-View Wrist Stereo vs. Monocular 3D Localization](perception/benchmarks/simulation/stereo_vs_monocular_3d_localization.png)

---

### 8.4 Closed-Loop Perception + RL & 3D Localization Noise Ablation
Evaluated on randomized **Stage-2** panels using **zero privileged coordinates** ([`rl/results/closed_loop_summary.json`](rl/results/closed_loop_summary.json), [`rl/results/mission_summary.json`](rl/results/mission_summary.json)):

| Task / Switch Mechanism | Scripted IK (Privileged) | Oracle SAC (Privileged) | Closed-Loop Vision + SAC (Ours) | Mean 3D Err | Disturbed Neighbors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rotary Main Isolators** | 20.0% | 100.0% | **100.0%** | `1.46 mm` | **0.0%** |
| **Toggle Switches** | 53.0% | 100.0% | **95.0%** | `3.47 mm` | **0.0%** |
| **Circuit Breakers (18 mm pitch vs. 21 mm jaw)** | 42.0% | 48.0% | **25.0%** (up from 15% w/ YOLO retry) | `2.03 mm` | 30.0% |
| **Multi-Switch ERC Checklist Demo (4 Goals)** | — | 100.0% | **100.0% (`4/4` YOLO & Physics Verified)** | `~2.0 mm` | **0 disturbed** |

- **Real-Time Trajectory Smoothness ([`erc_multiswitch_mission_demo.mp4`](rl/results/videos/erc_multiswitch_mission_demo.mp4)):** Recorded at exact `1.0×` physical speed (`25 FPS`, `stride=1`, `38.4 s`), achieving **`13.04 mm/frame` max fingertip displacement** (`8.69 mm/frame` 99th percentile, `0.43 mm/frame²` mean acceleration) via minimum-jerk quintic joint trajectories and cosine servo-spring relaxation.

![Closed-Loop Vision + RL Benchmarks & 3D Localization Sensitivity Ablation](perception/benchmarks/simulation/localization_noise_vs_rl_success.png)

The privileged columns of this table come from the earlier 60-episode evaluation; the paired evaluation on 100 poses with confidence intervals is in 8.5.

---

### 8.5 Paired Evaluation: SAC vs. Scripted IK on the Same 100 Panel Poses
Stage 2, eval seeds `10000–10099` (not used in training), the same scene for both methods (checked per episode), deterministic SAC, 95% Wilson intervals, **1 training seed per switch kind** (spread between training runs not measured). Privileged coordinates for both methods. Full table: [`rl/results/final_eval/summary.md`](rl/results/final_eval/summary.md).

| Switch kind | SAC | Scripted IK | McNemar (SAC only / IK only) | SAC time to flip (median) |
| :--- | :---: | :---: | :---: | :---: |
| **Rotary** | **100%** [96–100] | 25% [18–34] | 75 / 0, p < 1e-20 | 1.62 s |
| **Toggle** | **100%** [96–100] | 49% [39–59] | 51 / 0, p < 1e-15 | 1.50 s |
| **Breaker** | **55%** [45–64] | 35% [26–45] | 33 / 13, p = 0.0045 | 2.68 s |

- **Breakers fail in one direction:** SAC lifts a breaker lever in 55/56 episodes (98%) but never pushes it down (0/44), while the scripted IK pushes down in 12/44 (27%). Pushing down is physically possible; the policy did not learn it. The 21 mm jaw vs. 18 mm breaker pitch explains the panel contacts (59% of SAC episodes), not the whole failure.
- **Action-side compute per 40 ms control step** (CPU): SAC forward pass 1.4 ms, Cartesian IK 0.27 ms ([`latency.json`](rl/results/final_eval/latency.json)); the full camera-to-motion loop was not timed.
- **Cartesian vs. joint actions** (toggle, stage 0, one run each): ≥ 90% success after 40k vs. 560k environment steps.

![SAC vs. Scripted IK on the same 100 poses](rl/results/plots/sac_vs_scripted.png)

Reproduce (about 3 minutes on CPU):
```bash
cd rl
MUJOCO_GL=egl python -m scripts.final_eval          # results/final_eval/episodes.csv (one row per episode)
python -m scripts.summarize_final_eval             # summary.md / summary.json from episodes.csv only
```

---

## 9. Project Roadmap & Risk Management

### Milestones Timeline
- **Phase 1: Pre-Defense (Completed — October 26, 2026):**
  - [x] Physical panel data acquisition and CVAT bounding-box annotation.
  - [x] YOLOv8n fine-tuning (`best.pt`) with orientation-preserving augmentations (`80.6% mAP@0.50`).
  - [x] Initial MuJoCo simulation environment setup, Gymnasium wrappers, and baseline PPO/SAC scripts.
  - [x] Structured JSON telemetry interface bridging perception and downstream control.

- **Phase 2: Final Defense (Completed — December 2026):**
  - [x] Full MuJoCo Indomitus 6-DOF arm + 24-switch ERC panel physics scene with motor torque limits and switch detents.
  - [x] 3-stage curriculum learning + potential-based smoothness reward shaping for Cartesian SAC specialists (`100%` rotary & toggle Stage-2 oracle success).
  - [x] Segmentation-verified synthetic MuJoCo wrist-camera dataset (`1,450` frames, `28,746` instances) & 6-class YOLOv8n (`best_sim.pt`, `99.5% mAP@0.50`).
  - [x] Active 2-view wrist stereo + RANSAC wall-plane 3D localization bridge (`2.02 mm` mean 3D handle error).
  - [x] End-to-end closed-loop perception-to-RL integration, 3D localization sensitivity ablation, and multi-switch ERC maintenance mission demo video.

---

## 10. Team Contribution Statement

All participants contributed actively to the conception, implementation, and evaluation of this project according to the following agreed distribution:

- **Marko Pasternak (34%):** Physical & synthetic dataset collection/annotation, 2-class and 6-class YOLOv8n perception pipeline & spatial localization design, perception-to-RL stereo bridge integration, closed-loop mission demo & CV benchmarking.
- **Marta Kosiv (33%):** Indomitus arm + ERC panel MuJoCo dynamics & collision modeling (`scene.py`, `panel_env.py`), Cartesian/joint Gymnasium environment & MoveIt Servo IK formulation, Stage 0–2 SAC curriculum training & evaluation.
- **Solomiia Hadiichuk (33%):** Potential-based reward shaping and state/action space formulation, PPO/SAC hyperparameter & noise-robustness experiments, benchmark auditing, and system architecture documentation.

*All participants agree with this distribution of responsibilities.*

---

## 11. AI Usage

We used AI assistants throughout the project and declare it per part. Every number in this README is produced by a script in the repository from saved raw results, not written by hand.

**Tools:** Claude Code (Anthropic), Google Gemini / Antigravity. <!-- TODO: each member: add any other tools you used -->

**What they were used for:**
- **Simulation and RL (Marta Kosiv, Claude Code):** converting the rover xacro models to MJCF (`rl/scripts/build_assets.py`); writing the MuJoCo scene and the Gymnasium environment (`rl/src/scene.py`, `rl/src/panel_env.py`), the scripted IK baseline, the training, evaluation and overnight scripts; the paired final evaluation with statistics and the charts (`rl/scripts/final_eval.py`, `summarize_final_eval.py`, `plot_final_eval.py`); drafting documentation. The design decisions (our own arm instead of Meta-World, Cartesian actions, curriculum stages, one policy per switch kind, what to penalize in the reward) were made by the team and are explained in `rl/README.md`.
- **Perception and integration (Marko Pasternak):** refactoring the data-generation, evaluation and visualization scripts; prototyping the 2-view stereo triangulation, RANSAC plane fit and trajectory smoothing (`rl/src/perception_bridge.py`, `rl/src/perception_wrapper.py`); polishing documentation.
- **Reward, experiments and evaluation (Solomiia Hadiichuk):** <!-- TODO: Solomiia: describe your AI usage -->
- **Text:** editing README sections and slide text.

**How we checked the results:**
- `rl/scripts/check_panel_env.py` runs the Gymnasium `check_env` and random episodes for every switch kind and stage; the scene was inspected in the MuJoCo viewer (`rl/scripts/view_scene.py`), which is how we found and fixed switches sunk into the panel and wrong collision shapes.
- We watched the recorded episodes: this is how reward hacking was found (hovering at the handle, lunging, avoiding the panel) and fixed with potential-based shaping, and how jerky motion was found and fixed.
- In the final evaluation, the success flag was compared with the real switch angle (`qpos`), both methods were checked to see identical panel poses, a repeated run gave identical numbers, and the results were compared with the earlier 60-episode evaluation (all within the intervals).
- Perception: synthetic labels come from MuJoCo segmentation masks, 3D positions were compared with the true handle positions on 600 switches, and closed-loop success was checked both with YOLO and with the simulator joint angles.

---

## 12. References

<a id="1">[1]</a> A. Annusewicz-Mistal et al., "Autonomous manipulator of a mobile robot based on a vision system," *Applied Sciences*, vol. 13, no. 1, p. 439, 2023. doi: [10.3390/app13010439](https://doi.org/10.3390/app13010439).

<a id="2">[2]</a> A. Zhan, R. Zhao, L. Pinto, P. Abbeel, and M. Laskin, "Learning visual robotic control efficiently with contrastive pre-training and data augmentation," in *IEEE/RSJ IROS*, 2022, pp. 4040–4047.

<a id="3">[3]</a> S. B. Remman and A. M. Lekkas, "Robotic lever manipulation using hindsight experience replay and shapley additive explanations," 2021. arXiv: [2110.03292](https://arxiv.org/abs/2110.03292).

<a id="4">[4]</a> Y. Cao, X. Xu, and Y. Zhang, "Vision-based reinforcement learning for robotic grasping of moving objects on a conveyor," *Machines*, vol. 13, no. 10, p. 973, 2025. doi: [10.3390/machines13100973](https://doi.org/10.3390/machines13100973).

<a id="5">[5]</a> E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," in *IEEE/RSJ IROS*, 2012, pp. 5026–5033.

<a id="6">[6]</a> J. Schulman et al., "Proximal policy optimization algorithms," 2017. arXiv: [1707.06347](https://arxiv.org/abs/1707.06347).

<a id="7">[7]</a> T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, "Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor," 2018. arXiv: [1801.01290](https://arxiv.org/abs/1801.01290).

<a id="8">[8]</a> A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning implementations," *JMLR*, vol. 22, no. 268, pp. 1–8, 2021.

<a id="9">[9]</a> B. Sekachev et al., "Computer Vision Annotation Tool (CVAT)," 2020. doi: [10.5281/zenodo.4009388](https://doi.org/10.5281/zenodo.4009388).

<a id="10">[10]</a> A. Buslaev et al., "Albumentations: Fast and flexible image augmentations," 2018. arXiv: [1809.06839](https://arxiv.org/abs/1809.06839).

<a id="11">[11]</a> Y. Chen et al., "YOLO-MS: Rethinking multi-scale representation learning for real-time object detection," 2023. arXiv: [2308.05480](https://arxiv.org/abs/2308.05480).

<a id="12">[12]</a> M. Denninger et al., "BlenderProc: Reducing the reality gap with photorealistic rendering," 2019. arXiv: [1911.01911](https://arxiv.org/abs/1911.01911).
