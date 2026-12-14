# Perception Module — Industrial Switch Detection & 3D Localization

Computer Vision and 3D spatial localization subsystem for the **6-DOF Indomitus Robotic Arm** competing in the **European Rover Challenge (ERC 2026) Maintenance Task**. This module detects industrial switches from onboard wrist-camera RGB frames, classifies their physical `ON` / `OFF` states in real time, and estimates their 3D coordinates for closed-loop reinforcement learning manipulation.

---

## Table of Contents
1. [Module Overview](#1-module-overview)
2. [Real-World Panel Dataset & 2-Class Checkpoint (`best.pt`)](#2-real-world-panel-dataset--2-class-checkpoint-bestpt)
3. [Simulation 6-Class Dataset & Checkpoint (`best_sim.pt`)](#3-simulation-6-class-dataset--checkpoint-best_simpt)
4. [3D Spatial Localization: Monocular Pinhole vs. Active 2-View Wrist Stereo](#4-3d-spatial-localization-monocular-pinhole-vs-active-2-view-wrist-stereo)
5. [Visual Results Gallery (`perception/results/`)](#5-visual-results-gallery-perceptionresults)
6. [Benchmarks Directory Structure](#6-benchmarks-directory-structure)
7. [CLI Usage & Reproducibility](#7-cli-usage--reproducibility)

---

## 1. Module Overview

We provide two production **Ultralytics YOLOv8 Nano (`yolov8n`, 3.1M parameters, 8.6 GFLOPs)** checkpoints tailored to both physical testing and full-panel closed-loop simulation:

| Checkpoint | Domain | Classes (`nc`) | Validation Split | mAP @ 0.50 | mAP @ 0.50:0.95 | RTX 4050 Latency |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| [`models/best.pt`](models/best.pt) | Physical rover camera videos | **2** (`main_off`, `main_on`) | 58 frames (66 instances) | **80.6%** | **43.0%** | **< 5.0 ms (> 200 FPS)** |
| [`models/best_sim.pt`](models/best_sim.pt) | MuJoCo wrist camera on 24-switch ERC panel | **6** (Rotary, Toggle, Breaker × ON/OFF) | 250 frames (4,907 instances) | **99.5%** | **92.3%** | **3.91 ms (255.8 FPS)** |

### Orientation-Preserving Augmentations
Because switch state is encoded directly by lever angle (vertical downward `~6 o'clock` vs. horizontal rightward `~3 o'clock` or upward vs. downward breaker toggle), **`fliplr=0.0` and `flipud=0.0` are strictly enforced** in `src/train.py`. Mirroring an image inverts valid lever orientations into physically impossible states. Mild camera roll (`degrees=12.0`), perspective warp, scale jitter, and HSV lighting perturbations are enabled.

---

## 2. Real-World Panel Dataset & 2-Class Checkpoint (`best.pt`)

### Strict Split-by-Video Validation
To prevent temporal data leakage across adjacent frames, physical recordings are partitioned strictly by video session:
- **Training (`data/images/train/`):** 77 frames from `video1.mp4` & `video2.mp4` (`116` switch annotations).
- **Validation (`data/images/val/`):** 58 frames from `video3.mp4` & `video6.mp4` (`66` switch annotations).

| Metric | Baseline (Video 3) | Expanded Validation (Videos 3 + 6) |
| :--- | :---: | :---: |
| **Overall Precision / Recall** | 58.6% / 63.3% | **79.7% / 84.8%** |
| **Overall mAP @ 0.50 / mAP @ 0.50:0.95** | 48.0% / 23.1% | **80.6% / 43.0%** |
| **`main_off` Precision / Recall / mAP@0.50** | 85.7% / 60.0% / 58.1% | **89.7% / 83.9% / 83.2%** |
| **`main_on` Precision / Recall / mAP@0.50** | 31.6% / 66.7% / 38.0% | **69.8% / 85.7% / 78.0%** |

Real-world validation artifacts live in [`benchmarks/`](benchmarks/): [`BoxPR_curve.png`](benchmarks/BoxPR_curve.png), [`BoxF1_curve.png`](benchmarks/BoxF1_curve.png), [`confusion_matrix.png`](benchmarks/confusion_matrix.png), [`training_results.png`](benchmarks/training_results.png), and [`evaluation_summary.json`](benchmarks/evaluation_summary.json).

---

## 3. Simulation 6-Class Dataset & Checkpoint (`best_sim.pt`)

To connect perception directly to the 24-switch MuJoCo ERC panel (`2` rotary isolators, `5` toggles, `17` miniature circuit breakers), [`rl/scripts/generate_sim_dataset.py`](../rl/scripts/generate_sim_dataset.py) renders synthetic wrist-camera datasets (`640×480`, `fovy=70°`) across randomized Stage-2 panel offsets, randomized switch combinations, iluminación perturbations, and step-limited upright wrist IK poses:
- **Exact Pixel Ground Truth & Occlusion Filtering:** Uses MuJoCo's `enable_segmentation_rendering()` pass (`mjOBJ_GEOM`) comparing visible switch pixels against an arm-hidden pass (`group=2`), automatically discarding switches `>50%` occluded by the gripper fingers so the detector never learns corrupted boxes.
- **Dataset Scale:** `1,200` training frames + `250` validation frames (`28,746` total annotated switch instances; `19` negative background frames).

### 6-Class Simulation Validation Metrics ([`benchmarks/simulation/evaluation_summary.json`](benchmarks/simulation/evaluation_summary.json))

| Class ID | Class Name | Mechanism & Physical Lever Orientation | Precision | Recall | mAP @ 0.50 | mAP @ 0.50:0.95 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **0** | `main_off` | Red rotary isolator pointing **DOWN** (`-90°`) | 99.06% | 99.12% | **98.98%** | **97.14%** |
| **1** | `main_on` | Red rotary isolator pointing **RIGHT** (`0°`) | 99.20% | 100.00% | **100.00%** | **97.02%** |
| **2** | `toggle_off` | Gray toggle switch pointing **DOWN** (`-90°`) | 99.56% | 100.00% | **99.99%** | **93.03%** |
| **3** | `toggle_on` | Gray toggle switch pointing **RIGHT** (`0°`) | 99.36% | 99.62% | **98.99%** | **93.13%** |
| **4** | `breaker_off` | Narrow MCB breaker flipped **DOWN** (`+96°`) | 99.95% | 99.59% | **99.01%** | **88.36%** |
| **5** | `breaker_on` | Narrow MCB breaker flipped **UP** (`+36°`) | 99.70% | 99.66% | **99.98%** | **84.87%** |
| **All** | **Overall (4,907 val instances)** | **All 24 panel switches** | **99.47%** | **99.66%** | **99.49%** | **92.26%** |

![Simulation 6-Class Per-Class Detection Metrics](benchmarks/simulation/per_class_detection_metrics.png)

---

## 4. 3D Spatial Localization: Monocular Pinhole vs. Active 2-View Wrist Stereo

1. **Single-View Pinhole Back-Projection (`src/spatial.py`, `SwitchLocalizer`):** Estimates camera-frame depth $Z$ from known physical switch housing dimensions (`configs/switch_specs.yaml` and `configs/switch_specs_sim.yaml`) via $Z = f \cdot S_{\text{real}} / s_{\text{px}}$. Useful for single-camera HUD distance telemetry, but oblique viewing angles and protruding levers limit mean 3D accuracy to `56.08 mm` (`15.45 mm` on rotary, `43.18 mm` on toggle).
2. **Active 2-View Vertical Wrist Stereo + Wall-Plane RANSAC (`rl/src/perception_bridge.py`):** Moves the wrist camera between two taught arm-base survey poses (`OBS_QPOS_HIGH` and `OBS_QPOS_LOW`, `16 cm` vertical baseline — avoiding horizontal cross-matching on `18 mm`-spaced breakers), triangulates 3D rays, fits a vertical wall plane via 2D $(X, Y)$ RANSAC + SVD, and offsets exact STL handle pivot-to-tip vectors.
   - Across **25 randomized Stage-2 panels (`600` switches)**, 3D handle error drops **`27.8×` (`56.08 mm -> 2.02 mm`)**, recall reaches **`99.8%`**, state classification accuracy reaches **`100.0%`**, and panel normal error drops to **`0.50°`**.
   - Our **3D Localization Error vs. RL Manipulation Success Ablation** confirms that Stage-2 SAC policies maintain **`93–97%` success at `2 mm` stereo error**, whereas performance collapses to `0–13%` at monocular depth error levels (`15–56 mm`).

![Active 2-View Stereo vs. Monocular 3D Localization](benchmarks/simulation/stereo_vs_monocular_3d_localization.png)

![Closed-Loop Vision + RL & 3D Error Sensitivity Ablation](benchmarks/simulation/localization_noise_vs_rl_success.png)

---

## 5. Visual Results Gallery (`perception/results/`)

Committed visual outputs from our simulation perception and closed-loop actuation pipeline are stored in [`results/`](results/):

- [`01_full_panel_6class_detections.png`](results/01_full_panel_6class_detections.png) — Full ERC panel wrist-camera detection across all 6 switch classes.
- [`02_multi_angle_wrist_detections_grid.png`](results/02_multi_angle_wrist_detections_grid.png) — 2×2 gallery across oblique, close-range, and shifted Stage-2 viewpoints.
- [`03_ground_truth_vs_yolov8n_comparison.png`](results/03_ground_truth_vs_yolov8n_comparison.png) — Raw RGB vs. MuJoCo segmentation ground truth vs. YOLOv8n predictions.
- [`04_arm_approach_and_switch_flip_sequence.png`](results/04_arm_approach_and_switch_flip_sequence.png) — 4-stage wrist sequence during arm approach, partial occlusion, and switch flip verification.
- [`05_3d_stereo_handles_and_push_vectors.png`](results/05_3d_stereo_handles_and_push_vectors.png) — 3D stereo triangulated switch handles and push vectors on the panel.
- [`06_stereo_vs_monocular_3d_panel_card.png`](results/06_stereo_vs_monocular_3d_panel_card.png) — Side-by-side 2-view stereo vs. single-view 3D localization diagnostic card.
- [`07_closed_loop_rotary_switch_flip.png`](results/07_closed_loop_rotary_switch_flip.png) & [`08_closed_loop_toggle_switch_flip.png`](results/08_closed_loop_toggle_switch_flip.png) — Dual-camera closed-loop Vision+SAC actuation storyboards.

![3D Stereo Switch Handles and Actuation Vectors](results/05_3d_stereo_handles_and_push_vectors.png)

---

## 6. Benchmarks Directory Structure

```
perception/benchmarks/
├── BoxPR_curve.png                             # Real-world 2-class PR curve (80.6% mAP@0.50)
├── BoxF1_curve.png                             # Real-world 2-class F1 curve
├── confusion_matrix.png                        # Real-world confusion matrix
├── confusion_matrix_normalized.png             # Real-world normalized confusion matrix
├── training_results.png                        # Real-world 43-epoch training curves
├── val_batch1_labels.jpg / val_batch1_pred.jpg # Real-world validation batch comparison
├── evaluation_summary.json                     # Real-world JSON audit
└── simulation/                                 # Dedicated Simulation Perception Benchmarks
    ├── per_class_detection_metrics.png         # 6-class P/R/mAP50/mAP50-95 + Real vs. Sim chart
    ├── stereo_vs_monocular_3d_localization.png # 2-view stereo vs. monocular 3D error chart
    ├── localization_noise_vs_rl_success.png    # Closed-loop RL & 3D localization error ablation
    ├── BoxPR_curve.png / BoxF1_curve.png       # 6-class Ultralytics PR & F1 curves
    ├── BoxP_curve.png / BoxR_curve.png         # 6-class Precision & Recall confidence curves
    ├── confusion_matrix.png                    # 6-class confusion matrix (4,907 instances)
    ├── confusion_matrix_normalized.png         # 6-class normalized confusion matrix
    ├── training_results.png                    # 60-epoch training loss & mAP progression
    ├── training_metrics.csv                    # Epoch-by-epoch training log
    ├── val_batch0_labels.jpg / val_batch0_pred.jpg
    ├── evaluation_summary.json                 # 6-class mAP & RTX 4050 latency audit JSON
    ├── localization_3d_summary.json            # 600-switch Stage-2 3D localization JSON
    ├── closed_loop_summary.json                # 60-episode closed-loop Vision+SAC JSON
    └── localization_noise_ablation.json        # 3D error sweep vs. Stage-2 SAC success JSON
```

---

## 7. CLI Usage & Reproducibility

All commands below run from the repository root:

```bash
# Evaluate real-world 2-class checkpoint:
python perception/src/evaluate.py --weights perception/models/best.pt --data perception/configs/switches.yaml --save-json

# Evaluate simulation 6-class checkpoint:
python perception/src/evaluate.py --weights perception/models/best_sim.pt --data perception/configs/switches_sim.yaml --save-json

# Train 6-class simulation YOLOv8n from synthetic MuJoCo dataset:
MUJOCO_GL=egl python rl/scripts/generate_sim_dataset.py --train-frames 1200 --val-frames 250
python perception/src/train.py --data perception/configs/switches_sim.yaml --epochs 60 --batch 16 --output-name best_sim.pt

# Run inference with 3D monocular distance overlay:
python perception/src/inference.py --source videos/video6.mp4 --weights perception/models/best.pt --specs-config perception/configs/switch_specs.yaml

# Regenerate all simulation benchmark graphs and perception/results/ visuals:
python perception/scripts/build_sim_presentation_assets.py
```
