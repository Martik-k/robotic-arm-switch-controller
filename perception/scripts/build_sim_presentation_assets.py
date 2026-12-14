#!/usr/bin/env python3
"""Build Simulation Perception Benchmarks, Presentation Graphs, and Visual Results Gallery.

Organizes all evaluation metrics, Ultralytics diagnostic curves, publication-ready Matplotlib
figures, and curated ERC panel detection images into version-controlled folders:
  - `perception/benchmarks/simulation/`  (2D detection curves, 3D stereo localization charts,
                                          noise-vs-RL ablation graph, and machine-readable JSONs)
  - `perception/results/`                (Curated visual gallery of simulated panel switch
                                          detections, occlusion sequence, and 3D handle vectors)
  - `rl/results/`                        (Synced closed-loop & 3D localization ablation chart)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PERC_DIR = REPO_ROOT / "perception"
RL_DIR = REPO_ROOT / "rl"
SIM_BENCH_DIR = PERC_DIR / "benchmarks" / "simulation"
PERC_RESULTS_DIR = PERC_DIR / "results"
RL_RESULTS_DIR = RL_DIR / "results"
DEBUG_DIR = REPO_ROOT / "debug_outputs"


def copy_ultralytics_sim_artifacts() -> dict:
    """Copy Ultralytics validation/training curves and sanitize `evaluation_summary.json`."""
    SIM_BENCH_DIR.mkdir(parents=True, exist_ok=True)

    candidate_val_dirs = [
        Path("/home/marko/ucu-ai-hw-2/runs/detect/runs/detect/val_sim_6cls"),
        REPO_ROOT / "runs" / "detect" / "val_sim_6cls",
    ]
    candidate_train_dirs = [
        Path("/home/marko/ucu-ai-hw-2/runs/detect/runs/detect/switches_sim"),
        REPO_ROOT / "runs" / "detect" / "switches_sim",
    ]

    val_dir = next((p for p in candidate_val_dirs if p.exists()), None)
    train_dir = next((p for p in candidate_train_dirs if p.exists()), None)

    # Copy curves from train_dir / val_dir (matching parent `perception/benchmarks/` naming)
    file_map = [
        ("BoxPR_curve.png", "BoxPR_curve.png"),
        ("BoxF1_curve.png", "BoxF1_curve.png"),
        ("BoxP_curve.png", "BoxP_curve.png"),
        ("BoxR_curve.png", "BoxR_curve.png"),
        ("confusion_matrix.png", "confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
        ("val_batch0_labels.jpg", "val_batch0_labels.jpg"),
        ("val_batch0_pred.jpg", "val_batch0_pred.jpg"),
    ]
    for src_name, dst_name in file_map:
        for base in (val_dir, train_dir):
            if base is not None and (base / src_name).exists():
                shutil.copy2(base / src_name, SIM_BENCH_DIR / dst_name)
                break

    if train_dir is not None:
        if (train_dir / "results.png").exists():
            shutil.copy2(train_dir / "results.png", SIM_BENCH_DIR / "training_results.png")
        if (train_dir / "results.csv").exists():
            shutil.copy2(train_dir / "results.csv", SIM_BENCH_DIR / "training_metrics.csv")

    eval_json_src = (val_dir / "evaluation_summary.json") if (val_dir and (val_dir / "evaluation_summary.json").exists()) else (SIM_BENCH_DIR / "evaluation_summary.json")
    eval_data = json.loads(eval_json_src.read_text(encoding="utf-8"))

    # Make paths portable and repo-relative
    eval_data["weights"] = "perception/models/best_sim.pt"
    eval_data["dataset_config"] = "perception/configs/switches_sim.yaml"
    eval_data["dataset_summary"] = {
        "train_images": 1200,
        "val_images": 250,
        "val_instances": 4907,
        "total_annotated_instances": 28746,
        "classes": 6,
    }
    eval_data["artifact_dir"] = "perception/benchmarks/simulation"
    eval_data["artifacts"] = [
        "perception/benchmarks/simulation/BoxPR_curve.png",
        "perception/benchmarks/simulation/BoxF1_curve.png",
        "perception/benchmarks/simulation/confusion_matrix.png",
        "perception/benchmarks/simulation/confusion_matrix_normalized.png",
        "perception/benchmarks/simulation/training_results.png",
        "perception/benchmarks/simulation/val_batch0_labels.jpg",
        "perception/benchmarks/simulation/val_batch0_pred.jpg",
    ]
    (SIM_BENCH_DIR / "evaluation_summary.json").write_text(json.dumps(eval_data, indent=2), encoding="utf-8")
    return eval_data


def copy_3d_and_closed_loop_jsons() -> tuple[dict, dict, dict]:
    """Copy 3D stereo localization, closed-loop RL, and noise ablation JSON summaries."""
    loc_src = DEBUG_DIR / "step2_3d_localization" / "localization_benchmark.json"
    if loc_src.exists():
        shutil.copy2(loc_src, SIM_BENCH_DIR / "localization_3d_summary.json")
    loc_data = json.loads((SIM_BENCH_DIR / "localization_3d_summary.json").read_text(encoding="utf-8"))

    cl_src = DEBUG_DIR / "step3_closed_loop" / "closed_loop_benchmark.json"
    if cl_src.exists():
        shutil.copy2(cl_src, SIM_BENCH_DIR / "closed_loop_summary.json")
        shutil.copy2(cl_src, RL_RESULTS_DIR / "closed_loop_summary.json")
    cl_data = json.loads((SIM_BENCH_DIR / "closed_loop_summary.json").read_text(encoding="utf-8"))

    abl_path = RL_RESULTS_DIR / "localization_noise_ablation.json"
    shutil.copy2(abl_path, SIM_BENCH_DIR / "localization_noise_ablation.json")
    abl_data = json.loads(abl_path.read_text(encoding="utf-8"))
    return loc_data, cl_data, abl_data


def plot_per_class_detection_metrics(eval_data: dict) -> None:
    """Plot 1: 6-Class Simulation YOLOv8n Detection Metrics + Real vs. Sim Domain Summary."""
    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "#CCCCCC"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.85, 1.0]})
    fig.patch.set_facecolor("white")

    cls_list = eval_data["per_class_metrics"]
    names = [c["name"] for c in cls_list]
    p_vals = [c["precision"] * 100 for c in cls_list]
    r_vals = [c["recall"] * 100 for c in cls_list]
    map50_vals = [c["map50"] * 100 for c in cls_list]
    map95_vals = [c["map"] * 100 for c in cls_list]

    x = np.arange(len(names))
    w = 0.20
    b1 = ax1.bar(x - 1.5 * w, p_vals, w, label="Precision", color="#2563EB", edgecolor="white")
    b2 = ax1.bar(x - 0.5 * w, r_vals, w, label="Recall", color="#10B981", edgecolor="white")
    b3 = ax1.bar(x + 0.5 * w, map50_vals, w, label="mAP@0.50", color="#F59E0B", edgecolor="white")
    b4 = ax1.bar(x + 1.5 * w, map95_vals, w, label="mAP@0.50:0.95", color="#6366F1", edgecolor="white")

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.45,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1F2937",
            )

    ax1.set_ylim(78.0, 103.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Simulation 6-Class YOLOv8n (best_sim.pt) — Per-Class Validation (4,907 Instances)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", ncol=2, frameon=True, fontsize=9.2)

    # Panel 2: Real-World (best.pt) vs Simulation (best_sim.pt) Overall Summary
    real_json = json.loads((PERC_DIR / "benchmarks" / "evaluation_summary.json").read_text(encoding="utf-8"))
    metrics_labels = ["Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95"]
    real_scores = [
        real_json["overall_metrics"]["precision"] * 100,
        real_json["overall_metrics"]["recall"] * 100,
        real_json["overall_metrics"]["map50"] * 100,
        real_json["overall_metrics"]["map"] * 100,
    ]
    sim_scores = [
        eval_data["overall_metrics"]["precision"] * 100,
        eval_data["overall_metrics"]["recall"] * 100,
        eval_data["overall_metrics"]["map50"] * 100,
        eval_data["overall_metrics"]["map"] * 100,
    ]

    x2 = np.arange(len(metrics_labels))
    w2 = 0.34
    r_bars = ax2.bar(x2 - w2 / 2, real_scores, w2, label="Real Panel (best.pt, 2 cls)", color="#64748B", edgecolor="white")
    s_bars = ax2.bar(x2 + w2 / 2, sim_scores, w2, label="MuJoCo Sim (best_sim.pt, 6 cls)", color="#0EA5E9", edgecolor="white")

    for bars in (r_bars, s_bars):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#1F2937",
            )

    ax2.set_ylim(0, 113)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Overall Score (%)", fontsize=11, fontweight="bold")
    fps = 1000.0 / (
        eval_data["speed_ms"]["preprocess"] + eval_data["speed_ms"]["inference"] + eval_data["speed_ms"]["postprocess"]
    )
    ax2.set_title(f"Real vs. Sim Perception ({fps:.0f} FPS on RTX 4050)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(SIM_BENCH_DIR / "per_class_detection_metrics.png", dpi=220)
    plt.close(fig)


def plot_3d_stereo_vs_monocular(loc_data: dict) -> None:
    """Plot 2: Active 2-View Wrist Stereo vs. Monocular Pinhole Box-Size 3D Localization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.3, 1.1]})
    fig.patch.set_facecolor("white")

    groups = ["all", "rotary", "toggle", "breaker"]
    labels = ["All Switches\n(600 total)", "Rotary\n(50)", "Toggle\n(125)", "Breaker\n(425)"]
    mono_err = [loc_data["single_view"][g]["handle_3d_mean_mm"] for g in groups]
    ster_err = [loc_data["two_view_stereo"][g]["handle_3d_mean_mm"] for g in groups]

    x = np.arange(len(groups))
    w = 0.34
    b_mono = ax1.bar(x - w / 2, mono_err, w, label="Single-View Pinhole Box Depth", color="#EF4444", alpha=0.88, edgecolor="white")
    b_ster = ax1.bar(x + w / 2, ster_err, w, label="Active 2-View Wrist Stereo + Plane RANSAC", color="#10B981", edgecolor="white")

    for bar in b_mono:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f} mm", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#991B1B")
    for bar in b_ster:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.4,
            f"{h:.2f} mm",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#065F46",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
        )

    ax1.axhline(5.0, color="#059669", linestyle=":", linewidth=1.5, label="RL High-Success Tolerance (< 5 mm)")
    ax1.set_ylim(0, 90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Mean 3D Handle Position Error (mm)", fontsize=11, fontweight="bold")
    ax1.set_title("3D Switch Handle Localization Error (25 Stage-2 Panels, 27.8x Reduction)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.8)

    # Panel 2: Recall, State Accuracy, and Normal Estimation Quality
    q_labels = ["Panel Switch\nRecall (%)", "ON/OFF State\nAccuracy (%)", "Normal Alignment\n(100 - deg err)"]
    mono_q = [
        loc_data["single_view"]["all"]["recall"] * 100,
        loc_data["single_view"]["all"]["state_acc"] * 100,
        100.0 - loc_data["single_view"]["normal_err_deg_mean"],
    ]
    ster_q = [
        loc_data["two_view_stereo"]["all"]["recall"] * 100,
        loc_data["two_view_stereo"]["all"]["state_acc"] * 100,
        100.0 - loc_data["two_view_stereo"]["normal_err_deg_mean"],
    ]
    mono_txt = [
        f"{mono_q[0]:.1f}%",
        f"{mono_q[1]:.1f}%",
        f"{loc_data['single_view']['normal_err_deg_mean']:.1f}° err",
    ]
    ster_txt = [
        f"{ster_q[0]:.1f}%",
        f"{ster_q[1]:.1f}%",
        f"{loc_data['two_view_stereo']['normal_err_deg_mean']:.2f}° err",
    ]

    x2 = np.arange(len(q_labels))
    bm2 = ax2.bar(x2 - w / 2, mono_q, w, label="Single-View Monocular", color="#F87171", edgecolor="white")
    bs2 = ax2.bar(x2 + w / 2, ster_q, w, label="2-View Wrist Stereo", color="#059669", edgecolor="white")
    for bar, txt in zip(bm2, mono_txt):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, txt, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#991B1B")
    for bar, txt in zip(bs2, ster_txt):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, txt, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#065F46")

    ax2.set_ylim(0, 114)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(q_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Quality Score (%)", fontsize=11, fontweight="bold")
    ax2.set_title("Recall, State Classification & Wall-Normal Precision", fontsize=11.3, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, fontsize=9.0)

    plt.tight_layout()
    fig.savefig(SIM_BENCH_DIR / "stereo_vs_monocular_3d_localization.png", dpi=220)
    plt.close(fig)


def plot_closed_loop_and_noise_ablation(cl_data: dict, abl_data: dict) -> None:
    """Plot 3: Closed-Loop Vision+SAC vs. Privileged Baselines & 3D Localization Error Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.15, 1.30]})
    fig.patch.set_facecolor("white")

    # Left: Closed-Loop Vision+SAC vs Privileged Oracle SAC vs Scripted IK
    cats = ["Rotary\n(Stage 2)", "Toggle\n(Stage 2)", "Breaker\n(Stage 2)", "ERC Checklist\nMission (4/4)"]
    scripted_ik = [20.0, 53.0, 42.0, 35.0]
    priv_sac = [100.0, 100.0, 48.0, 100.0]
    vision_sac = [
        cl_data["rotary"]["closed_loop_final_success"] * 100,
        cl_data["toggle"]["closed_loop_final_success"] * 100,
        cl_data["breaker"]["closed_loop_final_success"] * 100,
        100.0,
    ]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax1.bar(x - w, scripted_ik, w, label="Scripted IK (Privileged State)", color="#94A3B8", edgecolor="white")
    b2 = ax1.bar(x, priv_sac, w, label="Oracle SAC (Privileged State)", color="#3B82F6", edgecolor="white")
    b3 = ax1.bar(x + w, vision_sac, w, label="Closed-Loop YOLOv8n + Stereo + SAC", color="#10B981", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax1.set_ylim(0, 127)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Manipulation Success Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_title("End-to-End Closed-Loop Vision + RL vs. Privileged Baselines", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Right: 3D Localization Noise Ablation Curve
    rot_pts = abl_data["curves"]["rotary"]
    tog_pts = abl_data["curves"]["toggle"]
    xs = [p["error_3d_mm"] for p in rot_pts]
    rot_sr = [p["success_rate"] * 100 for p in rot_pts]
    tog_sr = [p["success_rate"] * 100 for p in tog_pts]

    ax2.plot(xs, rot_sr, marker="o", linewidth=2.5, markersize=6.5, color="#2563EB", label="SAC Rotary Specialist (Stage 2)")
    ax2.plot(xs, tog_sr, marker="s", linewidth=2.5, markersize=6.5, color="#F59E0B", label="SAC Toggle Specialist (Stage 2)")

    ax2.axvline(2.02, color="#059669", linestyle="--", linewidth=2.0, label="Our 2-View Wrist Stereo (2.02 mm)")
    ax2.axvspan(0.0, 4.0, color="#10B981", alpha=0.12)
    ax2.axvline(15.45, color="#EF4444", linestyle=":", linewidth=1.8, label="Monocular Rotary Depth Err (15.5 mm)")
    ax2.axvline(43.18, color="#DC2626", linestyle="--", linewidth=1.8, label="Monocular Toggle Depth Err (43.2 mm)")

    ax2.set_xlim(-1.5, 58.0)
    ax2.set_ylim(-3, 108)
    ax2.set_xlabel("3D Switch Handle Localization Error (mm)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Stage-2 SAC Success Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_title("RL Sensitivity to 3D Perception Error (Why 2-View Stereo Matters)", fontsize=11.3, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.4)

    plt.tight_layout()
    out_p = SIM_BENCH_DIR / "localization_noise_vs_rl_success.png"
    fig.savefig(out_p, dpi=220)
    shutil.copy2(out_p, RL_RESULTS_DIR / "localization_noise_vs_rl_success.png")
    plt.close(fig)


def add_title_bar(img_bgr: np.ndarray, title: str) -> np.ndarray:
    """Add a clean dark caption header bar above an image tile."""
    h, w = img_bgr.shape[:2]
    bar = np.full((38, w, 3), (24, 26, 32), dtype=np.uint8)
    cv2.putText(bar, title, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.line(bar, (0, 37), (w, 37), (90, 96, 112), 1)
    return np.vstack([bar, img_bgr])


def build_perception_results_gallery() -> list[str]:
    """Curate clean, git-tracked panel switch detection & 3D localization visuals in `perception/results/`."""
    PERC_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d1 = DEBUG_DIR / "step1_sim_detections"
    d2 = DEBUG_DIR / "step2_3d_localization"
    saved: list[str] = []

    # 1. Full panel 6-class detection clean frame
    f01 = d1 / "val_01_frame0000_clean_boxes.png"
    if f01.exists():
        dst = PERC_RESULTS_DIR / "01_full_panel_6class_detections.png"
        shutil.copy2(f01, dst)
        saved.append(dst.name)

    # 2. 2x2 Multi-Angle Wrist Camera Detection Gallery across randomized Stage-2 viewpoints
    tiles_spec = [
        ("val_01_frame0000_clean_boxes.png", "Viewpoint A: Full ERC Panel Overview (All 6 Switch Classes)"),
        ("val_03_frame0025_clean_boxes.png", "Viewpoint B: Oblique Right-Yaw Wrist Survey"),
        ("val_04_frame0042_clean_boxes.png", "Viewpoint C: Close-Range Toggle & Breaker Row Inspection"),
        ("val_06_frame0110_clean_boxes.png", "Viewpoint D: Shifted Stage-2 Panel Pose (+Offset & Yaw)"),
    ]
    loaded_tiles = []
    for fname, cap in tiles_spec:
        p = d1 / fname
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None:
                im_r = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
                loaded_tiles.append(add_title_bar(im_r, cap))
    if len(loaded_tiles) == 4:
        vsep = np.full((loaded_tiles[0].shape[0], 6, 3), 235, dtype=np.uint8)
        row1 = np.hstack([loaded_tiles[0], vsep, loaded_tiles[1]])
        row2 = np.hstack([loaded_tiles[2], vsep, loaded_tiles[3]])
        hsep = np.full((6, row1.shape[1], 3), 235, dtype=np.uint8)
        grid = np.vstack([row1, hsep, row2])
        dst = PERC_RESULTS_DIR / "02_multi_angle_wrist_detections_grid.png"
        cv2.imwrite(str(dst), grid)
        saved.append(dst.name)

    # 3. Raw Wrist RGB vs. MuJoCo Segmentation Ground Truth vs. YOLOv8n Prediction Comparison
    f03 = d1 / "val_03_frame0025_comparison.png"
    if f03.exists():
        dst = PERC_RESULTS_DIR / "03_ground_truth_vs_yolov8n_comparison.png"
        shutil.copy2(f03, dst)
        saved.append(dst.name)

    # 4. Dynamic Arm Approach, Partial Gripper Occlusion & Switch State Flip Sequence (4 stages)
    seq_files = [
        ("episode_step00_start_pose_comparison.png", "1. Start Pose (Switch OFF Detected)"),
        ("episode_step18_approaching_comparison.png", "2. Gripper Approaching Target"),
        ("episode_step38_pushing_switch_comparison.png", "3. Contact & Partial Occlusion"),
        ("episode_step65_flipped_success_comparison.png", "4. Post-Push: Flipped State Verified!"),
    ]
    pred_crops = []
    for fname, cap in seq_files:
        p = d1 / fname
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None:
                # Extract the right-hand YOLOv8n prediction panel (last 1/3 width of the 3-column comparison)
                h, w = im.shape[:2]
                third = w // 3
                crop = im[:, 2 * third : w]
                crop_r = cv2.resize(crop, (640, int(round(640 * crop.shape[0] / crop.shape[1]))), interpolation=cv2.INTER_AREA)
                pred_crops.append(add_title_bar(crop_r, cap))
    if len(pred_crops) == 4:
        vsep = np.full((pred_crops[0].shape[0], 6, 3), 235, dtype=np.uint8)
        r1 = np.hstack([pred_crops[0], vsep, pred_crops[1]])
        r2 = np.hstack([pred_crops[2], vsep, pred_crops[3]])
        hsep = np.full((6, r1.shape[1], 3), 235, dtype=np.uint8)
        dst = PERC_RESULTS_DIR / "04_arm_approach_and_switch_flip_sequence.png"
        cv2.imwrite(str(dst), np.vstack([r1, hsep, r2]))
        saved.append(dst.name)

    # 5. 3D Stereo Triangulated Switch Handles & Push Vectors
    f05 = d2 / "ep00_front_3d_handles_and_goals.png"
    if f05.exists():
        dst = PERC_RESULTS_DIR / "05_3d_stereo_handles_and_push_vectors.png"
        shutil.copy2(f05, dst)
        saved.append(dst.name)

    # 6. 2-View Wrist Stereo vs. Single-View Monocular 3D Diagnostic Card
    f06 = d2 / "ep00_stereo_vs_single_3d_card.png"
    if f06.exists():
        dst = PERC_RESULTS_DIR / "06_stereo_vs_monocular_3d_panel_card.png"
        shutil.copy2(f06, dst)
        saved.append(dst.name)

    # 7 & 8. Closed-loop Wrist Perception -> SAC Switch Flip Storyboards (Rotary & Toggle)
    d3 = DEBUG_DIR / "step3_closed_loop"
    for src_n, dst_n in [
        ("storyboard_rotary_panel_main_switch_1.png", "07_closed_loop_rotary_switch_flip.png"),
        ("storyboard_toggle_panel_switch_1.png", "08_closed_loop_toggle_switch_flip.png"),
    ]:
        if (d3 / src_n).exists():
            shutil.copy2(d3 / src_n, PERC_RESULTS_DIR / dst_n)
            saved.append(dst_n)

    return saved


def sync_to_windows_if_in_wsl() -> None:
    """Mirror generated presentation assets into the Windows workspace when executed inside WSL."""
    win_root = Path("/mnt/c/Users/Marko/personal/UCU/third_year/ai/project/robotic-arm-switch-controller")
    if not win_root.exists() or win_root.resolve() == REPO_ROOT.resolve():
        return

    for rel_dir in ("perception/benchmarks/simulation", "perception/results", "rl/results"):
        src_d = REPO_ROOT / rel_dir
        dst_d = win_root / rel_dir
        dst_d.mkdir(parents=True, exist_ok=True)
        for item in src_d.iterdir():
            if item.is_file():
                shutil.copy2(item, dst_d / item.name)
    print(f"Synced benchmarks and results to Windows workspace: {win_root}")


def main() -> None:
    eval_data = copy_ultralytics_sim_artifacts()
    loc_data, cl_data, abl_data = copy_3d_and_closed_loop_jsons()
    plot_per_class_detection_metrics(eval_data)
    plot_3d_stereo_vs_monocular(loc_data)
    plot_closed_loop_and_noise_ablation(cl_data, abl_data)
    gallery_files = build_perception_results_gallery()
    sync_to_windows_if_in_wsl()

    print("Generated simulation benchmarks in:", SIM_BENCH_DIR)
    for p in sorted(SIM_BENCH_DIR.iterdir()):
        print("  +", p.name)
    print("Generated perception visual gallery in:", PERC_RESULTS_DIR)
    for g in gallery_files:
        print("  +", g)


if __name__ == "__main__":
    main()
