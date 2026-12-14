"""Benchmark 3D switch localization accuracy (Single-View vs 2-View Active Stereo) on Stage-2 panels.

Evaluates `PanelPerceptionBridge` across randomized Stage-2 episodes (+-5 cm panel position noise,
+-0.2 rad panel yaw, random switch ON/OFF states) using physical PD-servo stop-and-shoot wrist poses
with zero privileged panel information, and saves visual 3D alignment overlays to
`debug_outputs/step2_3d_localization/`.

Usage:
  MUJOCO_GL=egl python rl/scripts/check_localization.py --episodes 25
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

RL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from src.panel_env import PanelSwitchEnv  # noqa: E402
from src.perception_bridge import (  # noqa: E402
    DetectedSwitch3D,
    PanelPerceptionBridge,
    PanelPerceptionResult,
    active_perceive_panel,
)


def true_switch_state(env: PanelSwitchEnv, sw_name: str) -> str:
    lo, hi = env.switch_range[sw_name]
    mid = 0.5 * (lo + hi)
    q = float(env.data.qpos[env.switch_qadr[sw_name]])
    kind = env.switch_kind[sw_name]
    if kind == "breaker":
        return "off" if q > mid else "on"
    return "on" if q > mid else "off"


def true_handle_curr_and_goal(env: PanelSwitchEnv, sw_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read ground-truth current and opposite-end 3D handle site positions (for evaluation only)."""
    m, d = env.model, env.data
    qadr = env.switch_qadr[sw_name]
    q_orig = float(d.qpos[qadr])
    lo, hi = env.switch_range[sw_name]
    q_goal = float(lo if q_orig > 0.5 * (lo + hi) else hi)

    h_curr = env.handle_pos(sw_name).copy()
    d.qpos[qadr] = q_goal
    mujoco.mj_kinematics(m, d)
    h_goal = env.handle_pos(sw_name).copy()
    d.qpos[qadr] = q_orig
    mujoco.mj_kinematics(m, d)
    return h_curr, h_goal


def project_3d_to_camera(
    pts_world: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into pixel coordinates (u, v) and forward depth z_fwd."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy_rad = np.radians(float(model.cam_fovy[cam_id]))
    fy = (height / 2.0) / np.tan(0.5 * fovy_rad)
    fx = fy
    cx, cy = width / 2.0, height / 2.0

    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    p_cam = (pts_world - cam_pos) @ cam_rot
    z_fwd = -p_cam[:, 2]
    z_safe = np.maximum(z_fwd, 1e-3)
    u = cx + fx * (p_cam[:, 0] / z_safe)
    v = cy - fy * (p_cam[:, 1] / z_safe)
    return np.column_stack([u, v]), z_fwd


def render_3d_alignment_card(
    env: PanelSwitchEnv,
    res_two: PanelPerceptionResult,
    res_one: PanelPerceptionResult,
    gt_switches: dict[str, dict],
    ep_idx: int,
    out_dir: Path,
) -> None:
    """Render a 4-panel visual diagnostic card comparing 2-View vs Single-View 3D handle predictions."""
    m, d = env.model, env.data
    w, h = 640, 480
    r = mujoco.Renderer(m, h, w)

    # Temporarily swing arm base away so `panel_front` and `closeup` show all 24 handles unobstructed
    q_saved = d.qpos[env.arm_qadr].copy()
    d.qpos[env.arm_qadr[0]] = 0.0
    mujoco.mj_kinematics(m, d)

    def draw_overlay(cam_name: str, res: PanelPerceptionResult, title: str) -> np.ndarray:
        r.update_scene(d, cam_name)
        bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

        # Draw Ground-Truth handles (green circle) and push vector (dark green thin line)
        gt_curr = np.array([v["h_curr"] for v in gt_switches.values()])
        gt_goal = np.array([v["h_goal"] for v in gt_switches.values()])
        uv_gt_c, z_gt = project_3d_to_camera(gt_curr, m, d, cam_name, w, h)
        uv_gt_g, _ = project_3d_to_camera(gt_goal, m, d, cam_name, w, h)
        for (uc, vc), (ug, vg), zv in zip(uv_gt_c, uv_gt_g, z_gt):
            if zv <= 0.05:
                continue
            p1 = (int(round(uc)), int(round(vc)))
            p2 = (int(round(ug)), int(round(vg)))
            cv2.circle(bgr, p1, 6, (50, 225, 50), 2, cv2.LINE_AA)
            cv2.line(bgr, p1, p2, (40, 150, 40), 1, cv2.LINE_AA)

        # Draw Vision-Estimated handles (red/orange crosshair + bright yellow push arrow -> handle_goal)
        if res.switches:
            est_curr = np.array([s.handle_pos for s in res.switches])
            est_goal = np.array([s.handle_goal for s in res.switches])
            uv_ec, z_ec = project_3d_to_camera(est_curr, m, d, cam_name, w, h)
            uv_eg, _ = project_3d_to_camera(est_goal, m, d, cam_name, w, h)
            for (uc, vc), (ug, vg), zv in zip(uv_ec, uv_eg, z_ec):
                if zv <= 0.05:
                    continue
                p1 = (int(round(uc)), int(round(vc)))
                p2 = (int(round(ug)), int(round(vg)))
                cv2.arrowedLine(bgr, p1, p2, (0, 230, 255), 2, cv2.LINE_AA, tipLength=0.28)
                cv2.drawMarker(bgr, p1, (40, 50, 255), cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)

        # Compute mean 3D handle error on this episode for title badge
        errs_mm = []
        for gt in gt_switches.values():
            m_sw = res.match_nearest(gt["h_curr"], kind=gt["kind"])
            if m_sw is not None and np.linalg.norm(m_sw.handle_pos - gt["h_curr"]) < 0.08:
                errs_mm.append(1000.0 * float(np.linalg.norm(m_sw.handle_pos - gt["h_curr"])))
        mean_mm = float(np.mean(errs_mm)) if errs_mm else float("nan")
        n_ang = float(np.degrees(np.arccos(np.clip(res.panel_normal @ env.panel_normal(), -1.0, 1.0))))

        cv2.rectangle(bgr, (8, 8), (632, 62), (20, 20, 20), -1)
        cv2.putText(bgr, title, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 2, cv2.LINE_AA)
        sub = f"Mean 3D handle err: {mean_mm:.1f} mm | Normal err: {n_ang:.2f} deg | Green O=True, Red +=Est, Arrow=Goal"
        cv2.putText(bgr, sub, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 235, 255), 1, cv2.LINE_AA)
        return bgr

    try:
        # Top row: the two wrist-camera YOLO views captured during stop-and-shoot
        v1 = res_two.annotated_bgr[0].copy()
        v2 = res_two.annotated_bgr[1].copy()
        cv2.rectangle(v1, (10, 444), (275, 474), (20, 20, 20), -1)
        cv2.putText(v1, "Stop & Shoot Wrist View 1 (Left)", (14, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(v2, (10, 444), (285, 474), (20, 20, 20), -1)
        cv2.putText(v2, "Stop & Shoot Wrist View 2 (Right)", (14, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)

        # Bottom row: 3D projections onto closeup camera comparing Single-View vs 2-View Stereo
        b_one = draw_overlay("closeup", res_one, f"Ep #{ep_idx}: Single-View Box-Size 3D Projection (closeup cam)")
        b_two = draw_overlay("closeup", res_two, f"Ep #{ep_idx}: 2-View Stereo + Plane Fit 3D Projection (closeup cam)")
        b_front = draw_overlay("panel_front", res_two, f"Ep #{ep_idx}: 2-View Stereo 3D Handles & Push Arrows (front cam)")

        div_v = np.full((h, 6, 3), 240, dtype=np.uint8)
        top_row = np.concatenate([v1, div_v, v2], axis=1)
        bot_row = np.concatenate([b_one, div_v, b_two], axis=1)
        div_h = np.full((6, top_row.shape[1], 3), 240, dtype=np.uint8)
        grid = np.concatenate([top_row, div_h, bot_row], axis=0)

        cv2.imwrite(str(out_dir / f"ep{ep_idx:02d}_stereo_vs_single_3d_card.png"), grid)
        cv2.imwrite(str(out_dir / f"ep{ep_idx:02d}_front_3d_handles_and_goals.png"), b_front)
    finally:
        d.qpos[env.arm_qadr] = q_saved
        mujoco.mj_kinematics(m, d)
        r.close()


def evaluate_mode(
    res: PanelPerceptionResult,
    gt_switches: dict[str, dict],
    true_normal: np.ndarray,
    stats: dict,
) -> None:
    ang_deg = float(np.degrees(np.arccos(np.clip(res.panel_normal @ true_normal, -1.0, 1.0))))
    stats["normal_deg"].append(ang_deg)

    for sw_name, gt in gt_switches.items():
        kind = gt["kind"]
        cand: DetectedSwitch3D | None = res.match_nearest(gt["h_curr"], kind=kind)
        # Associate if within 45 mm in 3D (for single-view depth error, check 80 mm)
        if cand is None or float(np.linalg.norm(cand.handle_pos - gt["h_curr"])) > 0.090:
            stats[f"{kind}_detected"].append(0.0)
            stats["all_detected"].append(0.0)
            continue

        err_vec = cand.handle_pos - gt["h_curr"]
        err_3d_mm = 1000.0 * float(np.linalg.norm(err_vec))
        err_depth_mm = 1000.0 * abs(float(err_vec @ true_normal))
        err_inplane_mm = 1000.0 * float(np.linalg.norm(err_vec - float(err_vec @ true_normal) * true_normal))
        err_goal_mm = 1000.0 * float(np.linalg.norm(cand.handle_goal - gt["h_goal"]))
        state_ok = float(cand.state == gt["state"])

        for prefix in ("all", kind):
            stats[f"{prefix}_detected"].append(1.0)
            stats[f"{prefix}_state_acc"].append(state_ok)
            stats[f"{prefix}_err3d_mm"].append(err_3d_mm)
            stats[f"{prefix}_depth_mm"].append(err_depth_mm)
            stats[f"{prefix}_inplane_mm"].append(err_inplane_mm)
            stats[f"{prefix}_goal_mm"].append(err_goal_mm)


def summarize(stats: dict) -> dict:
    out = {"normal_err_deg_mean": round(float(np.mean(stats["normal_deg"])), 3)}
    for prefix in ("all", "rotary", "toggle", "breaker"):
        e3 = stats.get(f"{prefix}_err3d_mm", [])
        out[prefix] = {
            "recall": round(float(np.mean(stats.get(f"{prefix}_detected", [0.0]))), 4),
            "state_acc": round(float(np.mean(stats.get(f"{prefix}_state_acc", [0.0]))), 4),
            "handle_3d_mean_mm": round(float(np.mean(e3)), 2) if e3 else None,
            "handle_3d_median_mm": round(float(np.median(e3)), 2) if e3 else None,
            "handle_3d_p90_mm": round(float(np.percentile(e3, 90)), 2) if e3 else None,
            "depth_mean_mm": round(float(np.mean(stats.get(f"{prefix}_depth_mm", []))), 2) if e3 else None,
            "inplane_mean_mm": round(float(np.mean(stats.get(f"{prefix}_inplane_mm", []))), 2) if e3 else None,
            "goal_3d_mean_mm": round(float(np.mean(stats.get(f"{prefix}_goal_mm", []))), 2) if e3 else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--debug-cards", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "debug_outputs" / "step2_3d_localization",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bridge = PanelPerceptionBridge()
    env = PanelSwitchEnv(kind="all", stage=2, action_mode="cartesian")

    stats_single: dict[str, list[float]] = defaultdict(list)
    stats_two: dict[str, list[float]] = defaultdict(list)

    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        true_normal = env.panel_normal().copy()

        gt_switches = {}
        for sw_name in env.switch_names:
            hc, hg = true_handle_curr_and_goal(env, sw_name)
            gt_switches[sw_name] = {
                "kind": env.switch_kind[sw_name],
                "state": true_switch_state(env, sw_name),
                "h_curr": hc,
                "h_goal": hg,
            }

        # Physical stop-and-shoot 2-view sweep (also reuse View 1 to benchmark Single-View fairly!)
        res_two = active_perceive_panel(env, bridge, mode="two_view", return_to_start=True)

        # Re-evaluate View 1 alone via Single-View `SwitchLocalizer` for head-to-head comparison
        env_sv = env
        res_one = active_perceive_panel(env_sv, bridge, mode="single_view", return_to_start=True)

        evaluate_mode(res_one, gt_switches, true_normal, stats_single)
        evaluate_mode(res_two, gt_switches, true_normal, stats_two)

        if ep < args.debug_cards:
            render_3d_alignment_card(env, res_two, res_one, gt_switches, ep, out_dir)

    env.close()

    sum_single = summarize(stats_single)
    sum_two = summarize(stats_two)
    report = {"episodes": args.episodes, "stage": 2, "single_view": sum_single, "two_view_stereo": sum_two}
    (out_dir / "localization_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print(f"STAGE-2 3D SWITCH LOCALIZATION BENCHMARK ({args.episodes} randomized panels, {args.episodes * 24} switches)")
    print("=" * 88)
    for label, s in [("SINGLE-VIEW (Box-Size Depth)", sum_single), ("2-VIEW ACTIVE STEREO + PLANE FIT", sum_two)]:
        print(f"\n>>> {label}  |  Panel Normal Mean Error: {s['normal_err_deg_mean']:.2f} deg")
        print(f"{'Kind':<10} {'Recall':>8} {'StateAcc':>9} {'3D Mean':>10} {'3D Med':>9} {'3D P90':>9} {'Depth':>9} {'InPlane':>9} {'Goal 3D':>10}")
        print("-" * 88)
        for k in ("all", "rotary", "toggle", "breaker"):
            r = s[k]
            fmt = lambda v, w=8: f"{v:{w}.2f}mm" if v is not None else f"{'N/A':>{w+2}}"
            print(
                f"{k:<10} {100*r['recall']:7.1f}% {100*r['state_acc']:8.1f}% "
                f"{fmt(r['handle_3d_mean_mm'], 8)} {fmt(r['handle_3d_median_mm'], 7)} {fmt(r['handle_3d_p90_mm'], 7)} "
                f"{fmt(r['depth_mean_mm'], 7)} {fmt(r['inplane_mean_mm'], 7)} {fmt(r['goal_3d_mean_mm'], 8)}"
            )
    print("=" * 88)
    print(f"Saved {args.debug_cards} visual 3D alignment cards to: {out_dir}")

    win_dir = Path("/mnt/c/Users/Marko/personal/UCU/third_year/ai/project/robotic-arm-switch-controller/debug_outputs/step2_3d_localization")
    if win_dir.exists() and win_dir.resolve() != out_dir.resolve():
        shutil.rmtree(win_dir)
    if Path("/mnt/c/Users/Marko/personal/UCU/third_year/ai/project/robotic-arm-switch-controller").exists():
        win_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, win_dir)
        print(f"Synced debug cards to Windows: {win_dir}")


if __name__ == "__main__":
    main()
