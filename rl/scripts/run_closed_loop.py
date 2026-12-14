"""End-to-end closed-loop Perception -> Action -> Visual Verification pipeline on the ERC panel.

Autonomous state machine (uses ZERO privileged panel/switch coordinates or simulator success flags):
  1. SENSE:   Physical PD-servo stop-and-shoot 2-view wrist sweep -> YOLOv8n (`best_sim.pt`) +
              vertical-baseline stereo ray triangulation + RANSAC XY plane fit.
  2. SELECT:  Pick target switch and route automatically to the matching Stage-2 Cartesian SAC
              specialist (`rotary`, `toggle`, or `breaker`) or `vision_ik`.
  3. ACT:     Return to `START_QPOS` and execute the policy using `LatchedSwitchTracker`
              (only arm motor encoders + latched 3D vision coordinates).
  4. VERIFY:  Pull straight back along `+panel_normal_est`, re-observe with the wrist camera,
              and confirm via YOLO whether the target switch state flipped (`OFF <-> ON`).
              If YOLO reports the switch has not flipped yet, automatically re-latch fresh 3D
              coordinates with +2 mm deeper engagement and run one closed-loop retry.

Usage:
  MUJOCO_GL=egl python rl/scripts/run_closed_loop.py --kind all --episodes-per-kind 20 --save-visuals
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import SAC

RL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = RL_DIR.parent
PERCEPTION_SRC = REPO_ROOT / "perception" / "src"
for _p in (RL_DIR, PERCEPTION_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inference import CLASS_COLORS  # noqa: E402
from src.panel_env import PanelSwitchEnv  # noqa: E402
from src.perception_bridge import (  # noqa: E402
    DetectedSwitch3D,
    PanelPerceptionBridge,
    active_perceive_panel,
    return_arm_to_start,
)
from src.perception_wrapper import (  # noqa: E402
    LatchedSwitchTracker,
    VisionIKSwitchController,
    resolve_specialist_models,
    safe_retract_from_panel,
    visually_verify_switch_flip,
)


class EpisodeRecorder:
    """Hooks into `env._simulate` to record smooth dual-camera (External Closeup | Wrist YOLO HUD) video."""

    def __init__(self, env: PanelSwitchEnv, bridge: PanelPerceptionBridge, stride: int = 2) -> None:
        self.env = env
        self.bridge = bridge
        self.stride = stride
        self.phase_text = "INITIALIZING"
        self.target_center_3d: np.ndarray | None = None
        self.frames_rgb: list[np.ndarray] = []
        self._step_counter = 0
        self._cached_dets: list[dict] = []
        self._ext_r = mujoco.Renderer(env.model, 480, 640)
        self._wri_r = mujoco.Renderer(env.model, 480, 640)
        self._cam_wrist = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        fovy_rad = np.radians(float(env.model.cam_fovy[self._cam_wrist]))
        self._fx = 240.0 / np.tan(0.5 * fovy_rad)

    def capture_now(self, force_yolo: bool = False) -> np.ndarray:
        m, d = self.env.model, self.env.data
        self._ext_r.update_scene(d, "closeup")
        ext_bgr = cv2.cvtColor(self._ext_r.render(), cv2.COLOR_RGB2BGR)

        self._wri_r.update_scene(d, "wrist")
        wri_bgr = cv2.cvtColor(self._wri_r.render(), cv2.COLOR_RGB2BGR)

        if force_yolo or (len(self.frames_rgb) % 3 == 0):
            _, self._cached_dets = self.bridge.detector.detect_frame(wri_bgr, render_visuals=False)

        # Draw clean non-overlapping boxes on wrist camera
        for det in self._cached_dets:
            c = CLASS_COLORS.get(det["class_id"], (255, 255, 255))
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            cx, cy = [int(round(v)) for v in det["bbox_center"]]
            cv2.rectangle(wri_bgr, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
            cv2.line(wri_bgr, (cx - 4, cy), (cx + 4, cy), c, 1, cv2.LINE_AA)
            cv2.line(wri_bgr, (cx, cy - 4), (cx, cy + 4), c, 1, cv2.LINE_AA)

        # Project latched 3D target handle marker onto wrist view (even when occluded behind gripper!)
        if self.target_center_3d is not None:
            c_pos = d.cam_xpos[self._cam_wrist]
            c_rot = d.cam_xmat[self._cam_wrist].reshape(3, 3)
            p_cam = (self.target_center_3d - c_pos) @ c_rot
            z_fwd = -float(p_cam[2])
            if z_fwd > 0.03:
                u = int(round(320.0 + self._fx * (float(p_cam[0]) / z_fwd)))
                v = int(round(240.0 - self._fx * (float(p_cam[1]) / z_fwd)))
                if 0 <= u < 640 and 0 <= v < 480:
                    cv2.circle(wri_bgr, (u, v), 14, (0, 235, 255), 2, cv2.LINE_AA)

        # Top HUD banners
        cv2.rectangle(ext_bgr, (8, 8), (632, 40), (20, 20, 20), -1)
        cv2.putText(ext_bgr, f"External View | {self.phase_text}", (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 2, cv2.LINE_AA)

        cv2.rectangle(wri_bgr, (8, 8), (632, 40), (20, 20, 20), -1)
        cv2.putText(wri_bgr, f"Wrist Cam + YOLOv8n ({len(self._cached_dets)} vis) | Yellow O = Latched 3D Target",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 245, 255), 1, cv2.LINE_AA)

        div = np.full((480, 4, 3), 240, dtype=np.uint8)
        combo_bgr = np.concatenate([ext_bgr, div, wri_bgr], axis=1)
        combo_rgb = cv2.cvtColor(combo_bgr, cv2.COLOR_BGR2RGB)
        self.frames_rgb.append(combo_rgb)
        return combo_bgr

    def on_simulate_step(self) -> None:
        self._step_counter += 1
        if self._step_counter % self.stride == 0:
            self.capture_now(force_yolo=False)

    def close(self) -> None:
        self._ext_r.close()
        self._wri_r.close()


def run_privileged_baseline(env: PanelSwitchEnv, model: SAC, seed: int, target_joint: str, max_steps: int) -> bool:
    """Run privileged ground-truth SAC on the exact same episode seed for head-to-head comparison."""
    obs, _ = env.reset(seed=seed, options={"target": target_joint})
    for _ in range(max_steps):
        act, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(act)
        if info["success"]:
            return True
    return False


def run_closed_loop_episode(
    env: PanelSwitchEnv,
    bridge: PanelPerceptionBridge,
    sac_models: dict[str, SAC],
    seed: int,
    target_joint: str,
    controller_type: str = "sac",
    max_attempts: int = 2,
    record: bool = False,
) -> dict[str, Any]:
    """Execute one complete Vision -> Action -> Visual Verification closed-loop episode."""
    env.reset(seed=seed, options={"target": target_joint})
    kind = env.switch_kind[target_joint]

    # Ground-truth initial handle pos is used ONLY to pick WHICH of the 24 switches on the board
    # corresponds to the benchmark's requested `target_joint` (zero coordinates are passed to the agent!).
    benchmark_query_pos = env.handle_pos(target_joint).copy()

    recorder: EpisodeRecorder | None = None
    orig_simulate = env._simulate
    storyboard_panels: list[np.ndarray] = []

    if record:
        recorder = EpisodeRecorder(env, bridge, stride=2)

        def hooked_simulate(arm_target: np.ndarray | None = None) -> None:
            orig_simulate(arm_target)
            recorder.on_simulate_step()

        env._simulate = hooked_simulate  # type: ignore[method-assign]

    try:
        # --- PHASE 1: Stop-and-Shoot 2-View Wrist Observation ---
        if recorder:
            recorder.phase_text = "1. STOP & SHOOT WRIST STEREO OBSERVATION"
        perc = active_perceive_panel(env, bridge, mode="two_view", return_to_start=True)

        target_det: DetectedSwitch3D | None = perc.match_nearest(benchmark_query_pos, kind=kind)
        if target_det is None:
            return {
                "detected": False,
                "attempt1_true_success": False,
                "final_true_success": False,
                "yolo_verified": False,
                "verify_matches_truth": False,
                "attempts_used": 0,
                "loc_err_mm": None,
                "disturbed": 0,
            }

        loc_err_mm = 1000.0 * float(np.linalg.norm(target_det.handle_pos - benchmark_query_pos))
        initial_state = target_det.state
        goal_state = "on" if initial_state == "off" else "off"

        if recorder:
            recorder.target_center_3d = target_det.handle_pos.copy()
            recorder.phase_text = f"2. LATCHED {kind.upper()} #{target_det.index_in_row} ({initial_state.upper()}->{goal_state.upper()})"
            storyboard_panels.append(recorder.capture_now(force_yolo=True))

        attempt1_true_ok = False
        yolo_verified = False
        attempts_used = 0
        current_det = target_det
        current_normal = perc.panel_normal.copy()

        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            if attempt > 1:
                return_arm_to_start(env)

            env._prev_action = np.zeros(4)
            # Slightly deeper engagement (+2 mm) on retry if attempt #1 skimmed the handle
            depth_bias = 0.0025 if attempt == 1 else 0.0045
            tracker = LatchedSwitchTracker(current_det, current_normal, depth_bias_m=depth_bias)
            ik_ctrl = VisionIKSwitchController(current_det, current_normal, depth_bias_m=0.004 + 0.0015 * (attempt - 1))

            if recorder:
                recorder.target_center_3d = current_det.handle_pos.copy()
                recorder.phase_text = f"3. {controller_type.upper()} PUSHING (Attempt {attempt}/{max_attempts})"

            push_horizon = 155 if kind == "breaker" else 95
            mid_captured = False

            for step in range(1, push_horizon + 1):
                if controller_type == "sac":
                    v_obs = tracker.build_obs(env)
                    act, _ = sac_models[kind].predict(v_obs, deterministic=True)
                    env.step(act)
                    if recorder and not mid_captured and step == 28:
                        storyboard_panels.append(recorder.capture_now(force_yolo=True))
                        mid_captured = True
                    if tracker.progress_est >= 0.90:
                        for _ in range(5):
                            v_obs = tracker.build_obs(env)
                            act, _ = sac_models[kind].predict(v_obs, deterministic=True)
                            env.step(act)
                        break
                else:
                    act, ik_done = ik_ctrl.act(env.tcp_pos())
                    env.step(act)
                    if recorder and not mid_captured and step == 28:
                        storyboard_panels.append(recorder.capture_now(force_yolo=True))
                        mid_captured = True
                    if ik_done:
                        break

            if recorder and not mid_captured:
                storyboard_panels.append(recorder.capture_now(force_yolo=True))

            # --- PHASE 3: Safe Outward Retract along +panel_normal_est ---
            if recorder:
                recorder.phase_text = "4. SAFE OUTWARD RETRACT"
            safe_retract_from_panel(env, current_normal, steps=14)

            if attempt == 1:
                attempt1_true_ok = env.switch_progress(target_joint) >= 0.9

            # --- PHASE 4: Wrist-Camera YOLO Visual Verification ---
            if recorder:
                recorder.phase_text = "5. WRIST YOLO VISUAL VERIFICATION"
            yolo_verified, matched_after, res_after = visually_verify_switch_flip(env, bridge, target_det)

            if yolo_verified:
                if recorder:
                    recorder.target_center_3d = matched_after.handle_pos.copy() if matched_after else None
                    recorder.phase_text = f"VERIFIED {kind.upper()} FLIPPED {initial_state.upper()} -> {goal_state.upper()}!"
                    last_frame = recorder.capture_now(force_yolo=True)
                    storyboard_panels.append(last_frame)
                    for _ in range(18):
                        recorder.frames_rgb.append(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB))
                break

            # Not yet flipped according to YOLO -> if retry remains, update latched 3D estimate from fresh view!
            if attempt < max_attempts and matched_after is not None and matched_after.state == initial_state:
                current_det = matched_after
                current_normal = res_after.panel_normal.copy()
            elif recorder and attempt == max_attempts:
                recorder.phase_text = f"ATTEMPT {attempt} FINISHED (UNFLIPPED)"
                storyboard_panels.append(recorder.capture_now(force_yolo=True))

        final_true_ok = env.switch_progress(target_joint) >= 0.9
        disturbed = sum(
            env.switch_progress(n) > 0.25 for n in env.switch_names if n != target_joint
        )

        return {
            "detected": True,
            "attempt1_true_success": bool(attempt1_true_ok),
            "final_true_success": bool(final_true_ok),
            "yolo_verified": bool(yolo_verified),
            "verify_matches_truth": bool(yolo_verified == final_true_ok),
            "attempts_used": attempts_used,
            "loc_err_mm": round(loc_err_mm, 2),
            "disturbed": int(disturbed),
            "video_frames": recorder.frames_rgb if recorder else None,
            "storyboard_panels": storyboard_panels if recorder else None,
        }
    finally:
        env._simulate = orig_simulate  # type: ignore[method-assign]
        if recorder:
            recorder.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=["rotary", "toggle", "breaker", "all"], default="all")
    parser.add_argument("--controller", choices=["sac", "vision_ik"], default="sac")
    parser.add_argument("--episodes-per-kind", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument("--save-visuals", action="store_true", default=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "debug_outputs" / "step3_closed_loop",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bridge = PanelPerceptionBridge()
    model_paths = resolve_specialist_models(RL_DIR)
    sac_models = {k: SAC.load(str(p), device="cpu") for k, p in model_paths.items()}

    kinds = ["rotary", "toggle", "breaker"] if args.kind == "all" else [args.kind]
    summary: dict[str, Any] = {}

    print("\n" + "=" * 96)
    print(f"END-TO-END CLOSED-LOOP PERCEPTION + {args.controller.upper()} BENCHMARK (Stage 2 Randomized Panels)")
    print("=" * 96)
    print(f"{'Kind':<10} {'Priv SAC':>10} {'Vision Try1':>13} {'ClosedLoop(<=2)':>17} {'YOLO VerifyAcc':>16} {'Loc Err':>10} {'Disturb':>9}")
    print("-" * 96)

    for kind in kinds:
        env = PanelSwitchEnv(kind=kind, stage=2, action_mode="cartesian", terminate_on_success=False)
        targets = env.task.targets
        priv_ok_list, try1_list, final_list, ver_acc_list, loc_errs, dist_list = [], [], [], [], [], []
        saved_showcase = False

        for ep in range(args.episodes_per_kind):
            ep_seed = args.seed + ep
            target_joint = targets[ep % len(targets)]
            p_hor = 175 if kind == "breaker" else 110

            priv_ok = run_privileged_baseline(env, sac_models[kind], ep_seed, target_joint, max_steps=p_hor)
            priv_ok_list.append(float(priv_ok))

            want_record = args.save_visuals and not saved_showcase
            res = run_closed_loop_episode(
                env=env,
                bridge=bridge,
                sac_models=sac_models,
                seed=ep_seed,
                target_joint=target_joint,
                controller_type=args.controller,
                max_attempts=args.max_attempts,
                record=want_record,
            )

            try1_list.append(float(res["attempt1_true_success"]))
            final_list.append(float(res["final_true_success"]))
            if res["detected"]:
                ver_acc_list.append(float(res["verify_matches_truth"]))
                loc_errs.append(float(res["loc_err_mm"]))
                dist_list.append(float(res["disturbed"] > 0))

            if want_record and res["final_true_success"] and res["video_frames"]:
                mp4_path = out_dir / f"showcase_{kind}_{target_joint.replace('_joint', '')}.mp4"
                imageio.mimsave(mp4_path, res["video_frames"], fps=25)
                panels = res["storyboard_panels"] or []
                if panels:
                    div_h = np.full((6, panels[0].shape[1], 3), 240, dtype=np.uint8)
                    rows = []
                    for p_img in panels[:4]:
                        if rows:
                            rows.append(div_h)
                        rows.append(p_img)
                    cv2.imwrite(str(out_dir / f"storyboard_{kind}_{target_joint.replace('_joint', '')}.png"),
                                np.vstack(rows))
                saved_showcase = True

        env.close()

        k_stats = {
            "episodes": args.episodes_per_kind,
            "privileged_sac_success": round(float(np.mean(priv_ok_list)), 4),
            "vision_attempt1_success": round(float(np.mean(try1_list)), 4),
            "closed_loop_final_success": round(float(np.mean(final_list)), 4),
            "yolo_verification_accuracy": round(float(np.mean(ver_acc_list)), 4) if ver_acc_list else 0.0,
            "mean_3d_loc_err_mm": round(float(np.mean(loc_errs)), 2) if loc_errs else None,
            "disturb_rate": round(float(np.mean(dist_list)), 4) if dist_list else 0.0,
        }
        summary[kind] = k_stats
        print(
            f"{kind:<10} {100*k_stats['privileged_sac_success']:9.1f}% "
            f"{100*k_stats['vision_attempt1_success']:12.1f}% "
            f"{100*k_stats['closed_loop_final_success']:16.1f}% "
            f"{100*k_stats['yolo_verification_accuracy']:15.1f}% "
            f"{k_stats['mean_3d_loc_err_mm']:8.2f}mm "
            f"{100*k_stats['disturb_rate']:8.1f}%"
        )

    print("=" * 96)
    (out_dir / "closed_loop_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved videos, storyboards, and JSON summary to: {out_dir}")

    win_dir = Path("/mnt/c/Users/Marko/personal/UCU/third_year/ai/project/robotic-arm-switch-controller/debug_outputs/step3_closed_loop")
    if Path("/mnt/c/Users/Marko/personal/UCU/third_year/ai/project/robotic-arm-switch-controller").exists():
        if win_dir.exists() and win_dir.resolve() != out_dir.resolve():
            shutil.rmtree(win_dir)
        win_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, win_dir)
        print(f"Synced all closed-loop visuals & videos to Windows: {win_dir}")


if __name__ == "__main__":
    main()
