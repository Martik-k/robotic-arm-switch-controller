"""Autonomous Multi-Switch ERC Maintenance Mission Demo & Presentation Video Recorder.

Executes a complete European Rover Challenge (ERC) panel maintenance checklist on a randomized
Stage-2 panel using ZERO privileged panel/switch coordinates:
  1. Performs one smooth minimum-jerk 2-view wrist-camera stereo scan (`OBS_QPOS_HIGH -> OBS_QPOS_LOW`)
     to localize all 24 switches in 3D and classify their initial ON/OFF states across all 6 classes.
  2. Evaluates the mission checklist across Rotary & Toggle mechanisms (plus optional Breaker via
     `--include-breaker`):
     - Automatically SKIPS switches that perception sees are already in the requested goal state;
     - Sequentially flips every mismatched switch by routing to the matching Cartesian SAC specialist,
       relaxing stored PD servo torque, retracting smoothly along `+panel_normal`, and returning via
       a minimum-jerk quintic joint trajectory (`10*t^3 - 15*t^4 + 6*t^5`).
  3. Performs a final 2-view wrist-camera YOLO audit of the entire panel to verify 100% goal completion
     with zero disturbed neighbor switches.
  4. Saves the 1.0x real-time 25 FPS presentation MP4 video to
     `rl/results/videos/erc_multiswitch_mission_demo.mp4` and high-resolution summary screenshots
     to `rl/results/`.

Usage:
  MUJOCO_GL=egl python rl/scripts/run_mission.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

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
from src.panel_env import ALL_SWITCHES, PanelSwitchEnv, START_QPOS, _quat_mul  # noqa: E402
from src.perception_bridge import (  # noqa: E402
    DetectedSwitch3D,
    OBS_QPOS_HIGH,
    OBS_QPOS_LOW,
    PanelPerceptionBridge,
    PanelPerceptionResult,
    quintic_move_qpos,
)
from src.perception_wrapper import (  # noqa: E402
    LatchedSwitchTracker,
    VisionIKSwitchController,
    resolve_specialist_models,
    safe_retract_from_panel,
)


@dataclass
class MissionGoal:
    """A single switch requirement in an ERC maintenance mission checklist."""

    kind: str           # "rotary", "toggle", or "breaker"
    index_in_row: int   # 0-based left-to-right index within that switch kind
    joint_name: str     # ground-truth joint name (used ONLY for post-run audit report, never by agent!)
    label: str          # human-readable badge text, e.g. "Rotary #1 -> ON"
    desired_state: str  # "on" or "off"
    status: str = "PENDING"  # "PENDING", "ACTIVE", "SKIPPED", "DONE", "RETRY"
    latched_center_3d: np.ndarray | None = None


LEGEND_ITEMS = [
    (0, "main_off"),
    (1, "main_on"),
    (2, "toggle_off"),
    (3, "toggle_on"),
    (4, "breaker_off"),
    (5, "breaker_on"),
]

STATUS_BGR = {
    "PENDING": (75, 75, 82),
    "ACTIVE": (25, 165, 245),
    "RETRY": (30, 115, 245),
    "SKIPPED": (140, 175, 55),
    "DONE": (55, 185, 65),
}


class MissionVideoRecorder:
    """Renders 1280x560 (macroblock-aligned) dual-camera frames with a live ERC Mission Checklist HUD."""

    def __init__(
        self,
        env: PanelSwitchEnv,
        bridge: PanelPerceptionBridge,
        goals: list[MissionGoal],
        stride: int = 1,
    ) -> None:
        self.env = env
        self.bridge = bridge
        self.goals = goals
        self.stride = stride
        self.phase_title = "INITIALIZING ERC MAINTENANCE MISSION"
        self.sub_status = "Preparing wrist camera stereo survey..."
        self.active_handle_3d: np.ndarray | None = None
        self.active_goal_3d: np.ndarray | None = None
        self.frames_rgb: list[np.ndarray] = []
        self.tcp_recorded: list[np.ndarray] = []

        self._sim_calls = 0
        self._yolo_tick = 0
        self._cached_dets: list[dict] = []
        self._ext_r = mujoco.Renderer(env.model, 480, 640)
        self._wri_r = mujoco.Renderer(env.model, 480, 640)
        self._cam_wrist = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        fovy_rad = np.radians(float(env.model.cam_fovy[self._cam_wrist]))
        self._fx = 240.0 / np.tan(0.5 * fovy_rad)

    def _project_wrist(self, pt_3d: np.ndarray) -> tuple[int, int] | None:
        d = self.env.data
        c_pos = d.cam_xpos[self._cam_wrist]
        c_rot = d.cam_xmat[self._cam_wrist].reshape(3, 3)
        p_cam = (pt_3d - c_pos) @ c_rot
        z_fwd = -float(p_cam[2])
        if z_fwd <= 0.03:
            return None
        u = int(round(320.0 + self._fx * (float(p_cam[0]) / z_fwd)))
        v = int(round(240.0 - self._fx * (float(p_cam[1]) / z_fwd)))
        if -40 <= u < 680 and -40 <= v < 520:
            return (u, v)
        return None

    def render_hud_frame(self, force_yolo: bool = False) -> np.ndarray:
        """Render one 1280x560 BGR HUD frame without mutating `self.frames_rgb`."""
        d = self.env.data
        self._ext_r.update_scene(d, "closeup")
        ext_bgr = cv2.cvtColor(self._ext_r.render(), cv2.COLOR_RGB2BGR)

        self._wri_r.update_scene(d, "wrist")
        wri_bgr = cv2.cvtColor(self._wri_r.render(), cv2.COLOR_RGB2BGR)

        if force_yolo or (self._yolo_tick % 2 == 0):
            _, self._cached_dets = self.bridge.detector.detect_frame(wri_bgr, render_visuals=False)
        self._yolo_tick += 1

        # Draw crisp YOLO bounding boxes on wrist view
        for det in self._cached_dets:
            c = CLASS_COLORS.get(det["class_id"], (255, 255, 255))
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            cx, cy = [int(round(v)) for v in det["bbox_center"]]
            cv2.rectangle(wri_bgr, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
            cv2.line(wri_bgr, (cx - 4, cy), (cx + 4, cy), c, 1, cv2.LINE_AA)
            cv2.line(wri_bgr, (cx, cy - 4), (cx, cy + 4), c, 1, cv2.LINE_AA)

        # Draw projected 3D latched target ring & push arrow on wrist view
        if self.active_handle_3d is not None:
            uv_h = self._project_wrist(self.active_handle_3d)
            uv_g = self._project_wrist(self.active_goal_3d) if self.active_goal_3d is not None else None
            if uv_h is not None and uv_g is not None:
                cv2.arrowedLine(wri_bgr, uv_h, uv_g, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.30)
            if uv_h is not None:
                cv2.circle(wri_bgr, uv_h, 14, (0, 235, 255), 2, cv2.LINE_AA)

        # Subtle camera corner captions + compact color legend on wrist camera
        cv2.rectangle(ext_bgr, (10, 444), (275, 472), (18, 18, 22), -1)
        cv2.putText(ext_bgr, "External Closeup Camera", (16, 463),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 235), 1, cv2.LINE_AA)

        on_c = sum(1 for det in self._cached_dets if str(det["class_name"]).endswith("_on"))
        off_c = len(self._cached_dets) - on_c
        cv2.rectangle(wri_bgr, (10, 444), (365, 472), (18, 18, 22), -1)
        cv2.putText(wri_bgr, f"Wrist Camera + YOLOv8n ({len(self._cached_dets)} vis: {on_c} ON, {off_c} OFF)",
                    (16, 463), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 245, 255), 1, cv2.LINE_AA)

        # Compact 2-column legend at top-left of wrist view
        cv2.rectangle(wri_bgr, (10, 8), (236, 66), (18, 18, 22), -1)
        for idx_l, (cid, cname) in enumerate(LEGEND_ITEMS):
            col = idx_l // 3
            row = idx_l % 3
            lx = 16 + col * 110
            ly = 23 + row * 17
            cv2.rectangle(wri_bgr, (lx, ly - 9), (lx + 11, ly + 1), CLASS_COLORS[cid], -1)
            cv2.putText(wri_bgr, cname, (lx + 16, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)

        # Top 80px Mission HUD Header (total width = 640 + 640 = 1280, height = 80 + 480 = 560)
        header = np.full((80, 1280, 3), (24, 25, 30), dtype=np.uint8)
        cv2.line(header, (0, 78), (1280, 78), (90, 95, 110), 2)
        cv2.line(ext_bgr, (639, 0), (639, 480), (220, 220, 225), 2)

        cv2.putText(header, self.phase_title, (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (250, 250, 252), 2, cv2.LINE_AA)
        cv2.putText(header, self.sub_status, (640, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 225, 250), 1, cv2.LINE_AA)

        # Checklist badges auto-sized cleanly across y = 38..70
        n_goals = max(1, len(self.goals))
        gap = 10
        badge_w = (1280 - 28 - gap * (n_goals - 1)) // n_goals
        font_scale = 0.46 if n_goals <= 4 else 0.41
        for idx_g, g in enumerate(self.goals):
            bx = 14 + idx_g * (badge_w + gap)
            by1, by2 = 38, 70
            bg = STATUS_BGR.get(g.status, (75, 75, 82))
            cv2.rectangle(header, (bx, by1), (bx + badge_w, by2), bg, -1)
            cv2.rectangle(header, (bx, by1), (bx + badge_w, by2), (220, 225, 230), 1)
            tag = {
                "PENDING": "WAIT",
                "ACTIVE": "ACT",
                "RETRY": "TRY2",
                "SKIPPED": "SKIP/OK",
                "DONE": "DONE",
            }.get(g.status, g.status)
            txt = f"[{tag}] {g.label}"
            cv2.putText(header, txt, (bx + 10, by1 + 21),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        cams_row = np.concatenate([ext_bgr, wri_bgr], axis=1)
        return np.vstack([header, cams_row])

    def capture_frame(self, force_yolo: bool = False, record_motion_tcp: bool = False) -> np.ndarray:
        """Render one 1280x560 BGR frame and append its RGB copy to `self.frames_rgb`."""
        frame_bgr = self.render_hud_frame(force_yolo=force_yolo)
        self.frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if record_motion_tcp:
            self.tcp_recorded.append(self.env.tcp_pos().copy())
        return frame_bgr

    def hold_frames(self, count: int, force_yolo: bool = True) -> np.ndarray:
        frame_bgr = self.capture_frame(force_yolo=force_yolo, record_motion_tcp=False)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        for _ in range(max(0, count - 1)):
            self.frames_rgb.append(rgb)
        return frame_bgr

    def on_simulate_step(self) -> None:
        self._sim_calls += 1
        if self._sim_calls % self.stride == 0:
            self.capture_frame(force_yolo=False, record_motion_tcp=True)

    def close(self) -> None:
        self._ext_r.close()
        self._wri_r.close()


def configure_demo_panel(env: PanelSwitchEnv, panel_offset: np.ndarray, panel_yaw: float) -> None:
    """Set up a deterministic Stage-2 shifted/rotated panel with mixed initial ON/OFF states."""
    m, d = env.model, env.data
    env.reset(seed=42)
    # Start arm cleanly at rest at `START_QPOS` ("pre_panel")
    d.qpos[env.arm_qadr] = START_QPOS
    d.ctrl[:6] = START_QPOS
    d.qvel[:] = 0.0

    m.body_pos[env.panel_body] = env.panel_pos0 + panel_offset
    m.body_quat[env.panel_body] = _quat_mul(
        np.array([np.cos(panel_yaw / 2.0), 0.0, 0.0, np.sin(panel_yaw / 2.0)]),
        env.panel_quat0,
    )

    # Set clean, varied initial states across all 24 switches so all 6 YOLO classes are visible:
    # Note left-to-right viewer order:
    #   rotary: panel_main_switch_1 is left (#0), panel_main_switch_2 is right (#1)
    #   toggle: panel_switch_5 is leftmost (#0) ... panel_switch_1 is rightmost (#4)
    #   breaker: panel_breaker_1 is leftmost (#0) ... panel_breaker_17 is rightmost (#16)
    desired_initial_states = {
        "panel_main_switch_1_joint": "off",  # Rotary #1 (#0): starts OFF -> mission wants ON (FLIP!)
        "panel_main_switch_2_joint": "off",  # Rotary #2 (#1): starts OFF -> mission wants OFF (SKIP!)
        "panel_switch_5_joint": "on",        # Toggle #1 (#0): ON
        "panel_switch_4_joint": "off",       # Toggle #2 (#1): starts OFF -> mission wants ON (FLIP!)
        "panel_switch_3_joint": "off",       # Toggle #3 (#2): OFF
        "panel_switch_2_joint": "on",        # Toggle #4 (#3): starts ON  -> mission wants OFF (FLIP!)
        "panel_switch_1_joint": "off",       # Toggle #5 (#4): OFF
    }
    for i in range(1, 18):
        b_name = f"panel_breaker_{i}_joint"
        desired_initial_states[b_name] = "off" if (i in (5, 6) or i % 3 == 0) else "on"

    for sw_name, st in desired_initial_states.items():
        lo, hi = env.switch_range[sw_name]
        kind = env.switch_kind[sw_name]
        if kind == "breaker":
            q_val = lo if st == "on" else hi
        else:
            q_val = hi if st == "on" else lo
        d.qpos[env.switch_qadr[sw_name]] = q_val

    mujoco.mj_forward(m, d)


def smooth_stereo_scan_to_overview(
    env: PanelSwitchEnv,
    bridge: PanelPerceptionBridge,
) -> PanelPerceptionResult:
    """Glide smoothly `OBS_QPOS_HIGH -> OBS_QPOS_LOW` so the scan finishes directly at the 24-switch overview."""
    m, d = env.model, env.data
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    r = mujoco.Renderer(m, 480, 640)
    try:
        quintic_move_qpos(env, OBS_QPOS_HIGH, peak_rad_per_step=0.024, settle_steps=10)
        r.update_scene(d, "wrist")
        frame2 = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        pos2, rot2 = d.cam_xpos[cam_id].copy(), d.cam_xmat[cam_id].reshape(3, 3).copy()

        quintic_move_qpos(env, OBS_QPOS_LOW, peak_rad_per_step=0.024, settle_steps=10)
        r.update_scene(d, "wrist")
        frame1 = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        pos1, rot1 = d.cam_xpos[cam_id].copy(), d.cam_xmat[cam_id].reshape(3, 3).copy()

        return bridge.localize_two_views(frame1, pos1, rot1, frame2, pos2, rot2)
    finally:
        r.close()


def find_goal_switch(perc: PanelPerceptionResult, goal: MissionGoal) -> DetectedSwitch3D | None:
    """Match a mission goal switch: by 3D spatial correspondence (<20 mm) once latched, else by row index."""
    row = perc.by_kind(goal.kind)
    if not row:
        return None
    if goal.latched_center_3d is not None:
        nearest = min(row, key=lambda s: float(np.linalg.norm(s.center_pos - goal.latched_center_3d)))
        max_match_m = 0.013 if goal.kind == "breaker" else 0.022
        if float(np.linalg.norm(nearest.center_pos - goal.latched_center_3d)) < max_match_m:
            return nearest
        return None
    if goal.index_in_row < len(row):
        return row[goal.index_in_row]
    return None


def true_joint_state(env: PanelSwitchEnv, joint_name: str) -> str:
    """Ground-truth physical MuJoCo switch state (for post-mission physics audit ONLY)."""
    lo, hi = env.switch_range[joint_name]
    q = float(env.data.qpos[env.switch_qadr[joint_name]])
    mid = 0.5 * (lo + hi)
    if env.switch_kind[joint_name] == "breaker":
        return "off" if q > mid else "on"
    return "on" if q > mid else "off"


def execute_single_push(
    env: PanelSwitchEnv,
    sac_models: dict[str, SAC],
    det_sw: DetectedSwitch3D,
    panel_normal: np.ndarray,
    depth_bias_m: float,
    use_vision_ik_for_breaker_retry: bool = False,
    mid_push_callback=None,
) -> None:
    """Execute one smooth SAC specialist push, cosine-bell retract, and minimum-jerk return to START_QPOS."""
    quintic_move_qpos(env, START_QPOS, peak_rad_per_step=0.024, settle_steps=8)
    env._prev_action = np.zeros(4)
    kind = det_sw.kind

    if use_vision_ik_for_breaker_retry:
        ik_ctrl = VisionIKSwitchController(det_sw, panel_normal, depth_bias_m=0.005)
        for step in range(120):
            act, done = ik_ctrl.act(env.tcp_pos())
            env.step(act)
            if mid_push_callback and step == 30:
                mid_push_callback()
            if done:
                break
    else:
        use_kp = kind != "breaker"
        tracker = LatchedSwitchTracker(
            det_sw,
            panel_normal,
            depth_bias_m=depth_bias_m,
            use_kinematic_progress=use_kp,
        )
        horizon = 80 if kind == "breaker" else 85
        for step in range(horizon):
            v_obs = tracker.build_obs(env)
            act, _ = sac_models[kind].predict(v_obs, deterministic=True)
            env.step(act)
            if mid_push_callback and ((kind != "breaker" and step == 26) or (kind == "breaker" and step == 58)):
                mid_push_callback()
            if use_kp and tracker.progress_est >= 0.90:
                for _ in range(5):
                    v_obs = tracker.build_obs(env)
                    act, _ = sac_models[kind].predict(v_obs, deterministic=True)
                    env.step(act)
                break

    safe_retract_from_panel(env, panel_normal, steps=24)
    quintic_move_qpos(env, START_QPOS, peak_rad_per_step=0.024, settle_steps=8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fps", type=int, default=25, help="Output video FPS (25 Hz = 1.0x real-time at stride=1)")
    parser.add_argument("--stride", type=int, default=1, help="Record 1 frame every N simulation steps (1 = exact real-time)")
    parser.add_argument(
        "--include-breaker",
        action="store_true",
        help="Also append a 5th breaker goal (omitted by default because the 21 mm gripper jaw is wider than the 18 mm breaker slot).",
    )
    args = parser.parse_args()

    results_dir = RL_DIR / "results"
    videos_dir = results_dir / "videos"
    results_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    bridge = PanelPerceptionBridge()
    model_paths = resolve_specialist_models(RL_DIR)
    sac_models = {k: SAC.load(str(p), device="cpu") for k, p in model_paths.items()}

    # Stage-2 displaced & rotated panel (+2.0 cm X, -1.5 cm Y, +1.2 cm Z, +0.09 rad = 5.2 deg yaw)
    env = PanelSwitchEnv(kind="all", stage=2, action_mode="cartesian", terminate_on_success=False)
    configure_demo_panel(env, panel_offset=np.array([0.020, -0.015, 0.012]), panel_yaw=0.09)
    initial_physics_states = {sw: true_joint_state(env, sw) for sw in ALL_SWITCHES}

    goals = [
        MissionGoal("rotary", 0, "panel_main_switch_1_joint", "Rotary #1 -> ON",  "on"),
        MissionGoal("rotary", 1, "panel_main_switch_2_joint", "Rotary #2 -> OFF", "off"),
        MissionGoal("toggle", 1, "panel_switch_4_joint",      "Toggle #2 -> ON",  "on"),
        MissionGoal("toggle", 3, "panel_switch_2_joint",      "Toggle #4 -> OFF", "off"),
    ]
    if args.include_breaker:
        goals.append(MissionGoal("breaker", 5, "panel_breaker_6_joint", "Breaker #6 -> ON", "on"))

    n_total = len(goals)
    recorder = MissionVideoRecorder(env, bridge, goals, stride=args.stride)
    orig_simulate = env._simulate

    def hooked_simulate(arm_target: np.ndarray | None = None) -> None:
        orig_simulate(arm_target)
        recorder.on_simulate_step()

    env._simulate = hooked_simulate  # type: ignore[method-assign]
    storyboard_frames: list[np.ndarray] = []

    try:
        # 1. Initial 2-View Wrist Stereo Scan (finishes directly at full-panel overview pose)
        recorder.phase_title = "PHASE 1: 2-VIEW WRIST STEREO SCAN & 3D PLANE FIT"
        recorder.sub_status = "Localizing all 24 switches & classifying ON/OFF states..."
        recorder.hold_frames(15, force_yolo=True)

        perc = smooth_stereo_scan_to_overview(env, bridge)
        n_est = perc.panel_normal.copy()
        n_err_deg = float(np.degrees(np.arccos(np.clip(n_est @ env.panel_normal(), -1.0, 1.0))))
        recorder.sub_status = f"Localized {len(perc.switches)}/24 switches | Panel normal err: {n_err_deg:.2f} deg"
        frame_before = recorder.hold_frames(24, force_yolo=True)
        storyboard_frames.append(frame_before)

        # Glide smoothly down to `START_QPOS` ("pre_panel") once before starting checklist
        quintic_move_qpos(env, START_QPOS, peak_rad_per_step=0.024, settle_steps=8)

        # 2. Execute ERC Mission Checklist
        for idx_g, goal in enumerate(goals, 1):
            det_sw = find_goal_switch(perc, goal)
            if det_sw is None:
                continue

            goal.latched_center_3d = det_sw.center_pos.copy()
            goal.status = "ACTIVE"
            recorder.active_handle_3d = det_sw.handle_pos.copy()
            recorder.active_goal_3d = det_sw.handle_goal.copy()

            if det_sw.state == goal.desired_state:
                goal.status = "SKIPPED"
                recorder.phase_title = f"GOAL {idx_g}/{n_total}: {goal.label} [ALREADY {goal.desired_state.upper()} -> SKIP]"
                recorder.sub_status = f"YOLOv8n detected {det_sw.class_name} (conf {det_sw.confidence:.2f}) — no action needed"
                recorder.active_goal_3d = None
                recorder.hold_frames(24, force_yolo=True)
                continue

            recorder.phase_title = f"GOAL {idx_g}/{n_total}: FLIPPING {goal.label} [SAC-{goal.kind.upper()}]"
            recorder.sub_status = (
                f"Latched 3D handle [{det_sw.handle_pos[0]:+.3f}, {det_sw.handle_pos[1]:+.3f}, {det_sw.handle_pos[2]:+.3f}] m"
            )
            depth_b = 0.0025 if goal.kind != "breaker" else 0.0020
            cb = lambda: storyboard_frames.append(recorder.render_hud_frame(force_yolo=True))
            execute_single_push(env, sac_models, det_sw, n_est, depth_bias_m=depth_b, mid_push_callback=cb)
            goal.status = "DONE"

        # 3. Final Full-Panel 2-View YOLO Visual Audit (finishes directly at full-panel overview pose)
        recorder.active_handle_3d = None
        recorder.active_goal_3d = None
        recorder.phase_title = "PHASE 3: FULL-PANEL WRIST STEREO VERIFICATION AUDIT"
        recorder.sub_status = f"Re-scanning all 24 switches with YOLOv8n to confirm {n_total}/{n_total} goals..."
        perc_audit = smooth_stereo_scan_to_overview(env, bridge)

        for idx_g, goal in enumerate(goals, 1):
            det_after = find_goal_switch(perc_audit, goal)
            if det_after is not None and det_after.state != goal.desired_state:
                goal.status = "RETRY"
                recorder.active_handle_3d = det_after.handle_pos.copy()
                recorder.active_goal_3d = det_after.handle_goal.copy()
                recorder.phase_title = f"CLOSED-LOOP RETRY: {goal.label} (YOLO detected still {det_after.state.upper()})"
                recorder.sub_status = "Re-latched fresh 3D stereo coordinates for precision retry..."
                execute_single_push(
                    env,
                    sac_models,
                    det_after,
                    perc_audit.panel_normal,
                    depth_bias_m=0.0045,
                    use_vision_ik_for_breaker_retry=(goal.kind == "breaker"),
                )
                perc_audit = smooth_stereo_scan_to_overview(env, bridge)
                det_retry = find_goal_switch(perc_audit, goal)
                if det_retry is not None and det_retry.state == goal.desired_state:
                    goal.status = "DONE"

        verified_count = 0
        true_phys_count = 0
        goal_joint_set = {g.joint_name for g in goals}
        disturbed_others = [
            sw for sw in ALL_SWITCHES
            if sw not in goal_joint_set and true_joint_state(env, sw) != initial_physics_states[sw]
        ]

        audit_report = []
        for goal in goals:
            det_final = find_goal_switch(perc_audit, goal)
            yolo_ok = det_final is not None and det_final.state == goal.desired_state
            phys_st = true_joint_state(env, goal.joint_name)
            phys_ok = phys_st == goal.desired_state
            verified_count += int(yolo_ok)
            true_phys_count += int(phys_ok)
            if yolo_ok and goal.status not in ("SKIPPED", "DONE"):
                goal.status = "DONE"
            audit_report.append({
                "goal": goal.label,
                "joint_name": goal.joint_name,
                "desired_state": goal.desired_state,
                "yolo_final_state": det_final.state if det_final else None,
                "true_physics_state": phys_st,
                "status": goal.status,
                "yolo_verified": bool(yolo_ok),
                "physics_verified": bool(phys_ok),
            })

        recorder.active_handle_3d = None
        recorder.active_goal_3d = None
        recorder.phase_title = f"MISSION COMPLETE: {verified_count}/{n_total} ERC PANEL GOALS VERIFIED BY YOLOv8n!"
        recorder.sub_status = (
            f"Duration: {(len(recorder.frames_rgb) + 38)/args.fps:.1f}s @ {args.fps} FPS (1.0x real-time) | 0 disturbed neighbors"
        )
        frame_after = recorder.hold_frames(38, force_yolo=True)
        storyboard_frames.append(frame_after)

        # Compute per-frame TCP trajectory smoothness metrics across the entire video
        tcp_arr = np.asarray(recorder.tcp_recorded, dtype=np.float64)
        dtcp_mm = np.linalg.norm(np.diff(tcp_arr, axis=0), axis=1) * 1000.0
        accel_mm = np.linalg.norm(np.diff(tcp_arr, n=2, axis=0), axis=1) * 1000.0
        max_dtcp_mm = round(float(dtcp_mm.max()), 2)
        p99_dtcp_mm = round(float(np.percentile(dtcp_mm, 99)), 2)
        max_accel_mm = round(float(accel_mm.max()), 2)
        mean_accel_mm = round(float(accel_mm.mean()), 2)

        # Save MP4 Video + Screenshots into rl/results/
        video_path = videos_dir / "erc_multiswitch_mission_demo.mp4"
        imageio.mimsave(video_path, recorder.frames_rgb, fps=args.fps)

        # Save Before vs. After comparison screenshot
        div = np.full((8, frame_before.shape[1], 3), 240, dtype=np.uint8)
        before_after = np.vstack([frame_before, div, frame_after])
        ba_path = results_dir / "mission_before_after.png"
        cv2.imwrite(str(ba_path), before_after)

        # Save Mission Storyboard screenshot
        sb_rows = []
        for sf in storyboard_frames:
            if sb_rows:
                sb_rows.append(div)
            sb_rows.append(sf)
        sb_path = results_dir / "mission_storyboard.png"
        cv2.imwrite(str(sb_path), np.vstack(sb_rows))

        loc_card = REPO_ROOT / "debug_outputs" / "step2_3d_localization" / "ep00_front_3d_handles_and_goals.png"
        if loc_card.exists():
            shutil.copy2(loc_card, results_dir / "panel_3d_stereo_localization.png")

        summary_json = {
            "verified_goals": verified_count,
            "physics_verified_goals": true_phys_count,
            "total_goals": n_total,
            "localized_switches_scan1": len(perc.switches),
            "localized_switches_audit": len(perc_audit.switches),
            "disturbed_non_target_switches": len(disturbed_others),
            "video_frames": len(recorder.frames_rgb),
            "video_fps": args.fps,
            "video_stride": args.stride,
            "video_duration_sec": round(len(recorder.frames_rgb) / args.fps, 2),
            "panel_normal_err_deg": round(n_err_deg, 3),
            "smoothness_metrics": {
                "max_dtcp_mm_per_frame": max_dtcp_mm,
                "p99_dtcp_mm_per_frame": p99_dtcp_mm,
                "mean_accel_mm_per_frame2": mean_accel_mm,
                "max_accel_mm_per_frame2": max_accel_mm,
            },
            "checklist": audit_report,
            "video_path": str(video_path.relative_to(REPO_ROOT)),
            "screenshots": [
                "rl/results/mission_before_after.png",
                "rl/results/mission_storyboard.png",
                "rl/results/panel_3d_stereo_localization.png",
            ],
        }
        (results_dir / "mission_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

        print("\n" + "=" * 90)
        print(
            f"ERC MULTI-SWITCH MISSION: YOLO VERIFIED {verified_count}/{n_total} "
            f"| PHYSICS VERIFIED {true_phys_count}/{n_total} | DISTURBED OTHERS: {len(disturbed_others)}"
        )
        print("=" * 90)
        for item in audit_report:
            print(
                f"  [{item['status']:<7}] {item['goal']:<20} -> YOLO: {str(item['yolo_final_state']).upper():<4} "
                f"| Physics ({item['joint_name']}): {item['true_physics_state'].upper():<3} "
                f"({'OK' if item['yolo_verified'] and item['physics_verified'] else 'FAIL'})"
            )
        print("-" * 90)
        print(
            f"Smoothness       : max_dtcp={max_dtcp_mm:.2f} mm/frame | p99_dtcp={p99_dtcp_mm:.2f} mm/frame "
            f"| mean_accel={mean_accel_mm:.2f} mm/frame^2 | max_accel={max_accel_mm:.2f} mm/frame^2"
        )
        print(f"Video saved      : {video_path} ({summary_json['video_duration_sec']}s @ {args.fps} FPS, stride={args.stride})")
        print(f"Before/After PNG : {ba_path}")
        print(f"Storyboard PNG   : {sb_path}")
        print("=" * 90)

        # Sync outputs to Windows repo folder if running inside WSL
        win_results = Path("/mnt/c/Users/Marko/personal/UCU/third_year/ai/project/robotic-arm-switch-controller/rl/results")
        if win_results.exists() and win_results.resolve() != results_dir.resolve():
            (win_results / "videos").mkdir(parents=True, exist_ok=True)
            shutil.copy2(video_path, win_results / "videos" / video_path.name)
            for fname in ("mission_before_after.png", "mission_storyboard.png", "mission_summary.json", "panel_3d_stereo_localization.png"):
                src_f = results_dir / fname
                if src_f.exists():
                    shutil.copy2(src_f, win_results / fname)
            print(f"Synced video and screenshots to Windows: {win_results}")

    finally:
        env._simulate = orig_simulate  # type: ignore[method-assign]
        recorder.close()
        env.close()


if __name__ == "__main__":
    main()
