"""Vision-driven observation builder and closed-loop actuation helpers for SAC specialist policies.

Replaces privileged MuJoCo switch observations (`obs[18:34]`: handle_pos, handle_goal, handle - tcp,
switch_progress, switch_kind, panel_normal) with latched 3D estimates from `PanelPerceptionBridge`,
using only arm motor encoders / forward kinematics during contact when the gripper occludes the switch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.panel_env import OBS_BOUND, SWITCH_KINDS, PanelSwitchEnv
from src.perception_bridge import (
    DEFAULT_OBS_POSES_BASE,
    DetectedSwitch3D,
    PanelPerceptionBridge,
    PanelPerceptionResult,
    move_arm_physical_stop_and_shoot,
    panel_basis_from_normal,
)

DEFAULT_SAC_MODELS: dict[str, str] = {
    "rotary": "models/sac_cartesian_rotary_s2_smooth/best_model.zip",
    "toggle": "models/sac_cartesian_toggle_s2_smooth/best_model.zip",
    "breaker": "models/sac_cartesian_breaker_s2_direct_smooth/best_model.zip",
}


def resolve_specialist_models(rl_dir: Path) -> dict[str, Path]:
    """Locate the three trained Cartesian SAC specialist checkpoints inside `rl/models/`."""
    resolved: dict[str, Path] = {}
    for kind, rel in DEFAULT_SAC_MODELS.items():
        p = rl_dir / rel
        if not p.exists():
            # Fallback search across rl/models/*<kind>*/best_model.zip
            matches = sorted((rl_dir / "models").glob(f"*{kind}*/best_model.zip"))
            if not matches:
                raise FileNotFoundError(f"No SAC checkpoint found for kind='{kind}' under {rl_dir / 'models'}")
            p = matches[-1]
        resolved[kind] = p
    return resolved


class LatchedSwitchTracker:
    """Tracks a vision-localized switch during blind gripper contact using arm-only kinematics.

    Zero privileged simulator switch state (`data.qpos[switch]`, `env.handle_pos()`, `env.panel_normal()`)
    is ever accessed. During the push, once the TCP enters the contact neighborhood around `h0` and
    advances towards `h1`, estimated handle position and progress smoothly advance along the lever's
    physical arc so the SAC policy drives cleanly past the bistable detent midpoint.
    """

    def __init__(
        self,
        target_switch: DetectedSwitch3D,
        panel_normal_est: np.ndarray,
        depth_bias_m: float = 0.0025,
        use_kinematic_progress: bool = True,
    ) -> None:
        self.kind = target_switch.kind
        self.initial_state = target_switch.state
        self.expected_goal_state = "on" if target_switch.state == "off" else "off"
        self.panel_normal = panel_normal_est / (np.linalg.norm(panel_normal_est) + 1e-12)

        # Bias handle target slightly deeper (-panel_normal) so the jaw engages solidly instead of skimming
        bias = -depth_bias_m * self.panel_normal
        self.h0 = target_switch.handle_pos.copy() + bias
        self.h1 = target_switch.handle_goal.copy() + bias

        self.chord = self.h1 - self.h0
        self.chord_len = float(np.linalg.norm(self.chord)) + 1e-9
        self.push_dir = self.chord / self.chord_len

        right, up, n = panel_basis_from_normal(self.panel_normal)
        if self.kind in ("rotary", "toggle"):
            # 90-deg rotary/toggle levers swing between down (-up) and right (+right):
            # the circular arc bulges outward along (+right - up)/sqrt(2) by ~0.207 * chord_len
            self.bulge_dir = (right - up) / np.sqrt(2.0)
            self.bulge_amp = 0.207 * self.chord_len
        else:
            # 60-deg breaker lever swings +/-30 deg around horizontal, bulging slightly out (+n)
            self.bulge_dir = n
            self.bulge_amp = 0.0020

        self.use_kinematic_progress = use_kinematic_progress
        self.progress_est: float = 0.0
        self._engaged: bool = False
        self._contact_along0: float = 0.0

    def handle_at_progress(self, p: float) -> np.ndarray:
        return self.h0 + p * self.chord + (4.0 * p * (1.0 - p)) * self.bulge_amp * self.bulge_dir

    def update_from_tcp(self, tcp_pos: np.ndarray) -> None:
        """Advance estimated lever progress purely from fingertip kinematics during pushing."""
        if not self.use_kinematic_progress:
            return
        rel = tcp_pos - self.h0
        along = float(rel @ self.push_dir)
        perp = float(np.linalg.norm(rel - along * self.push_dir))

        if not self._engaged:
            if perp < 0.022 and -0.028 <= along <= 0.012:
                self._engaged = True
                # Record where along `push_dir` the jaw outer face first met the handle neighborhood
                self._contact_along0 = min(along, 0.0)
            return

        h_curr = self.handle_at_progress(self.progress_est)
        if float(np.linalg.norm(tcp_pos - h_curr)) < 0.030:
            # Require 5 mm of jaw compression slack before advancing lever travel
            pushed_m = max(0.0, along - self._contact_along0 - 0.005)
            cand_p = float(np.clip(pushed_m / self.chord_len, 0.0, 1.0))
            if cand_p > self.progress_est:
                self.progress_est = min(self.progress_est + 0.07, cand_p)

    def build_obs(self, env: PanelSwitchEnv) -> np.ndarray:
        """Construct the 38-D Cartesian SAC observation vector using ZERO privileged switch/panel state."""
        d = env.data
        q = d.qpos[env.arm_qadr]
        lo, hi = env.arm_range[:, 0], env.arm_range[:, 1]
        tcp = env.tcp_pos()
        self.update_from_tcp(tcp)

        h_now = self.handle_at_progress(self.progress_est)
        kind_oh = np.zeros(len(SWITCH_KINDS), dtype=np.float64)
        kind_oh[SWITCH_KINDS.index(self.kind)] = 1.0

        obs = np.concatenate([
            2.0 * (q - lo) / (hi - lo) - 1.0,
            0.1 * d.qvel[env.arm_vadr],
            tcp,
            d.site_xmat[env.tcp_site].reshape(3, 3)[:, 2],
            h_now,
            self.h1,
            h_now - tcp,
            [self.progress_est],
            kind_oh,
            self.panel_normal,
            env._prev_action,
        ])
        return np.clip(obs, -OBS_BOUND, OBS_BOUND).astype(np.float32)


class VisionIKSwitchController:
    """Privilege-free 3-phase Cartesian IK pusher controller driven solely by `DetectedSwitch3D`."""

    def __init__(self, target_switch: DetectedSwitch3D, panel_normal_est: np.ndarray, depth_bias_m: float = 0.004) -> None:
        self.h0 = target_switch.handle_pos.copy()
        self.h1 = target_switch.handle_goal.copy()
        self.n = panel_normal_est / (np.linalg.norm(panel_normal_est) + 1e-12)
        self.depth_bias = depth_bias_m
        chord = self.h1 - self.h0
        t_inplane = chord - float(chord @ self.n) * self.n
        self.tangent = t_inplane / (np.linalg.norm(t_inplane) + 1e-9)
        self.phase = "approach"
        self._push_step = 0

    def act(self, tcp_pos: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return `(cartesian_action_4d, finished_push)`."""
        standoff = 0.06
        side = 0.036
        if self.phase == "approach":
            wp = self.h0 - side * self.tangent + standoff * self.n
            if float(np.linalg.norm(wp - tcp_pos)) < 0.010:
                self.phase = "insert"
        if self.phase == "insert":
            wp = self.h0 - side * self.tangent - self.depth_bias * self.n
            if float(np.linalg.norm(wp - tcp_pos)) < 0.004:
                self.phase = "push"
        if self.phase == "push":
            self._push_step += 1
            alpha = min(1.20, self._push_step / 28.0)
            wp = self.h0 + alpha * (self.h1 - self.h0) - self.depth_bias * self.n

        pos_err = wp - tcp_pos
        limit = 1.0 if self.phase == "approach" else 0.35
        act = np.r_[np.clip(pos_err / 0.025, -limit, limit), 0.0].astype(np.float32)
        done = self.phase == "push" and self._push_step >= 36
        return act, done


def safe_retract_from_panel(env: PanelSwitchEnv, panel_normal_est: np.ndarray, steps: int = 24) -> None:
    """Relax stored PD servo spring, then glide straight out along `+panel_normal_est` with a cosine bell profile."""
    from src.perception_bridge import smooth_bleed_servo_lead

    smooth_bleed_servo_lead(env, steps=10)
    n = panel_normal_est / (np.linalg.norm(panel_normal_est) + 1e-12)
    env._prev_action = np.zeros(4)
    for k in range(steps):
        bell = 0.5 * (1.0 - np.cos(2.0 * np.pi * (k + 0.5) / steps))
        retract_cmd = np.r_[(0.42 * bell) * n, 0.0].astype(np.float32)
        env.step(retract_cmd)
    smooth_bleed_servo_lead(env, steps=4)


def visually_verify_switch_flip(
    env: PanelSwitchEnv,
    bridge: PanelPerceptionBridge,
    target_before: DetectedSwitch3D,
) -> tuple[bool, DetectedSwitch3D | None, PanelPerceptionResult]:
    """Move wrist back to the observation sweep, re-run YOLO + Stereo, and check if `state` flipped!

    Uses 100% camera perception (zero simulator joint state) to confirm `OFF -> ON` or `ON -> OFF`.
    """
    import cv2
    import mujoco

    m, d = env.model, env.data
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    renderer = mujoco.Renderer(m, 480, 640)
    expected_state = "on" if target_before.state == "off" else "off"

    try:
        frames_bgr = []
        cam_poses = []
        for tcp_t, fwd_t in DEFAULT_OBS_POSES_BASE:
            move_arm_physical_stop_and_shoot(env, tcp_t, fwd_t)
            renderer.update_scene(d, "wrist")
            frames_bgr.append(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            cam_poses.append((d.cam_xpos[cam_id].copy(), d.cam_xmat[cam_id].reshape(3, 3).copy()))

        res_after = bridge.localize_two_views(
            frames_bgr[0], cam_poses[0][0], cam_poses[0][1],
            frames_bgr[1], cam_poses[1][0], cam_poses[1][1],
        )

        # Match the same physical switch on the panel by its 3D visual center (`center_pos` moves <12 mm on flip)
        same_kind = res_after.by_kind(target_before.kind)
        if not same_kind:
            return False, None, res_after
        matched = min(same_kind, key=lambda s: float(np.linalg.norm(s.center_pos - target_before.center_pos)))
        if float(np.linalg.norm(matched.center_pos - target_before.center_pos)) > 0.035:
            return False, None, res_after

        verified_flipped = matched.state == expected_state
        return verified_flipped, matched, res_after
    finally:
        renderer.close()
