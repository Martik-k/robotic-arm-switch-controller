"""Gymnasium environment: flip a switch on the ERC maintenance panel with the Indomitus arm.

Episode: the arm starts near its "ready" pose, one switch is chosen as the target and is set to
one end of its travel; the agent must rotate it to the other end. Other switches must not be
disturbed. The episode ends with success (terminated) or after `max_steps` (truncated).

Action (6,), in [-1, 1]: change of the 6 arm joint position targets, times `action_scale` rad per
control step. The real arm is position-controlled too. The jaw stays closed and is used as a pusher.

Observation (40,), float32:
  [0:6]   arm joint positions, normalized to [-1, 1] by the joint limits
  [6:12]  arm joint velocities (rad/s * 0.1)
  [12:15] TCP (fingertip centre) position, m
  [15:18] TCP z axis (gripper pointing direction)
  [18:21] target handle position
  [21:24] where the target handle will be when the switch reaches the goal
  [24:27] handle - TCP
  [27]    progress of the target switch from its start (0) to its goal (1)
  [28:31] switch kind one-hot (toggle, rotary, breaker)
  [31:34] panel front normal (points from the panel towards the arm)
  [34:40] previous action
All positions are in the arm base frame (= world frame of the scene).
"""
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from src.scene import (ARM_JOINTS, ARM_TORQUE_LIMIT, FINGER_JOINTS, SWITCH_KINDS, SWITCHES,
                       build_model)

# "ready" pose from the rover repo's poses.json
READY_QPOS = np.array([-1.5461, 0.1734, 0.8292, 1.4197, 0.0086, -1.5314])

TOGGLES = tuple(s.name for s in SWITCHES if s.kind == "toggle")
ROTARIES = tuple(s.name for s in SWITCHES if s.kind == "rotary")
BREAKERS = tuple(s.name for s in SWITCHES if s.kind == "breaker")
ALL_SWITCHES = tuple(s.name for s in SWITCHES)


@dataclass(frozen=True)
class Level:
    """Curriculum level: possible targets and how much the scene is randomized (uniform +-)."""

    targets: tuple
    random_start: bool  # otherwise every switch starts at its upper limit
    panel_pos_noise: tuple = (0.0, 0.0, 0.0)  # m, world x/y/z
    panel_yaw_noise: float = 0.0  # rad
    arm_qpos_noise: float = 0.0  # rad per joint


LEVELS = {
    0: Level(targets=("panel_switch_3_joint",), random_start=False),
    1: Level(targets=("panel_switch_3_joint",), random_start=True,
             panel_pos_noise=(0.04, 0.04, 0.03), panel_yaw_noise=0.15, arm_qpos_noise=0.05),
    2: Level(targets=TOGGLES, random_start=True,
             panel_pos_noise=(0.04, 0.04, 0.03), panel_yaw_noise=0.15, arm_qpos_noise=0.05),
    3: Level(targets=TOGGLES + ROTARIES, random_start=True,
             panel_pos_noise=(0.05, 0.05, 0.04), panel_yaw_noise=0.2, arm_qpos_noise=0.08),
    4: Level(targets=ALL_SWITCHES, random_start=True,
             panel_pos_noise=(0.05, 0.05, 0.04), panel_yaw_noise=0.2, arm_qpos_noise=0.08),
}


@dataclass
class RewardWeights:
    reach: float = 1.0  # x (1 - tanh(10 * distance(TCP, handle)))
    progress: float = 4.0
    success: float = 20.0
    action: float = 0.05  # x |action|^2
    action_rate: float = 0.05  # x |action - previous action|^2; jerky commands load the motors
    torque: float = 0.5  # x mean((motor torque / limit)^2)
    panel_contact: float = 0.2
    self_collision: float = 0.5
    disturb: float = 1.0  # per non-target switch moved off its end


SUCCESS_PROGRESS = 0.9
DISTURB_PROGRESS = 0.25
OBS_BOUND = 10.0

# Real switches snap to the nearer end; the URDF has friction only, so a joint torque
# DETENT_TORQUE * tanh((q - mid) / (DETENT_WIDTH * travel)) is added.
# Estimates, not measurements: replace them with values measured on the real panel.
DETENT_TORQUE = {"toggle": 0.3, "rotary": 1.0, "breaker": 0.15}  # N*m
DETENT_WIDTH = 0.1  # fraction of the travel


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


class PanelSwitchEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, level: int = 0, max_steps: int = 250, frame_skip: int = 20,
                 action_scale: float = 0.04, reward_weights: RewardWeights | None = None,
                 render_mode: str | None = None, camera: str = "overview",
                 width: int = 640, height: int = 480):
        self.level = LEVELS[level]
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        # 0.04 rad per 0.04 s step = 1 rad/s, the arm's command speed limit
        self.action_scale = action_scale
        self.w = reward_weights or RewardWeights()
        self.render_mode = render_mode
        self.camera, self.width, self.height = camera, width, height
        self._renderer = None

        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.control_dt = m.opt.timestep * frame_skip

        jid = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        self.arm_qadr = np.array([m.jnt_qposadr[jid(n)] for n in ARM_JOINTS])
        self.arm_vadr = np.array([m.jnt_dofadr[jid(n)] for n in ARM_JOINTS])
        self.arm_range = np.array([m.jnt_range[jid(n)] for n in ARM_JOINTS])
        self.finger_act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", ""))
                           for n in FINGER_JOINTS]
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")

        self.switch_names = ALL_SWITCHES
        self.switch_kind = {s.name: s.kind for s in SWITCHES}
        self.switch_jid = {n: jid(n) for n in ALL_SWITCHES}
        self.switch_qadr = {n: m.jnt_qposadr[jid(n)] for n in ALL_SWITCHES}
        self.switch_range = {n: m.jnt_range[jid(n)].copy() for n in ALL_SWITCHES}
        self.switch_dofs = np.array([m.jnt_dofadr[jid(n)] for n in ALL_SWITCHES])
        self.switch_qadrs = np.array([m.jnt_qposadr[jid(n)] for n in ALL_SWITCHES])
        ranges = np.array([m.jnt_range[jid(n)] for n in ALL_SWITCHES])
        self.switch_mid = ranges.mean(axis=1)
        self.switch_travel = ranges[:, 1] - ranges[:, 0]
        self.switch_detent = np.array([DETENT_TORQUE[self.switch_kind[n]] for n in ALL_SWITCHES])
        self.handle_site = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n.replace("_joint", "_handle"))
                            for n in ALL_SWITCHES}

        self.panel_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "panel_base_link")
        self.panel_pos0 = m.body_pos[self.panel_body].copy()
        self.panel_quat0 = m.body_quat[self.panel_body].copy()
        arm_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm_mount_link")
        self.arm_geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == arm_root
                          and m.geom_contype[g]}
        self.panel_static_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.panel_body
                                   and m.geom_contype[g]}

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(40,), dtype=np.float32)

        self.target = self.level.targets[0]
        self._steps = 0
        self._prev_action = np.zeros(6)

    def switch_progress(self, name: str) -> float:
        """0 at the switch's start end, 1 at its goal end."""
        q = self.data.qpos[self.switch_qadr[name]]
        start, goal = self._switch_start[name], self._switch_goal[name]
        return float(np.clip((q - start) / (goal - start), 0.0, 1.0))

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def handle_pos(self, name: str | None = None) -> np.ndarray:
        return self.data.site_xpos[self.handle_site[name or self.target]].copy()

    def handle_tangent(self, name: str | None = None) -> np.ndarray:
        """Unit direction in which the handle moves when the switch turns towards its goal."""
        name = name or self.target
        j = self.switch_jid[name]
        lever = self.handle_pos(name) - self.data.xanchor[j]
        t = np.cross(self.data.xaxis[j], lever)
        sign = np.sign(self._switch_goal[name] - self._switch_start[name])
        return sign * t / (np.linalg.norm(t) + 1e-9)

    def panel_normal(self) -> np.ndarray:
        """Front normal of the panel (panel-local -y) in the world frame."""
        return -self.data.xmat[self.panel_body].reshape(3, 3)[:, 1].copy()

    def _arm_self_contact(self) -> bool:
        for c in self.data.contact[:self.data.ncon]:
            if c.geom1 in self.arm_geoms and c.geom2 in self.arm_geoms:
                return True
        return False

    def _arm_panel_contact(self) -> bool:
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if pair & self.arm_geoms and pair & self.panel_static_geoms:
                return True
        return False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        lvl, rng, m, d = self.level, self.np_random, self.model, self.data
        mujoco.mj_resetData(m, d)

        # The panel base is static, so moving it in the model is enough
        noise = rng.uniform(-1, 1, 3) * np.asarray(lvl.panel_pos_noise)
        yaw = rng.uniform(-1, 1) * lvl.panel_yaw_noise
        m.body_pos[self.panel_body] = self.panel_pos0 + noise
        m.body_quat[self.panel_body] = _quat_mul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
                                                 self.panel_quat0)

        self.target = options.get("target") or lvl.targets[rng.integers(len(lvl.targets))]
        self._switch_start, self._switch_goal = {}, {}
        for name in self.switch_names:
            lo, hi = self.switch_range[name]
            at_low = bool(rng.integers(2)) if lvl.random_start else False
            self._switch_start[name], self._switch_goal[name] = (lo, hi) if at_low else (hi, lo)
            d.qpos[self.switch_qadr[name]] = self._switch_start[name]

        q0 = READY_QPOS + rng.uniform(-1, 1, 6) * lvl.arm_qpos_noise
        q0 = np.clip(q0, self.arm_range[:, 0], self.arm_range[:, 1])
        d.qpos[self.arm_qadr] = q0
        d.ctrl[:6] = q0
        d.ctrl[self.finger_act] = 0.0

        # Handle position at the goal
        qa = self.switch_qadr[self.target]
        d.qpos[qa] = self._switch_goal[self.target]
        mujoco.mj_kinematics(m, d)
        self._handle_goal = self.handle_pos()
        d.qpos[qa] = self._switch_start[self.target]
        mujoco.mj_forward(m, d)

        self._steps = 0
        self._prev_action = np.zeros(6)
        return self._obs(), self._info(False, False, False, 0)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d = self.data
        q = d.qpos[self.arm_qadr]
        # Keep the target near the measured position, so pushing against something cannot wind it up
        target = d.ctrl[:6] + a * self.action_scale
        target = np.clip(target, q - 0.15, q + 0.15)
        self._simulate(np.clip(target, self.arm_range[:, 0], self.arm_range[:, 1]))
        self._steps += 1

        progress = self.switch_progress(self.target)
        success = progress >= SUCCESS_PROGRESS
        contact = self._arm_panel_contact()
        self_contact = self._arm_self_contact()
        disturbed = sum(self.switch_progress(n) > DISTURB_PROGRESS
                        for n in self.switch_names if n != self.target)
        dist = np.linalg.norm(self.handle_pos() - self.tcp_pos())

        w = self.w
        reward = (w.reach * (1.0 - np.tanh(10.0 * dist))
                  + w.progress * progress
                  + w.success * success
                  - w.action * float(a @ a)
                  - w.action_rate * float((a - self._prev_action) @ (a - self._prev_action))
                  - w.torque * float(np.mean((self.motor_torque() / np.asarray(ARM_TORQUE_LIMIT)) ** 2))
                  - w.panel_contact * contact
                  - w.self_collision * self_contact
                  - w.disturb * disturbed)
        self._prev_action = a
        truncated = self._steps >= self.max_steps
        info = self._info(success, contact, self_contact, disturbed)
        return self._obs(), float(reward), bool(success), truncated, info

    def _simulate(self, arm_target: np.ndarray | None = None) -> None:
        """Advance one control step with the switch detent torque.

        The arm target is ramped over the step like the real driver's slew limiter; a jump every
        40 ms would cause torque spikes the real arm never sees. Without `arm_target` the current
        ctrl is kept (e.g. set by the viewer's sliders).
        """
        d = self.data
        start = d.ctrl[:6].copy()
        for k in range(self.frame_skip):
            if arm_target is not None:
                d.ctrl[:6] = start + (arm_target - start) * (k + 1) / self.frame_skip
            q = d.qpos[self.switch_qadrs]
            d.qfrc_applied[self.switch_dofs] = self.switch_detent * np.tanh(
                (q - self.switch_mid) / (DETENT_WIDTH * self.switch_travel))
            mujoco.mj_step(self.model, d)

    def _obs(self) -> np.ndarray:
        d = self.data
        q = d.qpos[self.arm_qadr]
        lo, hi = self.arm_range[:, 0], self.arm_range[:, 1]
        tcp = self.tcp_pos()
        handle = self.handle_pos()
        kind = np.zeros(len(SWITCH_KINDS))
        kind[SWITCH_KINDS.index(self.switch_kind[self.target])] = 1.0
        obs = np.concatenate([
            2.0 * (q - lo) / (hi - lo) - 1.0,
            0.1 * d.qvel[self.arm_vadr],
            tcp,
            d.site_xmat[self.tcp_site].reshape(3, 3)[:, 2],
            handle,
            self._handle_goal,
            handle - tcp,
            [self.switch_progress(self.target)],
            kind,
            self.panel_normal(),
            self._prev_action,
        ])
        return np.clip(obs, -OBS_BOUND, OBS_BOUND).astype(np.float32)

    def _info(self, success: bool, contact: bool, self_contact: bool, disturbed: int) -> dict:
        return {
            "success": float(success),
            "progress": self.switch_progress(self.target),
            "distance": float(np.linalg.norm(self.handle_pos() - self.tcp_pos())),
            "target": self.target,
            "panel_contact": bool(contact),
            "self_collision": bool(self_contact),
            "disturbed": int(disturbed),
            "motor_torque": self.motor_torque(),
            "torque_ratio": np.abs(self.motor_torque()) / np.asarray(ARM_TORQUE_LIMIT),
        }

    def motor_torque(self) -> np.ndarray:
        """Arm motor torques (PD + gravity compensation), N*m, like the real motors report."""
        return self.data.qfrc_actuator[self.arm_vadr].copy()

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        self._renderer.update_scene(self.data, self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
