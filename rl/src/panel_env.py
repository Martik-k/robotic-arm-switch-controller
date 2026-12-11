"""Gymnasium environment: flip a switch on the ERC maintenance panel with the Indomitus arm.

Episode: the arm starts in front of the panel (START_QPOS), one switch is chosen as the target and is set to
one end of its travel; the agent must rotate it to the other end. Other switches must not be
disturbed. The episode ends on success (terminated) or after `max_steps` (truncated).

Task: a switch kind ("toggle", "rotary", "breaker" or "all") and a curriculum stage, see `make_task`.

Actions, in [-1, 1] (`action_mode`):
  "cartesian" (4,): TCP displacement dx, dy, dz (x CART_STEP m) and rotation about the gripper axis
                    (x YAW_STEP rad) per step; damped least squares IK turns it into joint targets
                    and keeps the gripper pointing into the panel. On the real arm: MoveIt Servo.
  "joint" (6,):     change of the 6 joint position targets (x `action_scale` rad per step).
Joint targets move at most `action_scale` rad per step (1 rad/s, the arm's command speed limit).
The jaw stays closed and is used as a pusher.

Observation (34 + action size,), float32:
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
  [34:]   previous action
All positions are in the arm base frame (= world frame of the scene).
"""
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from src.scene import (ARM_JOINTS, ARM_TORQUE_LIMIT, FINGER_JOINTS, SWITCH_KINDS, SWITCHES,
                       build_model)

# Episode start: TCP 0.15 m in front of the panel centre, gripper pointing into the panel (found by
# IK from the "ready" pose of the rover repo's poses.json). Teach it on the real arm as "pre_panel".
START_QPOS = np.array([-1.5614, 0.5016, 1.0650, -0.7811, 0.0094, -1.5631])

TOGGLES = tuple(s.name for s in SWITCHES if s.kind == "toggle")
ROTARIES = tuple(s.name for s in SWITCHES if s.kind == "rotary")
BREAKERS = tuple(s.name for s in SWITCHES if s.kind == "breaker")
ALL_SWITCHES = tuple(s.name for s in SWITCHES)


KIND_TARGETS = {"toggle": TOGGLES, "rotary": ROTARIES, "breaker": BREAKERS, "all": ALL_SWITCHES}
# One switch per kind for stage 0 (a central one)
STAGE0_TARGET = {"toggle": "panel_switch_3_joint", "rotary": "panel_main_switch_1_joint",
                 "breaker": "panel_breaker_9_joint", "all": "panel_switch_3_joint"}
STAGES = (0, 1, 2)
ACTION_MODES = ("cartesian", "joint")
CART_STEP = 0.006  # m per step (15 cm/s)
YAW_STEP = 0.1  # rad per step
# First-order low-pass on the commands, like the Butterworth smoothing filter MoveIt Servo runs on
# the real arm (arm_bringup/launch/arm.launch.py): applied = ACTION_FILTER * previous + (1 - ...) * new
ACTION_FILTER = 0.5
MAX_LEAD = 0.06  # rad, how far a joint target may run ahead of the measured joint position
GAMMA = 0.99  # discount of the potential-based shaping; same as SAC's gamma
IK_DAMPING = 0.03
IK_ORIENT_WEIGHT = 0.3
IK_ORIENT_GAIN = 0.5  # share of the pointing error corrected per step
# Cartesian mode keeps the TCP in this box in the panel frame (x across, y out of the face is
# negative, z up from the panel bottom), m: exploration stays near the panel, and it is a
# sensible safety limit for the real arm
WORKSPACE_LO = np.array([-0.20, -0.30, 0.0])
WORKSPACE_HI = np.array([0.20, 0.0, 0.45])


@dataclass(frozen=True)
class Task:
    """Possible targets and how much the scene is randomized (uniform +-)."""

    targets: tuple
    random_start: bool  # otherwise every switch starts at its upper limit
    panel_pos_noise: tuple = (0.0, 0.0, 0.0)  # m, world x/y/z
    panel_yaw_noise: float = 0.0  # rad
    arm_qpos_noise: float = 0.0  # rad per joint


def make_task(kind: str, stage: int) -> Task:
    """Stage 0: one switch, fixed scene. 1: every switch of the kind, random start end.
    2: plus panel pose and arm start pose noise."""
    if stage == 0:
        return Task(targets=(STAGE0_TARGET[kind],), random_start=False)
    if stage == 1:
        return Task(targets=KIND_TARGETS[kind], random_start=True, arm_qpos_noise=0.03)
    if stage == 2:
        return Task(targets=KIND_TARGETS[kind], random_start=True, panel_pos_noise=(0.05, 0.05, 0.04),
                    panel_yaw_noise=0.2, arm_qpos_noise=0.08)
    raise ValueError(f"unknown stage {stage}")


@dataclass
class RewardWeights:
    # Potential-based shaping, GAMMA * phi(s') - phi(s) with
    # phi = reach * (1 - tanh(3 * distance(TCP, handle))) + progress * switch progress:
    # only getting closer and turning the switch pay; hovering at the handle earns nothing, so no
    # bonus for speed is needed (a per-step bonus for speed taught the agent to lunge)
    reach: float = 10.0
    progress: float = 20.0
    success: float = 50.0  # once, the episode ends there
    action: float = 0.01  # x |applied action|^2
    action_rate: float = 0.1  # x |applied action - previous applied action|^2
    tcp_accel: float = 0.5  # x (|change of the TCP velocity per step| / CART_STEP)^2: jerk
    yaw: float = 0.05  # x (applied gripper rotation)^2: no needless twisting
    torque: float = 0.5  # x mean((motor torque / limit)^2)
    panel_contact: float = 0.2
    self_collision: float = 0.5
    # once per non-target switch moved off its end; a per-step penalty taught the agent to keep
    # away from the panel altogether
    disturb: float = 5.0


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

    def __init__(self, kind: str = "toggle", stage: int = 0, action_mode: str = "cartesian",
                 max_steps: int = 250, frame_skip: int = 20, action_scale: float = 0.04,
                 terminate_on_success: bool = True,
                 reward_weights: RewardWeights | None = None, render_mode: str | None = None,
                 camera: str = "overview", width: int = 640, height: int = 480):
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        self.kind, self.stage, self.action_mode = kind, stage, action_mode
        self.task = make_task(kind, stage)
        self.max_steps = max_steps
        # On success the episode ends with a bonus for every step left; without that bonus,
        # hovering at the handle for the whole episode out-earns flipping the switch
        self.terminate_on_success = terminate_on_success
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

        act_dim = 4 if action_mode == "cartesian" else 6
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(34 + act_dim,),
                                                dtype=np.float32)

        self.target = self.task.targets[0]
        self._steps = 0
        self._prev_action = np.zeros(act_dim)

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
        lvl, rng, m, d = self.task, self.np_random, self.model, self.data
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

        q0 = START_QPOS + rng.uniform(-1, 1, 6) * lvl.arm_qpos_noise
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
        self._prev_action = np.zeros_like(self._prev_action)
        self._succeeded = False
        self._disturbed = 0
        self._tcp_prev = self.tcp_pos()
        self._tcp_vel = np.zeros(3)
        self._phi = self._potential()
        return self._obs(), self._info(False, False, False, 0)

    def _potential(self) -> float:
        dist = np.linalg.norm(self.handle_pos() - self.tcp_pos())
        return self.w.reach * (1.0 - np.tanh(3.0 * dist)) + self.w.progress * self.switch_progress(self.target)

    def step(self, action):
        raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        a = ACTION_FILTER * self._prev_action + (1.0 - ACTION_FILTER) * raw
        d = self.data
        q = d.qpos[self.arm_qadr]
        dq = a * self.action_scale if self.action_mode == "joint" else self._cartesian_to_joint(a)
        # Integrate the command, but keep it near the measured position: pushing against something
        # cannot wind it up, and servo lag cannot build up into a catch-up lunge. The lead still
        # gives the position servo enough force to turn a switch (kp * lead)
        target = d.ctrl[:6] + dq
        target = np.clip(target, q - MAX_LEAD, q + MAX_LEAD)
        self._simulate(np.clip(target, self.arm_range[:, 0], self.arm_range[:, 1]))
        self._steps += 1

        progress = self.switch_progress(self.target)
        success = progress >= SUCCESS_PROGRESS
        first_success = success and not self._succeeded
        self._succeeded |= success
        contact = self._arm_panel_contact()
        self_contact = self._arm_self_contact()
        disturbed = sum(self.switch_progress(n) > DISTURB_PROGRESS
                        for n in self.switch_names if n != self.target)
        tcp = self.tcp_pos()
        vel = tcp - self._tcp_prev
        accel = float(np.linalg.norm(vel - self._tcp_vel)) / CART_STEP
        self._tcp_prev, self._tcp_vel = tcp, vel
        phi = self._potential()
        shaping = GAMMA * phi - self._phi
        self._phi = phi

        w = self.w
        newly_disturbed = max(0, disturbed - self._disturbed)
        self._disturbed = max(self._disturbed, disturbed)
        yaw = a[3] if self.action_mode == "cartesian" else 0.0
        reward = (shaping
                  + first_success * w.success
                  - w.action * float(a @ a)
                  - w.action_rate * float((a - self._prev_action) @ (a - self._prev_action))
                  - w.tcp_accel * accel ** 2
                  - w.yaw * yaw ** 2
                  - w.torque * float(np.mean((self.motor_torque() / np.asarray(ARM_TORQUE_LIMIT)) ** 2))
                  - w.panel_contact * contact
                  - w.self_collision * self_contact
                  - w.disturb * newly_disturbed)
        self._prev_action = a
        truncated = self._steps >= self.max_steps
        info = self._info(success, contact, self_contact, disturbed)
        info["tcp_speed"] = float(np.linalg.norm(vel)) / self.control_dt
        info["applied_action"] = a.copy()
        terminated = success and self.terminate_on_success
        return self._obs(), float(reward), bool(terminated), truncated, info

    def _cartesian_to_joint(self, a: np.ndarray) -> np.ndarray:
        """Damped least squares IK step for a TCP displacement and a rotation about the gripper axis."""
        m, d = self.model, self.data
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, jacr, self.tcp_site)
        z_axis = d.site_xmat[self.tcp_site].reshape(3, 3)[:, 2]
        omega = IK_ORIENT_GAIN * np.cross(z_axis, -self.panel_normal()) + YAW_STEP * a[3] * z_axis
        jac = np.vstack([jacp[:, self.arm_vadr], IK_ORIENT_WEIGHT * jacr[:, self.arm_vadr]])
        # Clamp the TCP target to the workspace box in the panel frame
        rot = d.xmat[self.panel_body].reshape(3, 3)
        origin = d.xpos[self.panel_body]
        local = rot.T @ (self.tcp_pos() - origin)
        target = np.clip(local + rot.T @ (CART_STEP * a[:3]), WORKSPACE_LO, WORKSPACE_HI)
        move = rot @ (target - local)  # also pulls the TCP back if contacts pushed it out
        err = np.concatenate([move, IK_ORIENT_WEIGHT * omega])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + IK_DAMPING ** 2 * np.eye(6), err)
        # Scale (not clip) to the joint speed limit, so the TCP keeps its direction
        return dq * min(1.0, self.action_scale / (np.abs(dq).max() + 1e-9))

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
