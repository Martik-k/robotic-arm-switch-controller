"""Scripted IK controller for PanelSwitchEnv: a baseline that uses privileged simulator state.

Moves the jaw beside the handle (on the side opposite to its motion), then keeps a target on the
handle's arc slightly ahead of it. Pushing along a straight line slides off the lever tip.
"""
import mujoco
import numpy as np

from src.panel_env import PanelSwitchEnv

APPROACH_OFFSET = 0.06  # stand-off from the panel face, m
SIDE_OFFSET = 0.04      # beside the handle, against its motion, m
PUSH_RADIUS = 1.2       # fraction of the handle's distance from the switch axis
PUSH_LEAD = 0.4         # rad ahead of the handle along its arc
APPROACH_TOL = 0.01     # m
INSERT_TOL = 0.003      # m; looser and the jaw lands on top of the lever
ORIENT_WEIGHT = 0.2
DAMPING = 0.05
DEPTH_BIAS = 0.004      # fingertip deeper than the handle point, so it does not ride over it, m
SMOOTHING = 0.6         # low-pass on actions; bang-bang commands saturate the motors
PUSH_SPEED = 0.3        # slower near the thin handles to avoid tunneling
CART_GAIN = 0.03        # m of position error per unit of Cartesian action


class ScriptedSwitchPolicy:
    def __init__(self, env: PanelSwitchEnv):
        self.env = env
        self.reset()

    def reset(self) -> None:
        self.phase = "approach"
        self._prev = np.zeros(6)

    def _waypoint(self) -> np.ndarray:
        env = self.env
        h, t, n = env.handle_pos(), env.handle_tangent(), env.panel_normal()
        # Side offset in the panel plane: a breaker lever tip also moves in depth, and an offset
        # along its full tangent would put the waypoint inside the panel
        t = t - (t @ n) * n
        t /= np.linalg.norm(t) + 1e-9
        if self.phase == "approach":
            return h - SIDE_OFFSET * t + APPROACH_OFFSET * n
        if self.phase == "insert":
            return h - SIDE_OFFSET * t - DEPTH_BIAS * n
        return self._push_target() - DEPTH_BIAS * n

    def _push_target(self) -> np.ndarray:
        """Handle point scaled by PUSH_RADIUS and rotated PUSH_LEAD ahead about the switch axis."""
        env, d = self.env, self.env.data
        j = env.switch_jid[env.target]
        axis, anchor = d.xaxis[j], d.xanchor[j]
        lever = env.handle_pos() - anchor
        along = (lever @ axis) * axis
        radial = PUSH_RADIUS * (lever - along)
        angle = PUSH_LEAD * np.sign(np.cross(axis, lever) @ env.handle_tangent())
        rotated = (radial * np.cos(angle) + np.cross(axis, radial) * np.sin(angle)
                   + axis * (axis @ radial) * (1 - np.cos(angle)))
        return anchor + along + rotated

    def _advance_phase(self) -> None:
        dist = np.linalg.norm(self._waypoint() - self.env.tcp_pos())
        if self.phase == "approach" and dist < APPROACH_TOL:
            self.phase = "insert"
        elif self.phase == "insert" and dist < INSERT_TOL:
            self.phase = "push"

    def act(self) -> np.ndarray:
        """Return a normalized action for the current env state, in the env's action mode."""
        env, m, d = self.env, self.env.model, self.env.data
        self._advance_phase()
        pos_err = self._waypoint() - env.tcp_pos()
        limit = 1.0 if self.phase == "approach" else PUSH_SPEED
        if env.action_mode == "cartesian":
            # The env's IK keeps the gripper pointing into the panel
            return np.r_[np.clip(pos_err / CART_GAIN, -limit, limit), 0.0].astype(np.float32)

        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, jacr, env.tcp_site)
        cols = env.arm_vadr
        # Keep the gripper pointing into the panel
        z_axis = d.site_xmat[env.tcp_site].reshape(3, 3)[:, 2]
        rot_err = np.cross(z_axis, -env.panel_normal())

        jac = np.vstack([jacp[:, cols], ORIENT_WEIGHT * jacr[:, cols]])
        err = np.concatenate([pos_err, ORIENT_WEIGHT * rot_err])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING ** 2 * np.eye(6), err)
        action = np.clip(dq / env.action_scale, -limit, limit)
        self._prev = SMOOTHING * self._prev + (1.0 - SMOOTHING) * action
        return self._prev.astype(np.float32)
