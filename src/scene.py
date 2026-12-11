"""Build the MuJoCo scene: the Indomitus arm in front of the ERC maintenance panel.

Composes the MJCF files from `assets/indomitus/` (see scripts/build_assets.py) and adds what the
URDF lacks or gets wrong for contact physics: the motor model, real masses, box collision shapes,
sites and cameras. See README "Simulation model" for the reasons behind each change.

World frame = arm frame (arm_mount_link at the origin, z up); the arm faces -y.
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "indomitus"

ARM_JOINTS = (
    "arm_mount_base_joint",
    "arm_base_shoulder_joint",
    "arm_shoulder_forearm_joint",
    "arm_forearm_wrist_1_joint",
    "arm_wrist_1_wrist_2_joint",
    "arm_wrist_2_end_effector_joint",
)
FINGER_JOINTS = ("arm_jaw_gripper_finger_right_joint", "arm_jaw_gripper_finger_left_joint")

# Real arm: gains from arm_macro.xacro, limits Steadywin 48 N*m (0-2) / Damiao 18 N*m peak (3-5)
ARM_KP = (500.0, 500.0, 500.0, 400.0, 400.0, 350.0)
ARM_KD = 5.0
ARM_TORQUE_LIMIT = (48.0, 48.0, 48.0, 18.0, 18.0, 18.0)
ARM_ARMATURE = 0.05  # not in the URDF; keeps the stiff servos stable
ARM_DAMPING = 0.5

# From the driver's gravity model (kLinkMass, kMotorMass); the URDF masses are placeholders.
# (link mass kg, link COM in the link frame m, mass of the motor at the link origin kg)
ARM_MASSES = {
    "arm_shoulder_link": (0.730, (0.0, 0.15, 0.0), 0.960),
    "arm_forearm_link": (0.630, (-0.00865, 0.15, 0.0), 0.960),
    "arm_wrist_1_link": (0.100, (0.01615, 0.0, -0.0175), 0.362),
    "arm_wrist_2_link": (0.100, (0.01615, 0.0, -0.0175), 0.362),
    # driver's default payload minus the two fingers
    "arm_end_effector_link": (0.300, (0.0, 0.0, 0.06), 0.362),
}

# Panel face 0.55 m in front of the arm: every switch is reachable with the gripper pointing into
# the panel and >= 0.5 rad from the joint limits (closer, the elbow runs into its limit)
PANEL_POS = np.array([0.05, -0.55, 0.10])
PANEL_YAW = np.pi  # panel front (local -y) faces the arm
FLOOR_Z = -0.40


@dataclass(frozen=True)
class SwitchSpec:
    """A switch the agent can be asked to flip."""

    name: str  # joint name in panel.xml
    kind: str  # one of SWITCH_KINDS
    handle_box: tuple  # collision box (center, half sizes) in the switch link frame, m
    handle_point: tuple  # reach target, switch link frame
    joint_range: tuple | None = None  # overrides the URDF limits, rad
    offset: tuple = (0.0, 0.0, 0.0)  # added to the URDF link position, m


# Handle boxes are measured from the STL vertices
TOGGLE_BOX = ((-0.00465, 0.02225, 0.0), (0.01865, 0.00625, 0.0036))
TOGGLE_POINT = (-0.020, 0.022, 0.0)
# Extended down to the bezel so a fast fingertip cannot tunnel through the thin bar
ROTARY_BOX = ((0.0, -0.0098, 0.02005), (0.0076, 0.0227, 0.00805))
ROTARY_POINT = (0.0, -0.024, 0.022)

# With the URDF range [0, 60] deg the breaker lever hides inside the body molded into panel.stl;
# a real MCB lever sticks out of its slot and swings +-30 deg around horizontal
BREAKER_RANGE = (np.radians(36.0), np.radians(96.0))
BREAKER_OFFSET = (-0.001, -0.004, 0.0)
# Lever from z = 8 mm up (thicker than the 4 mm handle, so the jaw cannot tunnel through it)
BREAKER_BOX = ((0.006, -0.00585, 0.012), (0.007, 0.00255, 0.004))
BREAKER_POINT = (0.006, -0.006, 0.014)
NUM_BREAKERS = 17

SWITCHES = (
    *(SwitchSpec(f"panel_switch_{i}_joint", "toggle", TOGGLE_BOX, TOGGLE_POINT) for i in range(1, 6)),
    *(SwitchSpec(f"panel_main_switch_{i}_joint", "rotary", ROTARY_BOX, ROTARY_POINT) for i in (1, 2)),
    *(SwitchSpec(f"panel_breaker_{i}_joint", "breaker", BREAKER_BOX, BREAKER_POINT,
                 joint_range=BREAKER_RANGE, offset=BREAKER_OFFSET) for i in range(1, NUM_BREAKERS + 1)),
)
SWITCH_KINDS = ("toggle", "rotary", "breaker")

# Root, prong and tip of one jaw finger, in its link frame. The convex hull of the curved finger
# mesh is far larger than the finger and wedges levers between the two fingers.
FINGER_BOXES = (
    ((-0.0268, -0.0014, 0.088), (0.0208, 0.0155, 0.012)),
    ((-0.0342, -0.00075, 0.115), (0.0133, 0.0079, 0.015)),
    ((-0.0278, 0.0, 0.1465), (0.0105, 0.0105, 0.015)),
)


def _quat_z(yaw: float) -> list:
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def _make_position_servo(act: mujoco.MjsActuator, kp: float, kv: float) -> None:
    """Configure an actuator as a PD position servo (same as MJCF <position kp kv>)."""
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.gainprm[0] = kp
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.biasprm[0:3] = [0.0, -kp, -kv]


def _remove_collision_geoms(body: mujoco.MjsBody) -> None:
    """Delete the URDF collision geoms of a body; disabled ones would still be drawn (group 0)."""
    for geom in list(body.geoms):
        if geom.contype or geom.conaffinity:
            geom.delete()


# disable_collisions from the rover repo's indomitus_arm.srdf
SRDF_DISABLED_COLLISIONS = (
    ("arm_base_link", "arm_forearm_link"), ("arm_base_link", "arm_mount_link"),
    ("arm_base_link", "arm_wrist_1_link"), ("arm_base_link", "arm_wrist_2_link"),
    ("arm_camera_link", "arm_end_effector_link"),
    ("arm_camera_link", "arm_jaw_gripper_finger_left_link"),
    ("arm_camera_link", "arm_jaw_gripper_finger_right_link"),
    ("arm_jaw_gripper_finger_left_link", "arm_jaw_gripper_finger_right_link"),
    ("arm_forearm_link", "arm_mount_link"), ("arm_forearm_link", "arm_wrist_2_link"),
    ("arm_mount_link", "arm_wrist_1_link"), ("arm_mount_link", "arm_wrist_2_link"),
    ("arm_shoulder_link", "arm_wrist_1_link"), ("arm_shoulder_link", "arm_wrist_2_link"),
)


def _set_link_inertial(body: mujoco.MjsBody, link_mass: float, com: tuple, motor_mass: float) -> None:
    """Link + its motor as one body: combined mass and COM, rough rod-like inertia."""
    mass = link_mass + motor_mass
    com = np.asarray(com) * link_mass / mass
    length = 2.0 * np.linalg.norm(com) + 0.05
    i_perp = link_mass * length ** 2 / 12.0 + 1e-3
    body.explicitinertial = True
    body.mass = mass
    body.ipos = list(com)
    body.iquat = [1, 0, 0, 0]
    body.inertia = [i_perp, i_perp, i_perp]


def _build_arm() -> mujoco.MjSpec:
    arm = mujoco.MjSpec.from_file(str(ASSETS_DIR / "arm.xml"))
    for name, (link_mass, com, motor_mass) in ARM_MASSES.items():
        _set_link_inertial(arm.body(name), link_mass, com, motor_mass)
    for body in arm.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    for i, name in enumerate(ARM_JOINTS):
        joint = arm.joint(name)
        joint.armature = ARM_ARMATURE
        joint.damping = ARM_DAMPING
        # Gravity compensation goes through the motor, so its torque and limit include it
        joint.actgravcomp = True
        joint.actfrcrange = [-ARM_TORQUE_LIMIT[i], ARM_TORQUE_LIMIT[i]]
        joint.actfrclimited = True
        act = arm.add_actuator(name=name.replace("_joint", ""), target=name,
                               trntype=mujoco.mjtTrn.mjTRN_JOINT)
        _make_position_servo(act, ARM_KP[i], ARM_KD)
        act.ctrlrange = joint.range
        act.ctrllimited = True
        act.forcerange = [-ARM_TORQUE_LIMIT[i], ARM_TORQUE_LIMIT[i]]
        act.forcelimited = True
    for name in FINGER_JOINTS:
        # The jaw stays closed and is used as a pusher
        arm.joint(name).armature = 0.01
        act = arm.add_actuator(name=name.replace("_joint", ""), target=name,
                               trntype=mujoco.mjtTrn.mjTRN_JOINT)
        _make_position_servo(act, 200.0, 5.0)
        act.forcerange = [-20, 20]
        act.forcelimited = True
        finger = arm.joint(name).parent
        _remove_collision_geoms(finger)
        for center, half in FINGER_BOXES:
            finger.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), size=list(half),
                            rgba=[0, 0, 0, 0], group=3)
    for link1, link2 in SRDF_DISABLED_COLLISIONS:
        arm.add_exclude(bodyname1=link1, bodyname2=link2)
    tcp = arm.body("arm_tcp_link")
    tcp.add_site(name="tcp", size=[0.006, 0, 0], rgba=[1, 0.2, 0.2, 1], group=3)
    # ROS optical frame looks along +z, a MuJoCo camera along -z
    arm.body("arm_camera_optical_frame").add_camera(name="wrist", xyaxes=[1, 0, 0, 0, -1, 0], fovy=70)
    return arm


def _build_panel() -> mujoco.MjSpec:
    panel = mujoco.MjSpec.from_file(str(ASSETS_DIR / "panel.xml"))
    base = panel.body("panel_base_link")

    # The URDF box starts 23 mm in front of the visible face; these match panel.stl (face at y=0)
    _remove_collision_geoms(base)
    base.add_geom(name="panel_face", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[0, 0.0245, 0.225], size=[0.165, 0.0245, 0.225], rgba=[0, 0, 0, 0], group=3)
    base.add_geom(name="panel_breaker_rail", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[0, -0.007, 0.3215], size=[0.16, 0.007, 0.0235], rgba=[0, 0, 0, 0], group=3)

    for spec in SWITCHES:
        joint = panel.joint(spec.name)
        body = joint.parent
        _remove_collision_geoms(body)
        body.pos = list(np.asarray(body.pos) + np.asarray(spec.offset))
        if spec.joint_range is not None:
            joint.range = list(spec.joint_range)
        # The base is welded to the world, so the parent-child contact filter does not apply
        panel.add_exclude(bodyname1="panel_base_link", bodyname2=body.name)
        center, half = spec.handle_box
        body.add_geom(name=spec.name.replace("_joint", "_handle"), type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=list(center), size=list(half), rgba=[0, 0, 0, 0], group=3)
        body.add_site(name=spec.name.replace("_joint", "_handle"), pos=list(spec.handle_point),
                      size=[0.005, 0, 0], rgba=[0.2, 0.4, 1, 1], group=3)
        if spec.kind == "rotary":
            # Static bezel (part of the rotating mesh in the URDF)
            base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0325, 0.009, 0],
                          pos=[body.pos[0], -0.009, body.pos[2]], quat=[0.7071068, 0.7071068, 0, 0],
                          rgba=[0, 0, 0, 0], group=3)
    stand_h = PANEL_POS[2] - FLOOR_Z
    base.add_geom(name="panel_stand", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.02, stand_h / 2],
                  pos=[0, 0.03, -stand_h / 2], rgba=[0.3, 0.3, 0.32, 1], contype=0, conaffinity=0)
    return panel


def _look_at(pos, target, up=(0.0, 0.0, 1.0)) -> list:
    """xyaxes of a MuJoCo camera at pos looking at target (a camera looks along its -z)."""
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    x = np.cross(forward, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, forward)
    return [*x, *y]


def build_scene() -> mujoco.MjSpec:
    """Return the full scene spec (arm + panel + floor + lights + cameras), not yet compiled."""
    spec = mujoco.MjSpec()
    spec.modelname = "indomitus_panel_task"
    # Attached specs use the parent's angle unit
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    grid = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                            rgb1=[0.32, 0.30, 0.27], rgb2=[0.27, 0.25, 0.22], width=300, height=300)
    floor_mat = spec.add_material(name="floor", texrepeat=[8, 8], reflectance=0.05)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = grid.name
    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                   pos=[0, 0, FLOOR_Z], material="floor")
    world.add_light(pos=[0.3, 0.4, 1.5], dir=[-0.2, -0.6, -1], diffuse=[0.7, 0.7, 0.7])
    world.add_light(pos=[-0.5, -1.2, 1.0], dir=[0.4, 0.8, -0.6], diffuse=[0.4, 0.4, 0.4])
    world.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.12, 0.5 * (-FLOOR_Z - 0.01)],
                   pos=[0.06, 0, 0.5 * (FLOOR_Z - 0.01)], rgba=[0.25, 0.27, 0.3, 1])

    spec.attach(_build_arm(), frame=world.add_frame(), prefix="")
    # The base hull reaches into the pedestal
    spec.add_exclude(bodyname1="world", bodyname2="arm_base_link")
    panel_frame = world.add_frame(name="panel_frame", pos=list(PANEL_POS), quat=_quat_z(PANEL_YAW))
    spec.attach(_build_panel(), frame=panel_frame, prefix="")

    world.add_camera(name="overview", pos=[0.75, 0.45, 0.55], xyaxes=[-0.6, 0.8, 0, -0.35, -0.26, 0.9], fovy=55)
    world.add_camera(name="side", pos=[1.0, -0.35, 0.15], xyaxes=[0, 1, 0, -0.1, 0, 1], fovy=50)
    world.add_camera(name="panel_front", pos=[0.05, -0.12, 0.22], xyaxes=[-1, 0, 0, 0, 0.1, 1], fovy=60)
    # Close-up of the switches from the side, for videos
    closeup_pos = [0.42, -0.22, 0.48]
    world.add_camera(name="closeup", pos=closeup_pos, xyaxes=_look_at(closeup_pos, [0.05, -0.53, 0.30]),
                     fovy=50)
    return spec


def build_model() -> mujoco.MjModel:
    return build_scene().compile()
