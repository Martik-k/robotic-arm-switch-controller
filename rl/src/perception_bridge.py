"""Bridge between YOLOv8 wrist-camera perception and 3D arm-base coordinates for RL / IK control.

Supports two 3D localization modes using only the monocular wrist camera and arm forward kinematics
(zero privileged simulator panel/switch state):
  1. Single-view (`localize_single_view`): converts `SwitchLocalizer` monocular box-size depth
     from OpenCV optical coordinates into the arm base frame.
  2. Stop-and-shoot 2-view active stereo (`localize_two_views` / `active_perceive_panel`):
     captures two wrist-camera views separated by a ~14 cm lateral baseline, matches YOLO detections
     via 3D epipolar ray skew distance, fits the shared flat panel plane via robust SVD, and
     intersects each switch's camera ray with its handle plane to recover millimeter-accurate
     `handle_pos`, `handle_goal`, and `panel_normal`.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

RL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = RL_DIR.parent
PERCEPTION_SRC = REPO_ROOT / "perception" / "src"
for _p in (RL_DIR, PERCEPTION_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inference import SwitchDetector  # noqa: E402
from src.panel_env import PanelSwitchEnv, START_QPOS  # noqa: E402

# Map YOLO class name -> (switch_kind, state)
CLASS_TO_KIND_STATE: dict[str, tuple[str, str]] = {
    "main_off": ("rotary", "off"),
    "main_on": ("rotary", "on"),
    "toggle_off": ("toggle", "off"),
    "toggle_on": ("toggle", "on"),
    "breaker_off": ("breaker", "off"),
    "breaker_on": ("breaker", "on"),
}

# Physical geometry constants (meters) measured from the CAD/STL meshes of panel.xml:
#   visual_out: protrusion of the visual mesh centroid in front of `panel_face`
#   handle_out: protrusion of the `*_handle` target site in front of `panel_face`
#   curr_dr_du: in-plane offset (viewer_right, panel_up) from visual box ray hit to current handle_pos
#   goal_dr_du: in-plane offset (viewer_right, panel_up) from visual box ray hit to flipped handle_goal
SWITCH_GEOMETRY: dict[str, dict[str, Any]] = {
    "main_off": {
        "visual_out": 0.0145,
        "handle_out": 0.0279,
        "curr_dr_du": (0.0018, -0.0235),
        "goal_dr_du": (0.0258, 0.0005),
    },
    "main_on": {
        "visual_out": 0.0145,
        "handle_out": 0.0279,
        "curr_dr_du": (0.0252, 0.0002),
        "goal_dr_du": (0.0012, -0.0238),
    },
    "toggle_off": {
        "visual_out": 0.0165,
        "handle_out": 0.0220,
        "curr_dr_du": (-0.0003, -0.0141),
        "goal_dr_du": (0.0197, 0.0059),
    },
    "toggle_on": {
        "visual_out": 0.0180,
        "handle_out": 0.0220,
        "curr_dr_du": (0.0172, 0.0012),
        "goal_dr_du": (-0.0028, -0.0188),
    },
    "breaker_off": {
        "visual_out": 0.0126,
        "handle_out": 0.0164,
        "curr_dr_du": (0.0006, -0.0047),
        "goal_dr_du": (0.0006, 0.0105),
    },
    "breaker_on": {
        "visual_out": 0.0108,
        "handle_out": 0.0162,
        "curr_dr_du": (-0.0005, 0.0044),
        "goal_dr_du": (-0.0005, -0.0108),
    },
}

# Fixed stop-and-shoot observation TCP targets in the ARM BASE FRAME (uses zero panel state!).
# Using a VERTICAL stereo baseline centered at x=0.05, y=-0.35 (Pose 1 at z=0.21, Pose 2 at z=0.33):
#   1. Keeps all 24 switches horizontally centered in the 640x480 wrist camera in both views;
#   2. Pose 1 (z=0.21) places the gripper below both bottom rotary switches so they are 100% unoccluded;
#   3. Vertical epipolar geometry prevents horizontal neighbor cross-matching ("wallpaper illusion")
#      across the 17 adjacent breakers spaced 18 mm apart horizontally!
DEFAULT_OBS_POSES_BASE: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([0.07, -0.35, 0.17]), np.array([-0.04, -1.0, 0.34])),
    (np.array([0.05, -0.35, 0.33]), np.array([0.00, -1.0, 0.02])),
)


@dataclass
class DetectedSwitch3D:
    """A panel switch localized in the 3D arm base frame (`arm_mount_link`)."""

    class_name: str
    kind: str               # "rotary", "toggle", or "breaker"
    state: str              # "on" or "off"
    index_in_row: int       # 0-based left-to-right index among detected switches of this kind
    confidence: float
    center_pos: np.ndarray  # (3,) switch visual center in arm base frame, m
    handle_pos: np.ndarray  # (3,) estimated current lever tip in arm base frame, m
    handle_goal: np.ndarray # (3,) estimated goal lever tip after flipping, m
    num_views: int          # 1 (monocular / single-ray) or 2 (stereo matched)
    bbox_xyxy: list[float]  # 2D box from the primary observation view


@dataclass
class PanelPerceptionResult:
    """Complete 3D perception snapshot of the panel from an observation sweep."""

    switches: list[DetectedSwitch3D]
    panel_normal: np.ndarray        # (3,) estimated unit normal pointing from panel towards arm
    panel_origin_est: np.ndarray    # (3,) a point on the estimated flat panel face
    views_bgr: list[np.ndarray]     # raw wrist-camera BGR frames used
    annotated_bgr: list[np.ndarray] # YOLO HUD BGR frames

    def by_kind(self, kind: str) -> list[DetectedSwitch3D]:
        return [s for s in self.switches if s.kind == kind]

    def match_nearest(self, true_handle_pos: np.ndarray, kind: str | None = None) -> DetectedSwitch3D | None:
        """Find the detected switch whose estimated handle_pos is closest to a query 3D point."""
        pool = self.by_kind(kind) if kind else self.switches
        if not pool:
            return None
        return min(pool, key=lambda s: float(np.linalg.norm(s.handle_pos - true_handle_pos)))


def opencv_cam_to_base(pos_cv: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray) -> np.ndarray:
    """Transform OpenCV camera optical coordinates (+X right, +Y down, +Z forward)
    into the MuJoCo arm base frame using camera pose (MuJoCo cam: +X right, +Y up, -Z forward)."""
    p_mj = np.array([pos_cv[0], -pos_cv[1], -pos_cv[2]], dtype=np.float64)
    return cam_pos + cam_rot @ p_mj


def pixel_to_world_ray(
    u_px: float,
    v_px: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pixel (u, v) into a unit 3D ray (origin, direction) in the arm base frame."""
    dir_mj = np.array([(u_px - cx) / fx, -(v_px - cy) / fy, -1.0], dtype=np.float64)
    dir_mj /= np.linalg.norm(dir_mj)
    return cam_pos.copy(), cam_rot @ dir_mj


def panel_basis_from_normal(panel_normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct orthonormal (viewer_right, panel_up, panel_normal) from outward normal and gravity +Z."""
    n = panel_normal / (np.linalg.norm(panel_normal) + 1e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up = up - float(up @ n) * n
    up /= np.linalg.norm(up) + 1e-12
    right = np.cross(-n, up)
    right /= np.linalg.norm(right) + 1e-12
    return right, up, n


def triangulate_rays(
    o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray
) -> tuple[np.ndarray, float, float, float]:
    """Closest midpoint between two unit rays o1 + t1*d1 and o2 + t2*d2.
    Returns (midpoint, skew_distance, t1, t2).
    """
    w0 = o1 - o2
    b = float(d1 @ d2)
    denom = 1.0 - b * b
    if denom < 1e-7:
        return 0.5 * (o1 + o2), 1e9, 0.0, 0.0
    c = float(d1 @ w0)
    f = float(d2 @ w0)
    t1 = (b * f - c) / denom
    t2 = (f - b * c) / denom
    p1 = o1 + t1 * d1
    p2 = o2 + t2 * d2
    skew = float(np.linalg.norm(p1 - p2))
    return 0.5 * (p1 + p2), skew, t1, t2


def ray_plane_intersect(
    ray_o: np.ndarray, ray_d: np.ndarray, plane_p: np.ndarray, plane_n: np.ndarray
) -> np.ndarray:
    """Intersect 3D ray `ray_o + t * ray_d` with plane `(plane_p, plane_n)`."""
    denom = float(ray_d @ plane_n)
    if abs(denom) < 1e-7:
        return plane_p.copy()
    t = float((plane_p - ray_o) @ plane_n) / denom
    return ray_o + t * ray_d


def fit_panel_plane_svd(
    tri_points: list[np.ndarray],
    tri_classes: list[str],
    default_normal: np.ndarray = np.array([0.0, 1.0, 0.0]),
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the vertical `panel_face` plane (origin_on_plane, outward_normal) via RANSAC + 2D SVD in XY.

    Since the maintenance panel stands vertically (yaw rotation about world +Z), its outward normal
    is horizontal (`n_z = 0`), preventing collinear switch rows from tilting the plane vertically.
    """
    n_def = np.array([default_normal[0], default_normal[1], 0.0], dtype=np.float64)
    n_def /= np.linalg.norm(n_def) + 1e-12
    if len(tri_points) < 2:
        p0 = np.mean(tri_points, axis=0) - 0.015 * n_def if tri_points else np.array([0.05, -0.55, 0.25])
        return p0, n_def

    pts_arr = np.asarray(tri_points, dtype=np.float64)
    protrusions = np.array([SWITCH_GEOMETRY[c]["visual_out"] for c in tri_classes], dtype=np.float64)
    n_est = n_def.copy()

    for _ in range(2):
        face_pts = pts_arr - protrusions[:, None] * n_est[None, :]
        xy = face_pts[:, :2]

        # RANSAC over wide-baseline point pairs (>6 cm apart in XY) to reject any depth outlier
        best_inliers = np.ones(len(xy), dtype=bool)
        best_count = 0
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                 tangent = xy[j] - xy[i]
                 dist_ij = float(np.linalg.norm(tangent))
                 if dist_ij < 0.06:
                     continue
                 tangent /= dist_ij
                 cand_n2 = np.array([-tangent[1], tangent[0]])
                 if float(cand_n2 @ n_def[:2]) < 0.0:
                     cand_n2 = -cand_n2
                 # Enforce plausible yaw (< 35 deg from nominal front)
                 if float(cand_n2 @ n_def[:2]) < 0.82:
                     continue
                 dists = np.abs((xy - xy[i]) @ cand_n2)
                 inliers = dists < 0.008
                 cnt = int(inliers.sum())
                 if cnt > best_count:
                     best_count = cnt
                     best_inliers = inliers

        inlier_pts = face_pts[best_inliers] if best_count >= 3 else face_pts
        p_plane = inlier_pts.mean(axis=0)
        xy_c = inlier_pts[:, :2] - p_plane[:2]
        if len(xy_c) >= 2 and float(np.linalg.norm(xy_c)) > 0.03:
            _, _, vh2 = np.linalg.svd(xy_c, full_matrices=False)
            cand_n2 = vh2[-1]
            if float(cand_n2 @ n_def[:2]) < 0.0:
                cand_n2 = -cand_n2
            if float(cand_n2 @ n_def[:2]) >= 0.82:
                n_est = np.array([cand_n2[0], cand_n2[1], 0.0], dtype=np.float64)
                n_est /= np.linalg.norm(n_est)

    face_inliers = (pts_arr - protrusions[:, None] * n_est[None, :])[best_inliers if best_count >= 3 else slice(None)]
    p_plane = face_inliers.mean(axis=0)
    return p_plane, n_est


def _is_near_gripper_or_edge(bbox_xyxy: list[float], w: int = 640, h: int = 480) -> bool:
    """True if a 2D bounding box touches the gripper jaw mask or outer image border."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = 0.5 * (x1 + x2)
    near_border = x1 < 4 or y1 < 4 or x2 > (w - 4) or y2 > (h - 4)
    near_jaw = (y2 > 352) and (185 < cx < 455)
    return near_border or near_jaw


def _sort_and_index_switches(
    switches: list[DetectedSwitch3D], panel_normal: np.ndarray, panel_origin: np.ndarray
) -> list[DetectedSwitch3D]:
    """Sort switches deterministically left-to-right along `viewer_right` within each switch kind."""
    right, _, _ = panel_basis_from_normal(panel_normal)
    grouped: dict[str, list[DetectedSwitch3D]] = {"breaker": [], "toggle": [], "rotary": []}
    for sw in switches:
        grouped.setdefault(sw.kind, []).append(sw)

    ordered: list[DetectedSwitch3D] = []
    for kind in ("breaker", "toggle", "rotary"):
        row = sorted(grouped.get(kind, []), key=lambda s: float((s.center_pos - panel_origin) @ right))
        for idx, sw in enumerate(row):
            sw.index_in_row = idx
            ordered.append(sw)
    return ordered


class PanelPerceptionBridge:
    """High-level 3D perception engine connecting YOLOv8 wrist-camera detections to MuJoCo/ROS arm coordinates."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        specs_config_path: str | Path | None = None,
        conf_threshold: float = 0.50,
        device: str | None = None,
    ) -> None:
        w_path = Path(weights_path) if weights_path else (REPO_ROOT / "perception" / "models" / "best_sim.pt")
        s_path = (
            Path(specs_config_path)
            if specs_config_path
            else (REPO_ROOT / "perception" / "configs" / "switch_specs_sim.yaml")
        )
        self.detector = SwitchDetector(
            weights_path=w_path,
            conf_threshold=conf_threshold,
            specs_config_path=s_path,
            device=device,
        )

    def localize_single_view(
        self,
        frame_bgr: np.ndarray,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
    ) -> PanelPerceptionResult:
        """Localize switches from a single RGB frame using `SwitchLocalizer` box-size depth."""
        annotated, telemetry = self.detector.detect_frame(frame_bgr, render_visuals=True)

        raw_centers: list[np.ndarray] = []
        raw_classes: list[str] = []
        valid_dets: list[dict[str, Any]] = []

        for det in telemetry:
            cls_name = str(det["class_name"])
            pos_cv = det.get("position_camera_m")
            if cls_name not in SWITCH_GEOMETRY or pos_cv is None:
                continue
            p_base = opencv_cam_to_base(np.asarray(pos_cv, dtype=np.float64), cam_pos, cam_rot)
            raw_centers.append(p_base)
            raw_classes.append(cls_name)
            valid_dets.append(det)

        p_plane, n_est = fit_panel_plane_svd(raw_centers, raw_classes)
        right, up, n_est = panel_basis_from_normal(n_est)

        switches: list[DetectedSwitch3D] = []
        for det, p_center in zip(valid_dets, raw_centers):
            cls_name = str(det["class_name"])
            kind, state = CLASS_TO_KIND_STATE[cls_name]
            geom = SWITCH_GEOMETRY[cls_name]
            dn = geom["handle_out"] - geom["visual_out"]
            dr_c, du_c = geom["curr_dr_du"]
            dr_g, du_g = geom["goal_dr_du"]

            h_pos = p_center + dr_c * right + du_c * up + dn * n_est
            h_goal = p_center + dr_g * right + du_g * up + dn * n_est
            switches.append(
                DetectedSwitch3D(
                    class_name=cls_name,
                    kind=kind,
                    state=state,
                    index_in_row=0,
                    confidence=float(det["confidence"]),
                    center_pos=p_center,
                    handle_pos=h_pos,
                    handle_goal=h_goal,
                    num_views=1,
                    bbox_xyxy=list(det["bbox_xyxy"]),
                )
            )

        switches = _sort_and_index_switches(switches, n_est, p_plane)
        return PanelPerceptionResult(
            switches=switches,
            panel_normal=n_est,
            panel_origin_est=p_plane,
            views_bgr=[frame_bgr],
            annotated_bgr=[annotated],
        )

    def localize_two_views(
        self,
        frame1_bgr: np.ndarray,
        cam_pos1: np.ndarray,
        cam_rot1: np.ndarray,
        frame2_bgr: np.ndarray,
        cam_pos2: np.ndarray,
        cam_rot2: np.ndarray,
    ) -> PanelPerceptionResult:
        """Localize all panel switches via 2-view stereo ray triangulation + shared panel-plane intersection."""
        h_img, w_img = frame1_bgr.shape[:2]
        assert self.detector.localizer is not None, "SwitchLocalizer intrinsics required"
        intr = self.detector.localizer.get_intrinsics(w_img, h_img)

        ann1, dets1 = self.detector.detect_frame(frame1_bgr, render_visuals=True)
        ann2, dets2 = self.detector.detect_frame(frame2_bgr, render_visuals=True)

        def build_rays(dets: list[dict], c_pos: np.ndarray, c_rot: np.ndarray) -> list[dict]:
            items = []
            for d in dets:
                cname = str(d["class_name"])
                if cname not in SWITCH_GEOMETRY:
                    continue
                ux, vy = d["bbox_center"]
                ro, rd = pixel_to_world_ray(ux, vy, intr.fx, intr.fy, intr.cx, intr.cy, c_pos, c_rot)
                items.append({
                    "det": d,
                    "class_name": cname,
                    "kind": CLASS_TO_KIND_STATE[cname][0],
                    "ray_o": ro,
                    "ray_d": rd,
                    "clean": not _is_near_gripper_or_edge(d["bbox_xyxy"], w_img, h_img),
                })
            return items

        r1_list = build_rays(dets1, cam_pos1, cam_rot1)
        r2_list = build_rays(dets2, cam_pos2, cam_rot2)

        # All candidate pairs of the same switch class with tight 3D epipolar ray intersection
        candidates: list[tuple[float, int, int, np.ndarray]] = []
        for i, a in enumerate(r1_list):
            for j, b in enumerate(r2_list):
                if a["class_name"] != b["class_name"]:
                    continue
                mid, skew, t1, t2 = triangulate_rays(a["ray_o"], a["ray_d"], b["ray_o"], b["ray_d"])
                if 0.10 < t1 < 0.60 and 0.10 < t2 < 0.60 and skew < 0.010:
                    candidates.append((skew, i, j, mid))

        # Greedy 1-to-1 matching by smallest 3D ray skew distance
        candidates.sort(key=lambda x: x[0])
        used1: set[int] = set()
        used2: set[int] = set()
        matched_pairs: list[tuple[int, int, np.ndarray]] = []
        for skew, i, j, mid in candidates:
            if i not in used1 and j not in used2:
                used1.add(i)
                used2.add(j)
                matched_pairs.append((i, j, mid))

        # Fit the flat panel plane using clean triangulated switch centers
        tri_pts = [
            mid for i, j, mid in matched_pairs
            if r1_list[i]["clean"] and r2_list[j]["clean"]
        ]
        tri_cls = [
            r1_list[i]["class_name"] for i, j, mid in matched_pairs
            if r1_list[i]["clean"] and r2_list[j]["clean"]
        ]
        if len(tri_pts) < 4:
            tri_pts = [mid for _, _, mid in matched_pairs]
            tri_cls = [r1_list[i]["class_name"] for i, _, _ in matched_pairs]

        p_plane, n_est = fit_panel_plane_svd(tri_pts, tri_cls)
        right, up, n_est = panel_basis_from_normal(n_est)

        switches: list[DetectedSwitch3D] = []

        def make_switch_from_rays(
            cls_name: str, ray_items: list[dict], num_views: int
        ) -> DetectedSwitch3D:
            geom = SWITCH_GEOMETRY[cls_name]
            kind, state = CLASS_TO_KIND_STATE[cls_name]
            clean_items = [it for it in ray_items if it["clean"]] or ray_items

            handle_plane = p_plane + geom["handle_out"] * n_est
            vis_plane = p_plane + geom["visual_out"] * n_est

            hits_handle = [ray_plane_intersect(it["ray_o"], it["ray_d"], handle_plane, n_est) for it in clean_items]
            hits_vis = [ray_plane_intersect(it["ray_o"], it["ray_d"], vis_plane, n_est) for it in clean_items]
            p_hit_h = np.mean(hits_handle, axis=0)
            p_center = np.mean(hits_vis, axis=0)

            dr_c, du_c = geom["curr_dr_du"]
            dr_g, du_g = geom["goal_dr_du"]
            h_pos = p_hit_h + dr_c * right + du_c * up
            h_goal = p_hit_h + dr_g * right + du_g * up

            best_it = max(clean_items, key=lambda it: float(it["det"]["confidence"]))
            return DetectedSwitch3D(
                class_name=cls_name,
                kind=kind,
                state=state,
                index_in_row=0,
                confidence=float(np.mean([it["det"]["confidence"] for it in clean_items])),
                center_pos=p_center,
                handle_pos=h_pos,
                handle_goal=h_goal,
                num_views=num_views,
                bbox_xyxy=list(best_it["det"]["bbox_xyxy"]),
            )

        for i, j, _ in matched_pairs:
            switches.append(make_switch_from_rays(r1_list[i]["class_name"], [r1_list[i], r2_list[j]], num_views=2))

        # Include any switch visible in only ONE view (e.g. bottom rotary switches seen in View 1
        # while occluded by the jaw in View 2) by intersecting its ray with the already-fitted panel plane!
        for idx_u, item in [(i, r1_list[i]) for i in range(len(r1_list)) if i not in used1] + [
            (j, r2_list[j]) for j in range(len(r2_list)) if j not in used2
        ]:
            x1, y1, x2, y2 = item["det"]["bbox_xyxy"]
            if x1 < 2 or y1 < 2 or x2 > (w_img - 2) or y2 > (h_img - 2):
                continue
            if not item["clean"] and item["kind"] != "rotary":
                continue
            cand_sw = make_switch_from_rays(item["class_name"], [item], num_views=1)
            min_sep = 0.040 if cand_sw.kind == "rotary" else (0.028 if cand_sw.kind == "toggle" else 0.013)
            if all(
                (existing.kind != cand_sw.kind)
                or (np.linalg.norm(cand_sw.center_pos - existing.center_pos) > min_sep)
                for existing in switches
            ):
                switches.append(cand_sw)

        switches = _sort_and_index_switches(switches, n_est, p_plane)
        return PanelPerceptionResult(
            switches=switches,
            panel_normal=n_est,
            panel_origin_est=p_plane,
            views_bgr=[frame1_bgr, frame2_bgr],
            annotated_bgr=[ann1, ann2],
        )


def move_arm_physical_stop_and_shoot(
    env: PanelSwitchEnv,
    target_tcp_base: np.ndarray,
    desired_forward_base: np.ndarray,
    max_steps: int = 35,
    settle_steps: int = 6,
) -> None:
    """Physically drive the simulated arm via PD servos (`env._simulate`) to an observation pose and let it settle.

    Uses only arm-base kinematics (zero panel state), matching a real ROS 2 MoveIt stop-and-shoot move.
    """
    m, d = env.model, env.data
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    fwd = desired_forward_base / (np.linalg.norm(desired_forward_base) + 1e-9)

    for _ in range(max_steps):
        pos_err = target_tcp_base - env.tcp_pos()
        z_axis = d.site_xmat[env.tcp_site].reshape(3, 3)[:, 2]
        rot_err = np.cross(z_axis, fwd)
        if np.linalg.norm(pos_err) < 0.003 and np.linalg.norm(rot_err) < 0.02:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, env.tcp_site)
        jac = np.vstack([jacp[:, env.arm_vadr], 0.3 * jacr[:, env.arm_vadr]])
        err = np.concatenate([np.clip(pos_err, -0.015, 0.015), 0.3 * 0.5 * rot_err])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.03**2 * np.eye(6), err)
        dq = dq * min(1.0, env.action_scale / (np.abs(dq).max() + 1e-9))
        q = d.qpos[env.arm_qadr]
        ctrl_target = np.clip(d.ctrl[:6] + dq, q - 0.06, q + 0.06)
        env._simulate(np.clip(ctrl_target, env.arm_range[:, 0], env.arm_range[:, 1]))

    # Hold fixed target for `settle_steps` (~0.24 s) so joint velocities damp to zero before camera capture
    hold = d.ctrl[:6].copy()
    for _ in range(settle_steps):
        env._simulate(hold)


# Fixed arm-base joint configurations for the 2-view vertical stereo survey (zero panel knowledge;
# equivalent to taught MoveIt poses `"survey_low"` and `"survey_high"` alongside `"pre_panel"`).
OBS_QPOS_LOW = np.array([-1.3871, 1.1949, 1.1971, -1.6822, 0.2171, -1.6757])
OBS_QPOS_HIGH = np.array([-1.5585, 0.1662, 1.1221, -0.5233, 0.0123, -1.6526])


def smooth_bleed_servo_lead(env: PanelSwitchEnv, steps: int = 8) -> None:
    """Smoothly relax stored PD servo spring (`ctrl[:6] - qpos`) to zero with a cosine ease."""
    d = env.data
    start_ctrl = d.ctrl[:6].copy()
    for k in range(1, steps + 1):
        q = d.qpos[env.arm_qadr]
        alpha = 0.5 * (1.0 - np.cos(np.pi * k / steps))
        target = (1.0 - alpha) * start_ctrl + alpha * q
        env._simulate(np.clip(target, env.arm_range[:, 0], env.arm_range[:, 1]))


def quintic_move_qpos(
    env: PanelSwitchEnv,
    target_q: np.ndarray,
    peak_rad_per_step: float = 0.024,
    settle_steps: int = 10,
) -> None:
    """Drive arm joints along a minimum-jerk quintic profile (zero velocity & acceleration at both ends)."""
    d = env.data
    smooth_bleed_servo_lead(env, steps=5)
    q_start = d.ctrl[:6].copy()
    max_delta = float(np.abs(target_q - q_start).max())
    if max_delta < 0.003:
        return
    n_steps = max(22, int(np.ceil(1.875 * max_delta / peak_rad_per_step)))
    for k in range(1, n_steps + 1):
        tau = k / n_steps
        s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
        ctrl_k = q_start + s * (target_q - q_start)
        env._simulate(np.clip(ctrl_k, env.arm_range[:, 0], env.arm_range[:, 1]))
    hold = np.clip(target_q, env.arm_range[:, 0], env.arm_range[:, 1])
    for _ in range(settle_steps):
        env._simulate(hold)


def return_arm_to_start(env: PanelSwitchEnv, max_steps: int = 140, settle_steps: int = 8) -> None:
    """Physically return the arm smoothly back to START_QPOS (`pre_panel` pose) via a minimum-jerk profile."""
    _ = max_steps
    quintic_move_qpos(env, START_QPOS, peak_rad_per_step=0.026, settle_steps=settle_steps)


def active_perceive_panel(
    env: PanelSwitchEnv,
    bridge: PanelPerceptionBridge,
    mode: str = "two_view",
    return_to_start: bool = True,
) -> PanelPerceptionResult:
    """Execute physical stop-and-shoot wrist-camera observation in `env` and return 3D switch estimates."""
    m, d = env.model, env.data
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    renderer = mujoco.Renderer(m, 480, 640)

    try:
        poses = DEFAULT_OBS_POSES_BASE[:1] if mode == "single_view" else DEFAULT_OBS_POSES_BASE
        frames_bgr: list[np.ndarray] = []
        cam_poses: list[tuple[np.ndarray, np.ndarray]] = []

        for tcp_target, fwd_target in poses:
            move_arm_physical_stop_and_shoot(env, tcp_target, fwd_target)
            renderer.update_scene(d, "wrist")
            rgb = renderer.render()
            frames_bgr.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cam_poses.append((d.cam_xpos[cam_id].copy(), d.cam_xmat[cam_id].reshape(3, 3).copy()))

        if return_to_start:
            return_arm_to_start(env)

        if mode == "single_view":
            return bridge.localize_single_view(frames_bgr[0], cam_poses[0][0], cam_poses[0][1])
        return bridge.localize_two_views(
            frames_bgr[0], cam_poses[0][0], cam_poses[0][1],
            frames_bgr[1], cam_poses[1][0], cam_poses[1][1],
        )
    finally:
        renderer.close()
