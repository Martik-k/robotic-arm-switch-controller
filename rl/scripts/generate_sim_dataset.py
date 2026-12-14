"""Generate an automatically annotated YOLO switch-detection dataset from the MuJoCo wrist camera.

Renders RGB frames and pixel-exact geom segmentation masks from `camera="wrist"` across randomized
panel poses, switch states (rotary, toggle, breaker), lighting, and realistic arm/wrist IK poses.
Filters out switches occluded by the gripper fingers or clipped by the camera border.

Usage (from repository root or `rl/`):
  MUJOCO_GL=egl python rl/scripts/generate_sim_dataset.py --train-frames 1200 --val-frames 250
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

RL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from src.panel_env import IK_DAMPING, IK_ORIENT_GAIN, IK_ORIENT_WEIGHT, START_QPOS, SWITCHES, _quat_mul
from src.scene import ARM_JOINTS, build_model

CLASS_NAMES = {
    0: "main_off",
    1: "main_on",
    2: "toggle_off",
    3: "toggle_on",
    4: "breaker_off",
    5: "breaker_on",
}

# BGR colors for debug preview overlays
PREVIEW_COLORS = {
    0: (50, 60, 235),    # main_off: red
    1: (60, 210, 60),    # main_on: green
    2: (40, 140, 245),   # toggle_off: orange
    3: (210, 210, 50),   # toggle_on: cyan/teal
    4: (180, 60, 220),   # breaker_off: magenta
    5: (80, 235, 160),   # breaker_on: mint green
}


def switch_class_id(kind: str, q: float, lo: float, hi: float) -> int:
    """Map switch kind and joint position to zero-indexed YOLO class ID in switches_sim.yaml."""
    mid = 0.5 * (lo + hi)
    if kind == "rotary":
        return 1 if q > mid else 0
    if kind == "toggle":
        return 3 if q > mid else 2
    if kind == "breaker":
        # Physical check: lo (+36 deg) is lever UP (ON), hi (+96 deg) is lever DOWN (OFF)
        return 4 if q > mid else 5
    raise ValueError(f"Unknown switch kind: {kind}")


def mesh_aabb_corners(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    """Return the 8 corners of a mesh geom's local axis-aligned bounding box, shape (8, 3)."""
    mesh_id = model.geom_dataid[geom_id]
    vadr = model.mesh_vertadr[mesh_id]
    vnum = model.mesh_vertnum[mesh_id]
    verts = model.mesh_vert[vadr : vadr + vnum]
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    return np.array(
        [[x, y, z] for x in (vmin[0], vmax[0]) for y in (vmin[1], vmax[1]) for z in (vmin[2], vmax[2])],
        dtype=np.float64,
    )


def move_arm_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_qadr: np.ndarray,
    arm_vadr: np.ndarray,
    arm_range: np.ndarray,
    tcp_site: int,
    target_world: np.ndarray,
    desired_forward: np.ndarray,
    roll_delta: float = 0.0,
    max_step_rad: float = 0.04,
    steps: int = 55,
) -> None:
    """Step-limited damped least-squares IK matching PanelSwitchEnv._cartesian_to_joint (no wrist flip)."""
    q = START_QPOS.copy()
    data.qpos[arm_qadr] = q
    mujoco.mj_kinematics(model, data)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    fwd = desired_forward / (np.linalg.norm(desired_forward) + 1e-9)

    for _ in range(steps):
        mujoco.mj_jacSite(model, data, jacp, jacr, tcp_site)
        tcp = data.site_xpos[tcp_site]
        z_axis = data.site_xmat[tcp_site].reshape(3, 3)[:, 2]
        pos_err = np.clip(target_world - tcp, -0.012, 0.012)
        roll_term = (roll_delta / steps) * z_axis
        omega = IK_ORIENT_GAIN * np.cross(z_axis, fwd) + roll_term
        jac = np.vstack([jacp[:, arm_vadr], IK_ORIENT_WEIGHT * jacr[:, arm_vadr]])
        err = np.concatenate([pos_err, IK_ORIENT_WEIGHT * omega])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + IK_DAMPING**2 * np.eye(6), err)
        # Scale (do not jump across wrist singularities), matching PanelSwitchEnv._cartesian_to_joint
        dq = dq * min(1.0, max_step_rad / (np.abs(dq).max() + 1e-9))
        q = np.clip(q + dq, arm_range[:, 0], arm_range[:, 1])
        data.qpos[arm_qadr] = q
        mujoco.mj_kinematics(model, data)


def generate_split(
    split: str,
    num_frames: int,
    seed: int,
    out_root: Path,
    width: int = 640,
    height: int = 480,
    num_previews: int = 8,
) -> dict:
    """Render and auto-annotate `num_frames` wrist-camera frames for `split` ('train' or 'val')."""
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    prev_dir = out_root / "previews"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if num_previews > 0:
        prev_dir.mkdir(parents=True, exist_ok=True)

    model = build_model()
    data = mujoco.MjData(model)

    # Put arm visual geoms into geom_group 2 so we can toggle arm visibility in segmentation
    arm_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_mount_link")
    for g in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[g]] == arm_root and model.geom_group[g] in (0, 1):
            model.geom_group[g] = 2

    opt_with_arm = mujoco.MjvOption()
    opt_no_arm = mujoco.MjvOption()
    opt_no_arm.geomgroup[2] = 0

    jid = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    arm_qadr = np.array([model.jnt_qposadr[jid(n)] for n in ARM_JOINTS])
    arm_vadr = np.array([model.jnt_dofadr[jid(n)] for n in ARM_JOINTS])
    arm_range = np.array([model.jnt_range[jid(n)] for n in ARM_JOINTS])
    tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    panel_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panel_base_link")
    panel_pos0 = model.body_pos[panel_body].copy()
    panel_quat0 = model.body_quat[panel_body].copy()
    light_pos0 = model.light_pos.copy()
    light_diffuse0 = model.light_diffuse.copy()

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    fovy_rad = np.radians(float(model.cam_fovy[cam_id]))
    fy = (height / 2.0) / np.tan(0.5 * fovy_rad)
    fx = fy
    cx_cam, cy_cam = width / 2.0, height / 2.0

    # Precompute switch metadata and local mesh AABB corners
    switch_meta = []
    by_kind: dict[str, list[dict]] = {"rotary": [], "toggle": [], "breaker": []}
    for spec in SWITCHES:
        j = jid(spec.name)
        bid = model.jnt_bodyid[j]
        vis_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_group[g] == 1]
        vis_g = vis_geoms[0]
        handle_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, spec.name.replace("_joint", "_handle"))
        entry = {
            "name": spec.name,
            "kind": spec.kind,
            "qadr": int(model.jnt_qposadr[j]),
            "range": model.jnt_range[j].copy(),
            "vis_geom": int(vis_g),
            "corners_local": mesh_aabb_corners(model, vis_g),
            "handle_site": int(handle_site),
        }
        switch_meta.append(entry)
        by_kind[spec.kind].append(entry)

    rgb_renderer = mujoco.Renderer(model, height, width)
    seg_renderer = mujoco.Renderer(model, height, width)
    seg_renderer.enable_segmentation_rendering()

    rng = np.random.default_rng(seed)
    class_counts: Counter[int] = Counter()
    empty_frames = 0
    preview_saved = 0
    preview_stride = max(1, num_frames // max(num_previews, 1))
    t0 = time.perf_counter()

    try:
        for idx in range(num_frames):
            mujoco.mj_resetData(model, data)

            # 1. Domain randomization: panel pose & lighting
            p_noise = rng.uniform(-1.0, 1.0, 3) * np.array([0.05, 0.05, 0.04])
            p_yaw = float(rng.uniform(-0.22, 0.22))
            model.body_pos[panel_body] = panel_pos0 + p_noise
            model.body_quat[panel_body] = _quat_mul(
                np.array([np.cos(p_yaw / 2.0), 0.0, 0.0, np.sin(p_yaw / 2.0)]),
                panel_quat0,
            )

            for l_idx in range(model.nlight):
                model.light_pos[l_idx] = light_pos0[l_idx] + rng.uniform(-0.35, 0.35, 3)
                scale = float(rng.uniform(0.65, 1.30))
                model.light_diffuse[l_idx] = np.clip(light_diffuse0[l_idx] * scale, 0.15, 1.0)

            # 2. Randomize all 24 switch states (binary stop + tiny resting jitter)
            for sw in switch_meta:
                lo, hi = sw["range"]
                travel = hi - lo
                at_hi = bool(rng.integers(2))
                jitter = float(rng.uniform(0.0, 0.03)) * travel
                data.qpos[sw["qadr"]] = (hi - jitter) if at_hi else (lo + jitter)

            mujoco.mj_forward(model, data)
            p_rot = data.xmat[panel_body].reshape(3, 3).copy()
            p_orig = data.xpos[panel_body].copy()
            panel_normal = -p_rot[:, 1]

            # 3. Sample diverse wrist-camera / arm poses via step-limited damped least-squares IK
            u_mode = float(rng.random())
            if u_mode < 0.50:
                # Survey / observation poses: clear view of full or partial panel (including bottom rotaries)
                local_tcp = np.array([
                    rng.uniform(-0.14, 0.14),
                    rng.uniform(-0.30, -0.15),
                    rng.uniform(0.00, 0.28),
                ])
                target_world = p_orig + p_rot @ local_tcp
                look_tilt = p_rot @ np.array([rng.uniform(-0.08, 0.08), 0.0, rng.uniform(-0.06, 0.10)])
            elif u_mode < 0.92:
                # Kind-balanced approach poses (equal focus on rotary, toggle, breaker)
                chosen_kind = ("rotary", "toggle", "breaker")[int(rng.integers(3))]
                sw_target = by_kind[chosen_kind][int(rng.integers(len(by_kind[chosen_kind])))]
                h_local = p_rot.T @ (data.site_xpos[sw_target["handle_site"]] - p_orig)
                # Offset slightly below in z so the wrist camera looks over the closed jaw onto the target
                offset_local = np.array([
                    rng.uniform(-0.05, 0.05),
                    -rng.uniform(0.06, 0.20),
                    -rng.uniform(0.00, 0.09),
                ])
                local_tcp = np.clip(
                    h_local + offset_local,
                    np.array([-0.18, -0.30, -0.02]),
                    np.array([0.18, -0.04, 0.36]),
                )
                target_world = p_orig + p_rot @ local_tcp
                look_tilt = p_rot @ np.array([rng.uniform(-0.06, 0.06), 0.0, rng.uniform(-0.04, 0.08)])
            else:
                # Close-in / partial-occlusion / hard-negative poses (~8% of dataset)
                chosen_kind = ("rotary", "toggle", "breaker")[int(rng.integers(3))]
                sw_target = by_kind[chosen_kind][int(rng.integers(len(by_kind[chosen_kind])))]
                h_local = p_rot.T @ (data.site_xpos[sw_target["handle_site"]] - p_orig)
                offset_local = np.array([
                    rng.uniform(-0.05, 0.05),
                    -rng.uniform(0.01, 0.06),
                    rng.uniform(-0.04, 0.04),
                ])
                local_tcp = np.clip(
                    h_local + offset_local,
                    np.array([-0.19, -0.28, -0.02]),
                    np.array([0.19, -0.01, 0.40]),
                )
                target_world = p_orig + p_rot @ local_tcp
                look_tilt = p_rot @ np.array([rng.uniform(-0.12, 0.12), 0.0, rng.uniform(-0.10, 0.10)])

            desired_fwd = -panel_normal + look_tilt
            roll_delta = float(rng.uniform(-0.18, 0.18))

            move_arm_ik(
                model=model,
                data=data,
                arm_qadr=arm_qadr,
                arm_vadr=arm_vadr,
                arm_range=arm_range,
                tcp_site=tcp_site,
                target_world=target_world,
                desired_forward=desired_fwd,
                roll_delta=roll_delta,
            )
            mujoco.mj_forward(model, data)

            # Guard against any rare kinematic wrist inversion: keep camera +Y upright like PanelSwitchEnv
            if data.cam_xmat[cam_id].reshape(3, 3)[2, 1] < 0.72:
                data.qpos[arm_qadr] = START_QPOS + rng.uniform(-0.08, 0.08, 6)
                data.qpos[arm_qadr] = np.clip(data.qpos[arm_qadr], arm_range[:, 0], arm_range[:, 1])
                mujoco.mj_forward(model, data)

            # 4. Render RGB, occluded segmentation, and arm-free segmentation
            rgb_renderer.update_scene(data, camera="wrist", scene_option=opt_with_arm)
            rgb = rgb_renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            seg_renderer.update_scene(data, camera="wrist", scene_option=opt_with_arm)
            seg_occ = seg_renderer.render()
            geom_occ = seg_occ[:, :, 0]
            is_geom_occ = seg_occ[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)

            seg_renderer.update_scene(data, camera="wrist", scene_option=opt_no_arm)
            seg_no_arm = seg_renderer.render()
            geom_no_arm = seg_no_arm[:, :, 0]
            is_geom_no_arm = seg_no_arm[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)

            cam_pos = data.cam_xpos[cam_id]
            cam_rot = data.cam_xmat[cam_id].reshape(3, 3)

            # 5. Extract clean YOLO labels per visible switch
            yolo_lines: list[str] = []
            preview_boxes: list[tuple[int, int, int, int, int]] = []

            for sw in switch_meta:
                g_id = sw["vis_geom"]
                mask_occ = is_geom_occ & (geom_occ == g_id)
                n_occ = int(mask_occ.sum())
                min_px = 35 if sw["kind"] == "breaker" else 80
                if n_occ < min_px:
                    continue

                n_no_arm = int((is_geom_no_arm & (geom_no_arm == g_id)).sum())
                arm_vis_frac = n_occ / max(n_no_arm, 1)
                if arm_vis_frac < 0.50:
                    # More than 50% hidden behind gripper/arm -> skip to avoid hallucination labels
                    continue

                # Check frustum border clipping via 3D mesh AABB projection
                g_pos = data.geom_xpos[g_id]
                g_rot = data.geom_xmat[g_id].reshape(3, 3)
                corners_world = sw["corners_local"] @ g_rot.T + g_pos
                p_cam = (corners_world - cam_pos) @ cam_rot
                z_fwd = -p_cam[:, 2]
                if np.all(z_fwd <= 0.03):
                    continue
                z_safe = np.maximum(z_fwd, 0.03)
                u = cx_cam + fx * (p_cam[:, 0] / z_safe)
                v = cy_cam - fy * (p_cam[:, 1] / z_safe)

                u1_raw, v1_raw, u2_raw, v2_raw = u.min(), v.min(), u.max(), v.max()
                raw_area = max((u2_raw - u1_raw) * (v2_raw - v1_raw), 1e-6)
                u1_clp, u2_clp = np.clip(u1_raw, 0.0, width), np.clip(u2_raw, 0.0, width)
                v1_clp, v2_clp = np.clip(v1_raw, 0.0, height), np.clip(v2_raw, 0.0, height)
                clp_area = max(0.0, u2_clp - u1_clp) * max(0.0, v2_clp - v1_clp)
                if (clp_area / raw_area) < 0.55:
                    # Cut off too heavily by image border
                    continue

                ys, xs = np.where(mask_occ)
                x1, y1 = float(xs.min()), float(ys.min())
                x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
                bw, bh = x2 - x1, y2 - y1
                if bw < 5.0 or bh < 5.0:
                    continue

                q_val = float(data.qpos[sw["qadr"]])
                lo, hi = float(sw["range"][0]), float(sw["range"][1])
                cls_id = switch_class_id(sw["kind"], q_val, lo, hi)

                cx_n = np.clip(0.5 * (x1 + x2) / width, 0.0, 1.0)
                cy_n = np.clip(0.5 * (y1 + y2) / height, 0.0, 1.0)
                w_n = np.clip(bw / width, 0.0, 1.0)
                h_n = np.clip(bh / height, 0.0, 1.0)

                yolo_lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}")
                class_counts[cls_id] += 1
                preview_boxes.append((cls_id, int(x1), int(y1), int(x2), int(y2)))

            if not yolo_lines:
                empty_frames += 1

            stem = f"sim_{split}_{idx:06d}"
            cv2.imwrite(str(img_dir / f"{stem}.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

            if preview_saved < num_previews and (idx % preview_stride == 0) and preview_boxes:
                vis = bgr.copy()
                for cls_id, x1i, y1i, x2i, y2i in preview_boxes:
                    color = PREVIEW_COLORS[cls_id]
                    cv2.rectangle(vis, (x1i, y1i), (x2i, y2i), color, 1, cv2.LINE_AA)
                    cv2.putText(
                        vis,
                        CLASS_NAMES[cls_id],
                        (x1i, max(12, y1i - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imwrite(str(prev_dir / f"{stem}_preview.png"), vis)
                preview_saved += 1

            if (idx + 1) % 250 == 0 or (idx + 1) == num_frames:
                elapsed = time.perf_counter() - t0
                print(
                    f"[{split}] {idx + 1}/{num_frames} frames ({(idx + 1) / elapsed:.1f} fps) | "
                    f"instances={sum(class_counts.values())}, empty={empty_frames}"
                )
    finally:
        rgb_renderer.close()
        seg_renderer.close()

    return {
        "split": split,
        "frames": num_frames,
        "empty_frames": empty_frames,
        "total_instances": sum(class_counts.values()),
        "per_class": {CLASS_NAMES[k]: int(class_counts[k]) for k in sorted(CLASS_NAMES)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data_sim")
    parser.add_argument("--train-frames", type=int, default=1200)
    parser.add_argument("--val-frames", type=int, default=250)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--previews", type=int, default=10)
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir)
    print(f"Generating MuJoCo wrist-camera dataset into: {out_dir}")

    train_stats = generate_split(
        "train", args.train_frames, seed=args.seed, out_root=out_dir,
        width=args.width, height=args.height, num_previews=args.previews,
    )
    val_stats = generate_split(
        "val", args.val_frames, seed=args.seed + 10_000, out_root=out_dir,
        width=args.width, height=args.height, num_previews=max(4, args.previews // 2),
    )

    summary = {"train": train_stats, "val": val_stats}
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nDataset summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
