#!/usr/bin/env python3
"""
Monocular 3D Switch Localization & Distance Estimation Module.

Estimates metric depth (Z), 3D camera-frame coordinates (X, Y, Z), and Euclidean
distance (D) from 2D YOLO bounding boxes using physical switch dimensions stored
in a YAML configuration file.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger("spatial")

VALID_ESTIMATION_MODES = {"min_axis", "mean", "width", "height"}


@dataclass(frozen=True)
class SwitchDimension:
    """Physical dimensions and metadata for a single switch class."""

    class_name: str
    width_m: float
    height_m: float
    switch_type: str = "unknown"
    state: str = "unknown"


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters for a specific frame resolution."""

    fx: float
    fy: float
    cx: float
    cy: float


class SwitchLocalizer:
    """Estimates 3D camera-frame coordinates and distance from 2D bounding boxes."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Switch specs config not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as fh:
            raw_cfg: dict[str, Any] = yaml.safe_load(fh) or {}

        cam_cfg = raw_cfg.get("camera", {}) or {}
        self.hfov_deg: float = float(cam_cfg.get("hfov_deg", 60.0))
        if not (1.0 < self.hfov_deg < 179.0):
            raise ValueError(f"camera.hfov_deg must be in (1, 179), got {self.hfov_deg}")

        self._fx: float | None = float(cam_cfg["fx"]) if cam_cfg.get("fx") is not None else None
        self._fy: float | None = float(cam_cfg["fy"]) if cam_cfg.get("fy") is not None else None
        self._cx: float | None = float(cam_cfg["cx"]) if cam_cfg.get("cx") is not None else None
        self._cy: float | None = float(cam_cfg["cy"]) if cam_cfg.get("cy") is not None else None

        ref_res = cam_cfg.get("reference_resolution")
        if isinstance(ref_res, (list, tuple)) and len(ref_res) == 2:
            self._ref_w: float | None = float(ref_res[0])
            self._ref_h: float | None = float(ref_res[1])
        else:
            self._ref_w = None
            self._ref_h = None

        est_cfg = raw_cfg.get("estimation", {}) or {}
        self.mode: str = str(est_cfg.get("mode", "min_axis")).strip().lower()
        if self.mode not in VALID_ESTIMATION_MODES:
            raise ValueError(
                f"Invalid estimation.mode '{self.mode}'. Choose from {sorted(VALID_ESTIMATION_MODES)}."
            )

        switches_cfg = raw_cfg.get("switches", {}) or {}
        self.switches: dict[str, SwitchDimension] = {}
        for cls_name, spec in switches_cfg.items():
            if not isinstance(spec, dict):
                continue
            w_m = float(spec["width_m"])
            h_m = float(spec["height_m"])
            if w_m <= 0 or h_m <= 0:
                raise ValueError(f"Switch '{cls_name}' dimensions must be positive (got {w_m}x{h_m} m).")
            self.switches[str(cls_name)] = SwitchDimension(
                class_name=str(cls_name),
                width_m=w_m,
                height_m=h_m,
                switch_type=str(spec.get("switch_type", "unknown")),
                state=str(spec.get("state", "unknown")),
            )

        logger.info(
            f"Loaded SwitchLocalizer from {self.config_path} "
            f"(mode={self.mode}, classes={list(self.switches.keys())})"
        )

    def get_intrinsics(self, frame_width: int, frame_height: int) -> CameraIntrinsics:
        """Resolve camera intrinsics scaled to the current frame resolution."""
        if self._fx is not None and self._fy is not None:
            scale_x = (frame_width / self._ref_w) if self._ref_w else 1.0
            scale_y = (frame_height / self._ref_h) if self._ref_h else 1.0
            fx = self._fx * scale_x
            fy = self._fy * scale_y
            cx = (self._cx * scale_x) if self._cx is not None else (frame_width / 2.0)
            cy = (self._cy * scale_y) if self._cy is not None else (frame_height / 2.0)
            return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy)

        half_fov_rad = math.radians(self.hfov_deg) / 2.0
        fx = frame_width / (2.0 * math.tan(half_fov_rad))
        fy = fx
        return CameraIntrinsics(
            fx=fx,
            fy=fy,
            cx=frame_width / 2.0,
            cy=frame_height / 2.0,
        )

    def estimate(
        self,
        class_name: str,
        bbox_xyxy: list[float] | tuple[float, float, float, float],
        frame_width: int,
        frame_height: int,
    ) -> dict[str, Any] | None:
        """Estimate 3D position and distance for a single detected switch.

        Camera coordinate convention (standard OpenCV optical frame):
            +X: right in image
            +Y: down in image
            +Z: forward along camera optical axis

        Returns:
            Dict with depth_z_m, distance_m, and position_camera_m [X, Y, Z],
            or None if class_name has no configured physical dimensions or box is degenerate.
        """
        spec = self.switches.get(class_name)
        if spec is None:
            return None

        x1, y1, x2, y2 = bbox_xyxy
        w_px = x2 - x1
        h_px = y2 - y1
        if w_px <= 1e-3 or h_px <= 1e-3:
            return None

        intr = self.get_intrinsics(frame_width, frame_height)

        z_w = (intr.fx * spec.width_m) / w_px
        z_h = (intr.fy * spec.height_m) / h_px

        if self.mode == "min_axis":
            # Viewing at a yaw/pitch angle foreshortens one pixel axis and inflates its Z;
            # taking min(z_w, z_h) selects the un-foreshortened axis.
            z_m = min(z_w, z_h)
        elif self.mode == "mean":
            z_m = 0.5 * (z_w + z_h)
        elif self.mode == "width":
            z_m = z_w
        else:  # "height"
            z_m = z_h

        cx_box = 0.5 * (x1 + x2)
        cy_box = 0.5 * (y1 + y2)

        x_m = ((cx_box - intr.cx) * z_m) / intr.fx
        y_m = ((cy_box - intr.cy) * z_m) / intr.fy
        dist_m = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)

        return {
            "depth_z_m": round(z_m, 4),
            "distance_m": round(dist_m, 4),
            "position_camera_m": [round(x_m, 4), round(y_m, 4), round(z_m, 4)],
        }

