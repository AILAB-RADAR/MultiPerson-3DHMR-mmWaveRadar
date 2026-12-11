"""Camera-to-radar conversion of pseudo-GT positions and the position range used by the model crop."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

GT_FRAMES = ("radar", "camera")

CAMERA_FRAME_TRANS_OFFSET = (-3.0, -1.0, 2.0)
CAMERA_FRAME_TRANS_SCALE = (7.0, 3.0, 12.0)

RUN_CONFIG_NAME = "run_config.json"


@dataclass
class RigExtrinsic:
    """p_radar = R @ p_camera + t (meters)."""

    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)
        if not np.allclose(self.R @ self.R.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(self.R), 1.0, atol=1e-6):
            raise ValueError(f"R must be a proper rotation matrix (orthonormal, det=+1), got\n{self.R}")

    def cam_to_radar_points(self, p: np.ndarray) -> np.ndarray:
        """p: (..., 3) camera-frame points -> radar-frame points, same shape and dtype."""
        p = np.asarray(p)
        return (p.astype(np.float64) @ self.R.T + self.t).astype(p.dtype)

    def radar_to_cam_points(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p)
        return ((p.astype(np.float64) - self.t) @ self.R).astype(p.dtype)

    def cam_to_radar_rotvec(self, rotvec: np.ndarray) -> np.ndarray:
        """Global (root) orientation, axis-angle (3,): R_radar = R @ R_camera."""
        rotvec = np.asarray(rotvec)
        m = self.R @ Rotation.from_rotvec(rotvec.astype(np.float64)).as_matrix()
        return Rotation.from_matrix(m).as_rotvec().astype(rotvec.dtype)


def load_rig_extrinsic(yaml_path: str) -> RigExtrinsic:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return RigExtrinsic(R=cfg["R"], t=cfg["t"])


def grid_aligned_trans_range(grid_cfg) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    lo = np.array([grid_cfg.bounds[a][0] for a in "xyz"], dtype=np.float64)
    hi = np.array([grid_cfg.bounds[a][1] for a in "xyz"], dtype=np.float64)
    n = np.array(grid_cfg.shape, dtype=np.float64)
    d = (hi - lo) / (n - 1)
    return tuple(lo.tolist()), tuple((n * d).tolist())


def trans_range_for(gt_frame: str, grid_cfg):
    if gt_frame == "radar":
        return grid_aligned_trans_range(grid_cfg)
    if gt_frame == "camera":
        return CAMERA_FRAME_TRANS_OFFSET, CAMERA_FRAME_TRANS_SCALE
    raise ValueError(f"gt_frame must be one of {GT_FRAMES}, got {gt_frame!r}")


def resolve_gt_frame(requested: Optional[str], checkpoint_path: Optional[str]) -> str:
    if requested:
        return requested
    if checkpoint_path:
        d = os.path.dirname(os.path.abspath(checkpoint_path))
        for cand in (os.path.join(d, RUN_CONFIG_NAME), os.path.join(os.path.dirname(d), RUN_CONFIG_NAME)):
            if os.path.exists(cand):
                with open(cand) as f:
                    frame = json.load(f).get("gt_frame")
                if frame in GT_FRAMES:
                    return frame
    return "camera"
