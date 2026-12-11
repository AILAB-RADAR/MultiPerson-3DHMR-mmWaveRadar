"""Tests for dataset_code/coord_frame.py."""
import json
import os
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_code.coord_frame import (
    CAMERA_FRAME_TRANS_OFFSET, CAMERA_FRAME_TRANS_SCALE, RUN_CONFIG_NAME,
    grid_aligned_trans_range, load_rig_extrinsic, resolve_gt_frame, trans_range_for,
)
from preprocessing.rt_grid import load_grid_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RIG = load_rig_extrinsic(os.path.join(REPO, "configs", "rig_extrinsic.yaml"))
GRID = load_grid_config(os.path.join(REPO, "configs", "rt_grid.yaml"))


def test_axis_mapping():
    nominal = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    assert np.allclose(RIG.R, nominal, atol=0.02), RIG.R
    assert np.linalg.norm(RIG.t) < 0.10, RIG.t
    radar = RIG.cam_to_radar_points(np.array([0.5, 0.1, 4.0]))
    assert np.allclose(radar, [0.5, 4.0, -0.1], atol=0.1), radar
    assert np.allclose(RIG.cam_to_radar_points(np.array([0.0, -1.0, 0.0])) - RIG.t, [0, 0, 1], atol=0.02)
    assert np.allclose(RIG.cam_to_radar_points(np.array([0.0, 0.0, 1.0])) - RIG.t, [0, 1, 0], atol=0.02)


def test_round_trip_and_dtype():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(100, 3)).astype(np.float32)
    q = RIG.cam_to_radar_points(p)
    assert q.dtype == np.float32 and q.shape == p.shape
    assert np.allclose(RIG.radar_to_cam_points(q), p, atol=1e-6)


def test_orientation_consistent_with_vertices():
    rng = np.random.default_rng(1)
    for _ in range(20):
        rotvec = Rotation.random(random_state=rng).as_rotvec()
        pelvis = rng.normal(size=3) + [0, 0, 5]
        local = rng.normal(size=(50, 3)) * 0.5
        verts_cam = local @ Rotation.from_rotvec(rotvec).as_matrix().T + pelvis
        rotvec_r = RIG.cam_to_radar_rotvec(rotvec)
        pelvis_r = RIG.cam_to_radar_points(pelvis)
        verts_from_params = local @ Rotation.from_rotvec(rotvec_r).as_matrix().T + pelvis_r
        assert np.allclose(verts_from_params, RIG.cam_to_radar_points(verts_cam), atol=1e-9)


def test_grid_aligned_range_matches_voxel_index():
    offset, scale = grid_aligned_trans_range(GRID)
    offset, scale = np.array(offset), np.array(scale)
    lo = np.array([GRID.bounds[a][0] for a in "xyz"])
    hi = np.array([GRID.bounds[a][1] for a in "xyz"])
    n = np.array(GRID.shape)
    d = (hi - lo) / (n - 1)
    rng = np.random.default_rng(2)
    p = lo + rng.random((5000, 3)) * (hi - lo)
    norm = (p - offset) / scale
    assert np.all((norm >= 0) & (norm <= 1))
    crop_center = np.round(norm * n)
    voxel = np.round((p - lo) / d)
    assert np.array_equal(crop_center, voxel)


def test_trans_range_modes():
    assert trans_range_for("camera", GRID) == (CAMERA_FRAME_TRANS_OFFSET, CAMERA_FRAME_TRANS_SCALE)
    assert trans_range_for("radar", GRID) == grid_aligned_trans_range(GRID)


def test_resolve_gt_frame():
    with tempfile.TemporaryDirectory() as d:
        fold = os.path.join(d, "foldall")
        os.makedirs(fold)
        ckpt = os.path.join(fold, "best_model.pth")
        assert resolve_gt_frame(None, ckpt) == "camera"
        with open(os.path.join(d, RUN_CONFIG_NAME), "w") as f:
            json.dump({"gt_frame": "radar"}, f)
        assert resolve_gt_frame(None, ckpt) == "radar"
        assert resolve_gt_frame("camera", ckpt) == "camera"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
