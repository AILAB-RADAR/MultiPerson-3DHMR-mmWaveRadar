"""Radar top view next to the camera frame, with the person zone borders."""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_code.coord_frame import load_rig_extrinsic
from preprocessing.rt_grid import decompress_sparse, load_grid_config

MARKS = {"NL": (-0.9, 2.7), "NC": (0.0, 2.7), "NR": (0.9, 2.7), "ML": (-1.5, 3.6), "MC": (0.0, 3.6),
         "MR": (1.5, 3.6), "FL": (-2.1, 4.5), "FC": (0.0, 4.5), "FR": (2.1, 4.5)}
SCALE = 4


def bev(path, shape, lo, hi):
    with np.load(path) as z:
        rt = decompress_sparse(z["rt_sparse"], shape)
    m = np.log10(np.maximum(rt.max(2), 1e-6))
    img = np.clip((m - lo) / (hi - lo), 0, 1)
    img = cv2.applyColorMap((img.T[::-1] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.resize(img, (shape[0] * SCALE, shape[1] * SCALE), interpolation=cv2.INTER_NEAREST)


def overlay(img, grid, gt=None):
    (x0, x1), (y0, y1) = grid.bounds["x"], grid.bounds["y"]
    h, w = img.shape[:2]
    px = lambda x, y: (int((x - x0) / (x1 - x0) * w), int((y1 - y) / (y1 - y0) * h))
    for xb in (-0.8, 0.8):
        cv2.line(img, px(xb, y0), px(xb, y1), (255, 255, 255), 1)
    for y in range(3, 8):
        cv2.putText(img, f"{y} m", (2, px(0, y)[1]), 0, 0.4, (200, 200, 200), 1)
    for name, p in MARKS.items():
        cv2.drawMarker(img, px(*p), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    for x, y in (gt if gt is not None else []):
        cv2.circle(img, px(x, y), 9, (255, 255, 0), 2)
        cv2.putText(img, f"GT {np.hypot(x, y):.2f} m", (px(x, y)[0] + 11, px(x, y)[1] + 4), 0, 0.45, (255, 255, 0), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--rgb-root", required=True)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--gt-root", default=None, help="rgb_gt_v2 root: draw each GT pelvis (trans_final) as a ring")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="radar frames for the still (instead of --times)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    grid = load_grid_config("configs/rt_grid.yaml")
    rig = load_rig_extrinsic("configs/rig_extrinsic.yaml")
    shape = tuple(grid.shape)
    for clip in args.clips:
        fmap = {int(k): v for k, v in json.load(open(f"{args.processed}/sync/{clip}_frame_map.json")).items()}
        frames = sorted(fmap)
        with np.load(f"{args.processed}/radar/{clip}/frame_{frames[len(frames) // 2]:06d}.npz") as z:
            v = np.log10(np.maximum(decompress_sparse(z["rt_sparse"], shape).max(2), 1e-6))
        lo, hi = np.percentile(v, 50), v.max()
        cap = cv2.VideoCapture(f"{args.rgb_root}/{clip}/color.mp4")

        def row(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fmap[n])
            ok, im = cap.read()
            gt = None
            if args.gt_root:
                gp = f"{args.gt_root}/{clip}/frame_{fmap[n]:06d}.npz"
                if os.path.exists(gp):
                    with np.load(gp) as z:
                        t = z["trans_final"][z["present"].astype(bool)].astype(np.float64)
                    gt = rig.cam_to_radar_points(t[np.isfinite(t).all(1)])[:, :2]
            b = overlay(bev(f"{args.processed}/radar/{clip}/frame_{n:06d}.npz", shape, lo, hi), grid, gt)
            im = cv2.resize(im, (int(im.shape[1] * b.shape[0] / im.shape[0]), b.shape[0]))
            r = np.hstack([im, b])
            cv2.putText(r, f"{clip} radar {n}", (10, 30), 0, 1, (0, 0, 255), 2)
            return r

        pick = args.frames or [frames[int(t * (len(frames) - 1))] for t in args.times]
        rows = [row(n) for n in pick]
        cv2.imwrite(f"{args.out}/{clip}.jpg", np.vstack(rows))
        if args.video:
            first = row(frames[0])
            wr = cv2.VideoWriter(f"{args.out}/{clip}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15 // args.stride,
                                 (first.shape[1], first.shape[0]))
            for n in frames[::args.stride]:
                wr.write(row(n))
            wr.release()
        print("saved", clip)


if __name__ == "__main__":
    main()
