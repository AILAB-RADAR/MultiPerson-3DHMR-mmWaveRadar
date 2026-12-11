"""Videos of model predictions next to the camera frame and the pseudo-GT."""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_code.coord_frame import load_rig_extrinsic
from dataset_code.multi_dataset import MultiPersonRadarDataset
from dataset_code.manifest import rgb_frame_for
from models.rtmesh_multi import MultiPersonRTMesh
from preprocessing.rt_grid import decompress_sparse, load_grid_config
from dataset_code.manifest import load_manifest
from train_multi import centre_to_metres

MARKS = [(-0.8, 2.7), (0.0, 2.7), (0.8, 2.7), (-1.4, 3.6), (0.0, 3.6), (1.4, 3.6), (-2.0, 4.5), (0.0, 4.5), (2.0, 4.5)]
GREEN, RED, WHITE = (60, 220, 60), (40, 40, 255), (255, 255, 255)


class Bev:
    """Top view canvas: x -3..3 m, y 2..6 m."""
    def __init__(self, w=480, h=540):
        self.w, self.h = w, h

    def px(self, x, y):
        return int((x + 3) / 6 * (self.w - 1)), int((6 - y) / 4 * (self.h - 1))

    def draw(self, rt_last, grid, heat):
        g = grid.bounds
        top = np.log1p(rt_last.max(2)).T[::-1]
        top = (np.clip(top / max(top.max(), 1e-6), 0, 1) * 255).astype(np.uint8)
        img = cv2.applyColorMap(top, cv2.COLORMAP_VIRIDIS)
        img = cv2.resize(img, (int(self.w * (g["x"][1] - g["x"][0]) / 6), int(self.h * (g["y"][1] - g["y"][0]) / 4)))
        canvas = np.zeros((self.h, self.w, 3), np.uint8)
        x0, y0 = self.px(g["x"][0], g["y"][1])
        H, W = img.shape[:2]
        ys, xs = max(y0, 0), max(x0, 0)
        canvas[ys:min(y0 + H, self.h), xs:min(x0 + W, self.w)] = img[ys - y0:ys - y0 + min(y0 + H, self.h) - ys,
                                                                      xs - x0:xs - x0 + min(x0 + W, self.w) - xs]
        hm = cv2.resize((heat.T[::-1] * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        red = np.zeros_like(canvas)
        red[ys:min(y0 + H, self.h), xs:min(x0 + W, self.w), 2] = hm[ys - y0:ys - y0 + min(y0 + H, self.h) - ys,
                                                                     xs - x0:xs - x0 + min(x0 + W, self.w) - xs]
        canvas = cv2.addWeighted(canvas, 1.0, red, 0.8, 0)
        for m in MARKS:
            cv2.drawMarker(canvas, self.px(*m), (200, 200, 200), cv2.MARKER_CROSS, 8, 1)
        return canvas


def put(img, lines, y0=30, scale=0.7):
    for k, t in enumerate(lines):
        cv2.putText(img, t, (10, y0 + 28 * k), 0, scale, (0, 0, 0), 4)
        cv2.putText(img, t, (10, y0 + 28 * k), 0, scale, WHITE, 2)


def draw_points(img, uv, color, step=3):
    uv = uv[::step].astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0] - 1)
    for du in (0, 1):
        for dv in (0, 1):
            img[uv[ok, 1] + dv, uv[ok, 0] + du] = color


def load_rt(rt_dir, n, T, shape, norm):
    fr = []
    for k in range(n - T + 1, n + 1):
        with np.load(os.path.join(rt_dir, f"frame_{max(k, 0):06d}.npz")) as z:
            fr.append(decompress_sparse(z["rt_sparse"], shape))
    rt = np.stack(fr)
    return np.maximum(np.log1p(rt) - norm[0], 0.0) / norm[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--manifest", default="data/processed/1012/manifest_v2.json")
    ap.add_argument("--position", default="final")
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--radar-only", nargs="*", default=[])
    ap.add_argument("--processed", default="data/processed/1012")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    cfg = argparse.Namespace(**json.load(open(os.path.join(a.exp, "run_config.json"))))
    grid, rig = load_grid_config(cfg.grid_config), load_rig_extrinsic(cfg.rig)
    model = MultiPersonRTMesh.from_config(cfg, grid).cuda().eval()
    model.load_state_dict(torch.load(os.path.join(a.exp, "best_model.pth"), map_location="cuda"))
    out_dir = os.path.join(a.exp, "test_videos")
    os.makedirs(out_dir, exist_ok=True)
    man = {e.clip_name: e for e in load_manifest(a.manifest)}
    bev = Bev()
    tag = os.path.basename(os.path.normpath(a.exp))

    def run(rt_batch):
        with torch.no_grad():
            o = model(torch.from_numpy(rt_batch).float().cuda(), k=cfg.max_people, thresh=cfg.det_thresh)
            pel = centre_to_metres(ds_ref, o["centre_idx"]) + o["pelvis_delta"]
            v, _ = model.mesh(o["betas"], o["pose_body"], o["root_orient"], pel)
        return o, pel.cpu().numpy(), v.cpu().numpy()

    for clip in a.clips + a.radar_only:
        radar_only = clip in a.radar_only
        if radar_only:
            rt_dir = os.path.join(a.processed, "radar", clip)
            frames = list(range(len([f for f in os.listdir(rt_dir) if f.startswith("frame_")])))
            ds_ref = MultiPersonRadarDataset([next(iter(man.values()))], grid, rig, position=a.position)
        else:
            ds_ref = MultiPersonRadarDataset([man[clip]], grid, rig, position=a.position)
            frames = [n for _, n in ds_ref.index]
            K = np.loadtxt(os.path.join(os.path.dirname(man[clip].rgb_video_path), "camera_matrix.csv"), delimiter=",")
            cap = cv2.VideoCapture(man[clip].rgb_video_path)
            cam_pos = 0
        tmp = os.path.join(out_dir, f"{clip}.raw.mp4")
        writer = None
        errs = []
        for b0 in range(0, len(frames), a.batch):
            chunk = frames[b0:b0 + a.batch]
            if radar_only:
                norm = (cfg.input_log_floor, cfg.input_log_span) if hasattr(cfg, "input_log_floor") else (20.0, 10.0)
                rts = np.stack([load_rt(rt_dir, n, 4, grid.shape, norm) for n in chunk])
                gts = [None] * len(chunk)
            else:
                its = [ds_ref[b0 + k] for k in range(len(chunk))]
                rts = np.stack([it["rt"].numpy() for it in its])
                gts = its
            o, pel, verts = run(rts)
            heat = torch.sigmoid(o["heat"])[:, 0].cpu().numpy()
            bidx = o["batch_idx"].cpu().numpy()
            for k, n in enumerate(chunk):
                sel = np.flatnonzero(bidx == k)
                left = bev.draw(rts[k, -1], grid, heat[k])
                for q in sel:
                    cv2.circle(left, bev.px(*pel[q, :2]), 8, RED, 2)
                lines = [f"{tag}", f"{clip}  radar {n} ({n / 15:.1f} s)  people found {len(sel)}"]
                if radar_only:
                    right = np.zeros((540, 960, 3), np.uint8)
                    for q in sel:
                        v = verts[q]
                        f = ((v[:, 0] + 3) / 6 * 470).astype(int), ((1.0 - v[:, 2]) / 2.2 * 520).astype(int)
                        draw_points(right, np.stack(f, 1), RED, 4)
                        t = ((v[:, 0] + 3) / 6 * 470 + 480).astype(int), ((6 - v[:, 1]) / 4 * 520).astype(int)
                        draw_points(right, np.stack(t, 1), RED, 4)
                    cv2.line(right, (480, 0), (480, 540), WHITE, 1)
                    cv2.putText(right, "front view (x-z)", (10, 520), 0, 0.6, WHITE, 2)
                    cv2.putText(right, "top view (x-y)", (490, 520), 0, 0.6, WHITE, 2)
                    lines.append("radar only: no camera, no GT")
                else:
                    it = gts[k]
                    cam_i = rgb_frame_for(man[clip], n)
                    while cam_pos <= cam_i:
                        ok, img = cap.read()
                        cam_pos += 1
                    right = img.copy()
                    gp = it["present"].nonzero(as_tuple=True)[0]
                    gv, _ = model.mesh(it["betas"][gp].cuda(), it["pose_body"][gp].cuda(), it["root_orient"][gp].cuda(),
                                       it["pelvis"][gp].cuda())
                    gv = gv.detach().cpu().numpy()
                    gxy = it["pelvis"][gp, :2].numpy()
                    for g_, v in zip(gp.tolist(), gv):
                        c = rig.radar_to_cam_points(v)
                        draw_points(right, np.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], 1), GREEN)
                        cv2.drawMarker(left, bev.px(*it["pelvis"][g_, :2].numpy()), GREEN, cv2.MARKER_TILTED_CROSS, 14, 2)
                    for q in sel:
                        c = rig.radar_to_cam_points(verts[q])
                        draw_points(right, np.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], 1), RED)
                    if len(sel) and len(gp):
                        cost = np.linalg.norm(gxy[:, None] - pel[sel, None, :2].transpose(1, 0, 2), axis=2)
                        gi, pi = linear_sum_assignment(cost)
                        for g_, q_ in zip(gi, pi):
                            if cost[g_, q_] > 0.5:
                                continue
                            V = np.linalg.norm(verts[sel[q_]] - gv[g_], axis=1).mean() * 100
                            T = np.linalg.norm(pel[sel[q_]] - it["pelvis"][gp[g_]].numpy()) * 100
                            errs.append(V)
                            lines.append(f"{ds_ref.slot_names(man[clip])[int(gp[g_])]}: V {V:.1f} cm  T {T:.1f} cm")
                    right = cv2.resize(right, (960, 540))
                    lines.append(f"green = GT ({os.path.basename(a.manifest)}), red = radar prediction")
                put(right, lines, 30)
                frame = np.hstack([left, right])
                if writer is None:
                    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (frame.shape[1], frame.shape[0]))
                writer.write(frame)
        if writer is not None:
            writer.release()
            out = os.path.join(out_dir, f"{clip}.mp4")
            os.system(f"ffmpeg -loglevel error -y -i '{tmp}' -c:v libx264 -pix_fmt yuv420p -crf 25 '{out}' && rm '{tmp}'")
            print(f"saved {out}" + (f"  mean V {np.mean(errs):.2f} cm" if errs else ""), flush=True)


if __name__ == "__main__":
    main()
