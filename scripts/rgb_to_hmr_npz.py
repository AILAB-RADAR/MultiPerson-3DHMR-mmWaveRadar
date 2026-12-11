"""Pseudo-GT SMPL-X meshes from RealSense frames with Multi-HMR, placed with depth."""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_code.coord_frame import load_rig_extrinsic

GENDER_LABEL = 0.0
PERSONS = ("A", "B", "C", "D")
TORSO_JOINTS = (0, 3, 6, 9, 13, 14)
BODY_JOINTS = 22
POSITIONS = ("mesh_fit", "torso_med", "pelvis_px", "multihmr")


def j2d_to_original_pixel(j2d_xy, orig_w: int, orig_h: int, img_size: int):
    scale = img_size / max(orig_w, orig_h)
    pad_x = (img_size - orig_w * scale) / 2
    pad_y = (img_size - orig_h * scale) / 2
    return (j2d_xy[0] - pad_x) / scale, (j2d_xy[1] - pad_y) / scale


def multihmr_camera_K(K_fov, intrinsics: dict, orig_w: int, orig_h: int, img_size: int):
    scale = img_size / max(orig_w, orig_h)
    pad_x = (img_size - orig_w * scale) / 2
    pad_y = (img_size - orig_h * scale) / 2
    K = K_fov.clone()
    K[0, 0, 0] = intrinsics["fx"] * scale
    K[0, 1, 1] = intrinsics["fy"] * scale
    K[0, 0, 2] = intrinsics["cx"] * scale + pad_x
    K[0, 1, 2] = intrinsics["cy"] * scale + pad_y
    return K


def open_frame(frame_rgb: np.ndarray, img_size: int, normalize_rgb, device):
    import torch
    img = ImageOps.contain(Image.fromarray(frame_rgb), (img_size, img_size))
    img = ImageOps.pad(img, size=(img_size, img_size))
    return torch.from_numpy(normalize_rgb(np.asarray(img))).unsqueeze(0).to(device)


def load_camera_intrinsics(camera_matrix_csv_path: str) -> dict:
    """camera_matrix.csv: header-less 3x3, fixed for the recording."""
    K = np.loadtxt(camera_matrix_csv_path, delimiter=",")
    if K.shape != (3, 3):
        raise ValueError(f"camera_matrix.csv should be 3x3, got shape {K.shape}")
    return {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])}


def backproject(u: float, v: float, z: float, intr: dict) -> np.ndarray:
    return np.array([(u - intr["cx"]) * z / intr["fx"], (v - intr["cy"]) * z / intr["fy"], z], np.float32)


def project(p: np.ndarray, intr: dict) -> tuple[np.ndarray, np.ndarray]:
    return intr["fx"] * p[:, 0] / p[:, 2] + intr["cx"], intr["fy"] * p[:, 1] / p[:, 2] + intr["cy"]


def iter_frames(video_path, frame_indices):
    wanted = sorted(set(frame_indices))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    try:
        pos, k = 0, 0
        while k < len(wanted):
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError(f"{video_path} ends at frame {pos}, frame {wanted[k]} was requested")
            if pos == wanted[k]:
                yield pos, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                k += 1
            pos += 1
    finally:
        cap.release()


def torso_mask(v3d: np.ndarray, j3d: np.ndarray) -> np.ndarray:
    """Vertices whose nearest body joint is a torso joint (TORSO_JOINTS)."""
    d = np.linalg.norm(v3d[:, None, :] - j3d[None, :BODY_JOINTS, :], axis=2)
    return np.isin(d.argmin(1), TORSO_JOINTS)


def visible_mask(all_v: list, intr: dict, w: int, h: int, cell: int = 4, tol_m: float = 0.03) -> list:
    uvz = []
    for v in all_v:
        u, vv = project(v, intr)
        uvz.append((u, vv, v[:, 2]))
    wc, hc = w // cell + 1, h // cell + 1
    zbuf = np.full(wc * hc, np.inf)
    keys = []
    for u, vv, z in uvz:
        inside = (u >= 0) & (u < w) & (vv >= 0) & (vv < h) & (z > 0)
        k = np.where(inside, (vv.clip(0, h - 1) // cell).astype(int) * wc + (u.clip(0, w - 1) // cell).astype(int), -1)
        np.minimum.at(zbuf, k[inside], z[inside])
        keys.append((k, inside))
    return [inside & (z <= zbuf[k] + tol_m) for (k, inside), (_, _, z) in zip(keys, uvz)]


def measure_positions(v3d, j3d, pelvis, pelvis_uv, vis, depth_m, intr) -> dict:
    """The four position estimates for one person (module docstring)."""
    h, w = depth_m.shape
    out = {"multihmr": pelvis.astype(np.float32)}
    pu, pv = int(round(np.clip(pelvis_uv[0], 0, w - 1))), int(round(np.clip(pelvis_uv[1], 0, h - 1)))
    if depth_m[pv, pu] > 0:
        out["pelvis_px"] = backproject(pu, pv, depth_m[pv, pu], intr)
    sel = vis & torso_mask(v3d, j3d)
    u, v = project(v3d[sel], intr)
    d = depth_m[v.astype(int).clip(0, h - 1), u.astype(int).clip(0, w - 1)]
    ok = d > 0
    stats = dict(fit_n=int(ok.sum()), fit_inlier=np.nan, fit_mad_m=np.nan)
    if ok.sum() >= 30:
        out["torso_med"] = backproject(pu, pv, float(np.median(d[ok])), intr)
        trans, zm = pelvis.astype(np.float64), v3d[sel][ok, 2].astype(np.float64)
        for _ in range(2):
            dz = float(np.median(d[ok] - zm))
            trans = trans * (1 + dz / trans[2])
            zm = zm + dz
        r = d[ok] - zm
        out["mesh_fit"] = trans.astype(np.float32)
        stats.update(fit_inlier=float(np.mean(np.abs(r) < 0.10)), fit_mad_m=float(np.median(np.abs(r))))
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb-dir", required=True, help="clip folder with color.mp4, depth/ and camera_matrix.csv")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frames", help="comma-separated colour frame indices")
    g.add_argument("--frames-file", help="JSON list of colour frame indices")
    ap.add_argument("--out", required=True, help="output directory; writes frame_<idx>.npz per frame")
    ap.add_argument("--multihmr-dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "multi-hmr"))
    ap.add_argument("--model-name", default="multiHMR_896_L")
    ap.add_argument("--det-thresh", type=float, default=0.3)
    ap.add_argument("--nms-kernel-size", type=float, default=3)
    ap.add_argument("--rig", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "configs", "rig_extrinsic.yaml"))
    ap.add_argument("--split-x", "--ab-split-x", dest="split_x", default="0.2",
                    help="comma list of radar-frame x (m) zone borders; slot 0 = rightmost zone; '' = one person")
    ap.add_argument("--keep-box", default="-3.3,3.3,1.5,8.0",
                    help="radar-frame x_min,x_max,y_min,y_max (m); detections outside are ignored")
    ap.add_argument("--jump-m", type=float, default=0.5, help="id_jump threshold between processed frames")
    ap.add_argument("--position", choices=POSITIONS, default="mesh_fit", help="which estimate goes into `trans`")
    ap.add_argument("--skip-existing", action="store_true", help="keep frame_<idx>.npz files that already exist")
    args = ap.parse_args()

    if args.frames_file:
        with open(args.frames_file) as f:
            frame_indices = [int(x) for x in json.load(f)]
    else:
        frame_indices = [int(x) for x in args.frames.split(",") if x.strip() != ""]
    os.makedirs(args.out, exist_ok=True)
    if args.skip_existing:
        frame_indices = [i for i in frame_indices if not os.path.exists(os.path.join(args.out, f"frame_{i:06d}.npz"))]
    if not frame_indices:
        print("nothing to do")
        return
    video_path = os.path.join(args.rgb_dir, "color.mp4")
    depth_dir = os.path.join(args.rgb_dir, "depth")
    intr = load_camera_intrinsics(os.path.join(args.rgb_dir, "camera_matrix.csv"))
    rig = load_rig_extrinsic(args.rig)
    splits = sorted(float(v) for v in str(args.split_x).split(",") if v.strip() != "")
    N = len(splits) + 1
    bx0, bx1, by0, by1 = (float(v) for v in args.keep_box.split(","))
    order = POSITIONS[POSITIONS.index(args.position):]

    multihmr_dir = os.path.abspath(args.multihmr_dir)
    if not os.path.isdir(multihmr_dir):
        sys.exit(f"multi-hmr checkout not found at {multihmr_dir}; pass --multihmr-dir")
    sys.path.insert(0, multihmr_dir)
    cwd = os.getcwd()
    os.chdir(multihmr_dir)
    try:
        import torch
        _torch_load = torch.load
        torch.load = lambda *a, **k: _torch_load(*a, **{"weights_only": False, **k})
        from demo import load_model, get_camera_parameters, forward_model
        from utils import normalize_rgb
        print(f"loading model {args.model_name} from {multihmr_dir} ...")
        model = load_model(args.model_name)
    finally:
        os.chdir(cwd)
    device = torch.device("cuda")

    print(f"{len(frame_indices)} frames from {video_path}")
    prev = {}
    counts = dict(frames=0, extra=0, jumps=0, **{PERSONS[p]: 0 for p in range(N)})
    for idx, frame in iter_frames(video_path, frame_indices):
        h, w = frame.shape[:2]
        x = open_frame(frame, model.img_size, normalize_rgb, device)
        K = multihmr_camera_K(get_camera_parameters(model.img_size), intr, w, h, model.img_size)
        humans = forward_model(model, x, K, det_thresh=args.det_thresh, nms_kernel_size=args.nms_kernel_size)
        depth_path = os.path.join(depth_dir, f"{idx:06d}.png")
        depth_m = (np.asarray(Image.open(depth_path), dtype=np.float32) / 1000.0 if os.path.exists(depth_path)
                   else np.zeros((h, w), np.float32))

        dets = []
        v_all = [hm["v3d"].detach().float().cpu().numpy() for hm in humans]
        vis = visible_mask(v_all, intr, w, h) if humans else []
        for hm, v3d, vm in zip(humans, v_all, vis):
            j3d = hm["j3d"].detach().float().cpu().numpy()
            pelvis = hm["transl_pelvis"].detach().float().cpu().numpy().reshape(3)
            j2d = hm["j2d"].detach().float().cpu().numpy()
            pos, stats = measure_positions(v3d, j3d, pelvis, j2d_to_original_pixel(j2d[0], w, h, model.img_size),
                                           vm, depth_m, intr)
            src = next(k for k in order if k in pos)
            side = rig.cam_to_radar_points(pos[src][None].astype(np.float64))[0]
            side_x = side[0]
            in_box = bx0 <= side[0] <= bx1 and by0 <= side[1] <= by1
            dets.append(dict(score=float(hm["scores"].detach().float().cpu()), v3d=v3d, j3d=j3d, pelvis=pelvis,
                             rotvec=hm["rotvec"].detach().float().cpu().numpy(),
                             shape=hm["shape"].detach().float().cpu().numpy(), pos=pos, stats=stats, src=src,
                             person=sum(side_x <= b for b in splits) if in_box else None))
        keep = {}
        for d in sorted(dets, key=lambda d: -d["score"]):
            if d["person"] is not None:
                keep.setdefault(d["person"], d)

        nv = 10475 if not dets else dets[0]["v3d"].shape[0]
        nj = 127 if not dets else dets[0]["j3d"].shape[0]
        rec = dict(present=np.zeros(N, bool), score=np.zeros(N, np.float32), betas=np.zeros((N, 10), np.float32),
                   root_orient=np.zeros((N, 3), np.float32), pose_body=np.zeros((N, 63), np.float32),
                   vertices_local=np.zeros((N, nv, 3), np.float32), j3d_local=np.zeros((N, nj, 3), np.float32),
                   trans=np.full((N, 3), np.nan, np.float32), trans_source=np.array([b""] * N, dtype="S9"),
                   fit_n=np.zeros(N, np.int32), fit_inlier=np.full(N, np.nan, np.float32),
                   fit_mad_m=np.full(N, np.nan, np.float32), id_jump=np.zeros(N, bool),
                   gender=np.full(N, GENDER_LABEL, np.float32))
        for k in POSITIONS:
            rec[f"trans_{k}"] = np.full((N, 3), np.nan, np.float32)
        for p, d in keep.items():
            rec["present"][p] = True
            rec["score"][p] = d["score"]
            rec["betas"][p] = d["shape"][:10]
            rec["root_orient"][p] = d["rotvec"][0]
            rec["pose_body"][p] = d["rotvec"][1:22].reshape(-1)
            rec["vertices_local"][p] = d["v3d"] - d["pelvis"]
            rec["j3d_local"][p] = d["j3d"] - d["pelvis"]
            for k, t in d["pos"].items():
                rec[f"trans_{k}"][p] = t
            rec["trans"][p] = d["pos"][d["src"]]
            rec["trans_source"][p] = d["src"].encode()
            rec["fit_n"][p], rec["fit_inlier"][p], rec["fit_mad_m"][p] = (d["stats"][k] for k in ("fit_n", "fit_inlier", "fit_mad_m"))
            now = rig.cam_to_radar_points(rec["trans"][p][None].astype(np.float64))[0]
            if PERSONS[p] in prev and np.linalg.norm(now - prev[PERSONS[p]]) > args.jump_m:
                rec["id_jump"][p] = True
                counts["jumps"] += 1
            prev[PERSONS[p]] = now
            counts[PERSONS[p]] += 1
        for p in range(N):
            if p not in keep:
                prev.pop(PERSONS[p], None)
        counts["frames"] += 1
        counts["extra"] += len(dets) - len(keep)
        np.savez_compressed(os.path.join(args.out, f"frame_{idx:06d}.npz"), n_detections=len(humans),
                            n_extra=len(dets) - len(keep), frame_index=idx, **rec)

    n = counts["frames"]
    seen = ", ".join(f"{PERSONS[p]} in {counts[PERSONS[p]]}" for p in range(N))
    print(f"done: {n} frames, {seen}, extra detections {counts['extra']}, id jumps {counts['jumps']}")


if __name__ == "__main__":
    main()
