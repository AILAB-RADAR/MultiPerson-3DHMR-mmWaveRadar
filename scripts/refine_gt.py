"""Refine the pseudo-GT: depth correction, per-person shape and height, temporal smoothing."""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.rgb_to_hmr_npz import POSITIONS, load_camera_intrinsics, measure_positions, project, visible_mask

PERIOD_S = 0.066666665


def _frames(d):
    return sorted(int(f[6:12]) for f in os.listdir(d) if f.startswith("frame_") and f.endswith(".npz"))


def positions_clip(job):
    args, clip = job
    src, dst = os.path.join(args.processed, "rgb_gt", clip), os.path.join(args.processed, args.out_name, clip)
    os.makedirs(dst, exist_ok=True)
    rgb = os.path.join(args.rgb_root, clip)
    intr = load_camera_intrinsics(os.path.join(rgb, "camera_matrix.csv"))
    corr = None
    n_done = 0
    for i in _frames(src):
        out = os.path.join(dst, f"frame_{i:06d}.npz")
        if args.skip_existing and os.path.exists(out):
            continue
        z = dict(np.load(os.path.join(src, f"frame_{i:06d}.npz")))
        dpath = os.path.join(rgb, "depth", f"{i:06d}.png")
        depth = np.asarray(Image.open(dpath), dtype=np.float32) / 1000.0 if os.path.exists(dpath) else None
        if depth is not None:
            if corr is None:
                u = np.arange(depth.shape[1], dtype=np.float32)
                corr = args.c * (u - intr["cx"]) / intr["fx"]
            ratio = 1.0 + corr[None, :] + args.k * np.where(depth > 0, depth - args.z0, 0.0)
            depth = depth / ratio
        for m in POSITIONS:
            z[f"trans_{m}_raw"] = z[f"trans_{m}"].copy()
        for k in ("fit_n", "fit_inlier", "fit_mad_m"):
            z[f"{k}_raw"] = z[k].copy()
        pres = z["present"].astype(bool)
        people = [p for p in range(len(pres)) if pres[p]]
        if depth is not None and people:
            h, w = depth.shape
            v_all = [z["vertices_local"][p].astype(np.float64) + z["trans_multihmr"][p] for p in people]
            vis = visible_mask(v_all, intr, w, h)
            for p, v3d, vm in zip(people, v_all, vis):
                pel = z["trans_multihmr"][p].astype(np.float64)
                j3d = z["j3d_local"][p].astype(np.float64) + pel
                pu, pv = project(pel[None], intr)
                pos, st = measure_positions(v3d, j3d, pel, (float(pu[0]), float(pv[0])), vm, depth, intr)
                for m in POSITIONS:
                    z[f"trans_{m}"][p] = pos.get(m, np.full(3, np.nan, np.float32))
                z["fit_n"][p], z["fit_inlier"][p], z["fit_mad_m"][p] = st["fit_n"], st["fit_inlier"], st["fit_mad_m"]
                src_m = next(m for m in POSITIONS if m in pos)
                z["trans"][p] = pos[src_m]
                z["trans_source"][p] = src_m.encode()
        z["lateral_depth_c"] = np.float32(args.c)
        z["depth_scale_k"], z["depth_scale_z0"] = np.float32(args.k), np.float32(args.z0)
        np.savez_compressed(out, **z)
        n_done += 1
    return clip, n_done


def quat_from_rotvec(r):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(r.reshape(-1, 3)).as_quat().reshape(r.shape[:-1] + (4,))


def rotvec_from_quat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(q.shape[:-1] + (3,))


def smooth_segment(x, window):
    from scipy.signal import savgol_filter
    if len(x) < window:
        return x
    return savgol_filter(x, window, 2, axis=0, mode="interp")


def collect_betas(job):
    """{person name: [per-frame betas of the trusted frames]} for one clip."""
    args, clip, names = job
    d = os.path.join(args.processed, args.out_name, clip)
    out = {n: [] for n in names}
    for i in _frames(d):
        with np.load(os.path.join(d, f"frame_{i:06d}.npz")) as z:
            for p, n in enumerate(names):
                if p < len(z["present"]) and z["present"][p] and not z["id_jump"][p] \
                        and z["fit_inlier"][p] >= args.min_inlier:
                    out[n].append(z["betas_frame" if "betas_frame" in z else "betas"][p])
    return out


def tpose_height(layer, betas):
    import torch
    with torch.no_grad():
        v = layer(betas=torch.tensor(betas[None], dtype=torch.float32)).vertices[0].numpy()
    return float(v[:, 1].max() - v[:, 1].min())


def fit_height(betas, height_m, smplx_neutral):
    """betas with betas[0] set (bisection) so that the neutral SMPL-X T-pose is height_m tall."""
    from smplx import SMPLXLayer
    layer = SMPLXLayer(model_path=smplx_neutral, gender="neutral", use_pca=False)
    b = np.array(betas, np.float32).copy()
    lo, hi = -6.0, 6.0
    sign = np.sign(tpose_height(layer, np.r_[np.float32(1.0), b[1:]]) - tpose_height(layer, np.r_[np.float32(-1.0), b[1:]]))
    for _ in range(40):
        b[0] = (lo + hi) / 2
        if (tpose_height(layer, b) - height_m) * sign > 0:
            hi = b[0]
        else:
            lo = b[0]
    return b, tpose_height(layer, b)


def smooth_clip(job):
    args, clip, names, betas_by_name = job
    betas_fixed = {p: betas_by_name[n] for p, n in enumerate(names)}
    import torch
    from smplx import SMPLXLayer
    from models.rtmesh_backbone import batch_rodrigues
    layer = SMPLXLayer(model_path=args.smplx_neutral, gender="neutral", use_pca=False)
    d = os.path.join(args.processed, args.out_name, clip)
    frames = _frames(d)
    Z = [dict(np.load(os.path.join(d, f"frame_{i:06d}.npz"))) for i in frames]
    cam_t = np.array([float(r["color_timestamp_ms"]) / 1000 for r in
                      __import__("csv").DictReader(open(os.path.join(args.rgb_root, clip, "frames.csv")))])
    t = cam_t[frames]
    stats = {}
    n_slots = len(Z[0]["present"]) if Z else 0
    for p in range(n_slots):
        pres = np.array([z["present"][p] for z in Z])
        idx = np.flatnonzero(pres)
        if len(idx) < 3:
            continue
        T = np.array([Z[k][f"trans_{args.position}"][p] for k in idx], np.float64)
        bad = ~np.isfinite(T).all(1)
        if bad.any():
            T[bad] = np.array([Z[k]["trans"][p] for k in idx[bad]], np.float64)
        ro = lambda k: Z[k]["root_orient_frame" if "root_orient_frame" in Z[k] else "root_orient"][p]
        pb = lambda k: Z[k]["pose_body_frame" if "pose_body_frame" in Z[k] else "pose_body"][p]
        R = np.concatenate([np.array([ro(k) for k in idx])[:, None],
                            np.array([pb(k) for k in idx]).reshape(-1, 21, 3)], 1)
        cut = np.flatnonzero(np.diff(t[idx]) > args.max_gap_s) + 1
        segs = np.split(np.arange(len(idx)), cut)
        T_out, R_out = T.copy(), R.copy()
        n_out = 0
        for s in segs:
            if len(s) < 2:
                continue
            ts, Ts = t[idx[s]], T[s].copy()
            med = np.stack([np.median(Ts[max(0, k - 4):k + 5], 0) for k in range(len(s))])
            out = (np.linalg.norm(Ts - med, axis=1) > args.outlier_m) | np.array([Z[idx[k]]["id_jump"][p] for k in s])
            n_out += int(out.sum())
            if out.any() and (~out).sum() >= 2:
                for a in range(3):
                    Ts[out, a] = np.interp(ts[out], ts[~out], Ts[~out, a])
            T_out[s] = smooth_segment(Ts, args.window)
            q = quat_from_rotvec(R[s])
            for k in range(1, len(s)):
                flip = (q[k] * q[k - 1]).sum(-1) < 0
                q[k, flip] *= -1
            if out.any() and (~out).sum() >= 2:
                for j in range(22):
                    for a in range(4):
                        q[out, j, a] = np.interp(ts[out], ts[~out], q[~out, j, a])
            q = smooth_segment(q, args.window)
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            R_out[s] = rotvec_from_quat(q)
        stats[p] = dict(frames=len(idx), outliers=n_out,
                        pelvis_jitter_cm_before=float(np.sqrt(np.mean(np.sum(np.diff(T, 2, axis=0) ** 2, 1)))) * 100,
                        pelvis_jitter_cm_after=float(np.sqrt(np.mean(np.sum(np.diff(T_out, 2, axis=0) ** 2, 1)))) * 100)
        with torch.no_grad():
            b = torch.tensor(np.repeat(betas_fixed[p][None], len(idx), 0), dtype=torch.float32)
            R0 = batch_rodrigues(torch.tensor(R_out[:, 0], dtype=torch.float32)).unsqueeze(1)
            Rb = batch_rodrigues(torch.tensor(R_out[:, 1:].reshape(-1, 3), dtype=torch.float32)).view(-1, 21, 3, 3)
            o = layer(betas=b, body_pose=Rb, global_orient=R0)
            j0 = o.joints[:, :1]
            V, J = (o.vertices - j0).numpy(), (o.joints - j0).numpy()
        for n, k in enumerate(idx):
            z = Z[k]
            for key in ("betas", "root_orient", "pose_body"):
                if f"{key}_frame" not in z:
                    z[f"{key}_frame"] = z[key].copy()
            if "trans_final" not in z:
                z["trans_final"] = np.full((n_slots, 3), np.nan, np.float32)
            z["betas"][p] = betas_fixed[p]
            z["root_orient"][p] = R_out[n, 0]
            z["pose_body"][p] = R_out[n, 1:].reshape(-1)
            z["trans_final"][p] = T_out[n]
            z["vertices_local"][p] = V[n]
            z["j3d_local"][p, :J.shape[1]] = J[n][:z["j3d_local"].shape[1]]
    for i, z in zip(frames, Z):
        if "trans_final" not in z:
            z["trans_final"] = np.full((n_slots, 3), np.nan, np.float32)
        z["people"] = np.array([n.encode() for n in names])
        z["final_position"] = np.bytes_(args.position)
        z["smooth_window"] = np.int32(args.window)
        np.savez_compressed(os.path.join(d, f"frame_{i:06d}.npz"), **z)
    return clip, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["positions", "shape_smooth"], required=True)
    ap.add_argument("--processed", default="data/processed/1012")
    ap.add_argument("--rgb-root", default="data/raw_rgb/1012")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--c", type=float, default=0.122, help="lateral depth coefficient (checkerboard)")
    ap.add_argument("--k", type=float, default=0.0142,
                    help="range term of the depth error: depth / true = 1 + c*t + k*(depth - z0); 0 = lateral only (v2)")
    ap.add_argument("--z0", type=float, default=3.0, help="reference depth (m) of the range term")
    ap.add_argument("--out-name", default="rgb_gt_v3", help="output folder under --processed")
    ap.add_argument("--position", default="mesh_fit", choices=list(POSITIONS))
    ap.add_argument("--min-inlier", type=float, default=0.6)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--max-gap-s", type=float, default=0.2)
    ap.add_argument("--outlier-m", type=float, default=0.3)
    ap.add_argument("--smplx-neutral", default="body_models/smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--betas-json", default=None,
                    help="per-person betas JSON ({id: [...]}) to use instead of the frame median")
    ap.add_argument("--sessions", default=None,
                    help="sessions YAML with `people` per clip (default slot names: A, B, C)")
    ap.add_argument("--heights", default=None,
                    help="CSV with columns ID and height_cm (metadata/people.csv)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    clips = args.clips or sorted(c for c in os.listdir(os.path.join(args.processed, "rgb_gt")) if not c.startswith("_"))
    people = {}
    if args.sessions:
        import yaml
        for c in yaml.safe_load(open(args.sessions, encoding="utf-8"))["clips"]:
            if c.get("people"):
                people[c["name"]] = [str(n) for n in c["people"]]
    names_of = lambda clip: people.get(clip) or list("ABC")[:_n_slots(args, clip)]
    with Pool(args.jobs) as pool:
        if args.stage == "positions":
            for clip, n in pool.imap_unordered(positions_clip, [(args, c) for c in clips]):
                print(clip, n, "frames", flush=True)
            return
        allb = {}
        for r in pool.imap_unordered(collect_betas, [(args, c, names_of(c)) for c in clips if c != "marks"]):
            for n, v in r.items():
                allb.setdefault(n, []).extend(v)
        fixed = {n: np.median(np.array(v), 0).astype(np.float32) for n, v in allb.items() if v}
        info = {n: dict(n_frames=len(allb[n]), betas_median=fixed[n].tolist(),
                        betas_std_over_frames=np.std(allb[n], 0).tolist()) for n in fixed}
        if args.betas_json:
            fixed = {n: np.array(v, np.float32) for n, v in json.load(open(args.betas_json)).items() if isinstance(v, list)}
            print("betas from", args.betas_json)
        elif args.heights:
            import csv
            rows = list(csv.DictReader(open(args.heights, encoding="utf-8-sig")))
            h = {r["ID"]: float(r["height_cm"]) / 100 for r in rows if r.get("height_cm")}
            for n in fixed:
                if n not in h:
                    print(f"no height for {n}: keeping the frame median shape")
                    continue
                before = tpose_height(__import__("smplx").SMPLXLayer(model_path=args.smplx_neutral, gender="neutral",
                                                                    use_pca=False), fixed[n])
                fixed[n], after = fit_height(fixed[n], h[n], args.smplx_neutral)
                info[n].update(height_measured_m=h[n], height_median_shape_m=before, height_fitted_m=after,
                               betas_fitted=fixed[n].tolist())
                print(f"{n}: median shape {before * 100:.1f} cm -> fitted {after * 100:.1f} cm (measured {h[n] * 100:.0f})")
        missing = sorted({n for c in clips for n in names_of(c)} - set(fixed))
        if missing:
            raise SystemExit(f"no betas for {missing} (no trusted frame and not in --betas-json)")
        json.dump(info, open(os.path.join(args.processed, args.out_name, "betas_fixed.json"), "w"),
                  indent=1, ensure_ascii=False)
        print("fixed betas from", {n: len(v) for n, v in allb.items()}, "frames")
        allstats = {}
        for clip, st in pool.imap_unordered(smooth_clip, [(args, c, names_of(c), fixed) for c in clips]):
            allstats[clip] = st
            print(clip, {names_of(clip)[p]: {k: round(v, 2) for k, v in s.items()} for p, s in st.items()}, flush=True)
        json.dump(allstats, open(os.path.join(args.processed, args.out_name, "smooth_stats.json"), "w"), indent=1)


def _n_slots(args, clip):
    d = os.path.join(args.processed, "rgb_gt", clip)
    f = next(f for f in sorted(os.listdir(d)) if f.startswith("frame_"))
    with np.load(os.path.join(d, f)) as z:
        return len(z["present"])


if __name__ == "__main__":
    main()
