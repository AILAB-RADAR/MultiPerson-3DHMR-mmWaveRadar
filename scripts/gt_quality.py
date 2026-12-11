"""Pseudo-GT quality check against depth and radar; marks frames excluded from test scoring."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_code.coord_frame import load_rig_extrinsic
from dataset_code.multi_dataset import MultiPersonRadarDataset, load_damaged_frames
from dataset_code.manifest import rgb_frame_for
from preprocessing.rt_grid import load_grid_config
from dataset_code.manifest import load_manifest

G = None


def init(args):
    global G
    grid, rig = load_grid_config("configs/rt_grid.yaml"), load_rig_extrinsic("configs/rig_extrinsic.yaml")
    G = dict(args=args, grid=grid, rig=rig)


def clip_rows(e):
    args = G["args"]
    try:
        ds = MultiPersonRadarDataset([e], G["grid"], G["rig"], T=1, input_log_norm=None,
                                     position=args.position, damaged=load_damaged_frames(args.damage_csv))
    except ValueError:
        return []
    xs = ds.to_metres(np.stack([np.arange(ds.shape[0]), np.zeros(ds.shape[0]), np.zeros(ds.shape[0])], 1))[:, 0]
    ys = ds.to_metres(np.stack([np.zeros(ds.shape[1]), np.arange(ds.shape[1]), np.zeros(ds.shape[1])], 1))[:, 1]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    rows = []
    for i, (_, n) in enumerate(ds.index):
        if i % args.step:
            continue
        g = ds.gt(e, n)
        rt = ds._rt(e, n)[0]
        with np.load(os.path.join(e.rgb_gt_dir, f"frame_{rgb_frame_for(e, n):06d}.npz")) as z:
            fit_mad, fit_in, fit_n = z["fit_mad_m"], z["fit_inlier"], z["fit_n"]
            idj = z["id_jump"]
            tf, tm = z["trans_final"], z["trans_mesh_fit"]
        names = ds.slot_names(e)
        session = "1012" if "/1012/" in e.radar_processed_dir else "1107"
        for p in range(int(g["n_people"])):
            if not g["present"][p]:
                continue
            px, py = g["pelvis"][p, 0], g["pelvis"][p, 1]
            col = (X - px) ** 2 + (Y - py) ** 2 <= args.radius ** 2
            for q in range(int(g["n_people"])):
                if q != p and g["present"][q]:
                    col &= (X - g["pelvis"][q, 0]) ** 2 + (Y - g["pelvis"][q, 1]) ** 2 > args.radius ** 2
            v = rt[col]
            if v.size == 0 or v.max() <= 0:
                continue
            flat = v.ravel()
            k = min(args.top, int((flat > 0).sum()))
            top = np.argpartition(flat, -k)[-k:]
            ci = top // v.shape[1]
            w = flat[top]
            cx, cy = X[col][ci], Y[col][ci]
            mx, my = float((w * cx).sum() / w.sum()), float((w * cy).sum() / w.sum())
            r_rad, r_gt = np.hypot(mx, my), np.hypot(px, py)
            az_rad, az_gt = np.arctan2(mx, my), np.arctan2(px, py)
            rows.append(dict(clip=e.clip_name, frame=n, session=session, fold=e.fold, n_people=int(g["n_people"]),
                             person=names[p], slot=p, range_gt=r_gt,
                             d_range=r_rad - r_gt, d_lat=(az_rad - az_gt) * r_gt,
                             fit_mad=float(fit_mad[p]), fit_inlier=float(fit_in[p]), fit_n=int(fit_n[p]),
                             id_jump=bool(idj[p]),
                             interp=bool(np.linalg.norm(tf[p] - tm[p]) > args.interp_m)))
    return rows


def mad(x):
    x = np.asarray(x)
    return float(np.median(np.abs(x - np.median(x))))


def flag_rows(rows, range_cm=20.0, min_inlier=0.4, bin_m=0.5):
    key = lambda x: (x["session"], round(x["range_gt"] / bin_m))
    by = {}
    for x in rows:
        by.setdefault(key(x), []).append(x["d_range"])
    med = {k: float(np.median(v)) for k, v in by.items()}
    for x in rows:
        x["d_range_c"] = x["d_range"] - med[key(x)]
        x["flag"] = bool(abs(x["d_range_c"]) * 100 > range_cm or x["fit_inlier"] < min_inlier)
    return rows


def summary(rows):
    out = {}
    groups = ["all"] + sorted({(x["session"], x["person"]) for x in rows}) + \
        [("n_people", k) for k in sorted({x["n_people"] for x in rows})] + \
        [("range", k) for k in ("near", "mid", "far")]
    rb = lambda r: "near" if r < 3.2 else ("mid" if r < 4.2 else "far")
    for who in groups:
        if who == "all":
            r = rows
        elif who[0] == "n_people":
            r = [x for x in rows if x["n_people"] == who[1]]
        elif who[0] == "range":
            r = [x for x in rows if rb(x["range_gt"]) == who[1]]
        else:
            r = [x for x in rows if (x["session"], x["person"]) == who]
        who = who if who == "all" else "/".join(map(str, who))
        if not r:
            continue
        a = lambda k: np.array([x[k] for x in r], float)
        dr, dl = a("d_range"), a("d_lat")
        dr_c = dr - np.median(dr)
        out[who] = dict(
            n=len(r), range_gt_median_m=float(np.median(a("range_gt"))),
            depth_resid_median_cm=100 * float(np.median(a("fit_mad"))),
            depth_inlier_median=float(np.median(a("fit_inlier"))),
            frac_inlier_lt_0p4=float((a("fit_inlier") < 0.4).mean()),
            radar_range_offset_median_cm=100 * float(np.median(dr)),
            radar_range_mad_cm=100 * mad(dr),
            radar_lat_offset_median_cm=100 * float(np.median(dl)),
            radar_lat_mad_cm=100 * mad(dl),
            frac_range_within_10cm_after_offset=float((np.abs(dr_c) <= 0.10).mean()),
            frac_range_over_20cm_after_offset=float((np.abs(dr_c) > 0.20).mean()),
            frac_id_jump=float(a("id_jump").mean()), frac_interp=float(a("interp").mean()),
            frac_flagged=float(a("flag").mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--damage-csv", default=None)
    ap.add_argument("--position", default="final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--radius", type=float, default=0.4)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--interp-m", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = load_manifest(args.manifest)
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        rows = flag_rows([r for rs in pool.imap_unordered(clip_rows, man) for r in rs])
    with open(os.path.join(args.out, "gt_quality_rows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = summary(rows)
    json.dump(s, open(os.path.join(args.out, "gt_quality.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(s, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
