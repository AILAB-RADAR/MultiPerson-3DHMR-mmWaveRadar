"""Training and evaluation of the multi-person model and the baselines."""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_code.coord_frame import load_rig_extrinsic
from dataset_code.multi_dataset import MultiPersonRadarDataset, load_damaged_frames
from models.rtmesh_multi import HEAT_STRIDE, MultiPersonRTMesh
from models.rtmesh_single import RTMeshSingle
from models.baselines import BASELINES, ORACLE_BASELINES
from preprocessing.rt_grid import load_grid_config
from scripts.plot_multi_log import plot as plot_curves
from dataset_code.manifest import fetch_vis_rgb_frame, load_manifest, _project_to_rgb_frame
from models.loss import rot_loss
from models.rtmesh_backbone import batch_rodrigues

Q_JOINTS = (1, 2, 4, 5, 16, 17, 18, 19)


def heat_targets(pelvis_idx, present, heat_hw, sigma=1.0):
    B, P = present.shape
    H, W = heat_hw
    c = pelvis_idx[..., :2] / HEAT_STRIDE
    ci = c.round().long()
    ci[..., 0].clamp_(0, H - 1)
    ci[..., 1].clamp_(0, W - 1)
    ii = torch.arange(H, device=c.device).view(1, 1, H, 1).float()
    jj = torch.arange(W, device=c.device).view(1, 1, 1, W).float()
    g = torch.exp(-((ii - ci[..., 0, None, None]) ** 2 + (jj - ci[..., 1, None, None]) ** 2) / (2 * sigma ** 2))
    g = g * present[..., None, None]
    return g.amax(1, keepdim=True), ci, c - ci


def focal_loss(logit, target, alpha=2, beta=4):
    """CenterNet's penalty-reduced focal loss, normalized by the number of peaks."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    l_pos = -((1 - p) ** alpha) * torch.log(p) * pos
    l_neg = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    return (l_pos.sum() + l_neg.sum()) / pos.sum().clamp(min=1)


def centre_to_metres(ds, centre_idx):
    """(N,2) RT-grid (x, y) cells -> (N,3) radar-frame metres at z = 0 (radar height ~ pelvis)."""
    o = torch.as_tensor(ds.origin[:2], dtype=centre_idx.dtype, device=centre_idx.device)
    s = torch.as_tensor(ds.pitch[:2], dtype=centre_idx.dtype, device=centre_idx.device)
    xy = centre_idx * s + o
    return torch.cat([xy, torch.zeros_like(xy[:, :1])], 1)


def train_step(model, batch, ds, args, w):
    rt = batch["rt"].cuda(non_blocking=True)
    present = batch["present"].cuda()
    pidx = batch["pelvis_idx"].cuda()
    heat_t, ci, off_t = heat_targets(pidx, present.float(), model.heat_size)
    b_idx, p_idx = present.nonzero(as_tuple=True)
    centre = pidx[b_idx, p_idx, :2]
    if args.jitter > 0:
        centre = centre + (torch.rand_like(centre) * 2 - 1) * args.jitter
    out = model(rt, centre_idx=centre, batch_idx=b_idx)
    L = {}
    L["heat"] = focal_loss(out["heat"], heat_t)
    off_pred = out["offset"][b_idx, :, ci[b_idx, p_idx, 0], ci[b_idx, p_idx, 1]]
    L["offset"] = F.l1_loss(off_pred, off_t[b_idx, p_idx])
    L["betas"] = F.l1_loss(out["betas"], batch["betas"].cuda()[b_idx, p_idx])
    L["pose"] = F.mse_loss(out["pose_body"], batch["pose_body"].cuda()[b_idx, p_idx])
    L["root"] = rot_loss(out["root_orient"], batch["root_orient"].cuda()[b_idx, p_idx])
    pel = centre_to_metres(ds, centre) + out["pelvis_delta"]
    L["pelvis"] = F.mse_loss(pel, batch["pelvis"].cuda()[b_idx, p_idx])
    total = sum(w[k] * v for k, v in L.items())
    return total, {k: v.item() for k, v in L.items()}


ORACLE_MODELS = ("rtmesh_oracle",) + ORACLE_BASELINES


def train_step_person(model, batch, ds, args, w):
    rt = batch["rt"].cuda(non_blocking=True)
    present = batch["present"].cuda()
    b_idx, p_idx = present.nonzero(as_tuple=True)
    if len(b_idx) == 0:
        return None, {}
    centre = batch["pelvis_idx"].cuda()[b_idx, p_idx, :2]
    if args.jitter > 0:
        centre = centre + (torch.rand_like(centre) * 2 - 1) * args.jitter
    out = model.forward_oracle(rt, centre, b_idx)
    gt_pel = batch["pelvis"].cuda()[b_idx, p_idx]
    L = {}
    L["betas"] = F.l1_loss(out["betas"], batch["betas"].cuda()[b_idx, p_idx])
    L["pose"] = F.mse_loss(out["pose_body"], batch["pose_body"].cuda()[b_idx, p_idx])
    L["root"] = rot_loss(out["root_orient"], batch["root_orient"].cuda()[b_idx, p_idx])
    L["pelvis"] = F.mse_loss(centre_to_metres(ds, centre) + out["pelvis_delta"], gt_pel)
    if "g_loc" in out:
        L["pelvis"] = L["pelvis"] + F.mse_loss(centre_to_metres(ds, centre)[:, :2] + out["g_loc"], gt_pel[:, :2])
    total = sum(w[k] * v for k, v in L.items())
    return total, {k: v.item() for k, v in L.items()}


def train_step_retr(model, batch, ds, args, w):
    rt = batch["rt"].cuda(non_blocking=True)
    o = model.predict(rt)
    bi, qi, gi = model.match(o, batch)
    if len(bi) == 0:
        return None, {}
    tgt = torch.zeros_like(o["logit"])
    tgt[bi, qi] = 1.0
    L = {"heat": F.binary_cross_entropy_with_logits(o["logit"], tgt)}
    L["betas"] = F.l1_loss(o["betas"][bi, qi], batch["betas"].cuda()[bi, gi])
    L["pose"] = F.mse_loss(o["pose_body"][bi, qi], batch["pose_body"].cuda()[bi, gi])
    L["root"] = rot_loss(o["root_orient"][bi, qi], batch["root_orient"].cuda()[bi, gi])
    L["pelvis"] = F.mse_loss(o["pelvis"][bi, qi], batch["pelvis"].cuda()[bi, gi])
    total = sum(w[k] * v for k, v in L.items())
    return total, {k: v.item() for k, v in L.items()}


def train_step_oracle(model, batch, ds, args, w):
    rt = batch["rt"].cuda(non_blocking=True)
    present = batch["present"].cuda()
    b_idx, p_idx = present.nonzero(as_tuple=True)
    if len(b_idx) == 0:
        return None, {}
    centre = batch["pelvis_idx"].cuda()[b_idx, p_idx, :2]
    if args.jitter > 0:
        centre = centre + (torch.rand_like(centre) * 2 - 1) * args.jitter
    out = model.forward_oracle(rt, centre, b_idx)
    L = {}
    L["betas"] = F.l1_loss(out["betas"], batch["betas"].cuda()[b_idx, p_idx])
    L["pose"] = F.mse_loss(out["pose_body"], batch["pose_body"].cuda()[b_idx, p_idx])
    L["root"] = rot_loss(out["root_orient"], batch["root_orient"].cuda()[b_idx, p_idx])
    L["pelvis"] = F.mse_loss(model.norm_to_metres(out["norm2"]), batch["pelvis"].cuda()[b_idx, p_idx])
    total = sum(w[k] * v for k, v in L.items())
    return total, {k: v.item() for k, v in L.items()}


def procrustes(x, y):
    """Align x (N,J,3) to y with scale/rotation/translation; returns aligned x."""
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    x0, y0 = x - mx, y - my
    U, S, Vt = torch.linalg.svd(x0.transpose(1, 2) @ y0)
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
    R = U @ D @ Vt
    s = (S * torch.diagonal(D, dim1=1, dim2=2)).sum(1) / (x0 ** 2).sum((1, 2))
    return s[:, None, None] * x0 @ R + my


def rot_angle_deg(a, b):
    """Angle (deg) between rotations given as axis-angle (..., 3)."""
    Ra, Rb = batch_rodrigues(a.reshape(-1, 3)), batch_rodrigues(b.reshape(-1, 3))
    tr = (Ra.transpose(1, 2) @ Rb).diagonal(dim1=1, dim2=2).sum(1)
    return torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1))).view(a.shape[:-1])


RANGE_BINS = (3.2, 4.2)


def range_bin(r):
    return "near" if r < RANGE_BINS[0] else ("mid" if r < RANGE_BINS[1] else "far")


@torch.no_grad()
def evaluate(model, loader, ds, args, max_batches=None):
    """Returns (summary dict, per-person-row list)."""
    model.eval()
    rows, n_unmatched, n_extra = [], 0, 0
    n_gt_bin, n_hit_bin = defaultdict(int), defaultdict(int)
    for k, batch in enumerate(tqdm(loader, desc="eval", leave=False)):
        if max_batches and k >= max_batches:
            break
        rt = batch["rt"].cuda(non_blocking=True)
        if args.model in ORACLE_MODELS:
            ob, op = batch["present"].nonzero(as_tuple=True)
            out = model.forward_oracle(rt, batch["pelvis_idx"][ob, op, :2].cuda(), ob.cuda())
        else:
            out = model(rt, k=args.max_people, thresh=args.det_thresh)
        pel_pred = centre_to_metres(ds, out["centre_idx"]) + out["pelvis_delta"]
        present = batch["present"]
        B = rt.shape[0]
        for b in range(B):
            sel = (out["batch_idx"] == b).nonzero(as_tuple=True)[0]
            gt_p = present[b].nonzero(as_tuple=True)[0]
            for g in gt_p:
                n_gt_bin[range_bin(float(batch["pelvis"][b, g, :2].norm()))] += 1
            if len(sel) == 0:
                n_unmatched += len(gt_p)
                continue
            gxy = batch["pelvis"][b, gt_p, :2].numpy()
            pxy = pel_pred[sel, :2].cpu().numpy()
            cost = np.linalg.norm(gxy[:, None] - pxy[None], axis=2)
            if args.model in ORACLE_MODELS:
                gi = pi = np.arange(len(gt_p))
                ok = np.ones(len(gt_p), bool)
            else:
                gi, pi = linear_sum_assignment(cost)
                ok = cost[gi, pi] <= args.match_m
            n_unmatched += len(gt_p) - int(ok.sum())
            n_extra += len(sel) - int(ok.sum())
            for g, q in zip(gi[ok], pi[ok]):
                p = int(gt_p[g])
                n_hit_bin[range_bin(float(batch["pelvis"][b, p, :2].norm()))] += 1
                s = sel[q]
                e = ds.entry_of[batch["clip_name"][b]]
                gpel = batch["pelvis"][b, p]
                rng = float(gpel[:2].norm())
                rows.append(dict(clip=batch["clip_name"][b], frame=int(batch["radar_frame_index"][b]),
                                 person=ds.slot_names(e)[p], slot=p, n_people=int(batch["n_people"][b]),
                                 range_m=round(rng, 3), range_bin=range_bin(rng),
                                 pred=(out["betas"][s], out["pose_body"][s], out["root_orient"][s], pel_pred[s]),
                                 gt=(batch["betas"][b, p].cuda(), batch["pose_body"][b, p].cuda(),
                                     batch["root_orient"][b, p].cuda(), batch["pelvis"][b, p].cuda())))
    for i in range(0, len(rows), 256):
        chunk = rows[i:i + 256]
        pv, pj = model.mesh(*[torch.stack([r["pred"][k] for r in chunk]) for k in range(4)])
        gv, gj = model.mesh(*[torch.stack([r["gt"][k] for r in chunk]) for k in range(4)])
        V = (pv - gv).norm(dim=2).mean(1) * 100
        S = (pj - gj).norm(dim=2).mean(1) * 100
        PAS = (procrustes(pj, gj) - gj).norm(dim=2).mean(1) * 100
        pp = torch.stack([r["pred"][1] for r in chunk]).view(-1, 21, 3)
        gp = torch.stack([r["gt"][1] for r in chunk]).view(-1, 21, 3)
        Q = rot_angle_deg(pp[:, [j - 1 for j in Q_JOINTS]], gp[:, [j - 1 for j in Q_JOINTS]]).mean(1)
        T = (torch.stack([r["pred"][3] for r in chunk]) - torch.stack([r["gt"][3] for r in chunk])).norm(dim=1) * 100
        pr = torch.cat([torch.stack([r["pred"][2] for r in chunk]).view(-1, 1, 3), pp], 1)
        gr = torch.cat([torch.stack([r["gt"][2] for r in chunk]).view(-1, 1, 3), gp], 1)
        R = rot_angle_deg(pr, gr).mean(1)
        pp3 = torch.stack([r["pred"][3] for r in chunk]).tolist()
        gp3 = torch.stack([r["gt"][3] for r in chunk]).tolist()
        for r, v, s, pa, q, t, rr, a, g in zip(chunk, V.tolist(), S.tolist(), PAS.tolist(), Q.tolist(), T.tolist(),
                                               R.tolist(), pp3, gp3):
            r.update(V=v, S=s, PA_S=pa, Q=q, T=t, R=rr)
            r.update({f"pred_{c}": round(x, 4) for c, x in zip("xyz", a)})
            r.update({f"gt_{c}": round(x, 4) for c, x in zip("xyz", g)})
            del r["pred"], r["gt"]
    model.train()

    def agg(rs):
        return {m: float(np.mean([r[m] for r in rs])) for m in ("V", "S", "PA_S", "Q", "T", "R")} | {"n": len(rs)} if rs else {}
    summary = {"all": agg(rows), "n_unmatched_gt": n_unmatched, "n_extra_pred": n_extra,
               "recall_by_range_bin": {k: n_hit_bin[k] / n for k, n in sorted(n_gt_bin.items())}}
    for key in ("person", "n_people", "range_bin", "clip"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        summary[f"by_{key}"] = {g: agg(rs) for g, rs in sorted(groups.items())}
    return summary, rows


@torch.no_grad()
def snapshot(model, ds, idxs, rgb, rig, path, args):
    model.eval()
    fig, axs = plt.subplots(len(idxs), 2, figsize=(14, 4.6 * len(idxs)), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1, 1.6]))
    g = ds.grid
    for row, i in enumerate(idxs):
        s = ds[i]
        rt = s["rt"][None].cuda()
        if args.model in ORACLE_MODELS:
            gp0 = s["present"].nonzero(as_tuple=True)[0]
            out = model.forward_oracle(rt, s["pelvis_idx"][gp0, :2].cuda(), torch.zeros_like(gp0).cuda())
        else:
            out = model(rt, k=args.max_people, thresh=args.det_thresh)
        pel = centre_to_metres(ds, out["centre_idx"]) + out["pelvis_delta"]
        pv, _ = model.mesh(out["betas"], out["pose_body"], out["root_orient"], pel)
        gp = s["present"].nonzero(as_tuple=True)[0]
        gv, _ = model.mesh(s["betas"][gp].cuda(), s["pose_body"][gp].cuda(), s["root_orient"][gp].cuda(),
                           s["pelvis"][gp].cuda())
        ax = axs[row, 0]
        heat = torch.sigmoid(out["heat"])[0, 0].cpu().numpy()
        bev = s["rt"][-1].numpy().max(2).T
        ax.imshow(bev, origin="lower", extent=[*g.bounds["x"], *g.bounds["y"]], cmap="gray", aspect="equal")
        ax.imshow(heat.T, origin="lower", extent=[*g.bounds["x"], *g.bounds["y"]], cmap="hot", alpha=0.45,
                  vmin=0, vmax=1, aspect="equal")
        gpel = s["pelvis"][gp].numpy()
        ax.scatter(gpel[:, 0], gpel[:, 1], c="lime", marker="x", s=90, label="GT pelvis")
        pp = pel.cpu().numpy()
        ax.scatter(pp[:, 0], pp[:, 1], facecolors="none", edgecolors="cyan", s=110, label="pred pelvis")
        ax.set_xlim(-3, 3); ax.set_ylim(2, 6)
        ax.set_title(f"{s['clip_name']} radar {s['radar_frame_index']}: RT top + heatmap", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax = axs[row, 1]
        if rgb[row] is not None:
            img, K = rgb[row]
            ax.imshow(img)
            for verts, c, lab in ((gv, "lime", "GT"), (pv, "red", "pred")):
                for k, v in enumerate(verts.cpu().numpy()):
                    uv = _project_to_rgb_frame(rig.radar_to_cam_points(v[::4]), K)
                    ax.scatter(uv[:, 0], uv[:, 1], s=0.2, c=c, alpha=0.5, label=lab if k == 0 else None)
            ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
            ax.legend(fontsize=7, markerscale=20)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)
    model.train()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest.json")
    ap.add_argument("--damage-csv", default=None, help="CSV of radar frames with packet loss to skip")
    ap.add_argument("--train-stride", type=int, default=1,
                    help="keep every n-th usable training frame (val / test always use every frame)")
    ap.add_argument("--grid-config", default="configs/rt_grid.yaml")
    ap.add_argument("--rig", default="configs/rig_extrinsic.yaml")
    ap.add_argument("--smplx-neutral", default="body_models/smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--position", default="mesh_fit", help="which GT pelvis estimate is the target")
    ap.add_argument("--train-folds", default="0")
    ap.add_argument("--val-folds", default="1")
    ap.add_argument("--test-folds", default="2")
    ap.add_argument("--only-clips", nargs="*", default=None, help="restrict every split to these clips (smoke tests)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--early-stop", type=int, default=15,
                    help="stop when val V has not improved for this many epochs (0 = never)")
    ap.add_argument("--min-delta", type=float, default=0.0,
                    help="minimum val improvement (cm) for early stopping")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-decay-step", type=int, default=5)
    ap.add_argument("--lr-decay-gamma", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--clip-grad", type=float, default=10.0)
    ap.add_argument("--jitter", type=float, default=2.0, help="training crop jitter, RT cells (~5 cm each)")
    ap.add_argument("--max-people", type=int, default=3)
    ap.add_argument("--det-thresh", type=float, default=0.3)
    ap.add_argument("--match-m", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=None, help="stop each epoch after this many steps (smoke tests)")
    ap.add_argument("--val-batches", type=int, default=None, help="evaluate only this many val batches per epoch")
    ap.add_argument("--n-vis", type=int, default=4)
    ap.add_argument("--exp-dir", default=None)
    for k, v in dict(heat=1.0, offset=1.0, betas=0.3, pose=15.0, root=1.0, pelvis=10.0).items():
        ap.add_argument(f"--w-{k}", type=float, default=v)
    ap.add_argument("--fill-holes", type=int, default=0,
                    help="fill empty RT voxels (polar->Cartesian scatter holes, worse far away) with the 3x3x3 "
                         "neighbour max, this many times")
    ap.add_argument("--seed", type=int, default=42, help="random seed (torch, numpy), the same for every run")
    ap.add_argument("--model", choices=["multi", "rtmesh_oracle", *BASELINES], default="multi",
                    help="multi = ours; rtmesh_oracle = RT-Mesh cropped at each GT person; others = baselines")
    ap.add_argument("--exclude-flagged", default=None, metavar="ROWS_CSV",
                    help="gt_quality.py rows (run with --step 1): drop every frame where any person is flagged, "
                         "in train, val and test")
    ap.add_argument("--eval-only", default=None, metavar="SUFFIX",
                    help="skip training; evaluate <exp-dir>/best_model.pth on the test split")
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    exp = args.exp_dir or f"experiments/multi_{datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(os.path.join(exp, "vis"), exist_ok=True)
    if args.eval_only is None:
        with open(os.path.join(exp, "run_config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
    else:
        args.epochs = 0
    print("[train_multi] experiment dir:", exp)

    grid, rig = load_grid_config(args.grid_config), load_rig_extrinsic(args.rig)
    damaged = load_damaged_frames(args.damage_csv)
    manifest = load_manifest(args.manifest)
    if args.only_clips:
        manifest = [e for e in manifest if e.clip_name in set(args.only_clips)]
    folds = lambda s: {int(x) for x in s.split(",") if x != ""}
    split = {name: [e for e in manifest if e.fold in folds(getattr(args, f"{name}_folds"))]
             for name in ("train", "val", "test")}
    exclude = defaultdict(set)
    if args.exclude_flagged:
        with open(args.exclude_flagged) as f:
            for r in csv.DictReader(f):
                if r["flag"] == "True":
                    exclude[r["clip"]].add(int(r["frame"]))
        print(f"[train_multi] excluding {sum(map(len, exclude.values()))} flagged frames")
    mk = lambda es, st: MultiPersonRadarDataset(es, grid, rig, position=args.position, damaged=damaged,
                                                frame_stride=st, exclude=exclude) if es else None
    ds = {k: mk(v, args.train_stride if k == "train" else 1) for k, v in split.items()}
    for k, d in ds.items():
        if d is not None:
            d.entry_of = {e.clip_name: e for e in split[k]}
    for k, d in ds.items():
        if d is not None:
            print(f"[train_multi] {k}: {len(split[k])} clips, {len(d)} frames, dropped {d.dropped}")
    loader = {k: DataLoader(d, batch_size=args.batch_size, shuffle=(k == "train"), num_workers=args.num_workers,
                            pin_memory=True, drop_last=(k == "train"), persistent_workers=args.num_workers > 0)
              for k, d in ds.items() if d is not None}

    if args.model in BASELINES:
        model = BASELINES[args.model](args.smplx_neutral, grid).cuda()
    else:
        model = (MultiPersonRTMesh if args.model == "multi" else RTMeshSingle).from_config(args, grid).cuda()
    step_fn = {"multi": train_step, "rtmesh_oracle": train_step_oracle,
               "retr_multi": train_step_retr, **{m: train_step_person for m in ORACLE_BASELINES}}[args.model]
    decay = [p for n, p in model.named_parameters() if p.requires_grad and not (n.endswith(".bias") or "norm" in n.lower())]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and (n.endswith(".bias") or "norm" in n.lower())]
    opt = torch.optim.Adam([{"params": decay, "weight_decay": args.weight_decay},
                            {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_decay_step, args.lr_decay_gamma)
    w = {k: getattr(args, f"w_{k}") for k in ("heat", "offset", "betas", "pose", "root", "pelvis")}

    vis_ds = ds["val"] or ds["train"] or ds["test"]
    vis_idx = list(np.linspace(0, len(vis_ds) - 1, args.n_vis).astype(int))
    vis_rgb = [fetch_vis_rgb_frame(*vis_ds.index[i]) for i in vis_idx]

    best, since_best = float("inf"), 0
    log_path = os.path.join(exp, "train_log.jsonl")
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums, n = defaultdict(float), 0
        bar = tqdm(loader["train"], desc=f"train e{epoch}")
        for step, batch in enumerate(bar):
            if args.max_steps and step >= args.max_steps:
                break
            loss, parts = step_fn(model, batch, ds["train"], args, w)
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            if not torch.isfinite(gn):
                print("[train_multi] non-finite gradient, step skipped")
                continue
            opt.step()
            n += 1
            for k, v in parts.items():
                sums[k] += v
            sums["total"] += float(loss.detach())
            bar.set_postfix({k: f"{v / n:.3f}" for k, v in sums.items()})
        sched.step()
        rec = {"epoch": epoch, "lr": sched.get_last_lr()[0], "train": {k: v / max(n, 1) for k, v in sums.items()}}
        if "val" in loader:
            summ, _ = evaluate(model, loader["val"], ds["val"], args, args.val_batches)
            rec["val"] = {k: summ[k] for k in ("all", "n_unmatched_gt", "n_extra_pred", "by_person", "by_n_people")}
            score = summ["all"].get("V", float("inf"))
            print(f"[train_multi] e{epoch} val all {summ['all']} unmatched {summ['n_unmatched_gt']} "
                  f"extra {summ['n_extra_pred']}")
        else:
            score = rec["train"]["total"]
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        plot_curves(exp)
        if vis_idx:
            snapshot(model, vis_ds, vis_idx, vis_rgb, rig, os.path.join(exp, "vis", f"epoch_{epoch:03d}.png"), args)
        torch.save(model.state_dict(), os.path.join(exp, "last_model.pth"))
        if score < best - args.min_delta:
            since_best = 0
        else:
            since_best += 1
        if score < best:
            best = score
            torch.save(model.state_dict(), os.path.join(exp, "best_model.pth"))
            print(f"[train_multi] e{epoch}: best so far ({score:.2f}) saved")
        if args.early_stop and since_best >= args.early_stop:
            print(f"[train_multi] no improvement for {since_best} epochs; early stop at epoch {epoch}")
            break

    if "test" in loader:
        ckpt = os.path.join(exp, "best_model.pth")
        if not os.path.isfile(ckpt):
            print("[train_multi] no best model (no validation detections); testing the last model")
            ckpt = os.path.join(exp, "last_model.pth")
        model.load_state_dict(torch.load(ckpt, map_location="cuda"))
        summ, rows = evaluate(model, loader["test"], ds["test"], args)
        sfx = args.eval_only or ""
        with open(os.path.join(exp, f"test_metrics{sfx}.json"), "w") as f:
            json.dump(summ, f, indent=2, ensure_ascii=False)
        with open(os.path.join(exp, f"test_rows{sfx}.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])) if rows else None
            if wr:
                wr.writeheader(); wr.writerows(rows)
        print("[train_multi] test", json.dumps({k: summ[k] for k in ("all", "by_person", "by_n_people", "by_range_bin")},
                                                indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
