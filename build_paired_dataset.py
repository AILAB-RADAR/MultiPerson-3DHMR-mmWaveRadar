"""Build the paired dataset: radar tensor, radar-camera sync, pseudo-GT meshes and manifest for every clip."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import yaml

ROOT = "."

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_code.coord_frame import load_rig_extrinsic
from dataset_code.manifest import ClipManifestEntry
from preprocessing import radar_io
from preprocessing.clip_sync import load_camera_times, plot_sync, radar_start_epoch, sync_clip
from preprocessing.rt_grid import load_grid_config


def run(cmd: list, **kwargs):
    print(f"[build_paired_dataset] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kwargs)


def rt_step(clip, args):
    """Step 1 for one clip; skipped when every radar frame already has an RT file."""
    hw = radar_io.resolve_hw_config(clip["radar_session_dir"], args.hw_config)
    n = radar_io.count_actual_frames(hw)
    out = os.path.join(args.out, "radar", clip["name"])
    have = set(os.listdir(out)) if os.path.isdir(out) else set()
    if all(f"frame_{i:06d}.npz" in have for i in range(n)):
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    run([sys.executable, "-m", "preprocessing.build_dataset", "--session", clip["radar_session_dir"],
         "--hw-config", args.hw_config, "--grid-config", args.grid_config, "--out", out],
        stdout=subprocess.DEVNULL, env=env)


def sync_step(clip, args, rig, grid):
    """Step 2 for one clip -> path of its frame map (reused if it already exists)."""
    name, sync_dir = clip["name"], os.path.join(args.out, "sync")
    map_path = os.path.join(sync_dir, f"{name}_frame_map.json")
    if os.path.exists(map_path):
        return map_path
    os.makedirs(sync_dir, exist_ok=True)
    hw = radar_io.resolve_hw_config(clip["radar_session_dir"], args.hw_config)
    rgb_dir = clip["rgb_dir"]
    cam = load_camera_times(os.path.join(rgb_dir, "frames.csv"))
    K = np.loadtxt(os.path.join(rgb_dir, "camera_matrix.csv"), delimiter=",")
    res, curves = sync_clip(os.path.join(args.out, "radar", name), radar_io.count_actual_frames(hw),
                            hw.frame_periodicity_ms / 1000.0, cam, os.path.join(rgb_dir, "depth"), K, rig, grid,
                            radar_start=radar_start_epoch(clip["radar_session_dir"], args.tz_hours),
                            walk_out=bool(clip.get("walk_out", False)), fixed_lag_s=clip.get("sync_lag_s"))
    for f in res.fits:
        print(f"[build_paired_dataset] {name} sync {f.name}: lag {f.lag:+.3f} s, |diff| {f.cost * 100:.1f} cm")
    plot_sync(os.path.join(sync_dir, f"{name}_sync.png"), name, res, curves)
    with open(os.path.join(sync_dir, f"{name}_sync.json"), "w") as f:
        json.dump(dict(coarse=res.coarse, drift_ms_per_min=res.drift_s_per_min * 1000, paired=len(res.frame_map),
                       fits=[{k: v for k, v in dataclasses.asdict(w).items() if k not in ("lags", "costs")}
                             for w in res.fits]), f, indent=2)
    with open(map_path, "w") as f:
        json.dump({str(k): v for k, v in res.frame_map.items()}, f)
    return map_path


def _sync_worker(clip, args):
    """sync_step in a worker process (loads its own rig/grid)."""
    import matplotlib
    matplotlib.use("Agg")
    return sync_step(clip, args, load_rig_extrinsic(args.rig), load_grid_config(args.grid_config))


def gt_radar_frames(clip, args, map_path):
    with open(map_path) as f:
        fmap = {int(k): int(v) for k, v in json.load(f).items()}
    with open(map_path.replace("_frame_map.json", "_sync.json")) as f:
        fit = json.load(f)["fits"][0]
    hw = radar_io.resolve_hw_config(clip["radar_session_dir"], args.hw_config)
    if clip.get("walk_out"):
        t_end = 0.0
    else:
        t_end = fit["t1"] if fit["name"] == "walk-in" else args.walkin_s
    first = int(np.ceil(t_end / (hw.frame_periodicity_ms / 1000.0)))
    return {k: v for k, v in fmap.items() if k >= first}


def gt_step(clip, args, map_path):
    """Step 3 for one clip: Multi-HMR on the camera frames of the radar frames gt_radar_frames keeps."""
    out = os.path.join(args.out, "rgb_gt", clip["name"])
    frames = sorted(set(gt_radar_frames(clip, args, map_path).values()))
    frames_file = os.path.join(args.out, "sync", f"{clip['name']}_camera_frames.json")
    with open(frames_file, "w") as f:
        json.dump(frames, f)
    cmd = [args.hmr_python, "scripts/rgb_to_hmr_npz.py", "--rgb-dir", clip["rgb_dir"],
           "--frames-file", frames_file, "--out", out, "--multihmr-dir", args.multihmr_dir, "--skip-existing"]
    if "split_x" in clip:
        cmd += ["--split-x=" + ",".join(str(v) for v in clip["split_x"])]
    run((["xvfb-run", "-a"] if args.xvfb else []) + cmd)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="YAML sessions config, see module docstring")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "processed"))
    ap.add_argument("--manifest-out", default=os.path.join(ROOT, "data", "manifest.json"))
    ap.add_argument("--hw-config", default="configs/radar_iwr6843isk.yaml")
    ap.add_argument("--grid-config", default="configs/rt_grid.yaml")
    ap.add_argument("--rig", default="configs/rig_extrinsic.yaml")
    ap.add_argument("--tz-hours", type=float, default=9.0, help="radar laptop's UTC offset (its log times are local)")
    ap.add_argument("--rt-jobs", type=int, default=8,
                    help="clips processed in parallel for the RT step (one CPU each)")
    ap.add_argument("--sync-jobs", type=int, default=8, help="clips synced in parallel (CPU, reads depth PNGs)")
    ap.add_argument("--steps", default="rt,sync,gt", help="comma list of steps to run: rt, sync, gt "
                    "(gt also writes the manifest)")
    ap.add_argument("--hmr-python", default=".venv-hmr/bin/python",
                    help="Python with Multi-HMR's own deps (torch/pyrender/smplx)")
    ap.add_argument("--multihmr-dir", default="third_party/multi-hmr")
    ap.add_argument("--no-xvfb", dest="xvfb", action="store_false", help="don't wrap Multi-HMR in xvfb-run -a")
    ap.add_argument("--gt-jobs", type=int, default=2, help="Multi-HMR processes at once (they share the GPU)")
    ap.add_argument("--walkin-s", type=float, default=8.0,
                    help="radar seconds skipped for GT when the clip has no walk-in fit (timestamp-only sync)")
    args = ap.parse_args()
    args.hmr_python = os.path.abspath(args.hmr_python)

    with open(args.sessions) as f:
        clips = yaml.safe_load(f)["clips"]
    rig, grid = load_rig_extrinsic(args.rig), load_grid_config(args.grid_config)
    failures = {}

    steps = set(args.steps.split(","))
    if "rt" in steps:
        print(f"[build_paired_dataset] step 1: RT for {len(clips)} clip(s), {args.rt_jobs} at a time")
        with ThreadPoolExecutor(args.rt_jobs) as pool:
            futures = {c["name"]: pool.submit(rt_step, c, args) for c in clips}
        for name, fut in futures.items():
            if fut.exception() is not None:
                failures[name] = f"RT: {fut.exception()}"
    cam_clips = [c for c in clips if c.get("rgb_dir") and c["name"] not in failures]
    if "sync" in steps:
        print(f"[build_paired_dataset] step 2: sync for {len(cam_clips)} clip(s), {args.sync_jobs} at a time")
        with ProcessPoolExecutor(args.sync_jobs) as pool:
            futures = {c["name"]: pool.submit(_sync_worker, c, args) for c in cam_clips}
        for name, fut in futures.items():
            if fut.exception() is not None:
                print(f"[build_paired_dataset] FAILED sync '{name}': {fut.exception()}")
                failures[name] = f"sync: {fut.exception()}"
    if "gt" not in steps:
        if failures:
            print(f"[build_paired_dataset] {len(failures)} clip(s) FAILED:")
            for name, err in failures.items():
                print(f"  - {name}: {err}")
        return

    todo = [c for c in cam_clips if c["name"] not in failures]
    print(f"[build_paired_dataset] step 3: GT for {len(todo)} clip(s), {args.gt_jobs} at a time")

    def one(clip):
        map_path = sync_step(clip, args, rig, grid)
        return map_path, gt_step(clip, args, map_path)

    with ThreadPoolExecutor(args.gt_jobs) as pool:
        futures = {c["name"]: pool.submit(one, c) for c in todo}
    manifest = []
    for clip in todo:
        name = clip["name"]
        try:
            map_path, gt_dir = futures[name].result()
            radar_frames = list(gt_radar_frames(clip, args, map_path))
            manifest.append(ClipManifestEntry(
                clip_name=name, fold=clip["fold"],
                radar_processed_dir=os.path.join(args.out, "radar", name), rgb_gt_dir=gt_dir,
                radar_start_frame=min(radar_frames), radar_end_frame=max(radar_frames),
                rgb_frame_map=map_path, rgb_video_path=os.path.join(clip["rgb_dir"], "color.mp4"),
            ))
        except Exception as e:
            print(f"[build_paired_dataset] FAILED clip '{name}': {e}")
            failures[name] = str(e)

    os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
    with open(args.manifest_out, "w") as f:
        json.dump([dataclasses.asdict(e) for e in manifest], f, indent=2)
    print(f"\n[build_paired_dataset] wrote {len(manifest)} clip(s) to {args.manifest_out}")
    if failures:
        print(f"[build_paired_dataset] {len(failures)} clip(s) FAILED and were left out:")
        for name, err in failures.items():
            print(f"  - {name}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
