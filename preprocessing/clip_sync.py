"""Radar-camera frame pairing for one clip from timestamps and the walk-in."""
from __future__ import annotations

import csv
import datetime as dt
import glob
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from preprocessing.rt_grid import RtGridConfig

LOG_TIME_FORMATS = (
    (re.compile(r"^(\d{1,2}-\w{3}-\d{4} \d{2}:\d{2}:\d{2}): API:SensorStart"), "%d-%b-%Y %H:%M:%S"),
    (re.compile(r"Capture start time - (\w{3} \w{3} +\d{1,2} \d{2}:\d{2}:\d{2} \d{4})"), "%a %b %d %H:%M:%S %Y"),
)


def load_camera_times(frames_csv: str) -> np.ndarray:
    """Seconds since the epoch for every extracted colour frame (index = color.mp4 frame = depth/<idx>.png)."""
    with open(frames_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{frames_csv}: no frames")
    domains = {r["timestamp_domain"] for r in rows}
    if domains != {"global_time"}:
        raise ValueError(f"{frames_csv}: timestamp_domain {sorted(domains)}, need global_time "
                         "(RealSense recording)")
    idx = np.array([int(r["idx"]) for r in rows])
    if not np.array_equal(idx, np.arange(len(rows))):
        raise ValueError(f"{frames_csv}: idx column is not 0..N-1")
    return np.array([float(r["color_timestamp_ms"]) for r in rows]) / 1000.0


def radar_start_epoch(session_dir: str, tz_hours: float = 9.0) -> Optional[float]:
    for pattern, fmt in LOG_TIME_FORMATS:
        for path in sorted(glob.glob(os.path.join(session_dir, "*LogFile*"))):
            with open(path, errors="ignore") as f:
                hits = [m.group(1) for line in f for m in [pattern.search(line)] if m]
            if hits:
                t = dt.datetime.strptime(re.sub(" +", " ", hits[-1]), fmt)
                return t.replace(tzinfo=dt.timezone(dt.timedelta(hours=tz_hours))).timestamp()
    return None


def radar_range_curve(rt_dir: str, n_frames: int, grid: RtGridConfig,
                      max_abs_x: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    nx, ny = grid.shape[:2]
    xs, ys = [np.linspace(*grid.bounds[a], n) for a, n in zip("xy", (nx, ny))]
    bev = np.full((n_frames, nx, ny), np.nan, np.float32)
    for n in range(n_frames):
        path = os.path.join(rt_dir, f"frame_{n:06d}.npz")
        if not os.path.exists(path):
            continue
        with np.load(path) as z:
            s = z["rt_sparse"]
        b = np.zeros((nx, ny), np.float32)
        if len(s):
            np.maximum.at(b, (s[:, 0].astype(int), s[:, 1].astype(int)), s[:, 3].astype(np.float32))
        bev[n] = b
    bev[:, np.abs(xs) > max_abs_x] = 0
    with np.errstate(all="ignore"):
        moving = np.clip(bev - np.nanmedian(bev, axis=0), 0, None)
    rng, pw = np.full(n_frames, np.nan), np.full(n_frames, np.nan)
    ok = ~np.isnan(moving).all(axis=(1, 2))
    flat = np.nan_to_num(moving[ok]).reshape(ok.sum(), -1)
    k = flat.argmax(1)
    ix, iy = np.unravel_index(k, (nx, ny))
    rng[ok], pw[ok] = np.hypot(xs[ix], ys[iy]), flat[np.arange(len(k)), k]
    return rng, pw


def camera_range_curve(depth_dir: str, frames: np.ndarray, K: np.ndarray, rig, bg_frames: np.ndarray,
                       stride: int = 4, min_change_m: float = 0.25, noise_k: float = 4.0,
                       min_pixels: int = 150, z_band=(-0.8, 1.0), range_band=(1.0, 6.5),
                       pct: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    def read(i):
        d = np.asarray(Image.open(os.path.join(depth_dir, f"{i:06d}.png")), dtype=np.float32)[::stride, ::stride]
        return np.where(d > 0, d / 1000.0, np.nan)

    bg = np.stack([read(i) for i in bg_frames])
    with np.errstate(all="ignore"):
        bg_med = np.nanmedian(bg, axis=0)
        bg_std = 1.4826 * np.nanmedian(np.abs(bg - bg_med), axis=0)
    thr = np.maximum(min_change_m, noise_k * np.nan_to_num(bg_std, nan=0.0))
    bg_med = np.nan_to_num(bg_med, nan=np.inf)
    h, w = bg_med.shape
    v, u = np.mgrid[0:h, 0:w] * stride
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)

    rng, cnt = np.full(len(frames), np.nan), np.zeros(len(frames), int)
    for k, i in enumerate(frames):
        d = read(i)
        with np.errstate(invalid="ignore"):
            fg = d < bg_med - thr
        if fg.sum() < min_pixels:
            cnt[k] = fg.sum()
            continue
        p = rig.cam_to_radar_points((rays[fg] * d[fg, None]).astype(np.float64))
        r = np.hypot(p[:, 0], p[:, 1])
        ok = (p[:, 2] > z_band[0]) & (p[:, 2] < z_band[1]) & (r > range_band[0]) & (r < range_band[1])
        cnt[k] = ok.sum()
        if ok.sum() >= min_pixels:
            rng[k] = np.percentile(r[ok], pct)
    return rng, cnt


@dataclass
class WindowFit:
    name: str
    t0: float
    t1: float
    lag: float
    cost: float
    n: int
    lags: List[float] = field(default_factory=list)
    costs: List[float] = field(default_factory=list)


def fit_lag(t_radar, r_radar, t_cam, r_cam, t0, t1, search, step=0.01, name="", clip_m=0.5
            ) -> Optional[WindowFit]:
    sel = (t_radar >= t0) & (t_radar <= t1) & ~np.isnan(r_radar)
    okc = ~np.isnan(r_cam)
    if sel.sum() < 15 or okc.sum() < 15:
        return None
    lags = np.arange(search[0], search[1] + step / 2, step)
    costs = np.full(len(lags), np.nan)
    for k, lag in enumerate(lags):
        rc = np.interp(t_radar[sel] + lag, t_cam[okc], r_cam[okc], left=np.nan, right=np.nan)
        near = np.abs(np.interp(t_radar[sel] + lag, t_cam[okc], t_cam[okc]) - (t_radar[sel] + lag)) < 0.1
        e = np.abs(r_radar[sel] - rc)[near & ~np.isnan(rc)]
        if len(e) >= 15:
            costs[k] = np.mean(np.minimum(e, clip_m))
    if np.all(np.isnan(costs)):
        return None
    b = int(np.nanargmin(costs))
    return WindowFit(name, float(t0), float(t1), float(lags[b]), float(costs[b]), int(sel.sum()),
                     lags.tolist(), costs.tolist())


@dataclass
class SyncResult:
    radar_period_s: float
    camera_ref_epoch: float
    coarse: str
    fits: List[WindowFit]
    drift_s_per_min: float
    max_dt_s: float
    frame_map: Dict[int, int]

    def lag_at(self, t_radar: np.ndarray) -> np.ndarray:
        if len(self.fits) == 1 or self.fits[0].name == "both":
            return np.full(np.shape(t_radar), self.fits[0].lag, dtype=float)
        a, b = self.fits[0], self.fits[-1]
        ca, cb = (a.t0 + a.t1) / 2, (b.t0 + b.t1) / 2
        return a.lag + (b.lag - a.lag) * (t_radar - ca) / (cb - ca)


def presence_windows(t_cam, r_cam, window_s, min_run_s=0.5, margin_s=0.5, walk_out=False, near_m=2.0):
    valid = ~np.isnan(r_cam)
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    runs = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if t_cam[b - 1] - t_cam[a] >= min_run_s]
    if not runs:
        return []
    near = [a + int(np.flatnonzero(r_cam[a:b + 1] < near_m)[0]) for a, b in runs if np.any(r_cam[a:b + 1] < near_m)]
    first = near[0] if near else runs[0][0]
    t_in, t_out = t_cam[first], t_cam[runs[-1][1]]
    w_in = (t_in - margin_s, min(t_in + window_s, t_out))
    w_out = (max(t_out - window_s, t_in), t_out + margin_s)
    return [("walk-in", *w_in)] + ([("walk-out", *w_out)] if walk_out else [])


def sync_clip(rt_dir, n_radar, radar_period_s, cam_epoch, depth_dir, K, rig, grid, radar_start=None,
              empty_s=2.0, window_s=4.0, search_s=3.0, max_dt_s=0.02, drift_tol_s=0.07,
              min_pixels=150, curves=None, walk_out=False, fixed_lag_s=None):
    """Run the three steps for one clip."""
    if radar_start is not None:
        ref, coarse, search = radar_start, "radar_log", (-search_s, search_s)
    else:
        ref, coarse, search = cam_epoch[0], "camera_start", (-3 * search_s, 3 * search_s)
    t_cam = cam_epoch - ref
    t_radar = np.arange(n_radar) * radar_period_s
    if curves is None:
        r_radar, p_radar = radar_range_curve(rt_dir, n_radar, grid)
        span = (t_cam >= t_radar[0] + search[0] - 1) & (t_cam <= t_radar[-1] + search[1] + 1)
        frames = np.flatnonzero(span)
        bg_frames = np.flatnonzero(t_cam <= t_cam[0] + empty_s)
        r_c, c_c = camera_range_curve(depth_dir, frames, K, rig, bg_frames, min_pixels=min_pixels)
        r_cam, cnt = np.full(len(t_cam), np.nan), np.zeros(len(t_cam), int)
        r_cam[frames], cnt[frames] = r_c, c_c
        curves = dict(t_radar=t_radar, r_radar=r_radar, p_radar=p_radar, t_cam=t_cam, r_cam=r_cam, cnt=cnt)
    fits = []
    if fixed_lag_s is not None:
        fits.append(WindowFit("timestamp", float(t_radar[0]), float(t_radar[-1]), float(fixed_lag_s),
                              float("nan"), 0))
    for name, c0, c1 in ([] if fits else presence_windows(t_cam, curves["r_cam"], window_s, walk_out=walk_out)):
        mid = (search[0] + search[1]) / 2
        f = fit_lag(t_radar, curves["r_radar"], t_cam, curves["r_cam"], c0 - mid, c1 - mid, search, name=name)
        if f is not None:
            fits.append(f)
    if not fits:
        raise RuntimeError("no window could be fitted (nobody walked in/out, or no overlap)")
    drift = 0.0
    if len(fits) == 2:
        dt_min = ((fits[1].t0 + fits[1].t1) - (fits[0].t0 + fits[0].t1)) / 2 / 60
        drift = (fits[1].lag - fits[0].lag) / dt_min if dt_min > 0 else 0.0
        if abs(fits[1].lag - fits[0].lag) <= drift_tol_s:
            m = (fits[0].lag + fits[1].lag) / 2
            fits = [WindowFit("both", fits[0].t0, fits[1].t1, m, max(f.cost for f in fits),
                              sum(f.n for f in fits))] + fits
    res = SyncResult(radar_period_s, float(ref), coarse, fits, float(drift), max_dt_s, {})
    res.frame_map = pair_frames(t_radar, t_cam, res.lag_at(t_radar), max_dt_s)
    return res, curves


def pair_frames(t_radar, t_cam, lag, max_dt_s=0.02) -> Dict[int, int]:
    want = t_radar + lag
    j = np.clip(np.searchsorted(t_cam, want), 1, len(t_cam) - 1)
    j = np.where(np.abs(t_cam[j - 1] - want) <= np.abs(t_cam[j] - want), j - 1, j)
    good = np.abs(t_cam[j] - want) <= max_dt_s
    return {int(n): int(j[n]) for n in np.flatnonzero(good)}


def plot_sync(path, name, res, c):
    """Radar and camera range curves of one clip with the found lag."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw=dict(height_ratios=[2, 1]))
    a = axs[0]
    lag_cam = res.lag_at(c["t_cam"])
    a.plot(c["t_radar"], c["r_radar"], ".", ms=3, c="tab:blue", label="radar: range of strongest moving voxel")
    a.plot(c["t_cam"] - lag_cam, c["r_cam"], "-", lw=1.2, c="tab:orange",
           label="camera: nearest person's range (25th pct of changed depth pixels) (shifted by the found lag)")
    for f in res.fits:
        if f.name != "both":
            a.axvspan(f.t0, f.t1, color="gray", alpha=0.15)
            a.text(f.t0, 0.3, f"{f.name}: lag {f.lag:+.3f} s, |diff| {f.cost * 100:.1f} cm", fontsize=9)
    a.set_ylim(0, 8); a.set_xlabel("radar time (s from frame 0)"); a.set_ylabel("horizontal range (m)")
    a.legend(loc="upper right"); a.set_title(f"{name}: coarse = {res.coarse}, drift {res.drift_s_per_min * 1000:+.0f} ms/min, "
                                             f"{len(res.frame_map)} radar frames paired")
    b = axs[1]
    for f in res.fits:
        if f.lags:
            b.plot(f.lags, np.array(f.costs) * 100, label=f.name)
            b.axvline(f.lag, ls="--", lw=0.8)
    b.set_xlabel("lag (s): camera time = radar time + lag"); b.set_ylabel("mean clipped |diff| (cm)"); b.legend()
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)
