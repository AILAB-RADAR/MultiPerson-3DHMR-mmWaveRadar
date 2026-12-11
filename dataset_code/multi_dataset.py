"""Multi-person (1-3) dataset: radar tensor windows paired with per-person pseudo-GT meshes."""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_code.coord_frame import RigExtrinsic
from dataset_code.manifest import ClipManifestEntry, rgb_frame_for
from preprocessing.rt_grid import RtGridConfig, decompress_sparse

PERSONS = ("A", "B", "C")
MAX_PEOPLE = 3
POSITIONS = ("mesh_fit", "torso_med", "pelvis_px", "multihmr", "final")


def load_damaged_frames(csv_path: Optional[str]) -> Dict[str, Set[int]]:
    out: Dict[str, Set[int]] = {}
    if not csv_path:
        return out
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["clip"]] = {int(x) for x in row["damaged_frames"].split()}
    return out


def present_table(gt_dir: str) -> Dict[int, List[bool]]:
    """{camera frame: [A present, B present]} for every GT file of a clip (cached)."""
    files = sorted(f for f in os.listdir(gt_dir) if f.startswith("frame_") and f.endswith(".npz"))
    cache = os.path.join(gt_dir, "_present.json")
    if os.path.exists(cache):
        with open(cache) as f:
            c = json.load(f)
        if c.get("n_files") == len(files):
            return {int(k): v for k, v in c["present"].items()}
    table = {}
    for name in files:
        with np.load(os.path.join(gt_dir, name)) as z:
            table[int(name[6:12])] = [bool(v) for v in z["present"]] if "present" in z else []
    try:
        with open(cache, "w") as f:
            json.dump({"n_files": len(files), "present": table}, f)
    except OSError:
        pass
    return table


class MultiPersonRadarDataset(Dataset):
    def __init__(self, manifest: List[ClipManifestEntry], grid: RtGridConfig, rig: RigExtrinsic,
                 T: int = 4, input_log_norm: Optional[Tuple[float, float]] = (20.0, 10.0),
                 position: str = "mesh_fit", damaged: Optional[Dict[str, Set[int]]] = None,
                 expected_people: Optional[int] = None, frame_stride: int = 1,
                 exclude: Optional[Dict[str, Set[int]]] = None):
        """expected_people: None = every slot of the clip's GT files must be present."""
        if position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}")
        self.grid, self.rig, self.T = grid, rig, T
        self.shape = tuple(grid.shape)
        self.input_log_norm, self.position = input_log_norm, position
        self.origin = np.array([grid.bounds[a][0] for a in "xyz"], np.float64)
        self.pitch = np.array([(grid.bounds[a][1] - grid.bounds[a][0]) / (n - 1)
                               for a, n in zip("xyz", self.shape)], np.float64)
        damaged = damaged or {}
        self.index: List[Tuple[ClipManifestEntry, int]] = []
        exclude = exclude or {}
        self.dropped = dict(no_pair=0, missing_person=0, damaged=0, gt_flagged=0)
        for e in manifest:
            table = present_table(e.rgb_gt_dir)
            bad = damaged.get(e.clip_name, set())
            for n in range(e.radar_start_frame, e.radar_end_frame + 1):
                cam = rgb_frame_for(e, n)
                if cam is None or cam not in table:
                    self.dropped["no_pair"] += 1
                    continue
                if not table[cam] or sum(table[cam]) < (expected_people or len(table[cam])):
                    self.dropped["missing_person"] += 1
                    continue
                if any(k in bad for k in range(n - T + 1, n + 1)):
                    self.dropped["damaged"] += 1
                    continue
                if n in exclude.get(e.clip_name, ()):
                    self.dropped["gt_flagged"] += 1
                    continue
                self.index.append((e, n))
        if frame_stride > 1:
            self.index = self.index[::frame_stride]
        if not self.index:
            raise ValueError("MultiPersonRadarDataset: no usable frame in this manifest")

    def slot_names(self, e: ClipManifestEntry) -> List[str]:
        """Who is in each slot of a clip: the `people` saved by refine_gt.py (1107), else A/B/C (1012)."""
        if not hasattr(self, "_names"):
            self._names = {}
        if e.clip_name not in self._names:
            f = next(f for f in sorted(os.listdir(e.rgb_gt_dir)) if f.startswith("frame_") and f.endswith(".npz"))
            with np.load(os.path.join(e.rgb_gt_dir, f)) as z:
                names = [x.decode() if isinstance(x, bytes) else str(x) for x in z["people"]] if "people" in z \
                    else list(PERSONS[:len(z["present"])])
            self._names[e.clip_name] = names
        return self._names[e.clip_name]

    def __len__(self):
        return len(self.index)

    def to_index(self, p_radar: np.ndarray) -> np.ndarray:
        """Radar-frame metres -> fractional RT-grid indices (x, y, z)."""
        return (p_radar - self.origin) / self.pitch

    def to_metres(self, idx: np.ndarray) -> np.ndarray:
        return idx * self.pitch + self.origin

    def _rt(self, e: ClipManifestEntry, n: int) -> np.ndarray:
        frames = []
        for k in range(n - self.T + 1, n + 1):
            k = max(k, e.radar_start_frame)
            with np.load(os.path.join(e.radar_processed_dir, f"frame_{k:06d}.npz")) as z:
                frames.append(z["rt_dense"].astype(np.float32) if "rt_dense" in z
                              else decompress_sparse(z["rt_sparse"], self.shape))
        rt = np.stack(frames)
        if self.input_log_norm is not None:
            floor, span = self.input_log_norm
            rt = np.maximum(np.log1p(rt) - floor, 0.0) / span
        return rt

    def gt(self, e: ClipManifestEntry, n: int) -> dict:
        """The GT of radar frame n, radar frame, numpy (also used by evaluation / plots)."""
        with np.load(os.path.join(e.rgb_gt_dir, f"frame_{rgb_frame_for(e, n):06d}.npz")) as z:
            n_slot = len(z["present"])
            pad = lambda a: np.concatenate([a, np.zeros((MAX_PEOPLE - n_slot,) + a.shape[1:], a.dtype)])
            present = pad(z["present"].astype(bool))
            trans = z[f"trans_{self.position}"].astype(np.float64)
            fallback = z["trans"].astype(np.float64)
            out = dict(present=present, betas=pad(z["betas"].astype(np.float32)[:, :10]),
                       pose_body=pad(z["pose_body"].astype(np.float32)),
                       root_orient=np.zeros((MAX_PEOPLE, 3), np.float32),
                       pelvis=np.zeros((MAX_PEOPLE, 3), np.float32), n_people=np.int64(n_slot))
            root_cam = z["root_orient"].astype(np.float32)
        for p in range(n_slot):
            if not present[p]:
                continue
            t = trans[p] if np.all(np.isfinite(trans[p])) else fallback[p]
            out["pelvis"][p] = self.rig.cam_to_radar_points(t[None])[0]
            out["root_orient"][p] = self.rig.cam_to_radar_rotvec(root_cam[p])
        out["pelvis_idx"] = self.to_index(out["pelvis"].astype(np.float64)).astype(np.float32)
        return out

    def __getitem__(self, i: int):
        e, n = self.index[i]
        g = self.gt(e, n)
        item = {k: torch.from_numpy(np.asarray(v)) for k, v in g.items()}
        item["rt"] = torch.from_numpy(self._rt(e, n))
        item["clip_name"] = e.clip_name
        item["radar_frame_index"] = n
        return item
