"""Clip manifest entries and radar-to-camera frame lookup."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

_FRAME_MAP_CACHE: dict = {}


def rgb_frame_for(entry: "ClipManifestEntry", radar_frame_idx: int) -> Optional[int]:
    """Camera frame paired with this radar frame by the clip's rgb_frame_map (None = not paired)."""
    if entry.rgb_frame_map not in _FRAME_MAP_CACHE:
        with open(entry.rgb_frame_map, "r", encoding="utf-8") as f:
            _FRAME_MAP_CACHE[entry.rgb_frame_map] = {int(k): int(v) for k, v in json.load(f).items()}
    return _FRAME_MAP_CACHE[entry.rgb_frame_map].get(radar_frame_idx)


@dataclass
class ClipManifestEntry:
    """One captured clip's worth of preprocessed data."""

    clip_name: str
    fold: int
    radar_processed_dir: str
    rgb_gt_dir: str
    radar_start_frame: int
    radar_end_frame: int
    rgb_frame_map: str
    rgb_video_path: Optional[str] = None


def load_manifest(path: str):
    """manifest.json (list of ClipManifestEntry dicts) -> list of ClipManifestEntry."""
    with open(path) as f:
        raw = json.load(f)
    return [ClipManifestEntry(**entry) for entry in raw]


def _project_to_rgb_frame(vertices, K):
    z = vertices[:, 2]
    u = K[0, 0] * vertices[:, 0] / z + K[0, 2]
    v = K[1, 1] * vertices[:, 1] / z + K[1, 2]
    return np.stack([u, v], axis=1)


def fetch_vis_rgb_frame(entry: ClipManifestEntry, radar_frame_idx: int):
    import cv2

    if not entry.rgb_video_path:
        return None
    rgb_idx = rgb_frame_for(entry, radar_frame_idx)
    if rgb_idx is None:
        return None
    cap = cv2.VideoCapture(entry.rgb_video_path)
    if not cap.isOpened():
        print(f"[vis] WARNING: could not open {entry.rgb_video_path} for vis overlay; skipping")
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, rgb_idx)
        ok, frame_bgr = cap.read()
    finally:
        cap.release()
    if not ok:
        print(f"[vis] WARNING: could not read frame {rgb_idx} from {entry.rgb_video_path}; skipping vis overlay")
        return None
    K = np.loadtxt(os.path.join(os.path.dirname(entry.rgb_video_path), "camera_matrix.csv"), delimiter=",")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), K
