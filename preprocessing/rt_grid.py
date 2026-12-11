"""Radar tensor grid configuration and sparse compression."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import yaml


@dataclass
class RtGridConfig:
    shape: Tuple[int, int, int]
    bounds: dict
    compression_enabled: bool
    compression_mode: str
    threshold_k: float
    min_value: float


def load_grid_config(yaml_path: str) -> RtGridConfig:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    g = cfg["grid"]
    comp = cfg["compression"]
    return RtGridConfig(
        shape=tuple(g["shape"]),
        bounds=g["bounds"],
        compression_enabled=comp["enabled"],
        compression_mode=comp.get("mode", "nonzero"),
        threshold_k=comp["threshold_k"],
        min_value=comp["min_value"],
    )


def compress_nonzero(rt: np.ndarray) -> np.ndarray:
    """rt: dense (Nx,Ny,Nz) float array."""
    rt = np.nan_to_num(rt, nan=0.0)
    idx = np.argwhere(rt != 0)
    if idx.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    values = rt[idx[:, 0], idx[:, 1], idx[:, 2]]
    return np.concatenate([idx.astype(np.float32), values[:, None].astype(np.float32)], axis=1)


def compress_dense(rt: np.ndarray, threshold_k: float, min_value: float) -> np.ndarray:
    """rt: dense (Nx,Ny,Nz) float array."""
    thresh = max(rt.mean() + threshold_k * rt.std(), min_value)
    idx = np.argwhere(rt > thresh)
    if idx.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    values = rt[idx[:, 0], idx[:, 1], idx[:, 2]]
    return np.concatenate([idx.astype(np.float32), values[:, None].astype(np.float32)], axis=1)


def decompress_sparse(compressed: np.ndarray, shape) -> np.ndarray:
    """Inverse of compress_dense."""
    rt = np.zeros(shape, dtype=np.float32)
    if compressed.shape[0] == 0:
        return rt
    idx = compressed[:, :3].astype(np.int64)
    values = compressed[:, 3]
    rt[idx[:, 0], idx[:, 1], idx[:, 2]] = values
    return rt
