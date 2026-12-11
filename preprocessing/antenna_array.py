"""Virtual antenna array geometry of the IWR6843ISK (TDM-MIMO)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import yaml


@dataclass
class VirtualArray:
    positions_d: np.ndarray
    tx_ids: List[int]
    rx_ids: List[int]
    phase_offset_rad: np.ndarray = None
    ref_freq_ghz: float = 60.0


def load_array_geometry(hw_config_yaml: str, tx_chirp_order: List[int],
                         num_rx: int) -> VirtualArray:
    with open(hw_config_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    arr_cfg = cfg["antenna_array"]
    tx_pos: Dict[int, Tuple[float, float]] = {
        int(k): tuple(v) for k, v in arr_cfg["tx_positions_d"].items()
    }
    rx_pos: Dict[int, Tuple[float, float]] = {
        int(k): tuple(v) for k, v in arr_cfg["rx_positions_d"].items()
    }

    tx_phase_deg = {int(k): float(v) for k, v in arr_cfg.get("tx_phase_offset_deg", {}).items()}

    positions = []
    tx_ids, rx_ids, phase_deg = [], [], []
    for tx in tx_chirp_order:
        tx_az, tx_el = tx_pos[tx]
        for rx in range(num_rx):
            rx_az, rx_el = rx_pos[rx]
            positions.append((tx_az + rx_az, tx_el + rx_el))
            tx_ids.append(tx)
            rx_ids.append(rx)
            phase_deg.append(tx_phase_deg.get(tx, 0.0))

    return VirtualArray(
        positions_d=np.asarray(positions, dtype=np.float64),
        tx_ids=tx_ids,
        rx_ids=rx_ids,
        phase_offset_rad=np.radians(np.asarray(phase_deg, dtype=np.float64)),
        ref_freq_ghz=float(arr_cfg.get("wavelength_ref_ghz", 60.0)),
    )


def steering_matrix(positions_d: np.ndarray, az_grid_rad: np.ndarray,
                     el_grid_rad: np.ndarray) -> np.ndarray:
    """Conventional-beamforming steering vectors for a half-wavelength-unit array."""
    az = az_grid_rad[:, None]
    el = el_grid_rad[None, :]
    sin_az_cos_el = np.sin(az) * np.cos(el)
    sin_el = np.broadcast_to(np.sin(el), sin_az_cos_el.shape)

    px = positions_d[:, 0][:, None, None]
    pz = positions_d[:, 1][:, None, None]
    phase = np.pi * (px * sin_az_cos_el[None] + pz * sin_el[None])
    return np.exp(1j * phase).astype(np.complex64)
