"""Signal chain: raw frame to a Cartesian radar tensor (range FFT, Doppler, beamforming)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .radar_io import HwConfig
from .antenna_array import VirtualArray, steering_matrix


@dataclass
class SignalChainConfig:
    range_fft_size: int = 256
    az_fov_deg: float = 60.0
    el_fov_deg: float = 20.0
    n_az: int = 121
    n_el: int = 31
    remove_clutter: bool = True
    clutter_guard_bins: int = 1


def range_fft(frame: np.ndarray, cfg: SignalChainConfig) -> np.ndarray:
    """frame: (num_chirps, num_rx, num_adc_samples) complex."""
    n_samples = frame.shape[-1]
    window = np.hanning(n_samples).astype(np.float32)
    windowed = frame * window[None, None, :]
    return np.fft.fft(windowed, n=cfg.range_fft_size, axis=-1)


def separate_tx_and_doppler(range_data: np.ndarray, num_tx: int, num_loops: int,
                             cfg: SignalChainConfig) -> np.ndarray:
    n_range = range_data.shape[-1]
    num_rx = range_data.shape[1]
    reshaped = range_data.reshape(num_loops, num_tx, num_rx, n_range)

    window = np.hanning(num_loops).astype(np.float32)
    windowed = reshaped * window[:, None, None, None]
    doppler = np.fft.fftshift(np.fft.fft(windowed, axis=0), axes=0)

    if cfg.remove_clutter:
        c = num_loops // 2
        g = cfg.clutter_guard_bins
        doppler[c - g: c + g + 1] = 0.0

    return doppler


def beamform_range_angle(doppler_data: np.ndarray, array: VirtualArray,
                          cfg: SignalChainConfig, center_freq_ghz: float = None):
    """doppler_data: (num_doppler, num_tx, num_rx, n_range) complex."""
    num_doppler, num_tx, num_rx, n_range = doppler_data.shape
    num_virtual = num_tx * num_rx
    data = doppler_data.reshape(num_doppler, num_virtual, n_range)
    if array.phase_offset_rad is not None and np.any(array.phase_offset_rad):
        data = data * np.exp(-1j * array.phase_offset_rad)[None, :, None].astype(np.complex64)
    spacing_scale = 1.0 if center_freq_ghz is None else center_freq_ghz / array.ref_freq_ghz

    az_grid = np.deg2rad(np.linspace(-cfg.az_fov_deg, cfg.az_fov_deg, cfg.n_az))
    el_grid = np.deg2rad(np.linspace(-cfg.el_fov_deg, cfg.el_fov_deg, cfg.n_el))
    steer = steering_matrix(array.positions_d * spacing_scale, az_grid, -el_grid)
    steer_flat = steer.reshape(num_virtual, cfg.n_az * cfg.n_el)
    steer_conj = np.conj(steer_flat)

    cov = np.einsum("dvr,dwr->rvw", data, np.conj(data), optimize=True)
    proj = cov @ steer_flat
    power = np.einsum("va,rva->ra", steer_conj, proj, optimize=True).real
    power = np.maximum(power, 0).reshape(n_range, cfg.n_az, cfg.n_el).astype(np.float32)

    return power, az_grid, el_grid


def sweep_center_ghz(hw: HwConfig):
    """Centre frequency of the SAMPLED part of the chirp (None if the config lacks it)."""
    if None in (hw.start_freq_ghz, hw.freq_slope_mhz_per_us, hw.sample_rate_ksps):
        return None
    adc_us = hw.num_adc_samples / (hw.sample_rate_ksps / 1000.0)
    t_mid_us = (hw.adc_start_time_us or 0.0) + adc_us / 2
    return hw.start_freq_ghz + hw.freq_slope_mhz_per_us * t_mid_us / 1000.0


def range_axis_meters(cfg: SignalChainConfig, hw: HwConfig) -> np.ndarray:
    c = 3e8
    if hw.freq_slope_mhz_per_us is None or hw.sample_rate_ksps is None:
        raise ValueError(
            "hw config missing freq_slope_mhz_per_us / sample_rate_ksps; "
            "cannot compute range axis. Use a mmWaveStudio JSON export "
            "(from_json) or fill the manual block in "
            "configs/radar_iwr6843isk.yaml."
        )
    slope_hz_per_s = hw.freq_slope_mhz_per_us * 1e6 / 1e-6
    fs_hz = hw.sample_rate_ksps * 1e3
    range_res = c * fs_hz / (2 * slope_hz_per_s * cfg.range_fft_size)
    return np.arange(cfg.range_fft_size) * range_res


def spherical_power_to_cartesian(power: np.ndarray, range_axis_m: np.ndarray,
                                  az_grid_rad: np.ndarray, el_grid_rad: np.ndarray,
                                  grid_shape, grid_bounds) -> np.ndarray:
    """power: (n_range, n_az, n_el) float32, source grid axes as given."""
    Nx, Ny, Nz = grid_shape
    x_min, x_max = grid_bounds["x"]
    y_min, y_max = grid_bounds["y"]
    z_min, z_max = grid_bounds["z"]
    dx = (x_max - x_min) / max(Nx - 1, 1)
    dy = (y_max - y_min) / max(Ny - 1, 1)
    dz = (z_max - z_min) / max(Nz - 1, 1)

    R, AZ, EL = np.meshgrid(range_axis_m, az_grid_rad, el_grid_rad, indexing="ij")
    X = R * np.cos(EL) * np.sin(AZ)
    Y = R * np.cos(EL) * np.cos(AZ)
    Z = R * np.sin(EL)

    ix = np.round((X - x_min) / dx).astype(np.int64)
    iy = np.round((Y - y_min) / dy).astype(np.int64)
    iz = np.round((Z - z_min) / dz).astype(np.int64)

    in_bounds = (
        (ix >= 0) & (ix < Nx) &
        (iy >= 0) & (iy < Ny) &
        (iz >= 0) & (iz < Nz)
    )

    out = np.zeros(grid_shape, dtype=np.float32)
    out_flat = out.reshape(-1)
    flat_idx = (ix[in_bounds] * Ny + iy[in_bounds]) * Nz + iz[in_bounds]
    vals = power[in_bounds].astype(np.float32)

    np.maximum.at(out_flat, flat_idx, vals)

    return out_flat.reshape(grid_shape)


def frame_to_rt_volume(frame: np.ndarray, hw: HwConfig, array: VirtualArray,
                        chain_cfg: SignalChainConfig, grid_shape, grid_bounds) -> np.ndarray:
    rfft = range_fft(frame, chain_cfg)
    doppler = separate_tx_and_doppler(rfft, hw.num_tx, hw.num_loops, chain_cfg)
    power, az_grid, el_grid = beamform_range_angle(doppler, array, chain_cfg,
                                                    center_freq_ghz=sweep_center_ghz(hw))
    range_axis_m = range_axis_meters(chain_cfg, hw)
    rt = spherical_power_to_cartesian(
        power, range_axis_m, az_grid, el_grid, grid_shape, grid_bounds,
    )
    return rt
