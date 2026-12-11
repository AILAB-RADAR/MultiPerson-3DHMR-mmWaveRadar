"""Beamforming through the channel covariance equals the direct per-Doppler sum."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import radar_io
from preprocessing.antenna_array import load_array_geometry, steering_matrix
from preprocessing.signal_chain import (SignalChainConfig, beamform_range_angle, range_fft,
                                        separate_tx_and_doppler, sweep_center_ghz)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAML = os.path.join(REPO, "configs", "radar_iwr6843isk.yaml")
REAL_SESSION = "data/raw_radar/calib-test"


def direct(doppler_data, array, cfg, center_freq_ghz):
    """The per-Doppler-bin loop beamform_range_angle used before."""
    D, T, R, N = doppler_data.shape
    data = doppler_data.reshape(D, T * R, N)
    if array.phase_offset_rad is not None and np.any(array.phase_offset_rad):
        data = data * np.exp(-1j * array.phase_offset_rad)[None, :, None].astype(np.complex64)
    az = np.deg2rad(np.linspace(-cfg.az_fov_deg, cfg.az_fov_deg, cfg.n_az))
    el = np.deg2rad(np.linspace(-cfg.el_fov_deg, cfg.el_fov_deg, cfg.n_el))
    steer = steering_matrix(array.positions_d * center_freq_ghz / array.ref_freq_ghz, az, -el)
    steer_conj = np.conj(steer.reshape(T * R, -1))
    power = np.zeros((N, cfg.n_az, cfg.n_el), np.float64)
    for d in range(D):
        if np.any(data[d]):
            power += (np.abs(data[d].T.astype(np.complex128) @ steer_conj) ** 2).reshape(N, cfg.n_az, cfg.n_el)
    return power


def check(doppler, array, cfg, f0, label):
    new, _, _ = beamform_range_angle(doppler, array, cfg, center_freq_ghz=f0)
    ref = direct(doppler, array, cfg, f0)
    rel = np.abs(new - ref).max() / ref.max()
    assert rel < 1e-4, (label, rel)
    assert np.array_equal(np.unravel_index(new.argmax(), new.shape), np.unravel_index(ref.argmax(), ref.shape)), label
    print(f"ok  {label}: max |new - direct| / max = {rel:.1e}")


def test_random():
    rng = np.random.default_rng(0)
    array = load_array_geometry(YAML, [0, 1, 2], 4)
    cfg = SignalChainConfig()
    x = (rng.normal(size=(128, 3, 4, 64)) + 1j * rng.normal(size=(128, 3, 4, 64))).astype(np.complex64)
    x[[0, 5, 77]] = 0
    check(x, array, cfg, 62.1, "random data")


def test_real_frame():
    if not os.path.isdir(REAL_SESSION):
        print("skip real frame (no data)")
        return
    hw = radar_io.resolve_hw_config(REAL_SESSION, YAML)
    array = load_array_geometry(YAML, hw.tx_chirp_order, hw.num_rx)
    cfg = SignalChainConfig()
    frames = radar_io.read_frames(hw)
    for _ in range(600):
        frame = next(frames)
    doppler = separate_tx_and_doppler(range_fft(frame, cfg), hw.num_tx, hw.num_loops, cfg)
    check(doppler, array, cfg, sweep_center_ghz(hw), "real T1 frame (calib-test #600)")


if __name__ == "__main__":
    test_random()
    test_real_frame()
