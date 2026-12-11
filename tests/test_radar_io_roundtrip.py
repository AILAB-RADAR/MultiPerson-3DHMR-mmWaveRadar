"""Round-trip test of the raw .bin parsing in preprocessing/radar_io.py."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.radar_io import HwConfig, read_frames


def encode_frame(frame_complex: np.ndarray, lanes: int, iq_swap: int,
                  chan_interleave: int) -> np.ndarray:
    """Inverse of radar_io's parsing chain, for test fixture generation only."""
    num_chirps, num_rx, num_samples = frame_complex.shape

    chirp_flats = []
    for c in range(num_chirps):
        block = frame_complex[c]
        if chan_interleave == 1:
            flat = block.reshape(-1)
        else:
            flat = block.T.reshape(-1)
        chirp_flats.append(flat)
    frame_cplx = np.concatenate(chirp_flats)

    real = np.real(frame_cplx).astype(np.int32)
    imag = np.imag(frame_cplx).astype(np.int32)
    if iq_swap == 1:
        real, imag = imag, real

    real_u16 = (real.astype(np.int64) % 65536).astype(np.uint16)
    imag_u16 = (imag.astype(np.int64) % 65536).astype(np.uint16)

    assert lanes == 2, "only 2-lane fixture generation implemented"
    n = real_u16.shape[0]
    assert n % 2 == 0
    real_pairs = real_u16.reshape(n // 2, 2)
    imag_pairs = imag_u16.reshape(n // 2, 2)
    groups = np.concatenate([real_pairs, imag_pairs], axis=1)
    return groups.reshape(-1)


def test_roundtrip():
    rng = np.random.default_rng(0)
    num_chirps, num_rx, num_samples = 9, 4, 8

    for chan_interleave in (0, 1):
        for iq_swap in (0, 1):
            original = (rng.integers(-100, 100, size=(num_chirps, num_rx, num_samples))
                        + 1j * rng.integers(-100, 100, size=(num_chirps, num_rx, num_samples))
                        ).astype(np.complex64)

            raw_u16 = encode_frame(original, lanes=2, iq_swap=iq_swap,
                                    chan_interleave=chan_interleave)

            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
                raw_u16.astype("<u2").tofile(f.name)
                bin_path = f.name

            try:
                cfg = HwConfig(
                    num_adc_samples=num_samples,
                    num_rx=num_rx,
                    num_tx=3,
                    tx_chirp_order=[0, 1, 2],
                    num_loops=3,
                    num_frames=1,
                    iq_swap=iq_swap,
                    chan_interleave=chan_interleave,
                    lvds_lanes=2,
                    bin_files=[bin_path],
                )
                frames = list(read_frames(cfg))
                assert len(frames) == 1, f"expected 1 frame, got {len(frames)}"
                recovered = frames[0]
                assert recovered.shape == original.shape, (recovered.shape, original.shape)
                assert np.array_equal(recovered.real, original.real), \
                    f"real mismatch (interleave={chan_interleave}, iq_swap={iq_swap})"
                assert np.array_equal(recovered.imag, original.imag), \
                    f"imag mismatch (interleave={chan_interleave}, iq_swap={iq_swap})"
            finally:
                os.remove(bin_path)

    print("OK: raw bin encode/decode round-trip matches for all "
          "interleave/iq_swap combinations")


def test_split_files():
    rng = np.random.default_rng(1)
    num_chirps, num_rx, num_samples, n_frames = 9, 4, 8, 7
    frames_in = [(rng.integers(-100, 100, size=(num_chirps, num_rx, num_samples))
                  + 1j * rng.integers(-100, 100, size=(num_chirps, num_rx, num_samples))).astype(np.complex64)
                 for _ in range(n_frames)]
    stream = np.concatenate([encode_frame(f, lanes=2, iq_swap=0, chan_interleave=1) for f in frames_in])
    frame_u16 = stream.size // n_frames
    cuts = [int(frame_u16 * 1.7) // 4 * 4, int(frame_u16 * 4.3) // 4 * 4]
    paths = []
    try:
        for part in np.split(stream, cuts):
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
                part.astype("<u2").tofile(f.name)
                paths.append(f.name)
        cfg = HwConfig(num_adc_samples=num_samples, num_rx=num_rx, num_tx=3, tx_chirp_order=[0, 1, 2],
                       num_loops=3, num_frames=n_frames, lvds_lanes=2, bin_files=paths)
        frames_out = list(read_frames(cfg))
        assert len(frames_out) == n_frames, f"expected {n_frames} frames, got {len(frames_out)}"
        for i, (a, b) in enumerate(zip(frames_in, frames_out)):
            assert np.array_equal(a, b), f"frame {i} differs after reading split files"
    finally:
        for p in paths:
            os.remove(p)
    print("OK: frames straddling .bin file splits are read back intact")


if __name__ == "__main__":
    test_roundtrip()
    test_split_files()
