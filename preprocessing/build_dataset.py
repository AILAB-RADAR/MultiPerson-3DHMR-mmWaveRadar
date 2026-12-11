"""Convert one capture session's raw .bin files into per-frame radar tensors."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import radar_io
from preprocessing.antenna_array import load_array_geometry
from preprocessing.signal_chain import SignalChainConfig, frame_to_rt_volume
from preprocessing.rt_grid import load_grid_config, compress_dense, compress_nonzero


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True, help="folder with adc_data*.bin (+ optional setup.json)")
    p.add_argument("--hw-config", default="configs/radar_iwr6843isk.yaml")
    p.add_argument("--grid-config", default="configs/rt_grid.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--dense", action="store_true", help="also store the dense RT volume (large!)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--start-frame", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    hw = radar_io.resolve_hw_config(args.session, args.hw_config)
    grid_cfg = load_grid_config(args.grid_config)
    array = load_array_geometry(args.hw_config, hw.tx_chirp_order, hw.num_rx)
    chain_cfg = SignalChainConfig()

    print(f"[build_dataset] session={args.session}")
    print(f"[build_dataset] hw_config: num_tx={hw.num_tx} num_rx={hw.num_rx} "
          f"num_adc_samples={hw.num_adc_samples} num_loops={hw.num_loops} "
          f"bin_files={hw.bin_files}")
    print(f"[build_dataset] output grid shape={grid_cfg.shape} bounds={grid_cfg.bounds}")
    print(f"[build_dataset] compression mode={grid_cfg.compression_mode} "
          f"({'exact match to M4Human compress_radar' if grid_cfg.compression_mode == 'nonzero' else 'lossy threshold, NOT M4Human-equivalent'})")

    t0 = time.time()
    n_written = 0
    frame_iter = radar_io.read_frames(hw)
    for i, frame in enumerate(tqdm(frame_iter, desc="frames")):
        if i < args.start_frame:
            continue
        if args.max_frames is not None and n_written >= args.max_frames:
            break

        rt = frame_to_rt_volume(frame, hw, array, chain_cfg, grid_cfg.shape, grid_cfg.bounds)
        if grid_cfg.compression_mode == "threshold":
            sparse = compress_dense(rt, grid_cfg.threshold_k, grid_cfg.min_value)
        else:
            sparse = compress_nonzero(rt)

        out_path = os.path.join(args.out, f"frame_{i:06d}.npz")
        payload = dict(rt_sparse=sparse, frame_index=i)
        if args.dense:
            payload["rt_dense"] = rt
        np.savez_compressed(out_path, **payload)
        n_written += 1

    dt = time.time() - t0
    print(f"[build_dataset] wrote {n_written} frames to {args.out} in {dt:.1f}s "
          f"({dt / max(n_written, 1):.3f}s/frame)")


if __name__ == "__main__":
    main()
