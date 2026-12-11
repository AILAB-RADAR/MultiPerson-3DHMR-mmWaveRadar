"""Read DCA1000 raw ADC data and mmWave Studio configuration files."""
from __future__ import annotations

import json
import os
import ntpath
import glob
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np
import yaml


@dataclass
class HwConfig:
    num_adc_samples: int
    num_rx: int
    num_tx: int
    tx_chirp_order: list
    num_loops: int
    num_frames: int
    adc_bits: int = 16
    iq_swap: int = 0
    chan_interleave: int = 1
    lvds_lanes: int = 2

    start_freq_ghz: Optional[float] = None
    freq_slope_mhz_per_us: Optional[float] = None
    sample_rate_ksps: Optional[float] = None
    frame_periodicity_ms: Optional[float] = None
    adc_start_time_us: Optional[float] = None

    bin_files: list = field(default_factory=list)

    @property
    def num_chirps_per_frame(self) -> int:
        return self.num_loops * self.num_tx

    @property
    def bytes_per_sample(self) -> int:
        return 4

    @property
    def bytes_per_chirp(self) -> int:
        return self.bytes_per_sample * self.num_adc_samples * self.num_rx

    @property
    def bytes_per_frame(self) -> int:
        return self.bytes_per_chirp * self.num_chirps_per_frame


def _count_enabled_channels(mask: int, max_chan: int = 4) -> int:
    return bin(mask & ((1 << max_chan) - 1)).count("1")


def load_setup_json(setup_json_path: str) -> HwConfig:
    with open(setup_json_path, "r", encoding="utf-8") as f:
        setup = json.load(f)

    base_dir = os.path.dirname(setup_json_path)
    mmwave_json_path = setup["configUsed"]
    candidate = os.path.join(base_dir, ntpath.basename(mmwave_json_path))
    if os.path.exists(candidate):
        mmwave_json_path = candidate
    elif not os.path.isabs(mmwave_json_path):
        mmwave_json_path = os.path.join(base_dir, mmwave_json_path)
    with open(mmwave_json_path, "r", encoding="utf-8") as f:
        mmwave = json.load(f)

    if setup.get("mmWaveDevice", "").lower() not in (
        "iwr6843", "awr6843",
    ):
        raise ValueError(
            f"Unexpected mmWaveDevice in setup.json: {setup.get('mmWaveDevice')!r} "
            "(this pipeline is written for IWR6843ISK)"
        )

    mmwave_devices = mmwave["mmWaveDevices"]
    if len(mmwave_devices) != 1:
        raise ValueError(
            f"{mmwave_json_path} has {len(mmwave_devices)} mmWaveDevices "
            "entries; this pipeline only supports a single, non-cascaded "
            "IWR6843ISK."
        )
    device = mmwave_devices[0]
    rf = device["rfConfig"]
    frame_cfg = rf["rlFrameCfg_t"]
    rl_profiles = rf["rlProfiles"]
    if len(rl_profiles) != 1:
        raise ValueError(
            f"{mmwave_json_path} has {len(rl_profiles)} rlProfiles entries; "
            "this pipeline assumes a single profile (profileId 0) shared by "
            "all chirps, per the capture protocol."
        )
    profile_cfg = rl_profiles[0]["rlProfileCfg_t"]
    chan_cfg = rf["rlChanCfg_t"]
    raw_cap = device["rawDataCaptureConfig"]

    rx_mask = int(chan_cfg["rxChannelEn"], 16)
    num_rx = _count_enabled_channels(rx_mask, max_chan=4)
    num_tx = frame_cfg["chirpEndIdx"] - frame_cfg["chirpStartIdx"] + 1

    num_lane_mask = int(raw_cap["rlDevLaneEnable_t"]["laneEn"], 16)
    lvds_lanes = _count_enabled_channels(num_lane_mask, max_chan=4)

    base_path = setup["capturedFiles"]["fileBasePath"]
    bin_files = [
        os.path.join(base_path, f["processedFileName"])
        for f in setup["capturedFiles"]["files"]
    ]
    if not all(os.path.exists(p) for p in bin_files):
        bin_files = [
            os.path.join(base_dir, os.path.basename(p)) for p in bin_files
        ]

    return HwConfig(
        num_adc_samples=profile_cfg["numAdcSamples"],
        num_rx=num_rx,
        num_tx=num_tx,
        tx_chirp_order=list(range(num_tx)),
        num_loops=frame_cfg["numLoops"],
        num_frames=frame_cfg.get("numFrames", 0) or 0,
        adc_bits=16,
        iq_swap=raw_cap["rlDevDataFmtCfg_t"]["iqSwapSel"],
        chan_interleave=raw_cap["rlDevDataFmtCfg_t"]["chInterleave"],
        lvds_lanes=lvds_lanes,
        start_freq_ghz=profile_cfg["startFreqConst_GHz"],
        freq_slope_mhz_per_us=profile_cfg["freqSlopeConst_MHz_usec"],
        sample_rate_ksps=profile_cfg["digOutSampleRate"],
        frame_periodicity_ms=frame_cfg.get("framePeriodicity_msec"),
        adc_start_time_us=profile_cfg.get("adcStartTimeConst_usec"),
        bin_files=bin_files,
    )


def load_manual_config(yaml_path: str, bin_files: list) -> HwConfig:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m = cfg["manual"]

    missing = [k for k, v in m.items() if v is None and k not in (
        "start_freq_ghz", "freq_slope_mhz_per_us", "adc_start_time_us",
        "ramp_end_time_us", "sample_rate_ksps", "num_loops", "num_frames",
        "frame_periodicity_ms",
    )]
    if missing:
        raise ValueError(f"configs/radar_iwr6843isk.yaml manual block missing: {missing}")

    if m["num_loops"] is None or m["num_frames"] is None:
        raise ValueError(
            "manual.num_loops / manual.num_frames must be filled in "
            "(read them off the mmWaveStudio Frame Configuration tab) "
            "before running without a setup.json export."
        )

    return HwConfig(
        num_adc_samples=m["num_adc_samples"],
        num_rx=m["num_rx"],
        num_tx=m["num_tx"],
        tx_chirp_order=m["tx_chirp_order"],
        num_loops=m["num_loops"],
        num_frames=m["num_frames"],
        adc_bits=m.get("adc_bits", 16),
        iq_swap=m.get("iq_swap", 0),
        chan_interleave=m.get("chan_interleave", 1),
        lvds_lanes=m.get("lvds_lanes", 2),
        start_freq_ghz=m.get("start_freq_ghz"),
        freq_slope_mhz_per_us=m.get("freq_slope_mhz_per_us"),
        sample_rate_ksps=m.get("sample_rate_ksps"),
        frame_periodicity_ms=m.get("frame_periodicity_ms"),
        adc_start_time_us=m.get("adc_start_time_us"),
        bin_files=bin_files,
    )


import xml.etree.ElementTree as ET


def _parse_xml_sections(xml_path: str) -> dict:
    tree = ET.parse(xml_path)
    sections = {}
    for section in tree.getroot():
        params = {}
        for p in section.findall("param"):
            name = p.get("name")
            value = p.get("value")
            params[name] = value
            params.setdefault(name.lower(), value)
        sections[section.tag] = params
    return sections


def _get_ci(params: dict, key: str, default=None):
    """Case-insensitive dict lookup with a default."""
    if key in params:
        return params[key]
    return params.get(key.lower(), default)


def _get_from_sections(sections: dict, key: str, preferred_section: str = None):
    if preferred_section and preferred_section in sections:
        v = _get_ci(sections[preferred_section], key)
        if v is not None:
            return v

    found = {}
    for sec_name, params in sections.items():
        v = _get_ci(params, key)
        if v is not None:
            found[sec_name] = v

    if not found:
        return None
    distinct_values = set(found.values())
    if len(distinct_values) > 1:
        raise ValueError(
            f"Param '{key}' appears in multiple XML sections with DIFFERENT "
            f"values: {found}. Pass preferred_section to disambiguate; "
            f"picking one silently would risk repeating the num_tx=0 bug."
        )
    return next(iter(found.values()))


def load_xml_config(xml_path: str, bin_files: list) -> HwConfig:
    sections = _parse_xml_sections(xml_path)

    def fval(key, preferred_section=None):
        v = _get_from_sections(sections, key, preferred_section)
        if v is None:
            raise KeyError(f"{xml_path} is missing expected param '{key}'")
        return float(v)

    def ival(key, preferred_section=None):
        return int(fval(key, preferred_section))

    channel_cfg = sections.get("apiname_channel_cfg", {})
    lvdslane_cfg = sections.get("apiname_lvdslane_cfg", {})

    num_rx = sum(int(_get_ci(channel_cfg, f"rx{n}En", "0")) for n in range(4))
    num_tx = sum(int(_get_ci(channel_cfg, f"tx{n}En", "0")) for n in range(3))
    lvds_lanes = sum(int(_get_ci(lvdslane_cfg, f"lane{n}En", "0")) for n in range(1, 5))

    if num_tx == 0 or num_rx == 0:
        candidates = sorted(set(k for k in channel_cfg if "en" in k.lower()))
        raise ValueError(
            f"Parsed num_tx={num_tx}, num_rx={num_rx} from {xml_path}'s "
            f"apiname_channel_cfg section specifically; expected "
            f"tx0En/tx1En/tx2En and rx0En/rx1En/rx2En/rx3En (case-insensitive) "
            f"there, but couldn't find them (or they were all '0'). Keys found "
            f"in apiname_channel_cfg containing 'en': {candidates[:30]}. "
            f"(Note: same-named params in OTHER sections, e.g. "
            f"apiname_loopbackburst_cfg, are ignored on purpose; they don't "
            f"reflect the active channel config.)"
        )

    return HwConfig(
        num_adc_samples=ival("numAdcSamples"),
        num_rx=num_rx,
        num_tx=num_tx,
        tx_chirp_order=list(range(num_tx)),
        num_loops=ival("loopCount"),
        num_frames=ival("frameCount"),
        adc_bits=16,
        iq_swap=ival("IQSwap"),
        chan_interleave=1,
        lvds_lanes=lvds_lanes if lvds_lanes > 0 else 2,
        start_freq_ghz=fval("startFreqConst"),
        freq_slope_mhz_per_us=fval("freqSlopeConst"),
        sample_rate_ksps=fval("digOutSampleRate"),
        frame_periodicity_ms=fval("periodicity"),
        adc_start_time_us=fval("adcStartTimeConst"),
        bin_files=bin_files,
    )


def resolve_hw_config(session_dir: str, hw_config_yaml: str) -> HwConfig:
    """Auto-detect a config file in `session_dir`, preferring (in order): 1."""
    with open(hw_config_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bin_files = sorted(glob.glob(os.path.join(session_dir, "*.bin")))
    if not bin_files:
        raise FileNotFoundError(f"No .bin files found in {session_dir}")

    if cfg.get("from_json", True):
        setup_candidates = sorted(glob.glob(os.path.join(session_dir, "*.setup.json")))
        if setup_candidates:
            return load_setup_json(setup_candidates[0])

        xml_candidates = sorted(glob.glob(os.path.join(session_dir, "*.xml")))
        if xml_candidates:
            return load_xml_config(xml_candidates[0], bin_files)

    return load_manual_config(hw_config_yaml, bin_files)


def _reshape_lvds_to_iq(raw_u16: np.ndarray, lanes: int, iq_swap: int = 0) -> np.ndarray:
    """raw_u16: flat uint16 array read straight off disk (one frame's worth)."""
    if lanes == 2:
        g = raw_u16.reshape(-1, 4)
        i = g[:, 0:2].reshape(-1)
        q = g[:, 2:4].reshape(-1)
    elif lanes == 4:
        g = raw_u16.reshape(-1, 8)
        i = g[:, 0:4].reshape(-1)
        q = g[:, 4:8].reshape(-1)
    else:
        raise ValueError(f"Unsupported LVDS lane count: {lanes}")

    if iq_swap == 1:
        i, q = q, i

    i = i.astype(np.int32)
    q = q.astype(np.int32)
    i = np.where(i >= 2**15, i - 2**16, i)
    q = np.where(q >= 2**15, q - 2**16, q)
    return (i + 1j * q).astype(np.complex64)


def _deinterleave_chirp(iq: np.ndarray, num_chirps: int, num_rx: int,
                         num_samples: int, chan_interleave: int) -> np.ndarray:
    """iq: complex64, flat, length num_chirps*num_rx*num_samples."""
    tmp = iq.reshape(num_chirps, num_rx * num_samples)
    out = np.empty((num_chirps, num_rx, num_samples), dtype=np.complex64)
    if chan_interleave == 1:
        for c in range(num_chirps):
            out[c] = tmp[c].reshape(num_rx, num_samples)
    else:
        for c in range(num_chirps):
            out[c] = tmp[c].reshape(num_samples, num_rx).T
    return out


def count_actual_frames(cfg: HwConfig) -> int:
    return sum(os.path.getsize(p) for p in cfg.bin_files) // cfg.bytes_per_frame


def read_frames(cfg: HwConfig) -> Iterator[np.ndarray]:
    """Yield one frame at a time as complex64 array of shape (num_chirps_per_frame, num_rx, num_adc_samples)."""
    n_chirps = cfg.num_chirps_per_frame
    frame_bytes = cfg.bytes_per_frame

    pending = b""
    for bin_path in cfg.bin_files:
        with open(bin_path, "rb") as f:
            while True:
                chunk = f.read(frame_bytes - len(pending))
                if not chunk:
                    break
                pending += chunk
                if len(pending) < frame_bytes:
                    continue
                raw = np.frombuffer(pending, dtype=np.uint16)
                pending = b""
                iq = _reshape_lvds_to_iq(raw, cfg.lvds_lanes, cfg.iq_swap)
                frame = _deinterleave_chirp(
                    iq, n_chirps, cfg.num_rx, cfg.num_adc_samples,
                    cfg.chan_interleave,
                )
                yield frame


