"""Test reading an mmWave Studio configuration XML."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.radar_io import load_xml_config

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "0813_full.xml")
ACTUAL_BIN_SIZE_BYTES = 224_919_552


def test_xml_config():
    hw = load_xml_config(FIXTURE_PATH, bin_files=["dummy.bin"])

    assert hw.num_adc_samples == 256
    assert hw.num_rx == 4
    assert hw.num_tx == 3, (
        f"num_tx={hw.num_tx}; if this is 0, the loopbackburst_cfg name-"
        f"collision regression is back (see module docstring)"
    )
    assert hw.num_loops == 128
    assert hw.num_frames == 143
    assert hw.lvds_lanes == 2
    assert abs(hw.start_freq_ghz - 60.0) < 1e-3
    assert abs(hw.freq_slope_mhz_per_us - 29.982) < 1e-6
    assert abs(hw.sample_rate_ksps - 10000.0) < 1e-6

    assert hw.bytes_per_frame * hw.num_frames == ACTUAL_BIN_SIZE_BYTES, (
        f"{hw.bytes_per_frame} * {hw.num_frames} = "
        f"{hw.bytes_per_frame * hw.num_frames} != {ACTUAL_BIN_SIZE_BYTES}"
    )

    print("OK: XML config parsed correctly (num_tx=3, surviving the "
          "loopbackburst_cfg name collision) and matches actual adc_data.bin "
          f"size ({ACTUAL_BIN_SIZE_BYTES} bytes = {hw.bytes_per_frame} B/frame * "
          f"{hw.num_frames} frames)")


if __name__ == "__main__":
    test_xml_config()
