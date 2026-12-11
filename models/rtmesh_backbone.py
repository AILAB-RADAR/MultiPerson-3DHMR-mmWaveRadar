"""M4Human RT-Mesh loaded from the user's clone, with a full-height mesh crop for our radar tensor."""
from __future__ import annotations

import importlib.util
import math
import os

import torch
import torch.nn as nn

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M4HUMAN_DIR = os.environ.get("M4HUMAN_DIR", os.path.join(_REPO, "third_party", "M4Human"))


def load_m4human_module(name: str, rel_path: str):
    """Import one file of the M4Human clone by path (M4Human is not an installable package)."""
    path = os.path.join(M4HUMAN_DIR, rel_path)
    if not os.path.isfile(path):
        raise ImportError(f"{path} not found. Clone M4Human first:\n"
                          f"    git clone https://github.com/FanJunqiao/M4Human.git {M4HUMAN_DIR}\n"
                          f"or set M4HUMAN_DIR to an existing clone.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tpn = load_m4human_module("m4human_tpn_mul_attn5",
                           os.path.join("mmwave_models", "Tensor_models", "RTmesh", "tpn_mul_attn5.py"))

batch_rodrigues = _tpn.batch_rodrigues
FPN3DWithMultiHeadAttention = _tpn.FPN3DWithMultiHeadAttention


class Simple3DConvModelWithTripleCNNFPNAndAttention(_tpn.Simple3DConvModelWithTripleCNNFPNAndAttention):
    """M4Human RT-Mesh with a full-height mesh crop (see module docstring)."""

    def __init__(self, smplx_model_paths, input_channels=(4, 121, 111, 34), fpn_out_channels=256,
                 reduced_channels=256, dropout_rate=0.0):
        super().__init__(smplx_model_paths, input_channels=input_channels, fpn_out_channels=fpn_out_channels,
                         reduced_channels=reduced_channels, dropout_rate=dropout_rate)
        nz = int(input_channels[3])
        self.register_buffer("tensor_trans_scale", torch.tensor([int(input_channels[1]), int(input_channels[2]), nz]))
        self.register_buffer("tensor_offset_min", torch.tensor([20, 16, nz // 2]))
        self.register_buffer("tensor_offset_max", torch.tensor([20, 16, nz - nz // 2]))
        self.crop_z_norm = (nz // 2) / nz
        self.cropsize = self.tensor_offset_min + self.tensor_offset_max

        s1 = [math.ceil(int(c) / 2) for c in self.cropsize]
        s2 = [math.ceil(d / 2) for d in s1]
        s3 = [math.ceil(d / 2) for d in s2]
        self.fpn_m = FPN3DWithMultiHeadAttention([[64, *s1], [128, *s2], [256, *s3]],
                                                 fpn_out_channels * 2, stride_perform=False)
        self.fc1_m = nn.Linear(reduced_channels * int(s3[0] * s3[1] * s3[2]), 1024)


__all__ = [
    "M4HUMAN_DIR",
    "load_m4human_module",
    "Simple3DConvModelWithTripleCNNFPNAndAttention",
    "FPN3DWithMultiHeadAttention",
    "batch_rodrigues",
]
