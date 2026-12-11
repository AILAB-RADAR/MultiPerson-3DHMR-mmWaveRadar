"""RT-Mesh baseline cropped at the ground-truth position of each person."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.rtmesh_multi import MultiPersonRTMesh
from models.rtmesh_backbone import Simple3DConvModelWithTripleCNNFPNAndAttention


class RTMeshSingle(Simple3DConvModelWithTripleCNNFPNAndAttention):
    def __init__(self, smplx_neutral: str, grid_shape=(121, 111, 34), grid_origin=(-3.236, 2.0, -0.917),
                 grid_pitch=(0.05393, 0.05393, 0.05393), fpn_out_channels=256):
        nx, ny, nz = grid_shape
        super().__init__({"male": smplx_neutral, "female": smplx_neutral, "neutral": smplx_neutral},
                         input_channels=(4, nx, ny, nz), fpn_out_channels=fpn_out_channels)
        self.grid_shape = tuple(grid_shape)
        self.register_buffer("g_origin3", torch.tensor(grid_origin, dtype=torch.float32), persistent=False)
        self.register_buffer("g_extent3", torch.tensor([n * p for n, p in zip(grid_shape, grid_pitch)],
                                                       dtype=torch.float32), persistent=False)
        self.register_buffer("g_cells3", torch.tensor(grid_shape, dtype=torch.float32), persistent=False)
        self.heat_size = (math.ceil(math.ceil(nx / 2) / 2), math.ceil(math.ceil(ny / 2) / 2))

    @classmethod
    def from_config(cls, cfg, grid):
        get = cfg.get if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
        shape = tuple(int(n) for n in grid.shape)
        origin = tuple(float(grid.bounds[a][0]) for a in ("x", "y", "z"))
        pitch = tuple((float(grid.bounds[a][1]) - float(grid.bounds[a][0])) / (n - 1)
                      for a, n in zip(("x", "y", "z"), shape))
        return cls(get("smplx_neutral"), grid_shape=shape, grid_origin=origin, grid_pitch=pitch)

    def norm_to_metres(self, n):
        return n * self.g_extent3 + self.g_origin3

    def mesh(self, betas, pose_body, root_orient, pelvis):
        return MultiPersonRTMesh.mesh(self, betas, pose_body, root_orient, pelvis)

    def forward_oracle(self, rt, centre_idx, batch_idx):
        x = rt.permute(0, 4, 1, 2, 3)
        c2 = F.relu(self.conv2(F.relu(self.conv1(x))))
        c3 = F.relu(self.conv3(c2))
        s = F.relu(self.conv1x1(self.fpn([c2, c3])[-1]))
        s = self.fc1(self.maxpool_trans(s).view(rt.shape[0], -1))
        norm = torch.cat([centre_idx / self.g_cells3[:2],
                          torch.full_like(centre_idx[:, :1], self.crop_z_norm)], 1)
        x_crop, _ = self.crop_5d_asym_fixed(rt[batch_idx], norm)
        cm1 = F.relu(self.conv1_m(x_crop))
        cm2 = F.relu(self.conv2_m(cm1))
        cm3 = F.relu(self.conv3_m(cm2))
        xm = F.relu(self.conv1x1_m(self.fpn_m([cm2, cm3])[-1]))
        h = s[batch_idx] + self.fc1_m(xm.view(xm.shape[0], -1))
        n2 = self.fc2_trans2(h)
        pel = self.norm_to_metres(n2)
        centre_m = torch.cat([self.norm_to_metres(torch.cat([centre_idx / self.g_cells3[:2],
                                                              torch.zeros_like(centre_idx[:, :1])], 1))[:, :2],
                              torch.zeros_like(centre_idx[:, :1])], 1)
        B = rt.shape[0]
        return dict(heat=rt.new_full((B, 1, *self.heat_size), -10.0), offset=rt.new_zeros(B, 2, *self.heat_size),
                    batch_idx=batch_idx, centre_idx=centre_idx, score=rt.new_ones(len(batch_idx)),
                    betas=self.fc2_betas(h), pose_body=self.fc2_pose_body(h), root_orient=self.fc2_root_orient(h),
                    pelvis_delta=pel - centre_m, norm2=n2)
