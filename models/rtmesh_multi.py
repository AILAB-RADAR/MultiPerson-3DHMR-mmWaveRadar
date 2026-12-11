"""Multi-person RT-Mesh: person heatmap detection and a per-person mesh branch."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rtmesh_backbone import Simple3DConvModelWithTripleCNNFPNAndAttention, batch_rodrigues

HEAT_STRIDE = 4


class MultiPersonRTMesh(Simple3DConvModelWithTripleCNNFPNAndAttention):

    def __init__(self, smplx_neutral: str, grid_shape=(121, 111, 34), fpn_out_channels=256, head_channels=128,
                 fill_holes=0):
        nx, ny, nz = grid_shape
        super().__init__({"male": smplx_neutral, "female": smplx_neutral, "neutral": smplx_neutral},
                         input_channels=(4, nx, ny, nz), fpn_out_channels=fpn_out_channels)
        self.fill_holes = int(fill_holes)
        for name in ("fc1", "fc2_trans1", "fc2_trans2", "fc2_gender", "maxpool_trans",
                     "smplx_layer_male", "smplx_layer_female"):
            delattr(self, name)
        self.heat_size = (math.ceil(math.ceil(nx / 2) / 2), math.ceil(math.ceil(ny / 2) / 2))
        c_in = 128 + fpn_out_channels
        self.head_trunk = nn.Sequential(nn.Conv2d(c_in, head_channels, 3, padding=1), nn.ReLU(),
                                        nn.Conv2d(head_channels, head_channels, 3, padding=1), nn.ReLU())
        self.head_heat = nn.Conv2d(head_channels, 1, 1)
        nn.init.constant_(self.head_heat.bias, -2.19)
        self.head_offset = nn.Conv2d(head_channels, 2, 1)
        self.local_fc = nn.Linear(head_channels, 1024)
        self.fc2_pelvis = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 3))
        self.grid_shape = tuple(grid_shape)

    @classmethod
    def from_config(cls, cfg, grid):
        """Build from a run_config (argparse Namespace / dict) and a preprocessing.rt_grid grid."""
        get = (lambda k, d: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d: getattr(cfg, k, d))
        return cls(get("smplx_neutral", None), grid_shape=grid.shape, fill_holes=get("fill_holes", 0))

    def input_fix(self, rt):
        """Fill empty RT cells with the 3x3x3 neighbourhood max (fill_holes times)."""
        if self.fill_holes:
            B, T = rt.shape[:2]
            x = rt.reshape(B * T, 1, *rt.shape[2:])
            for _ in range(self.fill_holes):
                x = torch.where(x > 0, x, F.max_pool3d(x, 3, stride=1, padding=1))
            rt = x.view_as(rt)
        return rt

    def detect_maps(self, rt):
        """rt (B, T, X, Y, Z) -> heat logits (B,1,H,W), offset (B,2,H,W), feature (B,C,H,W)."""
        x = rt.permute(0, 4, 1, 2, 3)
        c1 = F.relu(self.conv1(x))
        c2 = F.relu(self.conv2(c1))
        c3 = F.relu(self.conv3(c2))
        top = F.relu(self.conv1x1(self.fpn([c2, c3])[-1]))
        top = F.interpolate(top, size=c2.shape[2:], mode="trilinear", align_corners=False)
        f = torch.cat([c2, top], 1).amax(2)
        f = self.head_trunk(f)
        return self.head_heat(f), self.head_offset(f), f

    @staticmethod
    def decode(heat_logit, offset, k=3, thresh=0.3):
        """Peaks of the heatmap: list per batch item of (centres (n,2) in heatmap cells, scores (n,))."""
        heat = torch.sigmoid(heat_logit)
        peaks = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat >= thresh)
        out = []
        B, _, H, W = heat.shape
        for b in range(B):
            s = (heat[b, 0] * peaks[b, 0]).flatten()
            score, idx = s.topk(min(k, s.numel()))
            keep = score >= thresh
            score, idx = score[keep], idx[keep]
            i, j = idx // W, idx % W
            c = torch.stack([i.float() + offset[b, 0, i, j], j.float() + offset[b, 1, i, j]], 1)
            out.append((c, score))
        return out

    def person_forward(self, rt, feat, batch_idx, centre_idx):
        """batch_idx (N,) which sample each person is in; centre_idx (N, 2) RT-grid (x, y) cells."""
        nx, ny, nz = self.grid_shape
        norm = torch.stack([centre_idx[:, 0] / nx, centre_idx[:, 1] / ny,
                            torch.full_like(centre_idx[:, 0], self.crop_z_norm)], 1)
        crop, _ = self.crop_5d_asym_fixed(rt[batch_idx], norm)
        m = F.relu(self.conv1_m(crop))
        m2 = F.relu(self.conv2_m(m))
        m3 = F.relu(self.conv3_m(m2))
        m = F.relu(self.conv1x1_m(self.fpn_m([m2, m3])[-1]))
        m = self.fc1_m(m.flatten(1))
        H, W = feat.shape[2:]
        hc = centre_idx / HEAT_STRIDE
        g = torch.stack([2 * hc[:, 1] / (W - 1) - 1, 2 * hc[:, 0] / (H - 1) - 1], 1).view(-1, 1, 1, 2)
        loc = F.grid_sample(feat[batch_idx], g, align_corners=True).flatten(1)
        x = m + self.local_fc(loc)
        return self.fc2_betas(x), self.fc2_pose_body(x), self.fc2_root_orient(x), self.fc2_pelvis(x)

    def forward(self, rt, centre_idx=None, batch_idx=None, k=3, thresh=0.3):
        """Training: pass centre_idx/batch_idx (GT centres)."""
        rt = self.input_fix(rt)
        heat, offset, feat = self.detect_maps(rt)
        out = dict(heat=heat, offset=offset)
        if centre_idx is None:
            dets = self.decode(heat, offset, k, thresh)
            batch_idx = torch.cat([torch.full((len(c),), b, dtype=torch.long, device=rt.device)
                                   for b, (c, _) in enumerate(dets)])
            centre_idx = torch.cat([c for c, _ in dets]) * HEAT_STRIDE
            out["score"] = torch.cat([s for _, s in dets])
        out["batch_idx"], out["centre_idx"] = batch_idx, centre_idx
        if len(batch_idx):
            b, p, r, d = self.person_forward(rt, feat, batch_idx, centre_idx)
        else:
            z = rt.new_zeros
            b, p, r, d = z(0, 10), z(0, 63), z(0, 3), z(0, 3)
        out.update(betas=b, pose_body=p, root_orient=r, pelvis_delta=d)
        return out

    def mesh(self, betas, pose_body, root_orient, pelvis):
        if len(betas) == 0:
            z = betas.new_zeros
            return z(0, 10475, 3), z(0, 22, 3)
        R0 = batch_rodrigues(root_orient).unsqueeze(1)
        Rb = batch_rodrigues(pose_body.reshape(-1, 3)).view(-1, 21, 3, 3)
        o = self.smplx_layer_neutral(betas=betas, body_pose=Rb, global_orient=R0)
        shift = pelvis - o.joints[:, 0]
        return o.vertices + shift[:, None], o.joints[:, :22] + shift[:, None]
