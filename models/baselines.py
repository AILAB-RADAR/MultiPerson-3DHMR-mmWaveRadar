"""Published radar HMR baselines (mmMesh, P4Transformer, RT-Pose, RETR) with a shared SMPL-X head."""
from __future__ import annotations

import builtins
import importlib.util
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from smplx import SMPLXLayer

from models.rtmesh_multi import MultiPersonRTMesh

TP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")
CROP = (40, 32)
N_POINTS = 1000
CFAR_GUARD, CFAR_TRAIN, CFAR_PFA = 2, 4, 1e-3
LOG_SPAN = 10.0


def furthest_point_sample(xyz, npoint):
    """xyz (B, N, 3) -> (B, npoint) int indices, deterministic start at index 0 (as the CUDA op)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        idx[:, i] = far
        d = ((xyz - xyz[ar, far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(1)
    return idx.int()


def gather_operation(features, idx):
    """features (B, C, N), idx (B, npoint) -> (B, C, npoint)."""
    return torch.gather(features, 2, idx.long()[:, None].expand(-1, features.shape[1], -1))


def ball_query(radius, nsample, xyz, new_xyz):
    B, N, _ = xyz.shape
    d2 = torch.cdist(new_xyz, xyz) ** 2
    ar = torch.arange(N, device=xyz.device).expand_as(d2)
    key = torch.where(d2 < radius ** 2, ar, torch.full_like(ar, N))
    key = key.sort(-1).values[..., :nsample]
    first = key[..., :1]
    key = torch.where(key == N, first.expand_as(key), key)
    return torch.where(key == N, torch.zeros_like(key), key).int()


def grouping_operation(features, idx):
    """features (B, C, N), idx (B, S, k) -> (B, C, S, k)."""
    B, C, N = features.shape
    _, S, k = idx.shape
    g = torch.gather(features, 2, idx.long().reshape(B, 1, S * k).expand(-1, C, -1))
    return g.view(B, C, S, k)


def _load_p4transformer():
    """M4Human's P4Transformer with the CUDA ops swapped for the functions above."""
    p4dir = os.path.join(TP, "M4Human", "mmwave_models", "Point_models", "p4trans")
    builtins.__POINTNET2_SETUP__ = True
    sys.path.insert(0, p4dir)
    import pointnet2_utils
    sys.path.remove(p4dir)
    for f in (furthest_point_sample, gather_operation, ball_query, grouping_operation):
        setattr(pointnet2_utils, f.__name__, f)
    sys.path.insert(0, os.path.join(TP, "M4Human"))
    from mmwave_models.Point_models.p4Transformer_encode import P4Transformer
    return P4Transformer


def _load_mmmesh():
    path = os.path.join(TP, "mmMesh", "3.deep_model", "network.py")
    src = open(path).read().split("class SMPLModule")[0]
    src = src.replace("from smpl_utils_extend import SMPL", "")
    mod = types.ModuleType("mmmesh_network")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def _load_hrnet3d():
    base = os.path.join(TP, "RT-POSE", "det3d", "models", "backbones")
    pkg = types.ModuleType("rtpose_hr")
    pkg.__path__ = [os.path.join(base, "hr_util")]
    sys.modules["rtpose_hr"] = pkg
    for name in ("common", "hr3d"):
        spec = importlib.util.spec_from_file_location(f"rtpose_hr.{name}", os.path.join(base, "hr_util", f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"rtpose_hr.{name}"] = m
        spec.loader.exec_module(m)
    spec = importlib.util.spec_from_file_location("rtpose_hrcfg", os.path.join(base, "hrnet3D_config.py"))
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return sys.modules["rtpose_hr.hr3d"].HighResolution3DNet, cfg.MODEL_CONFIGS


def _load_retr():
    for n in ("pymanopt", "pymanopt.manifolds", "pymanopt.manifolds.group"):
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules["pymanopt.manifolds.group"].SpecialOrthogonalGroup = type("SO", (), {"__init__": lambda s, *a, **k: None})
    sys.path.insert(0, os.path.join(TP, "M4Human"))
    from mmwave_models.Tensor_models.retr_models.retr import RETR
    return RETR


class SharedHead(nn.Module):

    def __init__(self, in_dim):
        super().__init__()
        mlp = lambda h, o: nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, o))
        self.betas, self.pose, self.root, self.pelvis = mlp(256, 10), mlp(256, 63), mlp(128, 3), mlp(128, 3)

    def forward(self, x):
        return self.betas(x), self.pose(x), self.root(x), self.pelvis(x)


class _Base(nn.Module):
    def __init__(self, smplx_neutral, grid):
        super().__init__()
        self.smplx_layer_neutral = SMPLXLayer(model_path=smplx_neutral, gender="neutral", use_pca=False)
        self.grid_shape = tuple(grid.shape)
        o = [grid.bounds[a][0] for a in "xyz"]
        p = [(grid.bounds[a][1] - grid.bounds[a][0]) / (n - 1) for a, n in zip("xyz", grid.shape)]
        self.register_buffer("origin", torch.tensor(o, dtype=torch.float32), persistent=False)
        self.register_buffer("pitch", torch.tensor(p, dtype=torch.float32), persistent=False)
        self.heat_size = tuple((n + 3) // 4 for n in grid.shape[:2])

    mesh = MultiPersonRTMesh.mesh

    def _dummy_maps(self, rt):
        B = rt.shape[0]
        return rt.new_full((B, 1, *self.heat_size), -10.0), rt.new_zeros(B, 2, *self.heat_size)

    def crop(self, rt, centre_idx, batch_idx):
        X, Y, Z = self.grid_shape
        c = torch.round(centre_idx).long()
        sx = (c[:, 0] - CROP[0] // 2).clamp(0, X - CROP[0])
        sy = (c[:, 1] - CROP[1] // 2).clamp(0, Y - CROP[1])
        ix = sx[:, None] + torch.arange(CROP[0], device=rt.device)
        iy = sy[:, None] + torch.arange(CROP[1], device=rt.device)
        r = rt[batch_idx]
        r = torch.gather(r, 2, ix[:, None, :, None, None].expand(-1, r.shape[1], -1, Y, Z))
        r = torch.gather(r, 3, iy[:, None, None, :, None].expand(-1, r.shape[1], CROP[0], -1, Z))
        dx = (ix.float() - centre_idx[:, :1]) * self.pitch[0]
        dy = (iy.float() - centre_idx[:, 1:2]) * self.pitch[1]
        return r, dx, dy

    def cfar(self, rt):
        lin = torch.where(rt > 0, torch.exp(rt * LOG_SPAN), torch.zeros_like(rt))
        B, T, X, Y, Z = rt.shape
        lin = lin.reshape(B * T, 1, X, Y, Z)
        kb, ks = 2 * (CFAR_GUARD + CFAR_TRAIN) + 1, 2 * CFAR_GUARD + 1
        sb = F.avg_pool3d(lin, kb, 1, kb // 2, count_include_pad=True) * kb ** 3
        ss = F.avg_pool3d(lin, ks, 1, ks // 2, count_include_pad=True) * ks ** 3
        n = kb ** 3 - ks ** 3
        alpha = n * (CFAR_PFA ** (-1.0 / n) - 1.0)
        return ((lin > alpha * (sb - ss) / n) & (lin > 0)).reshape(B, T, X, Y, Z)

    def crop_points(self, rt, centre_idx, batch_idx):
        r, dx, dy = self.crop(rt, centre_idx, batch_idx)
        with torch.no_grad():
            m, _, _ = self.crop(self.cfar(rt).float(), centre_idx, batch_idx)
        N, T, cx, cy, Z = r.shape
        score = torch.where(m > 0, torch.rand_like(m) + 1.0, torch.zeros_like(m)).reshape(N, T, -1)
        s, i = score.topk(N_POINTS, dim=2)
        valid = (s > 0).float()
        v = torch.gather(r.reshape(N, T, -1), 2, i)
        iz = i % Z
        iy = (i // Z) % cy
        ix = i // (Z * cy)
        x = torch.gather(dx[:, None].expand(-1, T, -1), 2, ix)
        y = torch.gather(dy[:, None].expand(-1, T, -1), 2, iy)
        z = iz.float() * self.pitch[2] + self.origin[2]
        return torch.stack([x, y, z, v], -1) * valid[..., None]

    def centre_m(self, centre_idx):
        xy = centre_idx * self.pitch[:2] + self.origin[:2]
        return torch.cat([xy, torch.zeros_like(xy[:, :1])], 1)

    def _out(self, rt, centre_idx, batch_idx, head_out):
        b, p, r, d = head_out
        heat, offset = self._dummy_maps(rt)
        return dict(heat=heat, offset=offset, batch_idx=batch_idx, centre_idx=centre_idx,
                    score=rt.new_ones(len(batch_idx)), betas=b, pose_body=p, root_orient=r, pelvis_delta=d)


class P4TransformerOracle(_Base):

    def __init__(self, smplx_neutral, grid):
        super().__init__(smplx_neutral, grid)
        P4 = _load_p4transformer()
        self.enc = P4({"male": smplx_neutral, "female": smplx_neutral, "neutral": smplx_neutral},
                      radius=0.3, nsamples=32, spatial_stride=32, temporal_kernel_size=3, temporal_stride=1,
                      emb_relu=False, dim=1024, depth=10, heads=8, dim_head=256, mlp_dim=2048,
                      num_classes=17 * 3, dropout1=0.0, dropout2=0.0)
        for n in ("mlp_head", "fc2_betas", "fc2_pose_body", "fc2_root_orient", "fc2_trans", "fc2_gender",
                  "smplx_layer_male", "smplx_layer_female", "smplx_layer_neutral"):
            delattr(self.enc, n)
        self.head = SharedHead(1024)

    def encode(self, pts):
        e = self.enc
        xyzs, feats = e.tube_embedding(pts[..., :3].contiguous(), pts[..., 3:].permute(0, 1, 3, 2).contiguous())
        L, n = xyzs.shape[1], xyzs.shape[2]
        t = torch.arange(1, L + 1, device=pts.device, dtype=pts.dtype).view(1, L, 1, 1).expand(xyzs.shape[0], L, n, 1)
        xyzts = torch.cat([xyzs, t], 3).reshape(xyzs.shape[0], L * n, 4)
        feats = feats.permute(0, 1, 3, 2).reshape(xyzs.shape[0], L * n, -1)
        emb = e.pos_embedding(xyzts.permute(0, 2, 1)).permute(0, 2, 1) + feats
        return e.transformer(emb).max(1)[0]

    def forward_oracle(self, rt, centre_idx, batch_idx):
        return self._out(rt, centre_idx, batch_idx, self.head(self.encode(self.crop_points(rt, centre_idx, batch_idx))))


class MMMeshOracle(_Base):

    def __init__(self, smplx_neutral, grid):
        super().__init__(smplx_neutral, grid)
        m = _load_mmmesh()
        self.base, self.glob, self.anchor = m.BasePointNet(), m.GlobalModule(), m.AnchorModule()
        self.anchor.template_point = self.anchor.template_point.cpu()
        self.head = SharedHead(128)
        self.floor = float(grid.bounds["z"][0])

    def forward_oracle(self, rt, centre_idx, batch_idx, return_loc=False):
        p = self.crop_points(rt, centre_idx, batch_idx)
        N, T, P, _ = p.shape
        c = self.centre_m(centre_idx)[:, None, None, :2].expand(N, T, P, 2)
        x = torch.cat([p[..., :2], p[..., 2:3] - self.floor, p[..., 3:4], c], -1)
        x = x * (p.abs().sum(-1, keepdim=True) > 0).float()
        self.anchor.template_point = self.anchor.template_point.to(x.device)
        z = lambda: x.new_zeros(3, N, 64)
        h = self.base(x.view(N * T, P, 6))
        g_vec, g_loc, _, _, _ = self.glob(h, z(), z(), N, T)
        a_vec, _, _, _ = self.anchor(h, g_loc, z(), z(), N, T, 28)
        out = self._out(rt, centre_idx, batch_idx, self.head(torch.cat([g_vec[:, -1], a_vec[:, -1]], -1)))
        out["g_loc"] = g_loc[:, -1]
        return out


class RTPoseOracle(_Base):

    def __init__(self, smplx_neutral, grid, T=4):
        super().__init__(smplx_neutral, grid)
        HR, cfgs = _load_hrnet3d()
        cfg = cfgs["hr_tiny_feat32_zyx_l4"].clone()
        cfg.defrost()
        cfg.LAYER1.INPLANES = T
        self.backbone = HR(cfg, full_res_stem=True)
        self.proj = nn.Sequential(nn.Linear(64, 1024), nn.ReLU())
        self.head = SharedHead(1024)

    def forward_oracle(self, rt, centre_idx, batch_idx):
        r, _, _ = self.crop(rt, centre_idx, batch_idx)
        f = self.backbone(r.permute(0, 1, 4, 3, 2).contiguous())[0]
        f = torch.cat([f.amax((2, 3, 4)), f.mean((2, 3, 4))], 1)
        return self._out(rt, centre_idx, batch_idx, self.head(self.proj(f)))


class RETRMulti(_Base):

    def __init__(self, smplx_neutral, grid, T=4, n_query=3):
        super().__init__(smplx_neutral, grid)
        RETR = _load_retr()
        X, Y, Z = self.grid_shape
        paths = {"male": smplx_neutral, "female": smplx_neutral, "neutral": smplx_neutral}
        net = RETR(smplx_model_paths=paths, task="SEG", topk=64, in_channels=[T * Z, T * X])
        self.detr = net.model.detr
        self.query = nn.Parameter(torch.randn(n_query, 256))
        self.head = SharedHead(256)
        self.exist = nn.Linear(256, 1)
        nn.init.constant_(self.exist.bias, -2.19)
        lo = torch.tensor([grid.bounds[a][0] for a in "xyz"])
        hi = torch.tensor([grid.bounds[a][1] for a in "xyz"])
        self.register_buffer("box_lo", lo, persistent=False)
        self.register_buffer("box_span", hi - lo, persistent=False)

    def queries(self, rt):
        """rt (B, T, X, Y, Z) -> per query: feature (B, Q, 256)."""
        B, T, X, Y, Z = rt.shape
        hor = rt.permute(0, 1, 4, 2, 3).reshape(B, T * Z, X, Y)
        ver = rt.permute(0, 1, 3, 4, 2).reshape(B, T * X, Y, Z)
        d = self.detr
        from mmwave_models.Tensor_models.retr_models.module_retr.misc import nested_tensor_from_tensor_list
        s, sv = nested_tensor_from_tensor_list(hor), nested_tensor_from_tensor_list(ver)
        f, pos = d.backbone_h(s)
        fv, posv = d.backbone_v(sv)
        src, _ = f[0].decompose()
        srcv, _ = fv[0].decompose()
        a, ap, b, bp = d.topk_selection(d.input_proj(src), pos[0], d.input_proj_ver(srcv), posv[0])
        tokens = torch.cat([a.flatten(2).permute(2, 0, 1), b.flatten(2).permute(2, 0, 1)])
        tpos = torch.cat([ap.flatten(2).permute(2, 0, 1), bp.flatten(2).permute(2, 0, 1)])
        memory = d.encoder(tokens, src_key_padding_mask=None, pos=tpos)
        q = self.query[:, None].expand(-1, B, -1)
        hs, _ = d.decoder(torch.zeros_like(q), memory, memory_key_padding_mask=None, pos=tpos, query_pos=q)
        return hs[-1]

    def predict(self, rt):
        h = self.queries(rt)
        B, Q, _ = h.shape
        b, p, r, d = self.head(h.reshape(B * Q, -1))
        pel = torch.sigmoid(d) * self.box_span + self.box_lo
        return dict(betas=b.view(B, Q, -1), pose_body=p.view(B, Q, -1), root_orient=r.view(B, Q, -1),
                    pelvis=pel.view(B, Q, 3), logit=self.exist(h).squeeze(-1))

    def forward(self, rt, centre_idx=None, batch_idx=None, k=3, thresh=0.3):
        o = self.predict(rt)
        keep = torch.sigmoid(o["logit"]) >= thresh
        bi, qi = keep.nonzero(as_tuple=True)
        pel = o["pelvis"][bi, qi]
        cidx = (pel[:, :2] - self.origin[:2]) / self.pitch[:2]
        heat, offset = self._dummy_maps(rt)
        return dict(heat=heat, offset=offset, batch_idx=bi, centre_idx=cidx, score=torch.sigmoid(o["logit"][bi, qi]),
                    betas=o["betas"][bi, qi], pose_body=o["pose_body"][bi, qi], root_orient=o["root_orient"][bi, qi],
                    pelvis_delta=pel - self.centre_m(cidx))

    def match(self, o, batch):
        """Hungarian matching per frame: cost = pelvis (x, y) L1 (m) - existence probability (DETR)."""
        present, pel = batch["present"], batch["pelvis"]
        prob = torch.sigmoid(o["logit"]).detach().cpu()
        pp = o["pelvis"].detach().cpu()
        bi, qi, gi = [], [], []
        for b in range(pp.shape[0]):
            g = present[b].nonzero(as_tuple=True)[0]
            if len(g) == 0:
                continue
            cost = (pp[b, :, None, :2] - pel[b, g][None, :, :2]).abs().sum(-1) - prob[b][:, None]
            q, j = linear_sum_assignment(cost.numpy())
            bi += [b] * len(q); qi += list(q); gi += list(g[j].tolist())
        t = lambda x: torch.as_tensor(x, dtype=torch.long, device=o["logit"].device)
        return t(bi), t(qi), t(gi)


BASELINES = {"p4trans_oracle": P4TransformerOracle, "mmmesh_oracle": MMMeshOracle,
             "rtpose_oracle": RTPoseOracle, "retr_multi": RETRMulti}
ORACLE_BASELINES = ("p4trans_oracle", "mmmesh_oracle", "rtpose_oracle")
