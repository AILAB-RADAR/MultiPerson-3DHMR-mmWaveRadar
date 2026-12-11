"""Tests for the full-height mesh crop in models/rtmesh_backbone.py."""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models.rtmesh_backbone as tpn
from models.loss import combined_loss


class _StubSMPLX(nn.Module):
    faces = None

    def __init__(self, *a, **k):
        super().__init__()


tpn._tpn.SMPLXLayer = _StubSMPLX


def _model():
    torch.manual_seed(0)
    return tpn.Simple3DConvModelWithTripleCNNFPNAndAttention({"male": "", "female": "", "neutral": ""}).cuda()


def test_crop_window_and_slice():
    m = _model().eval()
    assert m.cropsize.tolist() == [40, 32, 34]
    x = torch.randn(3, 4, 121, 111, 34, device="cuda")
    for z in (0.0, 12 / 34, 17 / 34, 1.0):
        t = torch.tensor([[0.0, 0.0, z], [0.5, 0.5, z], [1.0, 1.0, z]], device="cuda")
        out, start = m.crop_5d_asym_fixed(x, t)
        assert tuple(out.shape) == (3, 4, 40, 32, 34)
        assert start[:, 2].tolist() == [0, 0, 0]
        for b in range(3):
            s0, s1, _ = start[b].tolist()
            assert torch.equal(out[b], x[b, :, s0:s0 + 40, s1:s1 + 32, :])


def test_forward_shapes_and_fc1m():
    m = _model().eval()
    cap = {}
    m.conv1x1_m.register_forward_hook(lambda mod, i, o: cap.__setitem__("s", tuple(o.shape)))
    with torch.no_grad():
        outs = m(torch.randn(2, 4, 121, 111, 34, device="cuda"))
    assert [tuple(o.shape) for o in outs] == [(2, 10), (2, 63), (2, 3), (2, 3), (2, 1), (2, 3)]
    assert cap["s"] == (2, 256, 5, 4, 5)
    assert m.fc1_m.in_features == 256 * 5 * 4 * 5


def test_backward_reaches_mesh_branch():
    m = _model().train()
    m.loss_weights = {"betas": 0.3, "pose_body": 15.0, "root_orient": 1.0, "trans": 10.0, "vertices": 1.0, "gender": 0.0}
    B = 2
    pb, pp, pr, pt, pg, pc = m(torch.rand(B, 4, 121, 111, 34, device="cuda"))
    z = lambda *s: torch.zeros(*s, device="cuda")
    loss, _ = combined_loss(pb, pp, pr, pt, None, z(B, 10), z(B, 63), z(B, 3), z(B, 3), None,
                            pg, z(B, 1), z(B, 3), nn.L1Loss(), nn.MSELoss(), nn.BCELoss(), m, pred_center=pc)
    loss.backward()
    assert torch.isfinite(loss)
    for name in ("conv1_m.weight", "fc1_m.weight", "fc2_pose_body.4.weight"):
        g = dict(m.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
