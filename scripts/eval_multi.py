"""Evaluate a trained model on a given manifest, pseudo-GT version and split."""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_code.coord_frame import load_rig_extrinsic
from dataset_code.multi_dataset import MultiPersonRadarDataset, load_damaged_frames
from models.rtmesh_multi import MultiPersonRTMesh
from preprocessing.rt_grid import load_grid_config
from dataset_code.manifest import load_manifest
from train_multi import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--position", required=True)
    ap.add_argument("--folds", default="2")
    ap.add_argument("--checkpoint", default="best_model.pth")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cfg = argparse.Namespace(**json.load(open(os.path.join(a.exp, "run_config.json"))))
    g, rig = load_grid_config(cfg.grid_config), load_rig_extrinsic(cfg.rig)
    folds = {int(x) for x in a.folds.split(",")}
    man = [e for e in load_manifest(a.manifest) if e.fold in folds]
    ds = MultiPersonRadarDataset(man, g, rig, position=a.position, damaged=load_damaged_frames(cfg.damage_csv))
    m = MultiPersonRTMesh.from_config(cfg, g).cuda()
    m.load_state_dict(torch.load(os.path.join(a.exp, a.checkpoint), map_location="cuda"))
    s, _ = evaluate(m, DataLoader(ds, batch_size=16, num_workers=8), ds, cfg)
    s["eval"] = dict(manifest=a.manifest, position=a.position, folds=sorted(folds), checkpoint=a.checkpoint)
    json.dump(s, open(os.path.join(a.exp, f"{a.name}.json"), "w"), indent=2)
    print(json.dumps({k: s[k] for k in ("all", "by_person")}, indent=1))


if __name__ == "__main__":
    main()
