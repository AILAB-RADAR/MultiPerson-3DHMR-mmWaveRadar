"""M4Human loss functions, loaded from the user's M4Human clone."""
from __future__ import annotations

import os

from models.rtmesh_backbone import load_m4human_module

_loss = load_m4human_module("m4human_loss", os.path.join("sources", "Train_and_model_loss.py"))

combined_loss = _loss.combined_loss
rot_loss = _loss.rot_loss

__all__ = [
    "combined_loss",
    "rot_loss",
]
