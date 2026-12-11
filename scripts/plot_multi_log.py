"""Training curves of a train_multi.py run."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = dict(heat=1.0, offset=1.0, betas=0.3, pose=15.0, root=1.0, pelvis=10.0)


def plot(exp):
    path = os.path.join(exp, "train_log.jsonl")
    if not os.path.exists(path):
        return
    recs = [json.loads(l) for l in open(path)]
    cfg_path = os.path.join(exp, "run_config.json")
    w = dict(W)
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        w = {k: cfg.get(f"w_{k}", v) for k, v in W.items()}
    ep = [r["epoch"] for r in recs]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    ax = axs[0, 0]
    ax.plot(ep, [r["train"]["total"] for r in recs], "k-o", ms=3)
    ax.set_title("train loss (total)"); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    ax = axs[0, 1]
    for k in W:
        if all(k in r["train"] for r in recs):
            ax.plot(ep, [r["train"][k] * w[k] for r in recs], "-o", ms=3, label=f"{k} x{w[k]:g}")
    ax.set_yscale("log"); ax.set_title("train loss parts (weighted)"); ax.set_xlabel("epoch")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axs[0, 2]
    ax.plot(ep, [r["lr"] for r in recs], "-o", ms=3)
    ax.set_title("learning rate"); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    val = [r for r in recs if "val" in r]
    if val:
        ve = [r["epoch"] for r in val]
        ax = axs[1, 0]
        for k in ("V", "S", "T", "PA_S"):
            ax.plot(ve, [r["val"]["all"].get(k, float("nan")) for r in val], "-o", ms=3, label=k)
        ax.set_title("val error, all (cm)"); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
        ax = axs[1, 1]
        for p, c in (("A", "tab:red"), ("B", "tab:orange")):
            for k, ls in (("V", "-"), ("T", "--"), ("PA_S", ":")):
                ax.plot(ve, [r["val"]["by_person"].get(p, {}).get(k, float("nan")) for r in val], ls, c=c,
                        marker="o", ms=3, label=f"{p} {k}")
        ax.set_title("val error by person (cm)  A = back, B = front"); ax.set_xlabel("epoch")
        ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
        ax = axs[1, 2]
        ax.plot(ve, [r["val"]["all"].get("Q", float("nan")) for r in val], "-o", ms=3, label="Q (deg)")
        ax2 = ax.twinx()
        ax2.plot(ve, [r["val"]["n_extra_pred"] for r in val], "s--", c="gray", ms=3, label="extra preds")
        ax2.plot(ve, [r["val"]["n_unmatched_gt"] for r in val], "^--", c="purple", ms=3, label="unmatched GT")
        ax.set_title("val joint rotation error / detection counts"); ax.set_xlabel("epoch")
        ax.legend(loc="upper left"); ax2.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(os.path.basename(os.path.normpath(exp)))
    fig.tight_layout()
    fig.savefig(os.path.join(exp, "curves.png"), dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    plot(sys.argv[1])
