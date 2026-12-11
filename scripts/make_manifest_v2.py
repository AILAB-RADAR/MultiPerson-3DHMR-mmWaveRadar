"""Training manifest on the refined pseudo-GT, with splits from the sessions YAML."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, help="manifest JSON files (build or v2)")
    ap.add_argument("--sessions", nargs="+", required=True, help="sessions YAML files (clip -> fold)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt-name", default="rgb_gt_v3", help="GT folder the manifest points to")
    args = ap.parse_args()
    fold = {}
    for path in args.sessions:
        for c in yaml.safe_load(open(path, encoding="utf-8"))["clips"]:
            fold[c["name"]] = int(c.get("fold", 0))
    out, left_out, replaced = {}, [], []
    for path in args.inputs:
        for e in json.load(open(path)):
            name = e["clip_name"]
            if name not in fold:
                left_out.append(name)
                continue
            if name in out:
                replaced.append(name)
            e["rgb_gt_dir"] = re.sub(r"/rgb_gt(_v\d+)?/", f"/{args.gt_name}/", e["rgb_gt_dir"])
            e["fold"] = fold[name]
            out[name] = e
    out = list(out.values())
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(out)} clips -> {args.out}, folds {dict(sorted(Counter(e['fold'] for e in out).items()))}"
          + (f", left out (not in sessions): {left_out}" if left_out else "")
          + (f", taken from the later input: {replaced}" if replaced else ""))


if __name__ == "__main__":
    main()
