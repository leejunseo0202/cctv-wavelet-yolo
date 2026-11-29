"""Compute a per-camera split ratio from the training labels.

For each camera, take the bottom edge (y_center + h/2, normalized) of every
small object (longest side <= --small-px on the original 1920x1080 frame) and
use its --percentile-th percentile as the split ratio: the wavelet branch is
applied above that line. Cameras with <= --min-objects small objects are skipped
(they fall back to the default ratio, 0.4).
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def main(args):
    bottoms = defaultdict(list)
    for path in glob.glob(os.path.join(args.labels, "*.txt")):
        scene = os.path.basename(path).split("_")[0]
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, _, yc, w, h = map(float, parts[:5])
                if max(w * args.img_w, h * args.img_h) <= args.small_px:
                    bottoms[scene].append(yc + h / 2)

    priors = {
        s: round(float(np.percentile(v, args.percentile)), 3) for s, v in bottoms.items() if len(v) > args.min_objects
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(priors, f, indent=4)
    print(f"{len(priors)} scenes -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="data/labels/train")
    p.add_argument("--out", default="configs/scene_priors.json")
    p.add_argument("--small-px", type=float, default=40)
    p.add_argument("--percentile", type=float, default=95)
    p.add_argument("--min-objects", type=int, default=10)
    p.add_argument("--img-w", type=int, default=1920)
    p.add_argument("--img-h", type=int, default=1080)
    main(p.parse_args())
