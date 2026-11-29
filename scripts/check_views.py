"""Phase 0 (E0-4): does a camera keep the same view across dates (PTZ check)?

For every (camera, date) group a mean grayscale thumbnail is built from up to
--per-group evenly spaced frames. Each group is compared with the median
thumbnail of its camera (Pearson correlation of the edge maps, which ignores
day/night brightness more than raw pixels do). Groups below --threshold are
flagged: a static scene prior would be wrong for them.

Outputs
  <out>/views.csv                      camera, date, split, frames, corr, flagged
  <sheet-dir>/<camera>.jpg             thumbnails per date (dataset images:
                                       keep out of the public repo)

    python scripts/check_views.py --data-root data
"""

import argparse
import csv
import os
from collections import defaultdict

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from wavelet_yolo.dataset_index import IMG_EXTS, parse_name


def thumb(path, size):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def edges(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def contact_sheet(items, size, cols=6):
    w, h = size
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (h + 18), cols * w), 255, np.uint8)
    for i, (label, img, flagged) in enumerate(items):
        r, c = divmod(i, cols)
        y, x = r * (h + 18), c * w
        sheet[y : y + h, x : x + w] = np.clip(img, 0, 255).astype(np.uint8)
        cv2.putText(sheet, label, (x + 2, y + h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0 if not flagged else 128, 1)
    return sheet


def main(args):
    size = tuple(args.thumb)
    groups = defaultdict(list)
    for split in args.splits:
        d = os.path.join(args.data_root, "images", split)
        for name in os.listdir(d):
            if name.lower().endswith(IMG_EXTS):
                cam, date, frame = parse_name(name)
                groups[(cam, date, split)].append((frame, os.path.join(d, name)))

    means = {}
    for key, files in groups.items():
        files.sort()
        idx = np.linspace(0, len(files) - 1, min(args.per_group, len(files))).round().astype(int)
        ts = [t for t in (thumb(files[i][1], size) for i in sorted(set(idx))) if t is not None]
        if ts:
            means[key] = (np.mean(ts, axis=0), len(ts))

    by_cam = defaultdict(list)
    for key in means:
        by_cam[key[0]].append(key)

    os.makedirs(args.out, exist_ok=True)
    rows, flagged_cams = [], set()
    for cam, keys in sorted(by_cam.items()):
        ref = edges(np.median([means[k][0] for k in keys], axis=0))
        items = []
        for k in sorted(keys, key=lambda k: (k[1], k[2])):
            c = corr(edges(means[k][0]), ref)
            flag = c < args.threshold
            flagged_cams.update([cam] if flag else [])
            rows.append({"camera": cam, "date": k[1], "split": k[2], "frames": means[k][1], "corr": round(c, 3), "flagged": int(flag)})
            items.append((f"{k[1]} {k[2]} {c:.2f}{' !' if flag else ''}", means[k][0], flag))
        if args.sheet_dir:
            os.makedirs(args.sheet_dir, exist_ok=True)
            cv2.imwrite(os.path.join(args.sheet_dir, f"{cam}.jpg"), contact_sheet(items, size))

    with open(os.path.join(args.out, "views.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_flag = sum(r["flagged"] for r in rows)
    print(f"{len(by_cam)} cameras, {len(rows)} (camera, date, split) groups, {n_flag} flagged (corr < {args.threshold})")
    if flagged_cams:
        print("cameras with a possible view change:", ", ".join(sorted(flagged_cams)))
    print(f"saved {os.path.join(args.out, 'views.csv')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--per-group", type=int, default=10)
    p.add_argument("--thumb", type=int, nargs=2, default=[192, 108], metavar=("W", "H"))
    p.add_argument("--threshold", type=float, default=0.7)
    p.add_argument("--out", default="results/phase0")
    p.add_argument("--sheet-dir", default="outputs/phase0/views")
    main(p.parse_args())
