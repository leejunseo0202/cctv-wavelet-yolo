"""Phase 0 (E0-3): per-camera 2D small-object heatmaps vs. the horizontal split.

1. Prior: for each camera, the centers of small objects in --prior-split are
   accumulated on a grid, Gaussian-blurred and normalized to [0, 1].
2. Analysis: on --eval-split (other frames of the same cameras) we ask how
   much image area each prior has to cover to contain a given fraction of the
   small objects:
     * horizontal split: the top `a` fraction of rows       (current method)
     * 2D heatmap:       the `a` fraction of cells with the highest heat
   Ties in the heatmap (e.g. zero-heat cells) are broken top-to-bottom, so the
   2D prior falls back to the horizontal one where it has no information.
   A curve that reaches high coverage at small area means the wavelet branch
   (or a sparse P2 head) could be restricted to a smaller region.

Outputs
  <prior-out>                         heatmaps, npz {camera: float16 [gh, gw]}
  <out>/coverage_curve.{csv,png}      macro-average coverage vs. area
  <out>/heatmap_stats.csv             per-camera numbers at fixed operating points
  <overlay-dir>/<camera>.jpg          heatmap over a sample frame (dataset
                                      images: keep out of the public repo)

    python scripts/scene_heatmaps.py --data-root data
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import _bootstrap  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavelet_yolo.dataset_index import DEFAULT_SMALL_PX, index_split, small_mask

AREAS = np.linspace(0, 1, 101)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def collect_centers(entries, small_px, all_objects):
    """camera -> (N, 2) array of normalized (x, y) object centers."""
    pts = defaultdict(list)
    for e in entries:
        lab = e.labels
        if len(lab) == 0:
            continue
        sel = np.ones(len(lab), bool) if all_objects else small_mask(lab, small_px)
        if sel.any():
            pts[e.camera].append(lab[sel][:, 1:3])
    return {c: np.concatenate(v) for c, v in pts.items()}


def heatmap(points, gw, gh, sigma):
    h = np.zeros((gh, gw), np.float32)
    xi = np.clip((points[:, 0] * gw).astype(int), 0, gw - 1)
    yi = np.clip((points[:, 1] * gh).astype(int), 0, gh - 1)
    np.add.at(h, (yi, xi), 1.0)
    if sigma > 0:
        h = cv2.GaussianBlur(h, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)
    return h / h.max() if h.max() > 0 else h


def cell_rank(h):
    """Rank of every cell (0 = covered first): by heat, ties top-to-bottom, left-to-right."""
    gh, gw = h.shape
    rows = np.repeat(np.arange(gh), gw)
    order = np.lexsort((np.arange(gh * gw), rows, -h.ravel()))
    rank = np.empty(gh * gw, int)
    rank[order] = np.arange(gh * gw)
    return rank.reshape(gh, gw)


def coverage_curves(h, pts):
    """Coverage of `pts` vs. covered area, for the 2D heatmap and the horizontal split."""
    gh, gw = h.shape
    n_cells = gh * gw
    xi = np.clip((pts[:, 0] * gw).astype(int), 0, gw - 1)
    yi = np.clip((pts[:, 1] * gh).astype(int), 0, gh - 1)
    pt_rank = cell_rank(h)[yi, xi]  # object is covered once area > rank / n_cells
    cov_2d = np.array([(pt_rank < a * n_cells).mean() for a in AREAS])
    cov_h = np.array([(pts[:, 1] < a).mean() for a in AREAS])
    return cov_2d, cov_h


def area_at(curve, target):
    """Smallest area whose coverage reaches `target`."""
    idx = np.argmax(curve >= target)
    return AREAS[idx] if curve[idx] >= target else 1.0


def sample_image(entries):
    for e in entries:
        if os.path.exists(e.path):
            return e.path
    return None


def overlay(img_path, h, ratios, out_path):
    img = cv2.imread(img_path)
    if img is None:
        return
    H, W = img.shape[:2]
    hm = cv2.resize(h, (W, H), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(img, 0.55, color, 0.45, 0)
    for label, r, col in ratios:
        y = int(r * H)
        cv2.line(out, (0, y), (W, y), col, 3)
        cv2.putText(out, label, (10, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    cv2.imwrite(out_path, cv2.resize(out, (W // 2, H // 2)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(args):
    gw, gh = args.grid
    prior_entries = index_split(args.data_root, args.prior_split, keep_labels=True, small_px=args.small_px)
    eval_entries = index_split(args.data_root, args.eval_split, keep_labels=True, small_px=args.small_px)
    prior_pts = collect_centers(prior_entries, args.small_px, args.all_objects)
    eval_pts = collect_centers(eval_entries, args.small_px, args.all_objects)
    scene_ratios = {}
    if args.scene_priors and os.path.exists(args.scene_priors):
        with open(args.scene_priors, encoding="utf-8") as f:
            scene_ratios = json.load(f)

    heatmaps = {c: heatmap(p, gw, gh, args.sigma) for c, p in prior_pts.items() if len(p) >= args.min_objects}
    os.makedirs(os.path.dirname(args.prior_out) or ".", exist_ok=True)
    np.savez_compressed(args.prior_out, **{c: h.astype(np.float16) for c, h in heatmaps.items()})
    print(f"{len(heatmaps)} camera heatmaps ({gw}x{gh}, sigma {args.sigma}) -> {args.prior_out}")

    os.makedirs(args.out, exist_ok=True)
    by_cam_img = defaultdict(list)
    for e in prior_entries:
        by_cam_img[e.camera].append(e)

    curves_2d, curves_h, rows = [], [], []
    for cam, h in sorted(heatmaps.items()):
        pts = eval_pts.get(cam)
        if pts is None or len(pts) < args.min_eval:
            continue
        c2d, ch = coverage_curves(h, pts)
        curves_2d.append(c2d)
        curves_h.append(ch)
        r_scene = scene_ratios.get(cam, 0.4)
        rows.append({
            "camera": cam,
            "n_prior": len(prior_pts[cam]),
            "n_eval": len(pts),
            "cov_split0.4": round(float(np.interp(0.4, AREAS, ch)), 4),
            "cov_2d_area0.4": round(float(np.interp(0.4, AREAS, c2d)), 4),
            "scene_ratio": r_scene,
            "cov_scene_ratio": round(float(np.interp(r_scene, AREAS, ch)), 4),
            "cov_2d_same_area": round(float(np.interp(r_scene, AREAS, c2d)), 4),
            "area90_split": round(float(area_at(ch, 0.9)), 3),
            "area90_2d": round(float(area_at(c2d, 0.9)), 3),
        })
        if args.overlay_dir:
            img = sample_image(by_cam_img[cam])
            if img:
                os.makedirs(args.overlay_dir, exist_ok=True)
                overlay(img, h, [("split 0.4", 0.4, (255, 255, 255)), (f"scene {r_scene:.2f}", r_scene, (0, 255, 255))],
                        os.path.join(args.overlay_dir, f"{cam}.jpg"))

    if not rows:
        print("no camera has enough objects in both splits")
        return

    with open(os.path.join(args.out, "heatmap_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    m2d, mh = np.mean(curves_2d, axis=0), np.mean(curves_h, axis=0)
    with open(os.path.join(args.out, "coverage_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["area", "coverage_horizontal", "coverage_2d"])
        w.writerows(zip(AREAS.round(3), mh.round(4), m2d.round(4)))

    plt.figure(figsize=(5.5, 4.5))
    plt.plot(AREAS, mh, label=f"horizontal split (AUC {_trapz(mh, AREAS):.3f})")
    plt.plot(AREAS, m2d, label=f"2D heatmap (AUC {_trapz(m2d, AREAS):.3f})")
    plt.axvline(0.4, color="gray", ls="--", lw=1)
    plt.xlabel("covered image area (fraction)")
    plt.ylabel(f"covered {'objects' if args.all_objects else 'small objects'} ({args.eval_split})")
    plt.title(f"{len(rows)} cameras, macro average")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "coverage_curve.png"), dpi=200)

    a90_h = np.mean([r["area90_split"] for r in rows])
    a90_2d = np.mean([r["area90_2d"] for r in rows])
    print(f"cameras analysed: {len(rows)}")
    print(f"coverage at area 0.4      : split {np.interp(0.4, AREAS, mh):.3f} | 2D {np.interp(0.4, AREAS, m2d):.3f}")
    print(f"mean area for 90% coverage: split {a90_h:.3f} | 2D {a90_2d:.3f}")
    print(f"saved {args.out}/coverage_curve.png, heatmap_stats.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--prior-split", default="train")
    p.add_argument("--eval-split", default="val")
    p.add_argument("--grid", type=int, nargs=2, default=[160, 90], metavar=("W", "H"))
    p.add_argument("--sigma", type=float, default=2.0, help="Gaussian blur in grid cells")
    p.add_argument("--small-px", type=float, default=DEFAULT_SMALL_PX)
    p.add_argument("--all-objects", action="store_true", help="use every object, not only small ones")
    p.add_argument("--min-objects", type=int, default=20, help="min prior objects for a camera heatmap")
    p.add_argument("--min-eval", type=int, default=20, help="min eval objects to include a camera in the analysis")
    p.add_argument("--scene-priors", default="configs/scene_priors.json")
    p.add_argument("--prior-out", default="data/priors/heatmap_small.npz")
    p.add_argument("--out", default="results/phase0/heatmaps")
    p.add_argument("--overlay-dir", default="outputs/phase0/heatmap_overlays")
    main(p.parse_args())
