"""Phase 4: per-camera small-object region found by YOLO, as masks for the wavelet branch.

For every camera, a detector (no labels) watches the camera's first --n-obs
frames in time order. The centers of its small detections give a heatmap;
the region is the smallest set of hottest cells that holds --target of those
detections (self-coverage, no labels), dilated by --dilate cells so that the
boxes around the centers fit. Two masks are written:

  masks_hard.npz   1 inside the region, 0 outside
  masks_soft.npz   heat / (heat at the region border), clipped to [0, 1]

Cameras with fewer than --min-small small detections get the horizontal band
(top 0.4 of the frame, the course setting) instead, and so does any camera not
in the lists (key "_default"). The masks are uint8 grids (--grid W H), 255 = 1.

Label-based check (written to summary.md, not used to build the masks): how
many of the small ground-truth objects in --check-list fall inside each
camera's hard mask, and how much of the frame the mask covers.

    python scripts/build_region_masks.py --weights runs/sweeps/A_ablation/A1_s0/weights/best.pt

--from-priors instead turns the course project's per-scene record (configs/scene_priors.json:
camera -> 95th percentile of the small boxes' bottom edge, from the training labels) into
per-camera band masks with the course ramp (1 at the top -> 0 at the recorded line), so the
recorded band can travel with augmentation in training (ablation B1). No detector is run.

    python scripts/build_region_masks.py --from-priors configs/scene_priors.json --out results/phase4/record
"""

import argparse
import json
import os
from collections import defaultdict

import _bootstrap  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pseudo_prior import centers, detect, time_key
from scene_heatmaps import heatmap
from wavelet_yolo.dataset_index import DEFAULT_SMALL_PX, label_path, parse_name, read_labels, small_mask
from wavelet_yolo.region_mask import DEFAULT_KEY


def load_pool(lists):
    by_cam = defaultdict(set)
    for path in lists:
        with open(path) as f:
            for line in f:
                p = line.strip()
                if p:
                    by_cam[parse_name(p)[0]].add(p)
    return {c: sorted(v, key=time_key) for c, v in by_cam.items()}


def band(gw, gh, ratio, ramp):
    rows = np.arange(gh) + 0.5
    v = np.clip(1.0 - rows / (ratio * gh), 0.0, 1.0) if ramp else (rows < ratio * gh).astype(np.float32)
    return np.repeat(v[:, None], gw, 1).astype(np.float32)


def region(pts, gw, gh, sigma, target, dilate):
    """(hard, soft) masks in [0, 1] from normalized small-detection centers."""
    h = heatmap(pts, gw, gh, sigma)
    xi = np.clip((pts[:, 0] * gw).astype(int), 0, gw - 1)
    yi = np.clip((pts[:, 1] * gh).astype(int), 0, gh - 1)
    # smallest heat threshold that keeps `target` of the detections inside
    tau = float(np.quantile(h[yi, xi], 1.0 - target))
    tau = max(tau, 1e-6)
    core = (h >= tau).astype(np.uint8)
    k = 2 * dilate + 1
    hard = cv2.dilate(core, np.ones((k, k), np.uint8)).astype(np.float32) if dilate else core.astype(np.float32)
    soft = np.clip(h / tau, 0.0, 1.0).astype(np.float32)
    return hard, soft


def from_priors(args):
    gw, gh = args.grid
    with open(args.from_priors, encoding="utf-8") as f:
        priors = json.load(f)
    masks = {cam: band(gw, gh, float(r), True) for cam, r in priors.items()}
    masks[DEFAULT_KEY] = band(gw, gh, args.band, True)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "masks_soft.npz"),
                        **{k: np.round(v * 255).astype(np.uint8) for k, v in masks.items()})
    r = np.array(list(priors.values()), float)
    lines = ["# 개별연구 장면별 기록으로 만든 띠 마스크 (Phase 4 B1)", "",
             f"`{args.from_priors}`의 카메라 {len(priors)}대 비율(소형 객체 아래 경계의 95백분위, 학습 라벨)로 카메라마다 "
             "위쪽 띠를 만들었습니다. 띠 안은 위 1 → 기록선 0의 램프(개별연구와 같음)이고, 기록이 없는 카메라는 "
             f"위 {args.band:.0%} 띠를 씁니다. 학습 때 마스크는 이미지와 함께 증강됩니다.", "",
             f"- 기록선 평균 {r.mean() * 100:.1f}% (최소 {r.min() * 100:.1f}%, 최대 {r.max() * 100:.1f}%)",
             f"- 마스크 평균 면적(램프 가중) {np.mean([m.mean() for k, m in masks.items() if k != DEFAULT_KEY]) * 100:.1f}%"]
    with open(os.path.join(args.out, "masks.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(args):
    os.chdir(_bootstrap.ROOT)
    if args.from_priors:
        return from_priors(args)
    gw, gh = args.grid
    pool = load_pool(args.lists)
    obs = {c: v[: args.n_obs] for c, v in pool.items()}
    frames = [p for c in sorted(obs) for p in obs[c]]
    print(f"{len(obs)} cameras, detecting on {len(frames)} observation frames ...")
    dets = detect(args.weights, frames, args.conf, args.imgsz, args.device, args.batch)

    hard, soft, info = {}, {}, {}
    for cam in sorted(obs):
        pts = centers([dets[p] for p in obs[cam]], True, args.small_px)
        if len(pts) < args.min_small:
            hard[cam], soft[cam] = band(gw, gh, args.band, False), band(gw, gh, args.band, True)
            info[cam] = {"n_small_det": int(len(pts)), "fallback": True}
        else:
            hard[cam], soft[cam] = region(pts, gw, gh, args.sigma, args.target, args.dilate)
            info[cam] = {"n_small_det": int(len(pts)), "fallback": False}
        info[cam]["area_hard"] = float(hard[cam].mean())
        info[cam]["area_soft"] = float(soft[cam].mean())
    hard[DEFAULT_KEY], soft[DEFAULT_KEY] = band(gw, gh, args.band, False), band(gw, gh, args.band, True)

    os.makedirs(args.out, exist_ok=True)
    for name, d in (("hard", hard), ("soft", soft)):
        np.savez_compressed(os.path.join(args.out, f"masks_{name}.npz"),
                            **{k: np.round(v * 255).astype(np.uint8) for k, v in d.items()})

    # label-based check on later frames (other dates / the official val)
    check = load_pool(args.check_list) if args.check_list else {}
    band_hard = band(gw, gh, args.band, False)
    for cam, paths in check.items():
        if cam not in hard:
            continue
        pts = []
        for p in paths[:: max(1, len(paths) // args.check_max)][: args.check_max]:
            lab = read_labels(label_path(p))
            if len(lab):
                pts.append(lab[small_mask(lab, args.small_px)][:, 1:3])
        pts = np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)
        if len(pts):
            xi = np.clip((pts[:, 0] * gw).astype(int), 0, gw - 1)
            yi = np.clip((pts[:, 1] * gh).astype(int), 0, gh - 1)
            info[cam].update(n_small_gt=int(len(pts)), cover_hard=float(hard[cam][yi, xi].mean()),
                             cover_band=float(band_hard[yi, xi].mean()))
    with open(os.path.join(args.out, "masks.json"), "w", encoding="utf-8") as f:
        json.dump({"weights": args.weights, "n_obs": args.n_obs, "target": args.target, "dilate": args.dilate,
                   "grid": [gw, gh], "sigma": args.sigma, "band": args.band, "cameras": info}, f, indent=1)

    cams = [c for c in sorted(info)]
    fb = [c for c in cams if info[c]["fallback"]]
    chk = [c for c in cams if "cover_hard" in info[c]]
    lines = ["# YOLO로 찾은 카메라별 소형 객체 영역 (Phase 4 마스크)", "",
             f"카메라 {len(cams)}대마다 시간순 첫 {args.n_obs}장을 `{args.weights}`로 관찰해, 소형 검출 중심의 "
             f"{args.target * 100:.0f}%를 담는 가장 작은 영역을 {args.dilate}칸 넓혀 마스크로 만들었습니다(라벨 사용 안 함). "
             f"소형 검출이 {args.min_small}개 미만인 카메라 {len(fb)}대는 가로 띠(위 {args.band:.0%})를 씁니다.", "",
             f"- hard 마스크 평균 면적: 화면의 {np.mean([info[c]['area_hard'] for c in cams]) * 100:.1f}% "
             f"(가로 띠 {band_hard.mean() * 100:.1f}%)"]
    if chk:
        lines.append(
            f"- 확인용(라벨 사용): `{', '.join(args.check_list)}`의 소형 정답 객체 중 hard 마스크 안 비율 "
            f"{np.mean([info[c]['cover_hard'] for c in chk]) * 100:.1f}%, 가로 띠 안 비율 "
            f"{np.mean([info[c]['cover_band'] for c in chk]) * 100:.1f}% (카메라 {len(chk)}대 평균)")
    lines += ["", "| 카메라 | 소형 검출 | 대체(가로 띠) | hard 면적 | 소형 정답 수 | hard 안 | 가로 띠 안 |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for c in cams:
        i = info[c]
        lines.append(f"| {c} | {i['n_small_det']} | {'예' if i['fallback'] else ''} | {i['area_hard'] * 100:.1f}% | "
                     f"{i.get('n_small_gt', '')} | " + (f"{i['cover_hard'] * 100:.1f}% | {i['cover_band'] * 100:.1f}%"
                                                        if 'cover_hard' in i else " | ") + " |")
    with open(os.path.join(args.out, "masks.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))

    n = len(cams)
    cols = 10
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.0 + 0.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, c in zip(axes.ravel(), cams):
        ax.imshow(soft[c], cmap="magma", vmin=0, vmax=1)
        ax.contour(hard[c], levels=[0.5], colors="c", linewidths=0.6)
        ax.set_title(c, fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "masks.png"), dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", help="observer detector (never sees labels here)")
    p.add_argument("--from-priors", default=None, help="camera -> split ratio json (course record); no detector")
    p.add_argument("--lists", nargs="+", default=["data/splits/screen_train.txt", "data/splits/holdout_test.txt"],
                   help="image lists; each camera is observed on its first frames in time order")
    p.add_argument("--check-list", nargs="*", default=["data/splits/screen_test.txt"],
                   help="label-based check only (empty to skip)")
    p.add_argument("--check-max", type=int, default=500, help="frames per camera for the check")
    p.add_argument("--n-obs", type=int, default=200)
    p.add_argument("--target", type=float, default=0.95)
    p.add_argument("--dilate", type=int, default=3, help="cells (grid 160 x 90 on 640 x 360: 1 cell = 4 px)")
    p.add_argument("--min-small", type=int, default=20)
    p.add_argument("--band", type=float, default=0.4, help="fallback: top fraction of the frame")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--grid", type=int, nargs=2, default=[160, 90], metavar=("W", "H"))
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--small-px", type=float, default=DEFAULT_SMALL_PX)
    p.add_argument("--out", default="results/phase4")
    a = p.parse_args()
    if not a.weights and not a.from_priors:
        p.error("--weights or --from-priors is required")
    main(a)
