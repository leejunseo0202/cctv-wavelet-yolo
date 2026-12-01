"""E0-7: per-camera candidate region found by YOLO (label-free prior) on unseen cameras.

The deployment we want: a camera is installed, a detector watches its first N
frames, and the places where it found objects become that camera's candidate
region. Later frames are detected only inside the region (speed), and the part
of the region where small objects appear gets extra computation (accuracy).

This script checks, without training, whether such a region is good enough:

  1. For each hold-out camera (never seen in training), take its first N frames
     in time order and run a detector trained on the other cameras.
  2. Build heatmaps from the detections (all boxes / small boxes only) and,
     as the upper bound, from the ground truth of the same N frames (oracle).
  3. On the camera's remaining frames (other dates when available) measure
     how much image area each map needs to cover 90 / 95 / 99 % of the
     ground-truth objects (all objects, and small objects). The horizontal
     split (top rows) is the baseline for small objects.

Outputs (results/phase0/pseudo_prior/)
  summary.md, per_camera.csv, coverage_<all|small>.png

    python scripts/pseudo_prior.py --weights runs/sweeps/H1_epochs/e80/weights/best.pt
"""

import argparse
import csv
import os
from collections import defaultdict

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scene_heatmaps import AREAS, area_at, coverage_curves, heatmap
from wavelet_yolo.dataset_index import DEFAULT_SMALL_PX, label_path, parse_name, read_labels, small_mask

TARGETS = (0.90, 0.95, 0.99)


def time_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    cam, date, frame = parse_name(path)
    middle = "_".join(stem.split("_")[2:-1])
    return date, middle, frame


def load_list(path, cameras=None):
    by_cam = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.strip()
            if p:
                cam = parse_name(p)[0]
                if cameras is None or cam in cameras:
                    by_cam[cam].append(p)
    return {c: sorted(v, key=time_key) for c, v in by_cam.items()}


def split_obs_eval(paths, n_obs):
    """First n_obs frames observe; evaluation uses frames from other dates (else the rest)."""
    obs = paths[:n_obs]
    obs_dates = {parse_name(p)[1] for p in obs}
    rest = paths[n_obs:]
    other = [p for p in rest if parse_name(p)[1] not in obs_dates]
    return obs, (other if len(other) >= 50 else rest), bool(len(other) >= 50)


def detect(weights, paths, conf, imgsz, device, batch):
    """path -> (N, 5) [cls, xc, yc, w, h] normalized detections."""
    from ultralytics import YOLO

    model = YOLO(weights)
    out = {}
    for i in range(0, len(paths), 256):
        chunk = paths[i:i + 256]
        for p, r in zip(chunk, model.predict(chunk, imgsz=imgsz, conf=conf, device=device, half=str(device) != "cpu",
                                             batch=batch, verbose=False, stream=True)):
            b = r.boxes
            out[p] = np.concatenate([b.cls.cpu().numpy()[:, None], b.xywhn.cpu().numpy()], 1).astype(np.float32) \
                if len(b) else np.zeros((0, 5), np.float32)
    return out


def centers(label_arrays, small_only, small_px):
    pts = [lab[small_mask(lab, small_px)] if small_only else lab for lab in label_arrays]
    pts = [p[:, 1:3] for p in pts if len(p)]
    return np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)


def main(args):
    os.chdir(_bootstrap.ROOT)
    cams = set(args.cameras) if args.cameras else None
    by_cam = load_list(args.list, cams)
    n_max = max(args.n_obs)
    obs_all = [p for c in sorted(by_cam) for p in by_cam[c][:n_max]]
    print(f"{len(by_cam)} cameras, detecting on {len(obs_all)} observation frames ...")
    dets = detect(args.weights, obs_all, args.conf, args.imgsz, args.device, args.batch)
    gts = {}

    def gt(p):
        if p not in gts:
            gts[p] = read_labels(label_path(p))
        return gts[p]

    gw, gh = args.grid
    rows, curves = [], defaultdict(list)  # (n, prior, target_set) -> list of curves
    for cam in sorted(by_cam):
        for n in args.n_obs:
            obs, ev, other_dates = split_obs_eval(by_cam[cam], n)
            ev_all = centers([gt(p) for p in ev], False, args.small_px)
            ev_small = centers([gt(p) for p in ev], True, args.small_px)
            if len(ev_small) < args.min_eval:
                continue
            priors = {
                "yolo_all": centers([dets[p] for p in obs], False, args.small_px),
                "yolo_small": centers([dets[p] for p in obs], True, args.small_px),
                "oracle_all": centers([gt(p) for p in obs], False, args.small_px),
                "oracle_small": centers([gt(p) for p in obs], True, args.small_px),
            }
            row = {"camera": cam, "n_obs": n, "eval_frames": len(ev), "eval_other_dates": int(other_dates),
                   "n_eval_all": len(ev_all), "n_eval_small": len(ev_small)}
            for name, pts in priors.items():
                h = heatmap(pts, gw, gh, args.sigma) if len(pts) else np.zeros((gh, gw), np.float32)
                for tset, ev_pts in (("all", ev_all), ("small", ev_small)):
                    c2d, ch = coverage_curves(h, ev_pts)
                    curves[(n, name, tset)].append(c2d)
                    curves[(n, "split", tset)].append(ch)  # identical for every prior; averaged anyway
                    for t in TARGETS:
                        row[f"{name}:{tset}:a{int(t * 100)}"] = round(float(area_at(c2d, t)), 3)
            for tset, ev_pts in (("all", ev_all), ("small", ev_small)):
                ch = np.array([(ev_pts[:, 1] < a).mean() for a in AREAS])
                for t in TARGETS:
                    row[f"split:{tset}:a{int(t * 100)}"] = round(float(area_at(ch, t)), 3)
            rows.append(row)

    if not rows:
        raise SystemExit("no camera has enough evaluation objects")
    os.makedirs(args.out, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(args.out, "per_camera.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    names = {"split": "가로 split (위에서부터)", "yolo_all": "YOLO 전체 검출", "yolo_small": "YOLO 소형 검출",
             "oracle_all": "정답 라벨 전체 (상한)", "oracle_small": "정답 라벨 소형 (상한)"}
    n_cams = len({r["camera"] for r in rows})
    other = sum(r["eval_other_dates"] for r in rows if r["n_obs"] == args.n_obs[0])
    lines = ["# YOLO로 찾은 카메라별 후보 영역 (hold-out 카메라)", "",
             f"hold-out 카메라 {n_cams}대. 카메라마다 시간순 첫 N장을 YOLO(`{args.weights}`)로 관찰해 "
             f"후보 영역을 만들고, 나머지 프레임(다른 날짜가 있으면 다른 날짜, {other}/{n_cams}대)의 정답 객체를 "
             f"몇 %의 화면 면적으로 담는지 쟀습니다. 값은 카메라 평균 **필요 면적**(작을수록 좋음).", ""]
    if args.note:
        lines += [f"> {args.note}", ""]
    for tset, title in (("all", "전체 객체"), ("small", f"소형 객체 (긴 변 ≤ {args.small_px:.0f}px)")):
        lines += [f"## {title}", "",
                  "| 관찰 프레임 N | 영역 | 90% 포함 | 95% 포함 | 99% 포함 |", "|---|---|---|---|---|"]
        for n in args.n_obs:
            sub = [r for r in rows if r["n_obs"] == n]
            for name in ("split", "yolo_all", "yolo_small", "oracle_all", "oracle_small"):
                vals = [np.mean([r[f"{name}:{tset}:a{int(t * 100)}"] for r in sub]) * 100 for t in TARGETS]
                lines.append(f"| {n} | {names[name]} | {vals[0]:.1f}% | {vals[1]:.1f}% | {vals[2]:.1f}% |")
        lines.append("")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    for tset in ("all", "small"):
        plt.figure(figsize=(6, 4.6))
        n = args.n_obs[-1]
        for name in ("split", "yolo_all", "yolo_small", "oracle_all", "oracle_small"):
            c = curves.get((n, name, tset))
            if c:
                plt.plot(AREAS, np.mean(c, 0), label=name)
        plt.xlabel("covered image area (fraction)")
        plt.ylabel(f"covered {tset} objects (later frames)")
        plt.title(f"hold-out cameras, first {n} frames observed")
        plt.xlim(0, 0.6)
        plt.grid(alpha=0.3)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, f"coverage_{tset}.png"), dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--list", default="data/splits/holdout_test.txt", help="image list of unseen cameras")
    p.add_argument("--cameras", nargs="*")
    p.add_argument("--n-obs", type=int, nargs="+", default=[50, 200, 1000])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--grid", type=int, nargs=2, default=[160, 90], metavar=("W", "H"))
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--small-px", type=float, default=DEFAULT_SMALL_PX)
    p.add_argument("--min-eval", type=int, default=20)
    p.add_argument("--note", default="", help="caveat printed under the summary title")
    p.add_argument("--out", default="results/phase0/pseudo_prior")
    main(p.parse_args())
