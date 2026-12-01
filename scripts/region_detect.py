"""Phase 3 (D1-D3): detect only inside each camera's candidate region, and measure speed.

Deployment being simulated: a new camera is installed, the detector watches
its first --n-obs frames on the whole image, and the places where it found
objects become the camera's candidate region (once per camera, no labels).
Afterwards every frame is processed only inside that region:

  D1  crop_<model>@t     one rectangle around the detections that hold t of
                         the observed objects (t = 1: all of them)
      band2_<model>@t    the same detections split into two stacked rectangles
                         (less empty road side) — two forward passes
  D2  casc@t             light model (YOLOv8n) on the candidate rectangle +
                         P2 model only on the small-object rectangle
      casc_<px>@t        the same with the small-object box built from detections up to
                         --alt-small-px (E0-8: the P2 gain lasts beyond the 40 px definition)
  (B) zoom               P2 model on the whole frame + the small-object
                         rectangle again at 2x (more compute, for accuracy)
  ref full_<model>       whole frame (the usual way)

Crops keep the full-frame scale (no resizing) and are padded to a multiple of
32, so a crop costs about its area. Detections from several crops are merged
with NMS and scored with COCO AP on the camera's later frames (other dates
when available) against ALL ground-truth objects, so objects outside the
region count as misses.

Speed: Ultralytics per-image timings (FP16, batch 1, image already decoded):
`inference` = forward pass, `e2e` = letterbox + forward + NMS; medians over
frames. GFLOPs scale the 640 x 640 count by the padded crop area.

Outputs (results/phase3/): summary.md, configs.csv, per_camera.csv,
speed_accuracy.png, regions.json; results/gates/G3.md (automatic verdict).

    python scripts/region_detect.py --v8n runs/sweeps/A_ablation/A0_s0/weights/best.pt \\
        --p2 runs/sweeps/A_ablation/A1_s0/weights/best.pt
"""

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict

import _bootstrap  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pseudo_prior import detect, load_list, split_obs_eval
from scene_heatmaps import heatmap
from wavelet_yolo.coco_eval import build_gt, score
from wavelet_yolo.dataset_index import DEFAULT_SMALL_PX, label_path, read_labels, small_mask

S = 32  # stride: crops are snapped to multiples of it


def select(d, t, gw=160, gh=90, sigma=2.0):
    """Detections (N, 5 normalized [cls, xc, yc, w, h]) inside the hottest cells holding t of them."""
    if t >= 1.0 or len(d) < 2:
        return d
    h = heatmap(d[:, 1:3], gw, gh, sigma)
    xi = np.clip((d[:, 1] * gw).astype(int), 0, gw - 1)
    yi = np.clip((d[:, 2] * gh).astype(int), 0, gh - 1)
    v = h[yi, xi]
    return d[v >= np.quantile(v, 1.0 - t)]


def snap(x0, y0, x1, y1, W, H, margin):
    x0 = max(0, int(math.floor((x0 - margin) / S)) * S)
    y0 = max(0, int(math.floor((y0 - margin) / S)) * S)
    x1 = min(W, int(math.ceil((x1 + margin) / S)) * S)
    y1 = min(H, int(math.ceil((y1 + margin) / S)) * S)
    return [x0, y0, max(x1, x0 + S), max(y1, y0 + S)]


def boxes_px(d, W, H):
    xc, yc, w, h = d[:, 1] * W, d[:, 2] * H, d[:, 3] * W, d[:, 4] * H
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1)


def one_rect(d, W, H, margin):
    b = boxes_px(d, W, H)
    return [snap(b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(), W, H, margin)]


def two_rects(d, W, H, margin):
    """Split the detections by center height into two groups with the smallest total rectangle area."""
    if len(d) < 4:
        return one_rect(d, W, H, margin)
    b = boxes_px(d, W, H)
    b = b[np.argsort((b[:, 1] + b[:, 3]) / 2)]
    pre = [np.minimum.accumulate(b[:, 0]), np.minimum.accumulate(b[:, 1]),
           np.maximum.accumulate(b[:, 2]), np.maximum.accumulate(b[:, 3])]
    suf = [np.minimum.accumulate(b[::-1, 0])[::-1], np.minimum.accumulate(b[::-1, 1])[::-1],
           np.maximum.accumulate(b[::-1, 2])[::-1], np.maximum.accumulate(b[::-1, 3])[::-1]]
    best, best_i = None, None
    for i in range(1, len(b)):
        a = (pre[2][i - 1] - pre[0][i - 1]) * (pre[3][i - 1] - pre[1][i - 1])
        c = (suf[2][i] - suf[0][i]) * (suf[3][i] - suf[1][i])
        if best is None or a + c < best:
            best, best_i = a + c, i
    r1 = snap(pre[0][best_i - 1], pre[1][best_i - 1], pre[2][best_i - 1], pre[3][best_i - 1], W, H, margin)
    r2 = snap(suf[0][best_i], suf[1][best_i], suf[2][best_i], suf[3][best_i], W, H, margin)
    single = one_rect(d, W, H, margin)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return [r1, r2] if area(r1) + area(r2) < 0.9 * area(single[0]) else single


class Runner:
    def __init__(self, weights, device, conf, half):
        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import get_flops

        self.model = YOLO(weights)
        self.device, self.conf, self.half = device, conf, half
        self.gflops640 = get_flops(self.model.model, 640)

    def __call__(self, img, rect, scale=1):
        x0, y0, x1, y1 = rect
        crop = img[y0:y1, x0:x1]
        if scale != 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = crop.shape[:2]
        sz = (int(math.ceil(h / S)) * S, int(math.ceil(w / S)) * S)
        r = self.model.predict(crop, imgsz=list(sz), conf=self.conf, iou=0.7, max_det=300, half=self.half,
                               device=self.device, verbose=False)[0]
        b = r.boxes
        xyxy = b.xyxy.float().cpu() / scale + torch.tensor([x0, y0, x0, y0], dtype=torch.float32)
        sp = r.speed
        return (xyxy, b.conf.float().cpu(), b.cls.float().cpu(), sp["inference"],
                sp["preprocess"] + sp["inference"] + sp["postprocess"], self.gflops640 * sz[0] * sz[1] / 640 ** 2,
                sz[0] * sz[1])


def merge(parts):
    import torchvision

    if len(parts) == 1:
        return parts[0][:3]
    xyxy = torch.cat([p[0] for p in parts])
    conf = torch.cat([p[1] for p in parts])
    cls = torch.cat([p[2] for p in parts])
    keep = torchvision.ops.batched_nms(xyxy, conf, cls.long(), 0.7)[:300]
    return xyxy[keep], conf[keep], cls[keep]


def inside(pts, rects, W, H):
    if not len(pts):
        return np.zeros(0, bool)
    x, y = pts[:, 0] * W, pts[:, 1] * H
    ok = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in rects:
        ok |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    return ok


def main(args):
    os.chdir(_bootstrap.ROOT)
    device = args.device
    half = str(device) != "cpu"
    by_cam = load_list(args.list, set(args.cameras) if args.cameras else None)

    obs, ev, ev_other = {}, {}, {}
    for cam, paths in by_cam.items():
        o, e, other = split_obs_eval(paths, args.n_obs)
        if len(e) < args.min_eval_frames:
            continue
        step = max(1, len(e) // args.max_eval)
        obs[cam], ev[cam], ev_other[cam] = o, e[::step][: args.max_eval], other
    cams = sorted(obs)
    print(f"{len(cams)} cameras: observing {sum(len(v) for v in obs.values())} frames with {args.p2} ...")
    dets = detect(args.p2, [p for c in cams for p in obs[c]], args.obs_conf, 640, device, 32)

    # regions, once per camera
    W, H = cv2.imread(ev[cams[0]][0]).shape[1::-1]
    full = [0, 0, W, H]
    regions = {}
    for cam in cams:
        d = np.concatenate([dets[p] for p in obs[cam]]) if obs[cam] else np.zeros((0, 5), np.float32)
        ds = d[small_mask(d, args.small_px)] if len(d) else d
        reg = {"n_det": int(len(d)), "n_small_det": int(len(ds))}
        for t in args.targets:
            sel = select(d, t)
            reg[f"one@{t:g}"] = one_rect(sel, W, H, args.margin) if len(sel) else [full]
            reg[f"two@{t:g}"] = two_rects(sel, W, H, args.margin) if len(sel) else [full]
        sel = select(ds, args.small_target)
        reg["small"] = one_rect(sel, W, H, args.margin) if len(sel) >= args.min_small \
            else [[0, 0, W, int(math.ceil(args.band * H / S)) * S]]
        reg["small_fallback"] = len(sel) < args.min_small
        for px in args.alt_small_px:
            da = d[small_mask(d, px)] if len(d) else d
            sel = select(da, args.small_target)
            reg[f"small{px:g}"] = one_rect(sel, W, H, args.margin) if len(sel) >= args.min_small \
                else [[0, 0, W, int(math.ceil(args.band * H / S)) * S]]
        regions[cam] = reg

    v8n, p2 = Runner(args.v8n, device, args.conf, half), Runner(args.p2, device, args.conf, half)
    configs = {"full_v8n": lambda r: [(v8n, [full], 1)], "full_p2": lambda r: [(p2, [full], 1)]}
    for t in args.targets:
        k = f"{t:g}"
        configs[f"crop_v8n@{k}"] = lambda r, k=k: [(v8n, r[f"one@{k}"], 1)]
        configs[f"crop_p2@{k}"] = lambda r, k=k: [(p2, r[f"one@{k}"], 1)]
        configs[f"band2_p2@{k}"] = lambda r, k=k: [(p2, r[f"two@{k}"], 1)]
        configs[f"casc@{k}"] = lambda r, k=k: [(v8n, r[f"one@{k}"], 1), (p2, r["small"], 1)]
        for px in args.alt_small_px:
            configs[f"casc_{px:g}@{k}"] = lambda r, k=k, px=px: [(v8n, r[f"one@{k}"], 1), (p2, r[f"small{px:g}"], 1)]
    configs["zoom"] = lambda r: [(p2, [full], 1), (p2, r["small"], 2)]

    preds = defaultdict(list)
    stats = defaultdict(lambda: defaultdict(list))  # config -> key -> per-frame values
    cover = defaultdict(lambda: [0, 0, 0, 0])  # config -> [all in, all, small in, small]
    images = [p for c in cams for p in ev[c]]
    cam_of = {p: c for c in cams for p in ev[c]}
    for i, path in enumerate(images):
        cam = cam_of[path]
        img = cv2.imread(path)
        lab = read_labels(label_path(path))
        pts_all = lab[:, 1:3] if len(lab) else np.zeros((0, 2))
        pts_small = lab[small_mask(lab, args.small_px)][:, 1:3] if len(lab) else np.zeros((0, 2))
        stem = os.path.basename(path)
        for name, plan in configs.items():
            parts, inf, e2e, gf, px, rects = [], 0.0, 0.0, 0.0, 0, []
            for runner, rs, scale in plan(regions[cam]):
                for rect in rs:
                    out = runner(img, rect, scale)
                    parts.append(out[:3])
                    inf, e2e, gf, px = inf + out[3], e2e + out[4], gf + out[5], px + out[6]
                    rects.append(rect)
            xyxy, conf, cls = merge(parts)
            for (x0, y0, x1, y1), s, c in zip(xyxy.tolist(), conf.tolist(), cls.tolist()):
                preds[name].append({"file_name": stem, "category_id": int(c) + 1, "score": round(s, 5),
                                    "bbox": [x0, y0, x1 - x0, y1 - y0]})
            st = stats[name]
            for key, val in (("inf", inf), ("e2e", e2e), ("gflops", gf), ("px", px)):
                st[key].append(val)
            cv_ = cover[name]
            cv_[0] += int(inside(pts_all, rects, W, H).sum()); cv_[1] += len(pts_all)
            cv_[2] += int(inside(pts_small, rects, W, H).sum()); cv_[3] += len(pts_small)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(images)} frames")

    names = p2.model.names
    gt, stem_to_id, scale = build_gt(images, [names[k] for k in sorted(names)])
    rows = []
    full_px = int(math.ceil(H / S)) * S * W
    for name in configs:
        m = score(gt, preds[name], stem_to_id, scale)
        st = stats[name]
        c = cover[name]
        rows.append({"config": name, "mAP50_95": m["AP"], "mAP50": m["AP50"], "AP_small": m["AP_small"],
                     "AR_small": m["AR_small"], "AP_medium": m["AP_medium"], "AP_large": m["AP_large"],
                     "inf_ms": statistics.median(st["inf"]), "e2e_ms": statistics.median(st["e2e"]),
                     "gflops": float(np.mean(st["gflops"])), "area": float(np.mean(st["px"])) / full_px,
                     "in_all": c[0] / max(c[1], 1), "in_small": c[2] / max(c[3], 1)})
        print(f"{name:16s} mAP50-95 {m['AP']:.4f} AP_small {m['AP_small']:.4f} "
              f"inf {rows[-1]['inf_ms']:.2f} ms e2e {rows[-1]['e2e_ms']:.2f} ms area {rows[-1]['area']:.2f}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "configs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "regions.json"), "w") as f:
        json.dump({"W": W, "H": H, "n_obs": args.n_obs, "targets": args.targets, "cameras": regions,
                   "eval_frames": {c: len(ev[c]) for c in cams}, "eval_other_dates": ev_other}, f, indent=1)
    write_summary(args, rows, cams, regions, ev, ev_other)
    plot(args, rows)


def gpu_name(device):
    return torch.cuda.get_device_name(int(device)) if str(device) != "cpu" and torch.cuda.is_available() else "CPU"


def write_summary(args, rows, cams, regions, ev, ev_other):
    R = {r["config"]: r for r in rows}
    desc = {"full_v8n": "YOLOv8n 전체 화면", "full_p2": "YOLOv8n-P2 전체 화면", "zoom": "P2 전체 + 소형 영역 2배 확대 재탐지"}
    for t in args.targets:
        k = f"{t:g}"
        cov = "검출 전부" if t >= 1 else f"검출 {t * 100:.0f}%"
        desc[f"crop_v8n@{k}"] = f"YOLOv8n, 후보 영역 1개 사각형({cov})"
        desc[f"crop_p2@{k}"] = f"YOLOv8n-P2, 후보 영역 1개 사각형({cov})"
        desc[f"band2_p2@{k}"] = f"YOLOv8n-P2, 후보 영역 2개 사각형({cov})"
        desc[f"casc@{k}"] = f"YOLOv8n 후보 영역({cov}) + P2는 소형(≤{args.small_px:g}px) 영역에서만"
        for px in args.alt_small_px:
            desc[f"casc_{px:g}@{k}"] = f"YOLOv8n 후보 영역({cov}) + P2는 ≤{px:g}px 객체 영역에서만"
    fb = sum(regions[c]["small_fallback"] for c in cams)
    lines = ["# Phase 3 · 후보 영역만 탐지 (속도)", "",
             f"hold-out 카메라 {len(cams)}대(학습 때 보지 않음). 카메라마다 시간순 첫 {args.n_obs}장을 P2 모델로 전체 화면 "
             f"관찰해 후보 영역을 한 번 정하고, 이후 프레임(다른 날짜 {sum(ev_other.values())}/{len(cams)}대, 카메라당 최대 "
             f"{args.max_eval}장, 총 {sum(len(ev[c]) for c in cams)}장)을 영역 안에서만 탐지했습니다. 정답은 화면 전체의 객체라서 "
             f"영역 밖 객체는 놓친 것으로 계산됩니다. 소형 영역은 소형 검출 {args.small_target * 100:.0f}%를 담는 사각형이고, "
             f"소형 검출이 적은 카메라 {fb}대는 위쪽 {args.band:.0%} 띠를 씁니다.", "",
             f"속도: {gpu_name(args.device)}, FP16, batch 1, 이미지 디코딩 제외, 프레임별 중앙값. "
             f"`{args.v8n}` / `{args.p2}`.", "",
             "| 구성 | 설명 | 연산 면적 | GFLOPs | 추론 ms | E2E ms | mAP50-95 | AP_small | 영역 안 객체 (전체/소형) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['config']} | {desc.get(r['config'], '')} | {r['area'] * 100:.0f}% | {r['gflops']:.1f} | "
                     f"{r['inf_ms']:.2f} | {r['e2e_ms']:.2f} | {r['mAP50_95']:.4f} | {r['AP_small']:.4f} | "
                     f"{r['in_all'] * 100:.1f}% / {r['in_small'] * 100:.1f}% |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n![속도-정확도](speed_accuracy.png)\n")
    print("\n".join(lines))

    # gate G3 (automatic): among region configs within 0.5%p mAP50-95 of full P2, the fastest one
    ref, base = R["full_p2"], R["full_v8n"]
    ok = [r for r in rows if not r["config"].startswith("full_") and r["config"] != "zoom"
          and r["mAP50_95"] >= ref["mAP50_95"] - 0.005]
    g = ["# 게이트 G3 판단 (자동, scripts/region_detect.py)", ""]
    if ok:
        best = min(ok, key=lambda r: r["e2e_ms"])
        faster_p2 = best["e2e_ms"] < ref["e2e_ms"]
        goal = best["e2e_ms"] < base["e2e_ms"] and best["AP_small"] > base["AP_small"]
        g.append("결론: " + (f"**통과**. `{best['config']}`이 P2 전체 화면과 정확도 차이 0.5%p 이내에서 더 빠릅니다."
                            if faster_p2 else f"**기준 미달**. 정확도를 지키는 가장 빠른 구성 `{best['config']}`도 P2 전체 화면보다 "
                                              f"빠르지 않습니다(배치 1에서는 GPU가 작은 입력을 충분히 활용하지 못할 수 있음)."))
        g.append("")
        g.append(f"- \"YOLO보다 빠르고 정확한\" 목표(YOLOv8n 전체 화면보다 빠르고 AP_small이 높음): **{'달성' if goal else '미달'}**.")
        g += ["", "| 구성 | E2E ms | mAP50-95 | AP_small |", "|---|---:|---:|---:|"]
        for r in (base, ref, best):
            g.append(f"| {r['config']} | {r['e2e_ms']:.2f} | {r['mAP50_95']:.4f} | {r['AP_small']:.4f} |")
    else:
        g.append("결론: **기준 미달**. 후보 영역 구성 모두 P2 전체 화면보다 mAP50-95가 0.5%p 넘게 낮습니다. 영역을 넓히거나"
                 " (t 증가, 여백 증가) 관찰 프레임을 늘려야 합니다.")
    g += ["", "기준: 같은 정확도(mAP50-95 손실 0.5%p 이내)에서 YOLOv8n-P2 전체 화면보다 E2E 지연시간이 짧으면 통과.",
          "GFLOPs와 연산 면적은 배치를 키우거나 CPU·엣지 장치에서의 이득을 가늠하는 값입니다. 상세: results/phase3/summary.md"]
    os.makedirs("results/gates", exist_ok=True)
    with open("results/gates/G3.md", "w", encoding="utf-8") as f:
        f.write("\n".join(g) + "\n")


def plot(args, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, label in ((axes[0], "mAP50_95", "mAP50-95"), (axes[1], "AP_small", "AP_small")):
        for r in rows:
            n = r["config"]
            color = "k" if n.startswith("full") else "C0" if "crop_p2" in n else "C1" if "casc" in n else \
                "C2" if "band2" in n else "C3" if "crop_v8n" in n else "C4"
            ax.scatter(r["e2e_ms"], r[key], c=color, s=22)
            ax.annotate(n, (r["e2e_ms"], r[key]), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("E2E latency per frame (ms, median, FP16, batch 1)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.suptitle("Phase 3: region-only detection on unseen cameras")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "speed_accuracy.png"), dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--v8n", required=True, help="light model (YOLOv8n)")
    p.add_argument("--p2", required=True, help="YOLOv8n-P2: observes the first frames and detects small objects")
    p.add_argument("--list", default="data/splits/holdout_test.txt", help="images of unseen cameras")
    p.add_argument("--cameras", nargs="*")
    p.add_argument("--n-obs", type=int, default=200)
    p.add_argument("--obs-conf", type=float, default=0.25, help="confidence for the observation detections")
    p.add_argument("--conf", type=float, default=0.001, help="confidence for the scored detections (as in val)")
    p.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99, 1.0])
    p.add_argument("--small-target", type=float, default=0.95)
    p.add_argument("--min-small", type=int, default=20)
    p.add_argument("--band", type=float, default=0.4, help="fallback small region: top fraction of the frame")
    p.add_argument("--margin", type=float, default=8, help="pixels added around the region before snapping")
    p.add_argument("--max-eval", type=int, default=300, help="evaluation frames per camera (evenly spaced)")
    p.add_argument("--min-eval-frames", type=int, default=50)
    p.add_argument("--small-px", type=float, default=DEFAULT_SMALL_PX)
    p.add_argument("--alt-small-px", type=float, nargs="*", default=[64],
                   help="extra size limits for the P2 box of the cascade (E0-8: P2 still helps up to ~92 px)")
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="results/phase3")
    main(p.parse_args())
