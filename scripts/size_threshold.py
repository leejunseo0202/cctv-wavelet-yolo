"""E0-8: a quantitative "small object" threshold from recall by object size.

The course project took 40 px by eye from a 10 px-bin recall plot (non 1:1
matching, class-agnostic, buggy data). Here the threshold follows two rules
fixed in advance, on clean data and models trained with the shared recipe:

  (a) knee   A 4-parameter logistic r(s) = lo + (hi - lo) / (1 + exp(-(s - s0) / k))
             is fitted to the baseline's (YOLOv8n) recall up to --fit-max px.
             The threshold is its upper bend, s0 + 1.317 k (largest change of
             slope: below it recall starts to fall quickly).
  (b) gain   The largest size up to which adding the P2 head raises recall
             with a camera-bootstrap 95 % interval above zero in every bin.

Size = longest box side in 1920 x 1080 pixels (as everywhere in the repo).
A ground-truth box counts as found if a prediction of the same class with
conf >= --conf matches it 1:1 (greedy by confidence, IoU >= 0.5).

The same file also measures, from the training labels only, which part of the
frame the small objects occupy for each candidate threshold (the course
setting: top 40 %; per-camera 95th percentile of the small boxes' bottom edge).

Outputs: <out>/summary.md, recall_by_size.{csv,png}, threshold.json

    python scripts/size_threshold.py --weights v8n=runs/sweeps/A_ablation/A0_s0/weights/best.pt \\
        p2=runs/sweeps/A_ablation/A1_s0/weights/best.pt
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavelet_yolo.dataset_index import FRAME_H, FRAME_W, label_path, parse_name, read_labels

KNEE = float(np.log(2 + np.sqrt(3)))  # 1.317: logistic points of maximum change of slope


def read_list(path, every=1):
    with open(path) as f:
        paths = [ln.strip() for ln in f if ln.strip()]
    return paths[::every]


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def match(gt_xyxy, gt_cls, pr_xyxy, pr_cls, pr_conf, thr):
    """Greedy 1:1 class-aware matching by confidence. Returns a hit flag per ground-truth box."""
    hit = np.zeros(len(gt_xyxy), bool)
    if not len(gt_xyxy) or not len(pr_xyxy):
        return hit
    m = iou(pr_xyxy, gt_xyxy)
    m[pr_cls[:, None] != gt_cls[None, :]] = 0
    for i in np.argsort(-pr_conf):
        cand = np.where(~hit & (m[i] >= thr))[0]
        if len(cand):
            hit[cand[np.argmax(m[i, cand])]] = True
    return hit


def run_model(weights, paths, args):
    """Per ground-truth object: hit flag (concatenated over images in `paths` order)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    hits = []
    half = str(args.device) != "cpu"
    for i in range(0, len(paths), 256):
        chunk = paths[i:i + 256]
        for p, r in zip(chunk, model.predict(chunk, imgsz=640, conf=args.conf, device=args.device, half=half,
                                             batch=args.batch, verbose=False, stream=True)):
            lab = read_labels(label_path(p))
            if not len(lab):
                continue
            h, w = r.orig_shape
            xc, yc, bw, bh = lab[:, 1] * w, lab[:, 2] * h, lab[:, 3] * w, lab[:, 4] * h
            gt = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)
            b = r.boxes
            hits.append(match(gt, lab[:, 0].astype(int), b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int),
                              b.conf.cpu().numpy(), args.iou))
        print(f"  {weights}: {min(i + 256, len(paths))}/{len(paths)}")
    return np.concatenate(hits)


def objects(paths):
    cams, sizes, bottoms = [], [], []
    for p in paths:
        lab = read_labels(label_path(p))
        if not len(lab):
            continue
        cams += [parse_name(p)[0]] * len(lab)
        sizes.append(np.maximum(lab[:, 3] * FRAME_W, lab[:, 4] * FRAME_H))
        bottoms.append(lab[:, 2] + lab[:, 4] / 2)
    return np.array(cams), np.concatenate(sizes), np.concatenate(bottoms)


def logistic(s, lo, hi, s0, k):
    return lo + (hi - lo) / (1 + np.exp(-(s - s0) / k))


def fit(mid, tp, n, fit_max):
    from scipy.optimize import curve_fit

    sel = (n > 0) & (mid <= fit_max)
    r = tp[sel] / n[sel]
    sigma = np.sqrt(np.clip(r * (1 - r), 0.01, None) / n[sel])
    p, _ = curve_fit(logistic, mid[sel], r, p0=[0.0, max(r.max(), 0.5), 25.0, 8.0], sigma=sigma,
                     bounds=([-0.2, 0.0, 0.0, 0.5], [0.5, 1.2, fit_max, 100.0]), maxfev=20000)
    return p


def main(args):
    os.chdir(_bootstrap.ROOT)
    paths = read_list(args.list, args.every)
    cams, sizes, _ = objects(paths)
    names = [w.split("=", 1)[0] for w in args.weights]
    hits = {}
    for spec in args.weights:
        name, w = spec.split("=", 1)
        print(f"{name}: predicting on {len(paths)} images ...")
        hits[name] = run_model(w, paths, args)
        assert len(hits[name]) == len(sizes), "label/prediction order mismatch"
    base, other = names[0], names[1] if len(names) > 1 else None

    edges = np.arange(0, args.max_px + args.bin, args.bin, dtype=float)
    mid = (edges[:-1] + edges[1:]) / 2
    b_idx = np.digitize(sizes, edges) - 1
    keep = (b_idx >= 0) & (b_idx < len(mid))
    cam_ids = {c: i for i, c in enumerate(sorted(set(cams)))}
    ci = np.array([cam_ids[c] for c in cams])
    C, B = len(cam_ids), len(mid)

    def per_cam(flag):
        out = np.zeros((C, B))
        np.add.at(out, (ci[keep], b_idx[keep]), flag[keep].astype(float))
        return out

    n_cb = per_cam(np.ones(len(sizes), bool))
    tp_cb = {k: per_cam(v) for k, v in hits.items()}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, C, C) for _ in range(args.n_boot)]

    def boot(stat):
        return np.array([stat(np.bincount(s, minlength=C)) for s in boots])

    def recall(wts, k):
        n = wts @ n_cb
        return np.where(n > 0, (wts @ tp_cb[k]) / np.maximum(n, 1), np.nan)

    ones = np.ones(C)
    rec = {k: recall(ones, k) for k in names}
    rec_ci = {k: np.nanpercentile(boot(lambda w, k=k: recall(w, k)), [2.5, 97.5], axis=0) for k in names}

    # (a) knee of the baseline curve
    p = fit(mid, ones @ tp_cb[base], ones @ n_cb, args.fit_max)
    knee = p[2] + KNEE * p[3]
    knees = []
    for s in boots[: args.n_boot_fit]:
        w = np.bincount(s, minlength=C).astype(float)
        try:
            q = fit(mid, w @ tp_cb[base], w @ n_cb, args.fit_max)
            knees.append(q[2] + KNEE * q[3])
        except RuntimeError:
            pass
    knee_ci = np.percentile(knees, [2.5, 97.5]) if knees else [np.nan, np.nan]

    # (b) where the P2 head still helps
    gain_px, gain_lo_px, gain, gain_ci = None, None, None, None
    if other:
        gain = rec[other] - rec[base]
        gain_ci = np.nanpercentile(boot(lambda w: recall(w, other) - recall(w, base)), [2.5, 97.5], axis=0)
        # first bin (with enough objects) where the gain is significant, then as far as it stays so;
        # sparse bins (< --min-n objects) are skipped, they neither start nor stop the range
        dense = n_cb.sum(0) >= args.min_n
        sig = dense & (gain_ci[0] > 0)
        if sig.any():
            j = int(np.argmax(sig))
            gain_lo_px = edges[j]
            while j < B and (sig[j] or not dense[j]):
                if sig[j]:
                    gain_px = edges[j + 1]
                j += 1

    # where small objects sit (training labels only)
    tr_cams, tr_sizes, tr_bottom = objects(read_list(args.train_list))
    cands = sorted({int(round(knee)), 32, 40, 48} | ({int(gain_px)} if gain_px else set()))
    where = []
    for t in cands:
        sm = tr_sizes <= t
        cam_r = [np.percentile(tr_bottom[sm & (tr_cams == c)], 95) for c in np.unique(tr_cams[sm])
                 if (sm & (tr_cams == c)).sum() >= 20]
        where.append({"px": t, "share": float(sm.mean()), "in_top40": float((tr_bottom[sm] <= args.band).mean()),
                      "band95": float(np.percentile(tr_bottom[sm], 95)),
                      "cam_ratio_mean": float(np.mean(cam_r)) if cam_r else float("nan"),
                      "cam_ratio_p90": float(np.percentile(cam_r, 90)) if cam_r else float("nan"),
                      "n_cams": len(cam_r)})

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "recall_by_size.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["from_px", "to_px", "n_objects"] + [f"recall_{k}" for k in names]
                   + ([f"gain_{other}", "gain_lo", "gain_hi"] if other else []))
        for j in range(B):
            w.writerow([edges[j], edges[j + 1], int(n_cb[:, j].sum())] + [round(float(rec[k][j]), 4) for k in names]
                       + ([round(float(gain[j]), 4), round(float(gain_ci[0][j]), 4), round(float(gain_ci[1][j]), 4)]
                          if other else []))
    result = {"knee_px": float(knee), "knee_ci": [float(x) for x in knee_ci], "logistic": [float(x) for x in p],
              "gain_px": gain_px, "gain_from_px": gain_lo_px, "list": args.list, "weights": args.weights, "conf": args.conf, "iou": args.iou,
              "bin": args.bin, "fit_max": args.fit_max, "where": where}
    with open(os.path.join(args.out, "threshold.json"), "w") as f:
        json.dump(result, f, indent=1)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k, c in zip(names, ("C0", "C1", "C2")):
        ax.plot(mid, rec[k] * 100, "-", color=c, label=f"{k} recall")
        ax.fill_between(mid, rec_ci[k][0] * 100, rec_ci[k][1] * 100, color=c, alpha=0.2)
    xs = np.linspace(0, args.fit_max, 300)
    ax.plot(xs, logistic(xs, *p) * 100, "k--", lw=1, label=f"logistic fit ({base})")
    ax.axvline(knee, color="r", lw=1.2, label=f"(a) knee {knee:.1f}px")
    if gain_px:
        ax.axvline(gain_px, color="g", lw=1.2, ls=":", label=f"(b) P2 gain > 0 up to {gain_px:.0f}px")
    ax.axvline(40, color="gray", lw=0.8, ls="-.", label="course 40px")
    ax.set_xlabel("object size (longest side, px on 1920x1080)")
    ax.set_ylabel("recall (%)")
    ax.set_xlim(0, args.max_px)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "recall_by_size.png"), dpi=160)

    lines = ["# E0-8 소형 객체 기준(px)을 크기별 recall로 정하기", "",
             f"평가: `{args.list}` {len(paths)}장, 객체 {len(sizes)}개, 카메라 {C}대. 모델: "
             + ", ".join(f"`{s}`" for s in args.weights) + f". 크기 = 1920×1080 기준 긴 변. 같은 클래스 예측과 1:1 매칭"
             f"(IoU ≥ {args.iou}, conf ≥ {args.conf}). 구간 {args.bin}px, 신뢰구간은 카메라 단위 부트스트랩 95%.", "",
             f"- **(a) 꺾임점:** {base} recall 곡선에 로지스틱을 맞춘 뒤(≤ {args.fit_max}px) 기울기 변화가 가장 큰 위쪽 지점 = "
             f"**{knee:.1f}px** (95% 구간 {knee_ci[0]:.1f}–{knee_ci[1]:.1f}). 로지스틱 중심 s0 = {p[2]:.1f}px, "
             f"폭 k = {p[3]:.1f}px, 최고 recall {p[1] * 100:.1f}%."]
    if other:
        lines.append(f"- **(b) P2 헤드 이득:** {other} − {base} recall 차이의 95% 구간이 0보다 큰 크기 = "
                     + (f"**{gain_lo_px:.0f}–{gain_px:.0f}px** (객체 {args.min_n}개 미만 구간은 판단에서 뺌)." if gain_px else "없음."))
    lines += ["- 개별연구 기준: 40px (10px 구간 그래프를 눈으로 보고 정함).", "",
              "## 크기 구간별 recall", "",
              "| 크기(px) | 객체 수 | " + " | ".join(f"{k} recall" for k in names) + (f" | {other} − {base} (95% 구간)" if other else "") + " |",
              "|---|---:|" + "---:|" * len(names) + ("---:|" if other else "")]
    for j in range(B):
        row = f"| {edges[j]:.0f}–{edges[j + 1]:.0f} | {int(n_cb[:, j].sum())} | " + " | ".join(
            f"{rec[k][j] * 100:.1f}%" for k in names)
        if other:
            row += f" | {gain[j] * 100:+.1f}%p ({gain_ci[0][j] * 100:+.1f}–{gain_ci[1][j] * 100:+.1f})"
        lines.append(row + " |")
    lines += ["", f"## 기준별 소형 객체의 화면 위치 (학습 라벨 `{args.train_list}`, 라벨만 사용)", "",
              f"| 기준(px) | 전체 객체 중 비율 | 위쪽 {args.band:.0%} 안에 완전히 들어감 | 95%를 담는 가로 띠 | "
              "카메라별 95백분위 절취선 평균 (상위 10%) |", "|---|---:|---:|---:|---:|"]
    for r in where:
        lines.append(f"| {r['px']} | {r['share'] * 100:.1f}% | {r['in_top40'] * 100:.1f}% | 위 {r['band95'] * 100:.1f}% | "
                     f"{r['cam_ratio_mean'] * 100:.1f}% ({r['cam_ratio_p90'] * 100:.1f}%), {r['n_cams']}대 |")
    lines += ["", "![recall](recall_by_size.png)"]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="name=path; the first one is the baseline")
    p.add_argument("--list", default="data/splits/screen_test.txt")
    p.add_argument("--train-list", default="data/splits/screen_train.txt")
    p.add_argument("--every", type=int, default=1, help="use every n-th image of --list")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--bin", type=float, default=4)
    p.add_argument("--max-px", type=float, default=160)
    p.add_argument("--fit-max", type=float, default=128)
    p.add_argument("--band", type=float, default=0.4)
    p.add_argument("--min-n", type=int, default=200, help="bins with fewer objects do not decide rule (b)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-boot-fit", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="results/phase0/size_threshold")
    main(p.parse_args())
