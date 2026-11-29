"""Recall by object size (longest side in pixels, measured on a 1920x1080 frame).

The data mixes 1080p and 720p frames; sizes are binned in 1080p pixels for both.

A GT box counts as detected if any prediction (class-agnostic, conf >= 0.25,
NMS IoU 0.45) overlaps it with IoU >= 0.5. This reproduces
results/pixel_accuracy_data.csv. Note: predictions are not consumed by a
match (one prediction may cover several GT boxes) and class is ignored, so
this is a localisation recall, not COCO AP_small.

    python scripts/size_recall.py --weights yolov8n=weights/yolov8n.pt proposed=weights/proposed.pt
"""

import argparse
import os

import _bootstrap  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

import wavelet_yolo  # noqa: F401
from wavelet_yolo.dataset_index import FRAME_H, FRAME_W


def iou_matrix(a, b):
    """IoU between every row of a (N,4) and b (M,4), xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def load_gt(lbl_path, W, H):
    boxes, sizes = [], []
    if os.path.exists(lbl_path):
        for line in open(lbl_path):
            p = line.split()
            if len(p) < 5:
                continue
            xc, yc, w, h = map(float, p[1:5])
            boxes.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
            sizes.append(max(w * FRAME_W, h * FRAME_H))
    return np.array(boxes).reshape(-1, 4), np.array(sizes)


def main(args):
    bins = list(range(0, args.max_px + args.bin, args.bin))
    images = sorted(f for f in os.listdir(args.images) if f.lower().endswith((".jpg", ".png")))
    if args.num:
        images = images[: args.num]

    table = {"Pixel_Range": [f"{b}~{b + args.bin}" if b < args.max_px else f"{args.max_px}+" for b in bins]}
    for spec in args.weights:
        name, path = spec.split("=", 1) if "=" in spec else (os.path.basename(spec), spec)
        model = YOLO(path)
        tp, total = np.zeros(len(bins)), np.zeros(len(bins))
        for f in tqdm(images, desc=name):
            img = cv2.imread(os.path.join(args.images, f))
            if img is None:
                continue
            H, W = img.shape[:2]
            gt, sizes = load_gt(os.path.join(args.labels, os.path.splitext(f)[0] + ".txt"), W, H)
            if len(gt) == 0:
                continue
            pred = model(img, conf=0.25, iou=0.45, verbose=False)[0].boxes.xyxy.cpu().numpy()
            hit = (iou_matrix(gt, pred) >= args.iou).any(axis=1) if len(pred) else np.zeros(len(gt), bool)
            idx = np.minimum((sizes // args.bin).astype(int), len(bins) - 1)
            np.add.at(total, idx, 1)
            np.add.at(tp, idx, hit)
        table[name] = list(np.where(total > 0, tp / np.maximum(total, 1) * 100, 0))
        plt.plot(bins, table[name], marker="o", linewidth=2, label=name)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    pd.DataFrame(table).to_csv(args.out_csv, index=False)
    plt.title("Recall by object size")
    plt.xlabel("Object size (longest side, px)")
    plt.ylabel("Recall (%)")
    plt.xticks(bins, table["Pixel_Range"], rotation=45)
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=300)
    print(f"saved {args.out_csv}, {args.out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="name=path or path")
    p.add_argument("--images", default="data/images/val")
    p.add_argument("--labels", default="data/labels/val")
    p.add_argument("--num", type=int, default=0, help="limit number of images (0 = all)")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--bin", type=int, default=10)
    p.add_argument("--max-px", type=int, default=100)
    p.add_argument("--out-csv", default="results/pixel_accuracy_data.csv")
    p.add_argument("--out-png", default="results/figures/pixel_accuracy_plot.png")
    main(p.parse_args())
