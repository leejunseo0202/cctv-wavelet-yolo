"""Measure inference speed (FP16, batch 1, 640) on validation images.

Reports
  * GPU FPS: model forward only (Ultralytics `speed['inference']`)
  * E2E FPS: preprocess + inference + NMS postprocess (image decoding excluded)

    python scripts/benchmark_fps.py --weights weights/yolov8n.pt weights/proposed.pt --source data/images/val
"""

import argparse
import os

import _bootstrap  # noqa: F401
import torch
from ultralytics import YOLO

import wavelet_yolo  # noqa: F401  (registers the custom layers)


def measure(weights, images, imgsz, device, warmup):
    model = YOLO(weights)
    for img in images[:warmup]:
        model(img, imgsz=imgsz, device=device, half=True, verbose=False)
    torch.cuda.synchronize()

    inf_ms = e2e_ms = 0.0
    for img in images:
        s = model(img, imgsz=imgsz, device=device, half=True, verbose=False)[0].speed
        inf_ms += s["inference"]
        e2e_ms += s["preprocess"] + s["inference"] + s["postprocess"]
    n = len(images)
    return n / (inf_ms / 1000), n / (e2e_ms / 1000)


def main(args):
    images = sorted(
        os.path.join(args.source, f) for f in os.listdir(args.source) if f.lower().endswith((".jpg", ".png"))
    )[: args.num]
    print(f"{len(images)} images, warmup {args.warmup}")
    print("| weights | GPU FPS | E2E FPS |\n|---|---|---|")
    for w in args.weights:
        gpu, e2e = measure(w, images, args.imgsz, args.device, args.warmup)
        print(f"| {w} | {gpu:.1f} | {e2e:.1f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--source", default="data/images/val")
    p.add_argument("--num", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    main(p.parse_args())
