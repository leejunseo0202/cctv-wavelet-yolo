"""Run a detector on CCTV videos and write annotated videos with an FPS overlay.

    python scripts/infer_video.py --weights weights/proposed.pt --source videos/ --out outputs/
"""

import argparse
import glob
import os
import time
from collections import deque

import _bootstrap  # noqa: F401
import cv2
from ultralytics import YOLO

import wavelet_yolo


def run(model, video_path, out_path, args):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"cannot open {video_path}")
        return
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
    hist = deque(maxlen=30)
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.45, device=args.device, verbose=False)
        frame = r[0].plot(labels=False, conf=False, line_width=2)
        hist.append(1.0 / (time.perf_counter() - t0))
        cv2.putText(frame, f"FPS: {sum(hist) / len(hist):.1f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        out.write(frame)
    cap.release()
    out.release()
    print(f"-> {out_path}")


def main(args):
    wavelet_yolo.set_split_ratio(args.split_ratio)
    model = YOLO(args.weights)
    os.makedirs(args.out, exist_ok=True)
    videos = [args.source] if os.path.isfile(args.source) else sorted(glob.glob(os.path.join(args.source, "*.mp4")))
    tag = args.tag or os.path.splitext(os.path.basename(args.weights))[0]
    for v in videos:
        run(model, v, os.path.join(args.out, f"{tag}_{os.path.basename(v)}"), args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="video file or folder of .mp4")
    p.add_argument("--out", default="outputs")
    p.add_argument("--tag", default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--device", default="0")
    p.add_argument("--split-ratio", type=float, default=wavelet_yolo.DEFAULT_SPLIT_RATIO)
    main(p.parse_args())
