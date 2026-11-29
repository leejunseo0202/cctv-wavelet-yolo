"""Evaluate one or more checkpoints on the validation split.

    python scripts/evaluate.py --weights weights/yolov8n.pt weights/proposed.pt
    python scripts/evaluate.py --weights weights/proposed_scene.pt --scene-priors configs/scene_priors.json

With --scene-priors each validation image uses its camera's split ratio;
otherwise every image uses --split-ratio (0.4, as in the reported results).
--legacy-channel-order reproduces the original evaluation script (see README).
"""

import argparse

import _bootstrap  # noqa: F401
from ultralytics import YOLO

import wavelet_yolo
from wavelet_yolo.scene import load_scene_priors, make_scene_validator


def main(args):
    ratio = 0.0 if args.disable_wavelet else args.split_ratio
    wavelet_yolo.configure(channel_order="legacy" if args.legacy_channel_order else "train", ramp=not args.no_ramp)
    validator = None
    if args.scene_priors:
        validator = make_scene_validator(load_scene_priors(args.scene_priors), ratio)

    rows = []
    for w in args.weights:
        wavelet_yolo.set_split_ratio(ratio)
        m = YOLO(w).val(
            data=args.data, split="val", imgsz=args.imgsz, batch=args.batch, device=args.device,
            validator=validator, verbose=True, plots=False,
        )
        rows.append((w, m.box.mp, m.box.mr, m.box.map50, m.box.map))

    print("\n| weights | P | R | mAP50 | mAP50-95 |\n|---|---|---|---|---|")
    for w, p, r, m50, m in rows:
        print(f"| {w} | {p:.3f} | {r:.3f} | {m50:.3f} | {m:.3f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--data", default="data/data.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--split-ratio", type=float, default=wavelet_yolo.DEFAULT_SPLIT_RATIO)
    p.add_argument("--scene-priors", default=None)
    p.add_argument("--disable-wavelet", action="store_true", help="zero the wavelet branch at test time")
    p.add_argument("--no-ramp", action="store_true")
    p.add_argument(
        "--legacy-channel-order", action="store_true",
        help="use the sub-band channel order of the original eval script (mismatched with training)",
    )
    main(p.parse_args())
