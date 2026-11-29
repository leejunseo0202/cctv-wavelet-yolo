"""Phase 0 (E0-1, E0-2): how much does a trained model rely on its wavelet branch?

Validates already-trained wavelet checkpoints under several test-time settings,
without any retraining:

    train        channel order used in training, split 0.4  (correct reference)
    legacy       channel order of the original eval script  (originally reported)
    off          wavelet branch zeroed
    r0.2/r0.6    other split ratios
    r1.0         whole image, with ramp
    full         whole image, no ramp
    scene        per-camera split ratio from --scene-priors (if given)

If "off" and "legacy" are close to "train", the detector barely uses the
wavelet features.

    python scripts/phase0_probe.py --weights proposed=weights/proposed_ratio0.4.pt \
        scene=weights/proposed_scene_run.pt --scene-priors configs/scene_priors_course.json
"""

import argparse
import csv
import os

import _bootstrap  # noqa: F401
from ultralytics import YOLO

import wavelet_yolo
from wavelet_yolo.scene import load_scene_priors, make_scene_validator

# name -> (split_ratio, channel_order, ramp, use_scene_priors)
SETTINGS = {
    "train": (0.4, "train", True, False),
    "legacy": (0.4, "legacy", True, False),
    "off": (0.0, "train", True, False),
    "r0.2": (0.2, "train", True, False),
    "r0.6": (0.6, "train", True, False),
    "r1.0": (1.0, "train", True, False),
    "full": (1.0, "train", False, False),
    "scene": (0.4, "train", True, True),
}


def main(args):
    priors = load_scene_priors(args.scene_priors) if args.scene_priors else None
    names = [n for n in args.settings if n != "scene" or priors]
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for spec in args.weights:
        tag, path = spec.split("=", 1) if "=" in spec else (os.path.splitext(os.path.basename(spec))[0], spec)
        model = YOLO(path)
        for name in names:
            ratio, order, ramp, use_scene = SETTINGS[name]
            wavelet_yolo.configure(split_ratio=ratio, channel_order=order, ramp=ramp)
            validator = make_scene_validator(priors, ratio) if use_scene else None
            m = model.val(
                data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch, device=args.device,
                validator=validator, plots=False, verbose=False, save_json=False,
            )
            row = dict(model=tag, setting=name, P=m.box.mp, R=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map)
            rows.append(row)
            print(f"[{tag} / {name}] mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50_95']:.4f}")
    wavelet_yolo.configure(split_ratio=wavelet_yolo.DEFAULT_SPLIT_RATIO, channel_order="train", ramp=True)

    out_csv = os.path.join(args.out, "probe.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["| model | setting | P | R | mAP50 | mAP50-95 | Δ mAP50-95 vs train |", "|---|---|---|---|---|---|---|"]
    ref = {r["model"]: r["mAP50_95"] for r in rows if r["setting"] == "train"}
    for r in rows:
        d = r["mAP50_95"] - ref.get(r["model"], r["mAP50_95"])
        lines.append(
            f"| {r['model']} | {r['setting']} | {r['P']:.3f} | {r['R']:.3f} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {d:+.3f} |"
        )
    with open(os.path.join(args.out, "probe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="name=path or path (wavelet checkpoints)")
    p.add_argument("--data", default="data/data.yaml")
    p.add_argument("--split", default="val")
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--scene-priors", default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="results/phase0")
    main(p.parse_args())
