"""Train a baseline or the proposed model.

Note: run one process per GPU (e.g. --device 0, --device 1 in separate tmux
windows). Multi-GPU DDP starts fresh worker processes that do not inherit the
wavelet settings or the custom-layer registration.

Baselines (COCO-pretrained):
    python scripts/train.py --model yolov8n.pt --name yolov8n --batch 64
    python scripts/train.py --model yolo11n.pt --name yolo11n --batch 64

Proposed, fixed split ratio 0.4 (the reported "Proposed" run, trained from scratch):
    python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name proposed

Ablation, same network without the wavelet branch:
    python scripts/train.py --model configs/yolov8n-p2.yaml --name p2_only

Ablation, full-image wavelet branch (no split, no ramp):
    python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name wtc_full --split-ratio 1.0 --no-ramp

Scene-adaptive split ratio (single-camera batches, per-camera ratio):
    python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name proposed_scene \
        --scene-priors configs/scene_priors.json --no-mosaic
"""

import argparse

import _bootstrap  # noqa: F401
from ultralytics import YOLO

import wavelet_yolo
from wavelet_yolo.scene import load_scene_priors, make_scene_trainer


def main(args):
    wavelet_yolo.configure(split_ratio=args.split_ratio, ramp=not args.no_ramp)
    model = YOLO(args.model)

    overrides = dict(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        project=args.project,
        name=args.name,
        patience=args.patience,
    )
    if args.pretrained:
        overrides["pretrained"] = args.pretrained
    if args.no_mosaic:
        # Mosaic/scale/translate move objects vertically and break the
        # "far objects are at the top" assumption behind the split ratio.
        overrides.update(mosaic=0.0, mixup=0.0, scale=0.0, translate=0.0, degrees=0.0)

    if args.scene_priors:
        trainer = make_scene_trainer(load_scene_priors(args.scene_priors), args.split_ratio)
        model.train(trainer=trainer, **overrides)
    else:
        model.train(**overrides)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="yolov8n.pt / yolo11n.pt / configs/*.yaml")
    p.add_argument("--data", default="data/data.yaml", help="written by scripts/setup_server.sh")
    p.add_argument("--name", required=True)
    p.add_argument("--project", default="runs")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--pretrained", default=None, help="e.g. yolov8n.pt to transfer matching layers into a YAML model")
    p.add_argument("--split-ratio", type=float, default=wavelet_yolo.DEFAULT_SPLIT_RATIO)
    p.add_argument("--scene-priors", default=None, help="enable scene-adaptive split ratio")
    p.add_argument("--no-mosaic", action="store_true", help="disable geometry-changing augmentations")
    p.add_argument("--no-ramp", action="store_true", help="no vertical ramp (with --split-ratio 1.0: full-image wavelet)")
    main(p.parse_args())
