"""Train a baseline or the proposed model.

Training arguments are merged in this order (later wins):
    built-in defaults  <  --recipe yaml  <  explicit CLI flags  <  --set key=value
so every model can share one recipe (configs/recipe.yaml, fixed in Phase 0.5).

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

Region mask instead of the horizontal split (Phase 4; masks from scripts/build_region_masks.py):
    python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name B2 --region-masks results/phase4/masks_hard.npz

With the shared recipe and extra overrides:
    python scripts/train.py --model configs/yolov8n-p2.yaml --name A1 --recipe configs/recipe.yaml --set lr0=0.02

Resume an interrupted run (pass the same wavelet flags as the original run):
    python scripts/train.py --model configs/yolov8n-p2.yaml --name A1 --resume runs/A1/weights/last.pt
"""

import argparse
import os

import _bootstrap  # noqa: F401
import yaml
from ultralytics import YOLO

import wavelet_yolo
from wavelet_yolo.scene import load_scene_priors, make_scene_trainer

DEFAULTS = dict(data="data/data.yaml", epochs=50, batch=32, imgsz=640, workers=8, device="0", seed=0, patience=100)
CLI_KEYS = list(DEFAULTS) + ["pretrained"]


def parse_set(items):
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        if not key or not _:
            raise ValueError(f"--set expects key=value, got {item!r}")
        out[key.strip()] = yaml.safe_load(value)  # "0.01" -> float, "true" -> bool, "SGD" -> str
    return out


def build_overrides(args):
    overrides = dict(DEFAULTS)
    if args.recipe:
        with open(args.recipe, encoding="utf-8") as f:
            overrides.update(yaml.safe_load(f) or {})
    overrides.update({k: getattr(args, k) for k in CLI_KEYS if getattr(args, k) is not None})
    if args.no_mosaic:
        # Mosaic/scale/translate move objects vertically and break the
        # "far objects are at the top" assumption behind the split ratio.
        overrides.update(mosaic=0.0, mixup=0.0, scale=0.0, translate=0.0, degrees=0.0)
    overrides.update(parse_set(args.set))
    # absolute: Ultralytics >= 8.4 puts a relative project under runs/detect/, where sweep.py and
    # run_phase0.sh would not find the weights
    overrides.update(project=os.path.abspath(args.project), name=args.name)
    return overrides


def main(args):
    wavelet_yolo.configure(split_ratio=args.split_ratio, ramp=not args.no_ramp)
    kwargs = {}
    if args.scene_priors and args.region_masks:
        raise SystemExit("--scene-priors and --region-masks cannot be combined")
    if args.scene_priors:
        kwargs["trainer"] = make_scene_trainer(load_scene_priors(args.scene_priors), args.split_ratio)
    if args.region_masks:
        from wavelet_yolo.region_mask import load_masks, make_region_trainer

        kwargs["trainer"] = make_region_trainer(load_masks(args.region_masks), static=args.static_mask)

    if args.resume:
        YOLO(args.resume).train(resume=True, **kwargs)
        return

    overrides = build_overrides(args)
    print("train args:", {k: overrides[k] for k in sorted(overrides)})
    YOLO(args.model).train(**overrides, **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="yolov8n.pt / yolo11n.pt / configs/*.yaml")
    p.add_argument("--name", required=True)
    p.add_argument("--project", default="runs")
    p.add_argument("--recipe", default=None, help="yaml of Ultralytics train args shared by all models")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="extra Ultralytics train args, e.g. lr0=0.02")
    p.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    p.add_argument("--data", default=None, help=f"default {DEFAULTS['data']} (written by setup_server.sh)")
    p.add_argument("--epochs", type=int, default=None, help=f"default {DEFAULTS['epochs']}")
    p.add_argument("--batch", type=int, default=None, help=f"default {DEFAULTS['batch']}")
    p.add_argument("--imgsz", type=int, default=None, help=f"default {DEFAULTS['imgsz']}")
    p.add_argument("--workers", type=int, default=None, help=f"default {DEFAULTS['workers']}")
    p.add_argument("--device", default=None, help=f"default {DEFAULTS['device']}")
    p.add_argument("--seed", type=int, default=None, help=f"default {DEFAULTS['seed']}")
    p.add_argument("--patience", type=int, default=None, help=f"default {DEFAULTS['patience']}")
    p.add_argument("--pretrained", default=None, help="e.g. yolov8n.pt to transfer matching layers into a YAML model")
    p.add_argument("--split-ratio", type=float, default=wavelet_yolo.DEFAULT_SPLIT_RATIO)
    p.add_argument("--scene-priors", default=None, help="enable scene-adaptive split ratio")
    p.add_argument("--no-mosaic", action="store_true", help="disable geometry-changing augmentations")
    p.add_argument("--no-ramp", action="store_true", help="no vertical ramp (with --split-ratio 1.0: full-image wavelet)")
    p.add_argument("--region-masks", default=None, help="per-camera 2D mask .npz for the wavelet branch (Phase 4)")
    p.add_argument("--static-mask", action="store_true",
                   help="with --region-masks: training mask does not follow augmentation (ablation)")
    main(p.parse_args())
