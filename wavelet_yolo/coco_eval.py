"""COCO-style evaluation (AP, AP_small / AP_medium / AP_large) for a YOLO dataset split.

Ultralytics' own validator reports mAP50 / mAP50-95 but no size breakdown for
custom datasets. Here the model is validated with ``save_json=True`` and the
predictions are scored with pycocotools against ground truth built from the
YOLO label files.

The dataset mixes 1920x1080 and 1280x720 frames of the same scenes, so ground
truth and predictions are both rescaled to a 1920x1080 reference frame before
scoring. The COCO size bins (small < 32^2, medium < 96^2 px^2) therefore refer
to 1080p pixels for every image, as the "small object" definition elsewhere.
"""

import contextlib
import io
import json
import os
import tempfile

import yaml
from PIL import Image

from .dataset_index import FRAME_H, FRAME_W, IMG_EXTS, label_path, read_labels

COCO_STATS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]  # AR100 = recall at MAX_DETS


def split_images(data_yaml: str, split: str):
    """Image paths of `split` in an Ultralytics data yaml (folder, list file, or list of those)."""
    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg.get("path", "")
    entries = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
    out = []
    for e in entries:
        p = e if os.path.isabs(e) else os.path.join(root, e)
        if os.path.isdir(p):
            out += sorted(os.path.join(p, n) for n in os.listdir(p) if n.lower().endswith(IMG_EXTS))
        else:
            with open(p, encoding="utf-8") as f:
                base = os.path.dirname(p)
                for line in f:
                    line = line.strip()
                    if line:
                        out.append(os.path.join(base, line[2:]) if line.startswith("./") else line)
    return out, cfg["names"]


def build_gt(images, names):
    """COCO ground truth in the 1920x1080 reference frame.

    Returns (gt, stem_to_id, scale) where scale[image_id] = (sx, sy) maps the
    image's own pixels to the reference frame (used for the predictions).
    """
    names = names if isinstance(names, dict) else dict(enumerate(names))
    gt = {"images": [], "annotations": [], "categories": [{"id": int(k) + 1, "name": v} for k, v in names.items()]}
    stem_to_id, scale = {}, {}
    w, h = FRAME_W, FRAME_H
    ann_id = 1
    for img_id, path in enumerate(images, start=1):
        with Image.open(path) as im:
            scale[img_id] = (FRAME_W / im.size[0], FRAME_H / im.size[1])
        stem = os.path.splitext(os.path.basename(path))[0]
        stem_to_id[stem] = img_id
        gt["images"].append({"id": img_id, "file_name": os.path.basename(path), "width": w, "height": h})
        for cls, xc, yc, bw, bh in read_labels(label_path(path)):
            box = [(xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h]
            gt["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": int(cls) + 1,
                "bbox": [round(float(v), 2) for v in box], "area": float(box[2] * box[3]), "iscrowd": 0,
            })
            ann_id += 1
    return gt, stem_to_id, scale


def score(gt: dict, preds: list, stem_to_id: dict, scale: dict = None) -> dict:
    """pycocotools evaluation of Ultralytics `predictions.json` entries (boxes in image pixels)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cat_offset = 1 if preds and min(p["category_id"] for p in preds) == 0 else 0  # Ultralytics uses cls+1
    dets = []
    for p in preds:
        stem = os.path.splitext(p.get("file_name", ""))[0] or str(p["image_id"])
        if stem in stem_to_id:
            img_id = stem_to_id[stem]
            sx, sy = (scale or {}).get(img_id, (1.0, 1.0))
            x, y, bw, bh = p["bbox"]
            dets.append({**p, "image_id": img_id, "category_id": p["category_id"] + cat_offset,
                         "bbox": [x * sx, y * sy, bw * sx, bh * sy]})
    if not dets:
        return {k: 0.0 for k in COCO_STATS}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 10, MAX_DETS]
        ev.evaluate()
        ev.accumulate()
    return summarize(ev)


MAX_DETS = 300  # Ultralytics keeps up to 300 detections per image; dense CCTV frames can exceed COCO's 100


def summarize(ev) -> dict:
    """COCO summary computed from the accumulated arrays.

    (pycocotools' own summarize() hard-codes maxDets=100 for some entries, which
    breaks when maxDets is changed.)
    """
    import numpy as np

    p = ev.params
    prec, rec = ev.eval["precision"], ev.eval["recall"]  # [T, R, K, A, M], [T, K, A, M]
    area = {name: i for i, name in enumerate(p.areaRngLbl)}  # all, small, medium, large
    m_idx = {d: i for i, d in enumerate(p.maxDets)}

    def mean_valid(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else -1.0

    def ap(a="all", iou=None, m=MAX_DETS):
        x = prec[:, :, :, area[a], m_idx[m]]
        if iou is not None:
            x = x[np.where(np.isclose(p.iouThrs, iou))[0]]
        return mean_valid(x)

    def ar(a="all", m=MAX_DETS):
        return mean_valid(rec[:, :, area[a], m_idx[m]])

    return {
        "AP": ap(), "AP50": ap(iou=0.5), "AP75": ap(iou=0.75),
        "AP_small": ap("small"), "AP_medium": ap("medium"), "AP_large": ap("large"),
        "AR1": ar(m=1), "AR10": ar(m=10), "AR100": ar(), "AR_small": ar("small"),
        "AR_medium": ar("medium"), "AR_large": ar("large"),
    }


def evaluate(weights, data_yaml, split="val", imgsz=640, batch=16, device="0", validator=None, workdir=None):
    """Run Ultralytics validation with JSON export, then COCO scoring. Returns one flat dict."""
    from ultralytics import YOLO

    images, names = split_images(data_yaml, split)
    gt, stem_to_id, scale = build_gt(images, names)
    workdir = workdir or tempfile.mkdtemp(prefix="coco_eval_")
    m = YOLO(weights).val(
        data=data_yaml, split=split, imgsz=imgsz, batch=batch, device=device, validator=validator,
        save_json=True, plots=False, verbose=False, project=os.path.abspath(workdir), name="val", exist_ok=True,
    )
    pred_json = os.path.join(str(m.save_dir), "predictions.json")
    preds = json.load(open(pred_json)) if os.path.exists(pred_json) else []
    out = {"P": float(m.box.mp), "R": float(m.box.mr), "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}
    out.update(score(gt, preds, stem_to_id, scale))
    return out
