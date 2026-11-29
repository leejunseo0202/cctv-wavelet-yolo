"""Convert the AI Hub CCTV (city road) dataset to YOLO format.

Images are linked (or copied) as ``<camera_id>_<file>.jpg`` so that the camera
id can be recovered from the file name (needed for scene priors). The AI Hub
"Training"/"Validation" folders define the train/val split.

Example:
    python scripts/prepare_dataset.py \
        --images "data/교통문제 해결을 위한 CCTV 교통 영상(시내도로)" \
        --labels "data/101.교통문제 해결을 위한 CCTV 교통 데이터(시내도로)" \
        --out data

Matching rules (fixed in v0.2; the course conversion got both wrong):

* An annotation's ``file_name`` is ``<camera>/<file>.jpg``. Images are matched
  on (split, camera, file), not on the bare file name: about 20k file names
  (time stamps) occur under two or more cameras, and matching on the bare name
  paired those labels with another camera's frame.
* The JSON files carry no image size, and the data mixes 1920x1080 and
  1280x720 frames, even within one camera. Boxes are in the pixels of the
  frame they belong to, so each box is normalized by that frame's real size
  (read from the JPEG header). Normalizing everything by 1920x1080 shrank the
  720p labels by a third.

Boxes are clipped to the frame; boxes with no area left are dropped.
"""

import argparse
import json
import os
import shutil
from collections import Counter

from PIL import Image
from tqdm import tqdm

# AI Hub class id (1-8) -> YOLO class id (0-7)
CLASS_INDEX = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}
IMG_EXTS = (".jpg", ".jpeg", ".png")


def split_of(path):
    return "val" if "Validation" in path else "train"


def to_yolo(xtl, ytl, xbr, ybr, img_w, img_h):
    """Clipped, normalized (cx, cy, w, h), or None if the clipped box has no area."""
    x1, x2 = sorted((min(max(xtl, 0.0), img_w), min(max(xbr, 0.0), img_w)))
    y1, y2 = sorted((min(max(ytl, 0.0), img_h), min(max(ybr, 0.0), img_h)))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return (round((x1 + x2) / 2 / img_w, 6), round((y1 + y2) / 2 / img_h, 6),
            round((x2 - x1) / img_w, 6), round((y2 - y1) / img_h, 6))


def index_images(root):
    """(split, camera, file) -> absolute path. The camera is the image's parent folder."""
    out, dup = {}, 0
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                key = (split_of(r), os.path.basename(r), f)
                dup += key in out
                out[key] = os.path.abspath(os.path.join(r, f))
    return out, dup


def main(args):
    dirs = {}
    for split in ("train", "val"):
        dirs[split] = (os.path.join(args.out, "images", split), os.path.join(args.out, "labels", split))
        for d in dirs[split]:
            os.makedirs(d, exist_ok=True)

    print("Indexing images ...")
    image_map, dup = index_images(args.images)
    print(f"{len(image_map)} images ({dup} duplicate keys)")

    json_files = sorted(os.path.join(r, f) for r, _, fs in os.walk(args.labels) for f in fs if f.endswith(".json"))
    print(f"{len(json_files)} annotation files")

    st = Counter()
    sizes = Counter()
    for json_path in tqdm(json_files):
        split = split_of(json_path)
        img_dir, lbl_dir = dirs[split]
        camera_id = os.path.basename(json_path).rsplit("_", 1)[-1][: -len(".json")]

        with open(json_path, "r", encoding="utf-8-sig") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                st["bad_json"] += 1
                continue

        anns = {a["image_id"]: a for a in data.get("annotations", [])}
        for img_info in data.get("images", []):
            rel = img_info.get("file_name", "").replace("\\", "/").split("/")
            cam, name = (rel[-2] if len(rel) > 1 else camera_id), rel[-1]
            src = image_map.get((split, cam, name))
            ann = anns.get(img_info.get("id"))
            if not src:
                st["image_missing"] += 1
                continue
            if ann is None:
                st["annotation_missing"] += 1
                continue
            with Image.open(src) as im:
                w, h = im.size
            sizes[f"{w}x{h}"] += 1

            bboxes = ann.get("bbox", [])
            classes = ann.get("class", ann.get("category_id", []))
            if not isinstance(classes, list):
                classes = [classes] * len(bboxes)

            lines = []
            for bbox, cat in zip(bboxes, classes):
                try:
                    cls = CLASS_INDEX.get(int(cat), -1)
                except (TypeError, ValueError):
                    cls = -1
                box = to_yolo(*bbox, w, h) if cls >= 0 and len(bbox) == 4 else None
                if box is None:
                    st["boxes_dropped"] += 1
                    continue
                lines.append("%d %s %s %s %s\n" % (cls, *box))
            st["boxes"] += len(lines)
            if not lines and not args.keep_empty:
                st["empty_skipped"] += 1
                continue

            stem = f"{cam}_{os.path.splitext(name)[0]}"
            dst = os.path.join(img_dir, f"{cam}_{name}")
            if os.path.lexists(dst):
                os.remove(dst)
            if args.copy:
                shutil.copy2(src, dst)
            else:
                os.symlink(src, dst)
            with open(os.path.join(lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
                f.writelines(lines)
            st[split] += 1

    print(f"train: {st['train']} images, val: {st['val']} images, boxes: {st['boxes']}")
    print("frame sizes:", dict(sizes))
    print("skipped:", {k: v for k, v in st.items() if k not in ("train", "val", "boxes")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="root folder of the AI Hub image archive")
    p.add_argument("--labels", required=True, help="root folder of the AI Hub JSON annotations")
    p.add_argument("--out", default="data")
    p.add_argument("--copy", action="store_true", help="copy images instead of creating symlinks")
    p.add_argument("--keep-empty", action="store_true", help="keep frames without boxes (empty label file)")
    main(p.parse_args())
