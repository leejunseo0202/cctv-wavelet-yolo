"""Convert the AI Hub CCTV (city road) dataset to YOLO format.

Images are linked (or copied) as ``<camera_id>_<file>.jpg`` so that the camera
id can be recovered from the file name (needed for scene priors). The AI Hub
"Training"/"Validation" folders define the train/val split.

Example:
    python scripts/prepare_dataset.py \
        --images "data/교통문제 해결을 위한 CCTV 교통 영상(시내도로)" \
        --labels "data/101.교통문제 해결을 위한 CCTV 교통 데이터(시내도로)" \
        --out data
"""

import argparse
import json
import os
import shutil

from tqdm import tqdm

# AI Hub class id (1-8) -> YOLO class id (0-7)
CLASS_INDEX = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}


def to_yolo(xtl, ytl, xbr, ybr, img_w, img_h):
    cx, cy, w, h = (xtl + xbr) / 2, (ytl + ybr) / 2, xbr - xtl, ybr - ytl
    return round(cx / img_w, 6), round(cy / img_h, 6), round(w / img_w, 6), round(h / img_h, 6)


def main(args):
    dirs = {}
    for split in ("train", "val"):
        dirs[split] = (os.path.join(args.out, "images", split), os.path.join(args.out, "labels", split))
        for d in dirs[split]:
            os.makedirs(d, exist_ok=True)

    print("Indexing images ...")
    image_map = {}
    for root, _, files in os.walk(args.images):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_map[f] = os.path.abspath(os.path.join(root, f))

    json_files = [os.path.join(r, f) for r, _, fs in os.walk(args.labels) for f in fs if f.endswith(".json")]
    print(f"{len(json_files)} annotation files")

    counts = {"train": 0, "val": 0}
    for json_path in tqdm(json_files):
        split = "val" if "Validation" in json_path else "train"
        img_dir, lbl_dir = dirs[split]
        camera_id = os.path.basename(json_path).split("_")[-1].replace(".json", "")

        with open(json_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                continue

        images, anns = data.get("images", []), data.get("annotations", [])
        if len(images) != len(anns):
            continue

        for img_info, ann in zip(images, anns):
            name = os.path.basename(img_info.get("file_name", ""))
            src = image_map.get(name)
            if not src:
                continue
            w, h = img_info.get("width", 1920), img_info.get("height", 1080)
            bboxes = ann.get("bbox", [])
            classes = ann.get("class", ann.get("category_id", []))
            if not isinstance(classes, list):
                classes = [classes] * len(bboxes)

            lines = []
            for bbox, cat in zip(bboxes, classes):
                try:
                    cls = CLASS_INDEX.get(int(cat), -1)
                except (TypeError, ValueError):
                    continue
                if cls < 0 or len(bbox) != 4:
                    continue
                lines.append("%d %s %s %s %s\n" % (cls, *to_yolo(*bbox, w, h)))
            if not lines:
                continue

            dst = os.path.join(img_dir, f"{camera_id}_{name}")
            if not os.path.exists(dst):
                if args.copy:
                    shutil.copy2(src, dst)
                else:
                    os.symlink(src, dst)
            with open(os.path.join(lbl_dir, f"{camera_id}_{os.path.splitext(name)[0]}.txt"), "w", encoding="utf-8") as f:
                f.writelines(lines)
            counts[split] += 1

    print(f"train: {counts['train']} images, val: {counts['val']} images")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="root folder of the AI Hub image archive")
    p.add_argument("--labels", required=True, help="root folder of the AI Hub JSON annotations")
    p.add_argument("--out", default="data")
    p.add_argument("--copy", action="store_true", help="copy images instead of creating symlinks")
    main(p.parse_args())
