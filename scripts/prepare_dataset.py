"""Convert the AI Hub CCTV (city road) dataset to YOLO format.

Images are written as ``<camera_id>_<file>.jpg`` so that the camera id can be
recovered from the file name (needed for scene priors). The AI Hub
"Training"/"Validation" folders define the train/val split.

    # extracted archives, images symlinked (no copy)
    python scripts/prepare_dataset.py --images raw/images --labels raw/labels --out data

    # straight from the AI Hub zips (no extraction), frames shrunk to 640 px
    python scripts/prepare_dataset.py --images "<folder with the image zips>" \
        --labels "<extracted label folder>" --out data/yolo640 --max-side 640 --workers 12

--images may contain extracted images, the original image zips, or both. With
--max-side the frames are resized (long side, INTER_AREA, never upscaled) and
re-encoded as JPEG; training at imgsz <= --max-side sees the same pixels as
with the originals, at a fraction of the size and decoding cost.

Matching rules (fixed in v0.2; the course conversion got both wrong):

* An annotation's ``file_name`` is ``<camera>/<file>.jpg``. Images are matched
  on (split, camera, file), not on the bare file name: about 20k file names
  (time stamps) occur under two or more cameras, and matching on the bare name
  paired those labels with another camera's frame.
* The JSON files carry no image size, and the data mixes 1920x1080 and
  1280x720 frames, even within one camera. Boxes are in the pixels of the
  frame they belong to, so each box is normalized by that frame's real size.
  Normalizing everything by 1920x1080 shrank the 720p labels by a third.

Boxes are clipped to the frame; boxes with no area left are dropped. The
original frame size of every written image is listed in <out>/orig_sizes.csv.
"""

import argparse
import csv
import io
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool

from tqdm import tqdm

# AI Hub class id (1-8) -> YOLO class id (0-7)
CLASS_INDEX = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}
IMG_EXTS = (".jpg", ".jpeg", ".png")
CHUNK = 400  # images per worker job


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
    """(split, camera, file) -> source, where source is a path or (zip path, member).

    The camera is the image's parent folder (inside the zip for archives).
    """
    out, dup = {}, 0
    for r, _, files in os.walk(root):
        for f in files:
            p = os.path.join(r, f)
            if f.lower().endswith(IMG_EXTS):
                key = (split_of(r), os.path.basename(r), f)
                dup += key in out
                out[key] = os.path.abspath(p)
            elif f.lower().endswith(".zip"):
                split = split_of(p)
                with zipfile.ZipFile(p) as zf:
                    for info in zf.infolist():
                        parts = info.filename.split("/")
                        if len(parts) >= 2 and parts[-1].lower().endswith(IMG_EXTS):
                            key = (split, parts[-2], parts[-1])
                            dup += key in out
                            out[key] = (os.path.abspath(p), info.filename)
    return out, dup


def collect_tasks(labels_root, image_map, st):
    """Per-image work items, grouped by source archive (or None for loose files)."""
    groups = defaultdict(list)
    json_files = sorted(os.path.join(r, f) for r, _, fs in os.walk(labels_root) for f in fs if f.endswith(".json"))
    print(f"{len(json_files)} annotation files")
    for json_path in json_files:
        split = split_of(json_path)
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
            classes = ann.get("class", ann.get("category_id", []))
            bboxes = ann.get("bbox", [])
            if not isinstance(classes, list):
                classes = [classes] * len(bboxes)
            item = {"split": split, "cam": cam, "name": name, "bboxes": bboxes, "classes": classes,
                    "src": src if isinstance(src, str) else src[1]}
            groups[src[0] if isinstance(src, tuple) else None].append(item)
    return groups


def label_lines(item, w, h, st):
    lines = []
    for bbox, cat in zip(item["bboxes"], item["classes"]):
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
    return lines


def process_group(job):
    """Write images and labels of one archive (or of the loose files). Runs in a worker."""
    import cv2
    import numpy as np
    from PIL import Image

    zip_path, items, opt = job
    st, sizes = Counter(), []
    zf = zipfile.ZipFile(zip_path) if zip_path else None
    try:
        for item in items:
            img_dir = os.path.join(opt["out"], "images", item["split"])
            lbl_dir = os.path.join(opt["out"], "labels", item["split"])
            stem = f"{item['cam']}_{os.path.splitext(item['name'])[0]}"
            dst = os.path.join(img_dir, f"{item['cam']}_{item['name']}")
            data = zf.read(item["src"]) if zf else None

            if opt["max_side"]:
                buf = data if data is not None else open(item["src"], "rb").read()
                img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    st["decode_failed"] += 1
                    continue
                h, w = img.shape[:2]
            else:
                with Image.open(io.BytesIO(data) if data is not None else item["src"]) as im:
                    w, h = im.size
            sizes.append((stem, w, h))

            lines = label_lines(item, w, h, st)
            if not lines and not opt["keep_empty"]:
                st["empty_skipped"] += 1
                continue

            if os.path.lexists(dst):
                os.remove(dst)
            if opt["max_side"]:
                s = opt["max_side"] / max(w, h)
                if s < 1:
                    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, opt["quality"]])
                with open(dst, "wb") as f:  # cv2.imwrite cannot handle non-ASCII paths on Windows
                    f.write(enc.tobytes())
            elif data is not None or opt["copy"]:
                if data is not None:
                    with open(dst, "wb") as f:
                        f.write(data)
                else:
                    shutil.copy2(item["src"], dst)
            else:
                os.symlink(item["src"], dst)
            with open(os.path.join(lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
                f.writelines(lines)
            st[item["split"]] += 1
            st[f"{w}x{h}"] += 1
    finally:
        if zf:
            zf.close()
    return st, sizes


def main(args):
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(args.out, kind, split), exist_ok=True)

    print("Indexing images ...")
    image_map, dup = index_images(args.images)
    print(f"{len(image_map)} images ({dup} duplicate keys)")

    st = Counter()
    groups = collect_tasks(args.labels, image_map, st)
    opt = {"out": args.out, "max_side": args.max_side, "quality": args.quality,
           "copy": args.copy, "keep_empty": args.keep_empty}
    # chunks of at most CHUNK images, so one large archive does not end up on a single worker
    jobs = [(z, items[i : i + CHUNK], opt) for z, items in groups.items() for i in range(0, len(items), CHUNK)]
    jobs.sort(key=lambda j: -len(j[1]))
    n_items = sum(len(j[1]) for j in jobs)

    sizes = []
    with Pool(args.workers) as pool, tqdm(total=n_items, unit="img") as bar:
        for part, sz in pool.imap_unordered(process_group, jobs):
            st.update(part)
            sizes += sz
            bar.update(len(sz) + part["decode_failed"])

    with open(os.path.join(args.out, "orig_sizes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "width", "height"])
        w.writerows(sorted(sizes))

    frame = {k: v for k, v in st.items() if "x" in k and k[0].isdigit()}
    print(f"train: {st['train']} images, val: {st['val']} images, boxes: {st['boxes']}")
    print("original frame sizes:", frame)
    print("skipped:", {k: v for k, v in st.items() if k not in ("train", "val", "boxes") and k not in frame})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="folder with extracted AI Hub images and/or the image zips")
    p.add_argument("--labels", required=True, help="root folder of the AI Hub JSON annotations (extracted)")
    p.add_argument("--out", default="data")
    p.add_argument("--max-side", type=int, default=0, help="resize frames so the long side is at most this (0: keep)")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality when resizing")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--copy", action="store_true", help="copy extracted images instead of creating symlinks")
    p.add_argument("--keep-empty", action="store_true", help="keep frames without boxes (empty label file)")
    main(p.parse_args())
