"""Index of the converted AI Hub dataset (label statistics, camera / date / frame).

File names written by ``scripts/prepare_dataset.py`` look like::

    BC1000101_20201015_180500-210704_S_51450.jpg
    <camera>  _<date>  _<...>              _<frame>

Labels are YOLO txt files in the parallel ``labels/`` folder.
"""

import os
import re
from dataclasses import dataclass, field

import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png")
FRAME_W, FRAME_H = 1920, 1080  # original AI Hub resolution, used for pixel sizes
COURSE_SMALL_PX = 40  # the course project's threshold, read off a recall plot by eye


def _small_px():
    """ "small" = longest side <= this many px on the original frame.

    configs/small_object.yaml (written from results of scripts/size_threshold.py, E0-8) fixes
    the value for every later step; without it the course value is used.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "small_object.yaml")
    if os.path.exists(path):
        import yaml

        with open(path, encoding="utf-8") as f:
            return float(yaml.safe_load(f)["small_px"])
    return float(COURSE_SMALL_PX)


DEFAULT_SMALL_PX = _small_px()


def parse_name(path: str):
    """Return (camera, date, frame) from an image or label file name."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    camera = parts[0]
    date = parts[1] if len(parts) > 1 and re.fullmatch(r"\d{8}", parts[1]) else "unknown"
    m = re.search(r"(\d+)$", stem)
    frame = int(m.group(1)) if m else 0
    return camera, date, frame


def label_path(img_path: str) -> str:
    """images/<split>/x.jpg -> labels/<split>/x.txt (same rule as Ultralytics)."""
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    p = os.path.normpath(img_path)
    return os.path.splitext(sb.join(p.rsplit(sa, 1)))[0] + ".txt"


def read_labels(path: str) -> np.ndarray:
    """(N, 5) array of [cls, xc, yc, w, h] (normalized). Empty array if missing."""
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) >= 5:
                    rows.append([float(v) for v in p[:5]])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def small_mask(labels: np.ndarray, small_px: float = DEFAULT_SMALL_PX) -> np.ndarray:
    return np.maximum(labels[:, 3] * FRAME_W, labels[:, 4] * FRAME_H) <= small_px


@dataclass
class ImageEntry:
    path: str
    split: str
    camera: str
    date: str
    frame: int
    n_obj: int = 0
    n_small: int = 0
    labels: np.ndarray = field(default=None, repr=False)


def index_split(data_root: str, split: str, keep_labels: bool = False, small_px: float = DEFAULT_SMALL_PX):
    """List every image of ``<data_root>/images/<split>`` with its label statistics."""
    img_dir = os.path.join(data_root, "images", split)
    entries = []
    for name in sorted(os.listdir(img_dir)):
        if not name.lower().endswith(IMG_EXTS):
            continue
        path = os.path.abspath(os.path.join(img_dir, name))
        camera, date, frame = parse_name(name)
        lab = read_labels(label_path(path))
        entries.append(
            ImageEntry(
                path=path, split=split, camera=camera, date=date, frame=frame,
                n_obj=len(lab), n_small=int(small_mask(lab, small_px).sum()),
                labels=lab if keep_labels else None,
            )
        )
    return entries
