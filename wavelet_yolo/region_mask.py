"""Phase 4: per-camera 2D region mask for the wavelet branch, carried through augmentation.

Each camera has a small-object region found by YOLO on its first frames
(scripts/build_region_masks.py, stored as a uint8 grid per camera in an .npz).
During training and validation the mask travels with the image as a 4th
channel, so mosaic, scale/translate, flips and letterboxing move it exactly
like the pixels; ``preprocess`` strips it off again and hands it to the
WTCBlocks (``set_region_mask``). Colour augmentations (HSV, Albumentations)
are applied to the three colour channels only.

Encoding: Ultralytics fills empty mosaic cells and letterbox borders with 114
(and warp borders with 0 for a 4th channel), so the mask is stored as
114 + 141 * m and decoded with clamp((v - 114) / 141, 0, 1): every fill value
decodes to "outside the region".

``static=True`` (ablation B4) ignores the transformed channel during training
and stretches each camera's mask over the augmented image instead, i.e. the
mask does not follow mosaic / scale / flip. Validation always uses the
transformed channel.
"""

import cv2
import numpy as np
import torch
from ultralytics.data import YOLODataset
from ultralytics.data.augment import Albumentations, RandomHSV
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from .modules import set_region_mask
from .scene import scene_id_from_path

FILL = 114
SPAN = 255 - FILL
DEFAULT_KEY = "_default"  # mask for cameras that have none (the horizontal band)


def load_masks(path):
    """camera id -> float32 grid in [0, 1]; key '_default' for unknown cameras."""
    with np.load(path) as z:
        return {k: z[k].astype(np.float32) / 255.0 for k in z.files}


def mask_for(masks, path):
    m = masks.get(scene_id_from_path(path))
    return masks[DEFAULT_KEY] if m is None else m


def encode(m, w, h):
    v = FILL + SPAN * np.clip(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    return np.round(v).astype(np.uint8)


def decode(ch):
    return ((ch.float() - FILL) / SPAN).clamp_(0.0, 1.0)


class _ColorOnly:
    """Apply a colour transform to channels 0-2 and keep the mask channel untouched."""

    def __init__(self, t):
        self.t = t

    def __call__(self, labels):
        img = labels["img"]
        if img.ndim == 3 and img.shape[2] == 4:
            extra = img[..., 3:].copy()
            labels["img"] = np.ascontiguousarray(img[..., :3])
            labels = self.t(labels)
            labels["img"] = np.concatenate([labels["img"], extra], axis=2)
            return labels
        return self.t(labels)


class MaskedYOLODataset(YOLODataset):
    masks: dict = {}

    def load_image(self, i, rect_mode=True):
        im, hw0, hw = super().load_image(i, rect_mode)
        if im.ndim == 3 and im.shape[2] == 3:
            m = encode(mask_for(self.masks, self.im_files[i]), im.shape[1], im.shape[0])
            im = np.concatenate([im, m[..., None]], axis=2)
        return im, hw0, hw

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        t.transforms = [_ColorOnly(x) if isinstance(x, (RandomHSV, Albumentations)) else x for x in t.transforms]
        return t


def _masked(ds, masks, hyp):
    ds.__class__ = type("BoundMaskedYOLODataset", (MaskedYOLODataset,), {"masks": masks})
    ds.transforms = ds.build_transforms(hyp=hyp)
    return ds


def take_mask(batch, masks, static=False):
    """Strip the mask channel from batch['img'] (uint8, B x 4 x H x W) and return the mask (B x 1 x H x W)."""
    img = batch["img"]
    ch = None
    if img.shape[1] == 4:
        ch = img[:, 3:4]
        batch["img"] = img[:, [2, 1, 0]]  # Format() leaves non-3-channel images in BGR order
    if static or ch is None:
        h, w = batch["img"].shape[2:]
        m = np.stack([cv2.resize(mask_for(masks, f), (w, h), interpolation=cv2.INTER_LINEAR) for f in batch["im_file"]])
        return torch.from_numpy(np.clip(m, 0, 1)[:, None])
    return decode(ch)


class RegionMaskValidator(DetectionValidator):
    masks: dict = {}

    def build_dataset(self, img_path, mode="val", batch=None):
        return _masked(super().build_dataset(img_path, mode, batch), self.masks, self.args)

    def preprocess(self, batch):
        m = take_mask(batch, self.masks)
        batch = super().preprocess(batch)
        set_region_mask(m.to(self.device))
        return batch

    def __call__(self, *args, **kwargs):
        try:
            return super().__call__(*args, **kwargs)
        finally:
            set_region_mask(None)


class RegionMaskTrainer(DetectionTrainer):
    masks: dict = {}
    static: bool = False

    def build_dataset(self, img_path, mode="train", batch=None):
        return _masked(super().build_dataset(img_path, mode, batch), self.masks, self.args)

    def preprocess_batch(self, batch):
        m = take_mask(batch, self.masks, self.static)
        batch = super().preprocess_batch(batch)
        set_region_mask(m.to(self.device))
        return batch

    def get_validator(self):
        validator = super().get_validator()
        validator.__class__ = make_region_validator(self.masks)
        return validator


def make_region_validator(masks):
    return type("BoundRegionMaskValidator", (RegionMaskValidator,), {"masks": masks})


def make_region_trainer(masks, static=False):
    return type("BoundRegionMaskTrainer", (RegionMaskTrainer,), {"masks": masks, "static": static})


__all__ = ["load_masks", "make_region_trainer", "make_region_validator", "mask_for", "DEFAULT_KEY"]
