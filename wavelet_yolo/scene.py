"""Scene (camera)-adaptive split ratio.

Every image file is named ``<camera_id>_<original_name>.jpg`` (see
``scripts/prepare_dataset.py``). ``configs/scene_priors.json`` maps each
camera id to a split ratio, computed by ``scripts/compute_scene_priors.py``.

* Training: ``SceneDetectionTrainer`` builds single-camera batches with
  ``SceneBatchSampler`` and sets the split ratio in ``preprocess_batch``.
* Validation: ``SceneDetectionValidator`` sets a per-image split ratio, so
  mixed-camera validation batches are handled correctly.

Note on the original (course-project) implementation
----------------------------------------------------
The original scripts set the ratio in an ``on_train_batch_start`` callback
via ``trainer.batch`` and replaced the loader in ``build_dataloader``. With
Ultralytics 8.4 neither hook is effective (the trainer has no ``batch``
attribute and calls ``get_dataloader``), so the ratio silently stayed at 0.4
and batches were not grouped by scene. This module hooks
``preprocess_batch``/``get_dataloader`` instead.
"""

import json
import os
import random
from collections import defaultdict

from torch.utils.data import DataLoader, Sampler
from ultralytics.data.build import seed_worker
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import LOGGER

from .modules import DEFAULT_SPLIT_RATIO, set_split_ratio


def scene_id_from_path(path: str) -> str:
    return os.path.basename(path).split("_")[0]


def load_scene_priors(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class SceneBatchSampler(Sampler):
    """Yields batches whose images all come from the same camera.

    Scenes and images inside each scene are shuffled every epoch; incomplete
    tail batches are dropped.
    """

    def __init__(self, im_files, batch_size):
        self.batch_size = batch_size
        self.scene_indices = defaultdict(list)
        for idx, path in enumerate(im_files):
            self.scene_indices[scene_id_from_path(path)].append(idx)

    def __iter__(self):
        batches = []
        for indices in self.scene_indices.values():
            indices = indices.copy()
            random.shuffle(indices)
            for i in range(0, len(indices) - self.batch_size + 1, self.batch_size):
                batches.append(indices[i : i + self.batch_size])
        random.shuffle(batches)
        yield from batches

    def __len__(self):
        return sum(len(v) // self.batch_size for v in self.scene_indices.values())


class _ResettableDataLoader(DataLoader):
    """The trainer calls ``train_loader.reset()`` when mosaic is closed.

    Workers are not persistent here, so a fresh iterator is created every
    epoch anyway and the dataset change is picked up without doing anything.
    """

    def reset(self):
        pass


class SceneDetectionValidator(DetectionValidator):
    scene_priors: dict = {}
    default_ratio: float = DEFAULT_SPLIT_RATIO

    def preprocess(self, batch):
        set_split_ratio([self.scene_priors.get(scene_id_from_path(f), self.default_ratio) for f in batch["im_file"]])
        return super().preprocess(batch)

    def __call__(self, *args, **kwargs):
        try:
            return super().__call__(*args, **kwargs)
        finally:
            set_split_ratio(self.default_ratio)


def make_scene_validator(scene_priors: dict, default: float = DEFAULT_SPLIT_RATIO):
    """Validator class bound to the given priors (pass as ``validator=`` to ``YOLO.val``)."""
    return type(
        "BoundSceneDetectionValidator",
        (SceneDetectionValidator,),
        {"scene_priors": scene_priors, "default_ratio": default},
    )


class SceneDetectionTrainer(DetectionTrainer):
    """Trainer with single-camera batches and a per-batch split ratio.

    Set ``SceneDetectionTrainer.scene_priors`` before training (or use
    ``make_scene_trainer``).
    """

    scene_priors: dict = {}
    default_ratio: float = DEFAULT_SPLIT_RATIO

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode != "train":
            return loader
        if self.args.mosaic > 0:
            LOGGER.warning(
                "Scene-adaptive training with mosaic>0: mosaic mixes images from other cameras, "
                "so the per-scene split ratio does not match the mosaic layout."
            )
        dataset = loader.dataset
        return _ResettableDataLoader(
            dataset,
            batch_sampler=SceneBatchSampler(dataset.im_files, batch_size),
            num_workers=self.args.workers,
            pin_memory=True,
            collate_fn=getattr(dataset, "collate_fn", None),
            worker_init_fn=seed_worker,
        )

    def preprocess_batch(self, batch):
        files = batch.get("im_file", [])
        set_split_ratio(self.scene_priors.get(scene_id_from_path(files[0]), self.default_ratio) if files else self.default_ratio)
        return super().preprocess_batch(batch)

    def get_validator(self):
        validator = super().get_validator()
        validator.__class__ = make_scene_validator(self.scene_priors, self.default_ratio)
        return validator


def make_scene_trainer(scene_priors: dict, default: float = DEFAULT_SPLIT_RATIO):
    return type(
        "BoundSceneDetectionTrainer",
        (SceneDetectionTrainer,),
        {"scene_priors": scene_priors, "default_ratio": default},
    )


__all__ = [
    "SceneBatchSampler",
    "SceneDetectionTrainer",
    "SceneDetectionValidator",
    "load_scene_priors",
    "make_scene_trainer",
    "make_scene_validator",
    "scene_id_from_path",
]
