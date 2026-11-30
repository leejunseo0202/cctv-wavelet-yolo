"""Phase 0 (E0-5, E0-6) / Phase 0.5 (T10): screening subset, camera hold-out and S-tune splits.

Writes image lists and Ultralytics data yamls to <out>/ (absolute paths):

  subset_train.txt + data_subset.yaml
      Every k-th frame (k = round(1/--subset-frac)) of each (camera, date)
      group of the training split, in frame order. Validation stays complete.

  holdout_{train,val,test}.txt + data_holdout.yaml
      --holdout-frac of the cameras are moved to `test` (all their train AND
      val images). Cameras are stratified by type prefix (BC / SC ...) and by
      small-object ratio. The chosen cameras are stored in --cameras-json; if
      that file exists it is reused, so the split is reproducible.

  screen_{train,val,test}.txt + data_screen.yaml              (Phase 1-4)
      The subset without the hold-out cameras; val = every k-th frame and
      test = all of the official val without the hold-out cameras.

  tune_{train,val}.txt + data_tune.yaml                       (S-tune)
      For hyper-parameter and method-parameter selection only. Per camera,
      --tune-frac of its *dates* in the training split become tune-val; the
      remaining training images are tune-train. Both keep every k-th frame,
      as for the subset. Cameras with a single date stay entirely in tune-train.
      The official validation split is never used for selection. The chosen
      dates are stored in --tune-json and reused if it exists.

A statistics table is written to <stats>.

    python scripts/make_splits.py --data-root data
"""

import argparse
import json
import os
import random
from collections import defaultdict

import _bootstrap  # noqa: F401
import yaml

from wavelet_yolo.dataset_index import DEFAULT_SMALL_PX, index_split


def write_list(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(e.path + "\n" for e in entries)


def write_yaml(path, data_root, names, **splits):
    cfg = {"path": os.path.abspath(data_root), **{k: os.path.abspath(v) for k, v in splits.items()}}
    cfg["names"] = names
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def make_subset(train, frac):
    k = max(1, round(1 / frac))
    groups = defaultdict(list)
    for e in train:
        groups[(e.camera, e.date)].append(e)
    out = []
    for g in groups.values():
        g.sort(key=lambda e: (e.frame, e.path))
        out.extend(g[::k])
    return sorted(out, key=lambda e: e.path)


def choose_holdout(entries, frac, seed):
    stats = defaultdict(lambda: [0, 0])  # camera -> [objects, small objects]
    for e in entries:
        stats[e.camera][0] += e.n_obj
        stats[e.camera][1] += e.n_small
    by_prefix = defaultdict(list)
    for cam, (n, s) in stats.items():
        by_prefix[cam[:2]].append((s / max(n, 1), cam))

    rng = random.Random(seed)
    k = max(1, round(1 / frac))
    chosen = []
    for prefix in sorted(by_prefix):
        cams = sorted(by_prefix[prefix])  # by small-object ratio
        for i in range(0, len(cams), k):  # one camera per bin of k similar cameras
            bin_ = cams[i : i + k]
            if len(bin_) == k or rng.random() < len(bin_) / k:
                chosen.append(rng.choice(bin_)[1])
    return sorted(chosen)


def choose_tune_dates(train, frac, seed):
    """camera -> sorted list of dates held out for tune-val."""
    dates = defaultdict(set)
    for e in train:
        dates[e.camera].add(e.date)
    rng = random.Random(seed)
    out = {}
    for cam in sorted(dates):
        ds = sorted(dates[cam])
        if len(ds) < 2:
            continue
        n = max(1, round(frac * len(ds)))
        out[cam] = sorted(rng.sample(ds, min(n, len(ds) - 1)))
    return out


def summarize(name, entries):
    cams = {e.camera for e in entries}
    n_obj = sum(e.n_obj for e in entries)
    n_small = sum(e.n_small for e in entries)
    return f"| {name} | {len(cams)} | {len(entries)} | {n_obj} | {n_small} | {n_small / max(n_obj, 1):.3f} |"


def main(args):
    os.makedirs(args.out, exist_ok=True)
    with open(args.base_yaml, encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]

    print("indexing ...")
    train = index_split(args.data_root, "train", small_px=args.small_px)
    val = index_split(args.data_root, "val", small_px=args.small_px)
    print(f"train {len(train)} images, val {len(val)} images")

    # subset (E0-5)
    subset = make_subset(train, args.subset_frac)
    write_list(os.path.join(args.out, "subset_train.txt"), subset)
    write_yaml(
        os.path.join(args.out, "data_subset.yaml"), args.data_root, names,
        train=os.path.join(args.out, "subset_train.txt"), val=os.path.join(args.data_root, "images", "val"),
    )

    # camera hold-out (E0-6)
    if os.path.exists(args.cameras_json):
        with open(args.cameras_json, encoding="utf-8") as f:
            holdout = json.load(f)["holdout_cameras"]
        print(f"reusing {len(holdout)} hold-out cameras from {args.cameras_json}")
    else:
        holdout = choose_holdout(train + val, args.holdout_frac, args.seed)
        os.makedirs(os.path.dirname(args.cameras_json) or ".", exist_ok=True)
        with open(args.cameras_json, "w", encoding="utf-8") as f:
            json.dump(
                {"holdout_cameras": holdout, "holdout_frac": args.holdout_frac, "seed": args.seed,
                 "small_px": args.small_px}, f, indent=2,
            )
        print(f"chose {len(holdout)} hold-out cameras -> {args.cameras_json}")
    hold = set(holdout)
    h_train = [e for e in train if e.camera not in hold]
    h_val = [e for e in val if e.camera not in hold]
    h_test = [e for e in train + val if e.camera in hold]
    for name, lst in (("train", h_train), ("val", h_val), ("test", h_test)):
        write_list(os.path.join(args.out, f"holdout_{name}.txt"), lst)
    write_yaml(
        os.path.join(args.out, "data_holdout.yaml"), args.data_root, names,
        **{s: os.path.join(args.out, f"holdout_{s}.txt") for s in ("train", "val", "test")},
    )

    # screening split for Phase 1-4: the subset without the hold-out cameras, so every screening
    # model can also be tested on (and observe) cameras it has never seen. val = every k-th frame of
    # the official val without hold-out cameras (per-epoch validation); test = all of it (scoring).
    s_train = make_subset(h_train, args.subset_frac)
    s_val = make_subset(h_val, args.subset_frac)
    for name, lst in (("train", s_train), ("val", s_val), ("test", h_val)):
        write_list(os.path.join(args.out, f"screen_{name}.txt"), lst)
    write_yaml(
        os.path.join(args.out, "data_screen.yaml"), args.data_root, names,
        **{s: os.path.join(args.out, f"screen_{s}.txt") for s in ("train", "val", "test")},
    )
    print(f"screen: train {len(s_train)}, val {len(s_val)}, test {len(h_val)} images")
    if args.screen_only:
        return

    # S-tune (T10)
    if os.path.exists(args.tune_json):
        with open(args.tune_json, encoding="utf-8") as f:
            tune_dates = json.load(f)["tune_dates"]
        print(f"reusing tune-val dates of {len(tune_dates)} cameras from {args.tune_json}")
    else:
        tune_dates = choose_tune_dates(train, args.tune_frac, args.seed)
        os.makedirs(os.path.dirname(args.tune_json) or ".", exist_ok=True)
        with open(args.tune_json, "w", encoding="utf-8") as f:
            json.dump({"tune_dates": tune_dates, "tune_frac": args.tune_frac, "seed": args.seed}, f, indent=2)
        print(f"chose tune-val dates for {len(tune_dates)} cameras -> {args.tune_json}")
    held = {(c, d) for c, ds in tune_dates.items() for d in ds}
    # every k-th frame for tune-val too: consecutive frames are near duplicates, and Ultralytics
    # validates after every epoch, so a full tune-val would cost as much as the training itself
    t_val = make_subset([e for e in train if (e.camera, e.date) in held], args.subset_frac)
    t_train = make_subset([e for e in train if (e.camera, e.date) not in held], args.subset_frac)
    for name, lst in (("train", t_train), ("val", t_val)):
        write_list(os.path.join(args.out, f"tune_{name}.txt"), lst)
    write_yaml(
        os.path.join(args.out, "data_tune.yaml"), args.data_root, names,
        **{s: os.path.join(args.out, f"tune_{s}.txt") for s in ("train", "val")},
    )

    table = [
        f"# Splits (small = longest side <= {args.small_px:g}px on 1920x1080)",
        "",
        "| split | cameras | images | objects | small objects | small ratio |",
        "|---|---:|---:|---:|---:|---:|",
        summarize("original train", train),
        summarize("original val", val),
        summarize(f"subset train (1/{max(1, round(1 / args.subset_frac))})", subset),
        summarize("holdout train", h_train),
        summarize("holdout val", h_val),
        summarize("holdout test (unseen cameras)", h_test),
        summarize("tune train (S-tune)", t_train),
        summarize("tune val (S-tune, held-out dates)", t_val),
        "",
        f"hold-out cameras ({len(holdout)}): {', '.join(holdout)}",
    ]
    os.makedirs(os.path.dirname(args.stats) or ".", exist_ok=True)
    with open(args.stats, "w", encoding="utf-8") as f:
        f.write("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--base-yaml", default="configs/data.yaml", help="for class names")
    p.add_argument("--out", default="data/splits")
    p.add_argument("--subset-frac", type=float, default=0.2)
    p.add_argument("--holdout-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--small-px", type=float, default=DEFAULT_SMALL_PX)
    p.add_argument("--cameras-json", default="configs/splits/holdout_cameras.json")
    p.add_argument("--tune-frac", type=float, default=0.1, help="fraction of each camera's dates for tune-val")
    p.add_argument("--tune-json", default="configs/splits/tune_dates.json")
    p.add_argument("--stats", default="results/phase0/splits.md")
    p.add_argument("--screen-only", action="store_true",
                   help="stop after the screening split (leaves the S-tune lists and the stats table alone)")
    main(p.parse_args())
