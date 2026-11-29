"""Pack a converted dataset into tar shards for a resumable upload.

    python scripts/pack_shards.py data/yolo640 --out data/shards --shard-mb 500 --workers 8
    FOLLOW=1 JOBS=6 bash scripts/push_shards.sh data/shards <ssh port> <user@host> /workspace/cctv-wavelet-yolo/data

Every image goes into the same shard as its label file. Paths inside the tars
are relative to the dataset root (images/train/..., labels/train/..., plus
orig_sizes.csv), so extracting all shards into one folder rebuilds the dataset.

Shards are written in parallel. <out>/manifest.tsv gets one line (name, size,
SHA-256) as soon as a shard is finished, and <out>/manifest.complete when all
are done, so push_shards.sh (FOLLOW=1) can upload while packing continues.
"""

import argparse
import hashlib
import os
import tarfile
from multiprocessing import Pool


def items(root):
    """Groups of paths that must stay together: an image and its label; loose files on their own."""
    for split in sorted(os.listdir(os.path.join(root, "images"))):
        img_dir = os.path.join(root, "images", split)
        for name in sorted(os.listdir(img_dir)):
            stem = os.path.splitext(name)[0]
            group = [f"images/{split}/{name}"]
            if os.path.exists(os.path.join(root, "labels", split, stem + ".txt")):
                group.append(f"labels/{split}/{stem}.txt")
            yield group
    for name in sorted(os.listdir(root)):
        if os.path.isfile(os.path.join(root, name)):
            yield [name]


def plan(root, limit):
    shards, cur, size = [], [], 0
    for group in items(root):
        g = sum(os.path.getsize(os.path.join(root, a)) for a in group)
        if cur and size + g > limit:
            shards.append(cur)
            cur, size = [], 0
        cur += group
        size += g
    if cur:
        shards.append(cur)
    return shards


def write_shard(job):
    root, out, idx, files = job
    path = os.path.join(out, f"shard_{idx:04d}.tar")
    tmp = path + ".part"
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for a in files:
            tar.add(os.path.join(root, a), arcname=a)
    h = hashlib.sha256()
    with open(tmp, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    os.replace(tmp, path)
    return os.path.basename(path), os.path.getsize(path), h.hexdigest()


def main(args):
    os.makedirs(args.out, exist_ok=True)
    for name in ("manifest.tsv", "manifest.complete"):
        if os.path.exists(os.path.join(args.out, name)):
            os.remove(os.path.join(args.out, name))
    shards = plan(args.root, args.shard_mb * 1024 * 1024)
    print(f"{len(shards)} shards planned", flush=True)
    total = 0
    with Pool(args.workers) as pool, open(os.path.join(args.out, "manifest.tsv"), "a", encoding="utf-8",
                                          newline="\n") as man:
        jobs = [(args.root, args.out, i, files) for i, files in enumerate(shards)]
        for k, (name, size, sha) in enumerate(pool.imap_unordered(write_shard, jobs), 1):
            man.write(f"{name}\t{size}\t{sha}\n")
            man.flush()
            total += size
            print(f"[{k}/{len(shards)}] {name}  {size / 1e6:7.1f} MB", flush=True)
    open(os.path.join(args.out, "manifest.complete"), "w").write(f"{len(shards)}\n")
    print(f"{len(shards)} shards, {total / 1e9:.2f} GB -> {args.out}/manifest.tsv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", help="converted dataset root (images/, labels/)")
    p.add_argument("--out", required=True)
    p.add_argument("--shard-mb", type=int, default=500)
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args())
