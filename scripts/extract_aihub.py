"""Extract AI Hub zip archives into the layout scripts/prepare_dataset.py expects.

    python scripts/extract_aihub.py /workspace/raw/zips/Training/*.zip --dest /workspace/raw --delete

Each zip goes to <dest>/images/<Split>/... (JPEG archives) or
<dest>/labels/<Split>/... (JSON archives). <Split> is "Validation" if the zip's
path contains "Validation", otherwise "Training", so keep the AI Hub folder
names (or upload the zips into .../Training/ and .../Validation/ folders).

* The image archives store UTF-8 names, the label archives CP949 names without
  the UTF-8 flag; both are decoded correctly here (plain `unzip` garbles the
  Korean folder names of the label archives).
* Files that already exist with the right size are skipped, so an interrupted
  run can simply be repeated.
* --delete removes each zip right after it was extracted completely, so the
  disk only has to hold the extracted data plus one archive.
"""

import argparse
import os
import shutil
import sys
import zipfile


def decoded_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437")
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return info.filename


def extract(zip_path: str, dest: str) -> tuple:
    split = "Validation" if "Validation" in os.path.abspath(zip_path) else "Training"
    done = skipped = 0
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        kind = "labels" if any(i.filename.lower().endswith(".json") for i in infos) else "images"
        root = os.path.realpath(os.path.join(dest, kind, split))
        for info in infos:
            name = decoded_name(info)
            out = os.path.realpath(os.path.join(root, name))
            if not out.startswith(root + os.sep):
                raise ValueError(f"unsafe path in {zip_path}: {name!r}")
            if name.endswith("/"):
                os.makedirs(out, exist_ok=True)
                continue
            if os.path.exists(out) and os.path.getsize(out) == info.file_size:
                skipped += 1
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".part"
            with zf.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, out)
            done += 1
    return kind, split, done, skipped


def main(args):
    failed = []
    for i, z in enumerate(args.zips, 1):
        try:
            kind, split, done, skipped = extract(z, args.dest)
        except (zipfile.BadZipFile, OSError, ValueError) as e:
            print(f"[{i}/{len(args.zips)}] FAILED {z}: {e}", flush=True)
            failed.append(z)
            continue
        print(f"[{i}/{len(args.zips)}] {kind}/{split}: {done} extracted, {skipped} already there  <- {os.path.basename(z)}",
              flush=True)
        if args.delete:
            os.remove(z)
    if failed:
        print(f"{len(failed)} archive(s) failed (kept): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zips", nargs="+")
    p.add_argument("--dest", required=True, help="raw data root; images/ and labels/ are created inside")
    p.add_argument("--delete", action="store_true", help="delete each zip after a complete extraction")
    main(p.parse_args())
