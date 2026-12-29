"""Build a smaller, more balanced training set from data.zip (the output of prepare.py).

Train split only, per video sequence:
  1. drop near-duplicates: keep a frame only if its 96x54 grey thumbnail differs from the
     last kept frame by at least MIN_DIFF (mean absolute pixel difference, 0-255);
  2. cap each sequence at MAX_PER_SEQ frames, picked evenly in time, so that long
     sequences (one camera) do not outweigh short ones.
The val split is copied unchanged so results stay comparable with earlier models.

Usage (from the vehicle_counter folder): python training/dedup.py [data.zip] [out.zip]      (add --dry-run to only print counts)
"""
import sys
import zipfile
from collections import defaultdict

import cv2
import numpy as np

MIN_DIFF = 4.0
MAX_PER_SEQ = 150
NAMES = ["car", "bus", "van", "others"]  # same order as CLASSES in prepare.py


def thumb(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (96, 54), interpolation=cv2.INTER_AREA).astype(np.int16)


def pick(z, names):
    """Return the image names to keep for one sequence, in frame order."""
    kept, last = [], None
    for n in names:
        t = thumb(z.read(n))
        if last is None or np.abs(t - last).mean() >= MIN_DIFF:
            kept.append(n)
            last = t
    if len(kept) > MAX_PER_SEQ:
        idx = np.linspace(0, len(kept) - 1, MAX_PER_SEQ).round().astype(int)
        kept = [kept[i] for i in idx]
    return kept


def main():
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    src = args[0] if args else "data.zip"
    dst = args[1] if len(args) > 1 else "data_dedup.zip"
    z = zipfile.ZipFile(src)
    all_names = z.namelist()

    seqs = defaultdict(list)
    for n in sorted(all_names):
        if n.startswith("data/images/train/") and n.endswith(".jpg"):
            seq = n.rsplit("/", 1)[1][:-4].rsplit("_", 1)[0]
            seqs[seq].append(n)

    train = []
    for seq, names in sorted(seqs.items()):
        kept = pick(z, names)
        train += kept
        print(f"{seq}: {len(names)} -> {len(kept)}", flush=True)
    total = sum(len(v) for v in seqs.values())
    print(f"TRAIN: {total} -> {len(train)} images ({len(train) / total:.0%}) from {len(seqs)} sequences")

    val = [n for n in all_names if n.startswith("data/images/val/") and n.endswith(".jpg")]
    print(f"VAL: {len(val)} images (unchanged)")
    if "--dry-run" in sys.argv:
        return

    yaml = "path: .\ntrain: images/train\nval: images/val\nnames:\n" + "".join(
        f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    # Images are already JPEG, so store them without recompressing.
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as out:
        out.writestr("data_dedup/data.yaml", yaml)
        for n in train + val:
            label = n.replace("data/images/", "data/labels/")[:-4] + ".txt"
            out.writestr(n.replace("data/", "data_dedup/", 1), z.read(n))
            out.writestr(label.replace("data/", "data_dedup/", 1), z.read(label))
    print("wrote", dst)


if __name__ == "__main__":
    main()
