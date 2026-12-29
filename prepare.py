"""Convert UA-DETRAC to YOLO format: every 5th frame, ignored regions greyed out."""
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT, OUT = BASE / "archive", BASE / "data"
CLASSES = {"car": 0, "bus": 1, "van": 2, "others": 3}
STEP = 5


def box(el):
    x, y, w, h = (float(el.get(k)) for k in ("left", "top", "width", "height"))
    return x, y, x + w, y + h


def convert(job):
    xml, split = job
    root, seq = ET.parse(xml).getroot(), xml.stem
    ignored = [box(b) for b in root.findall("ignored_region/box")]
    images = boxes = missing = hidden = 0
    for frame in root.findall("frame"):
        n = int(frame.get("num"))
        if n % STEP:
            continue
        img = cv2.imread(str(ROOT / "DETRAC-Images/DETRAC-Images" / seq / f"img{n:05d}.jpg"))
        if img is None:
            missing += 1
            continue
        H, W = img.shape[:2]
        mask = np.zeros((H, W), bool)
        for x1, y1, x2, y2 in ignored:
            mask[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = True
        img[mask] = 114
        lines = []
        for t in frame.findall("target_list/target"):
            x1, y1, x2, y2 = box(t.find("box"))
            x1, x2 = max(0, x1), min(W, x2)
            y1, y2 = max(0, y1), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            # A vehicle hidden under the grey must not stay labelled.
            if mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].mean() > 0.5:
                hidden += 1
                continue
            c = CLASSES[t.find("attribute").get("vehicle_type").lower()]
            lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                         f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        name = f"{seq}_{n:05d}"
        if not cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), img):
            raise OSError(f"could not write {name}.jpg")
        (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        images += 1
        boxes += len(lines)
    return seq, split, images, boxes, missing, hidden


def xmls(s):
    return sorted((ROOT / f"DETRAC-{s}-Annotations-XML").rglob("*.xml"))


def main():
    # Split by sequence: 50 train / 10 val, plus the 40 official test sequences.
    jobs = [(x, "val" if i % 6 == 0 else "train") for i, x in enumerate(xmls("Train"))]
    jobs += [(x, "test") for x in xmls("Test")]
    if len(sys.argv) > 1:  # optional: only convert the named sequences
        jobs = [j for j in jobs if j[0].stem in sys.argv[1:]]
    for split in ("train", "val", "test"):
        for d in ("images", "labels"):
            (OUT / d / split).mkdir(parents=True, exist_ok=True)
    totals = {}
    with ProcessPoolExecutor(6) as pool:
        for seq, split, *counts in pool.map(convert, jobs):
            print(seq, split, *counts, flush=True)
            totals[split] = [a + b for a, b in zip(totals.get(split, [0, 0, 0, 0]), counts)]
    for split, (images, boxes, missing, hidden) in totals.items():
        print(f"TOTAL {split}: {images} images, {boxes} boxes, {missing} missing, {hidden} hidden boxes dropped")


if __name__ == "__main__":
    main()
