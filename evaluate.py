"""Compare line counts with the DETRAC ground truth.

.venv\\Scripts\\python evaluate.py tune     try settings on the 20 dev videos
.venv\\Scripts\\python evaluate.py dev      score the settings in track.py on dev
.venv\\Scripts\\python evaluate.py final    the same on the 20 final videos (do not tune on these)

Add a model file to check another one than track.py uses:  evaluate.py dev my_model.pt
"""
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from app import BASE, track_frames  # first: it also switches off YOLO's reporting

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.utils.matching import linear_assignment

from prepare import box, xmls
from track import MODEL, MODELS, WEIGHTS_REPO, LineCounter, sequence_frames, weights_path

CLASSES = ("car", "bus", "others")
WIDTH, HEIGHT = 960, 540
SAVED = BASE / "outputs/detections"  # one folder per model
MAX_FRAMES, MAX_PIXELS = 25, 50  # how far apart a true and a predicted crossing may be


def split(which):
    groups = {}
    for path in xmls("Test"):
        groups.setdefault(path.stem[:8], []).append(path.stem)
    names = sorted(groups)[0::2] if which == "dev" else sorted(groups)[1::2]
    return [seq for name in names for seq in groups[name]]


@cache
def load_truth(seq):
    """The line, ignored regions and true crossings of one sequence.

    Line rule: of 8 candidates (across the full image at 40, 50, 60 or 70% of its height
    or width) take the one that most labelled vehicles cross; a tie goes to the one nearest
    the middle. It uses only the labels, never the model's predictions.
    """
    root = ET.parse(next(p for p in xmls("Train") + xmls("Test") if p.stem == seq)).getroot()
    ignored = [box(b) for b in root.findall("ignored_region/box")]
    frames = {}
    for frame in root.findall("frame"):
        rows = frames[int(frame.get("num"))] = []
        for t in frame.findall("target_list/target"):
            name = t.find("attribute").get("vehicle_type").lower()
            rows.append((*box(t.find("box")), int(t.get("id")), 1.0, "car" if name == "van" else name))
    counters = []
    for part in (0.5, 0.6, 0.4, 0.7):  # nearest the middle first: max() keeps the first of a tie
        for line in ((0, part * HEIGHT, WIDTH, part * HEIGHT), (part * WIDTH, 0, part * WIDTH, HEIGHT)):
            counter = LineCounter(line, ignored)
            for n in range(1, max(frames) + 1):  # frames without vehicles are missing from the XML
                counter.update(frames.get(n, []))
            counters.append(counter)
    best = max(counters, key=lambda c: len(c.crossings))
    return best.line, ignored, best


class SavedDetections:
    """Stands in for the YOLO model, so trying tracker settings does not need the GPU again."""

    def __init__(self, seq, model_file):
        # shortcut: goes by file name; if a model file is replaced by a retrained one, delete its folder
        # The published model gets its own name: older copies may have a "best" folder from another best.pt.
        folder = WEIGHTS_REPO.replace("/", "_") if model_file == MODEL else Path(model_file).stem
        path = SAVED / folder / f"{seq}.pt"
        if not path.exists():
            model = YOLO(weights_path(model_file))
            # 0.1 is the lowest score track_frames ever asks for.
            boxes = [model.predict(f, imgsz=960, conf=0.1, verbose=False)[0].boxes.data.cpu()
                     for f in sequence_frames(seq)]
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(boxes, path)
        self.boxes = torch.load(path)
        self.names = dict(enumerate(CLASSES))

    def predict(self, frame_index, **_):
        return [SimpleNamespace(boxes=Boxes(self.boxes[frame_index], (HEIGHT, WIDTH)))]


def count_vehicles(seq, settings, model_file):
    line, ignored, _ = load_truth(seq)
    counter = LineCounter(line, ignored)
    model = SavedDetections(seq, model_file)
    for _, tracks in track_frames(model, range(len(model.boxes)), **settings):
        counter.update(tracks)
    return counter


def match(truth, predicted):
    """Pair true and predicted crossings: same direction, close in time and place."""
    true_ids, pred_ids = list(truth.crossings), list(predicted.crossings)
    cost = np.full((len(true_ids), len(pred_ids)), 1000.0)  # 1000 = not allowed
    for i, t in enumerate(true_ids):
        for j, p in enumerate(pred_ids):
            (f1, way1, (x1, y1)), (f2, way2, (x2, y2)) = truth.crossings[t], predicted.crossings[p]
            frames, pixels = abs(f1 - f2), np.hypot(x1 - x2, y1 - y2)
            if way1 == way2 and frames <= MAX_FRAMES and pixels <= MAX_PIXELS:
                cost[i, j] = frames / MAX_FRAMES + pixels / MAX_PIXELS
    return [(true_ids[i], pred_ids[j]) for i, j in linear_assignment(cost, thresh=10)[0]]


def score(seqs, settings, model_file, show=True):
    true, pred, off = Counter(), Counter(), Counter()
    correct = wrong_class = 0
    if show:
        print(f"{'video':11}{'line':12}{'true':>5}{'pred':>5}{'error':>6}{'matched':>9}{'missed':>7}{'extra':>6}")
    for seq in seqs:
        line, _, truth = load_truth(seq)
        predicted = count_vehicles(seq, settings, model_file)
        t = Counter(truth.name(i) for i in truth.crossings)
        p = Counter(predicted.name(i) for i in predicted.crossings)
        t["all"], p["all"] = len(truth.crossings), len(predicted.crossings)
        for name in (*CLASSES, "all"):
            true[name] += t[name]
            pred[name] += p[name]
            off[name] += abs(p[name] - t[name])
        pairs = match(truth, predicted)
        correct += len(pairs)
        wrong_class += sum(truth.name(a) != predicted.name(b) for a, b in pairs)
        if show:
            where = f"y={line[1]:.0f}" if line[1] == line[3] else f"x={line[0]:.0f}"
            print(f"{seq:11}{where:12}{t['all']:5}{p['all']:5}{p['all'] - t['all']:+6}"
                  f"{len(pairs):9}{t['all'] - len(pairs):7}{p['all'] - len(pairs):6}")
    missed, extra = true["all"] - correct, pred["all"] - correct
    if show:
        print(f"\n{'class':8}{'true':>6}{'pred':>6}{'error':>7}{'sum |error| per video':>23}{'counting accuracy':>19}")
        for name in (*CLASSES, "all"):
            print(f"{name:8}{true[name]:6}{pred[name]:6}{pred[name] - true[name]:+7}{off[name]:23}"
                  f"{1 - off[name] / true[name]:19.1%}")
        print(f"\nSingle crossings: {correct} correct ({wrong_class} of them with the wrong class), "
              f"{missed} missed, {extra} extra")
    return missed + extra, wrong_class, off["all"], pred["all"] - true["all"]


def tune(model_file):
    """Fewest missed + extra crossings wins (unlike a total, those cannot cancel out), then
    the smallest sum of per-video errors."""
    seqs = split("dev")
    print("conf buffer match | missed+extra wrong-class sum|error| total-error", flush=True)
    for conf in (0.15, 0.25, 0.35, 0.45, 0.55):
        for buffer in (30, 60):
            for match_limit in (0.8, 0.9):
                result = score(seqs, {"conf": conf, "buffer": buffer, "match": match_limit},
                               model_file, show=False)
                print(f"{conf:4} {buffer:6} {match_limit:5} |", *(f"{v:12}" for v in result), flush=True)


if __name__ == "__main__":
    which, model_file = (*sys.argv[1:], MODEL)[:2] if len(sys.argv) in (2, 3) else ("", MODEL)
    if model_file != MODEL and not (BASE / model_file).is_file():
        raise SystemExit(f"{model_file} is not a file in {BASE}")
    if which == "tune":
        tune(model_file)
    elif which in ("dev", "final"):
        if model_file not in MODELS:
            raise SystemExit(f"Run tune for {model_file} first and add its settings to MODELS in track.py")
        print("Model:", model_file, " Settings:", MODELS[model_file])
        score(split(which), MODELS[model_file], model_file)
    else:
        raise SystemExit(__doc__)
