"""Count vehicles crossing a line, in a DETRAC sequence or a video file.

.venv\\Scripts\\python track.py MVI_40771 --save outputs/count.mp4
.venv\\Scripts\\python track.py my_video.mp4 --line 0,400,1280,400 --save outputs/count.mp4
"""
import argparse
import time
from collections import Counter
from pathlib import Path

from app import BASE, draw, h264_writer, track_frames  # first: it also switches off YOLO's reporting

import cv2
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from ultralytics import YOLO

IMAGES = BASE / "archive/DETRAC-Images/DETRAC-Images"
# Chosen on the 20 dev videos with: evaluate.py tune
MODELS = {
    "best.pt": {"conf": 0.45, "buffer": 60, "match": 0.8},
}
MODEL = "best.pt"  # the one in use everywhere, with its settings; it comes from WEIGHTS_REPO
WEIGHTS_REPO = "quoocnhaan/VeCount"  # on Hugging Face
SETTINGS = MODELS[MODEL]


def weights_path(model_file=MODEL):
    """The path of a model file. MODEL is downloaded once, then always read from the local cache;
    any other name is a file next to this script."""
    if model_file != MODEL:
        return BASE / model_file
    try:
        return hf_hub_download(WEIGHTS_REPO, MODEL, local_files_only=True)  # no network
    except LocalEntryNotFoundError:
        pass
    print(f"Downloading {MODEL} from https://huggingface.co/{WEIGHTS_REPO} (about 20 MB, only once)", flush=True)
    try:
        return hf_hub_download(WEIGHTS_REPO, MODEL, token=False)  # public: no account needed
    except Exception as e:
        raise SystemExit(f"Could not download {MODEL} from https://huggingface.co/{WEIGHTS_REPO}\n"
                         f"({type(e).__name__}: {e})\n"
                         "Check the internet connection and try again. It is needed only for this first download.") from e


class LineCounter:
    """Counts each track ID once, when the centre of its box first crosses the line."""

    def __init__(self, line, ignored=()):
        self.line, self.ignored = line, ignored
        self.frame = 0
        self.last = {}       # ID -> centre when last seen
        self.votes = {}      # ID -> how often each class was seen
        self.crossings = {}  # ID -> (frame number, direction, (x, y) of the crossing)

    def update(self, tracks):
        """Call once per frame with (x1, y1, x2, y2, id, score, class name) tuples."""
        self.frame += 1
        for x1, y1, x2, y2, track_id, _, name in tracks:
            self.votes.setdefault(track_id, Counter())[name] += 1
            now = (x1 + x2) / 2, (y1 + y2) / 2
            before = self.last.get(track_id, now)
            self.last[track_id] = now
            if track_id not in self.crossings:
                crossing = self.crossing(before, now)
                if crossing:
                    self.crossings[track_id] = (self.frame, *crossing)

    def crossing(self, p, q):
        """Direction and place where the step p -> q crosses the line, or None."""
        ax, ay, bx, by = self.line
        dx, dy = bx - ax, by - ay
        # Which side of the line a point is on: the sign says which, the size how far.
        side_p = dx * (p[1] - ay) - dy * (p[0] - ax)
        side_q = dx * (q[1] - ay) - dy * (q[0] - ax)
        if (side_p >= 0) == (side_q >= 0):
            return None
        part = side_p / (side_p - side_q)
        x, y = p[0] + part * (q[0] - p[0]), p[1] + part * (q[1] - p[1])
        along = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
        if not 0 <= along <= 1:  # passed beyond an end of the line
            return None
        if any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in self.ignored):
            return None
        if abs(dx) >= abs(dy):  # flat line: up or down
            direction = "down" if (side_q > side_p) == (dx > 0) else "up"
        else:
            direction = "left" if (side_q > side_p) == (dy > 0) else "right"
        return direction, (x, y)

    def name(self, track_id):
        return self.votes[track_id].most_common(1)[0][0]

    def counts(self):
        """{(class, direction): number of vehicles} so far."""
        return Counter((self.name(i), c[1]) for i, c in self.crossings.items())


def sequence_frames(name):
    """Every raw image of a DETRAC sequence, in order."""
    for path in sorted((IMAGES / name).glob("*.jpg")):
        yield cv2.imread(str(path))


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def draw_count(frame, tracks, counter):
    for x1, y1, x2, y2 in counter.ignored:  # grey outline: not labelled in DETRAC, so not counted
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (150, 150, 150), 1)
    draw(frame, tracks)
    ax, ay, bx, by = map(int, counter.line)
    size = max(1, frame.shape[0] / 540)  # bigger text on bigger videos
    just_crossed = any(counter.frame - c[0] < 5 for c in counter.crossings.values())
    cv2.line(frame, (ax, ay), (bx, by), (0, 255, 0) if just_crossed else (0, 0, 255), round(3 * size))
    rows = [f"Total {len(counter.crossings)}"]
    rows += [f"{name} {way}: {n}" for (name, way), n in sorted(counter.counts().items())]
    cv2.rectangle(frame, (0, 0), (int(190 * size), int((12 + 24 * len(rows)) * size)), (0, 0, 0), -1)
    for i, text in enumerate(rows):
        cv2.putText(frame, text, (int(8 * size), int((24 + 24 * i) * size)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * size, (255, 255, 255), round(size), cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Count vehicles crossing a line.")
    parser.add_argument("source", help="a DETRAC sequence name such as MVI_40771, or a video file")
    parser.add_argument("--line", help="x1,y1,x2,y2 in pixels (default: the evaluation line for a "
                                       "DETRAC sequence, 60%% of the way down for a video)")
    parser.add_argument("--save", help="write an annotated .mp4 here")
    args = parser.parse_args()

    line, ignored, fps = None, [], 25  # DETRAC was filmed at 25 frames a second
    if (IMAGES / args.source).is_dir():
        from evaluate import load_truth
        line, ignored, _ = load_truth(args.source)
        frames = sequence_frames(args.source)
    elif Path(args.source).is_file():
        fps = cv2.VideoCapture(args.source).get(cv2.CAP_PROP_FPS) or 25
        frames = video_frames(args.source)
    else:
        parser.error(f"{args.source} is neither a DETRAC sequence nor a file")
    if args.line:
        line = tuple(float(v) for v in args.line.split(","))
        if len(line) != 4 or line[:2] == line[2:]:
            parser.error("--line needs two different points: x1,y1,x2,y2")

    model = YOLO(weights_path())
    counter = writer = None
    start = time.perf_counter()
    for frame, tracks in track_frames(model, frames, **SETTINGS):
        if counter is None:
            h, w = frame.shape[:2]
            counter = LineCounter(line or (0, 0.6 * h, w, 0.6 * h), ignored)
            if args.save:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = h264_writer(args.save, w, h, fps)
        counter.update(tracks)
        if counter.frame == 1:
            start = time.perf_counter()  # the first frame includes one-time GPU start-up
        if writer:
            writer.stdin.write(draw_count(frame, tracks, counter).tobytes())
    if counter is None:
        raise SystemExit("No frames could be read.")
    if writer and (writer.communicate()[1] or writer.returncode):
        raise SystemExit(f"ffmpeg could not write {args.save}")
    ms = 1000 * (time.perf_counter() - start) / max(1, counter.frame - 1)

    for (name, way), n in sorted(counter.counts().items()):
        print(f"{name:7}{way:6}{n}")
    print(f"Total {len(counter.crossings)} vehicles in {counter.frame} frames, {ms:.1f} ms per frame")


if __name__ == "__main__":
    main()
