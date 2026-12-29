"""Local website: upload a video and watch the model find, follow and count vehicles, live.

Start:  .venv\\Scripts\\python app.py     then open http://127.0.0.1:7860
"""
import os

# Must be set before the imports below: nothing on this PC is reported to anyone.
os.environ["YOLO_OFFLINE"] = "true"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

BASE = Path(__file__).resolve().parent
COLORS = {"car": (80, 200, 60), "bus": (0, 140, 255), "others": (220, 80, 200)}  # BGR
MAX_OVERLAP = 0.7  # boxes sharing more than this (IoU) are treated as one vehicle


class VideoError(Exception):
    """A problem with the video that the user should be told about."""


def track_frames(model, frames, conf=0.25, buffer=30, match=0.8):
    """Detect and track vehicles, one frame at a time.

    Yields (frame, tracks). Each track is (x1, y1, x2, y2, id, score, class name).
    `frames` is any iterable of BGR images, in order. IDs restart on every call.
    `buffer`: how many frames a lost vehicle is remembered. `match`: how different a
    box may be from where the track was expected (higher accepts more).
    """
    # ByteTrack starts a track only on a detection scoring `conf` or more. Weaker
    # ones (down to 0.1) can only continue an existing track, e.g. behind a pole.
    low = min(0.1, conf)
    tracker = BYTETracker(SimpleNamespace(
        track_high_thresh=conf, new_track_thresh=conf, track_low_thresh=low,
        track_buffer=buffer, match_thresh=match, fuse_score=True))
    for frame in frames:
        result = model.predict(frame, imgsz=960, conf=low, verbose=False)[0]
        # YOLO26 should give one box per vehicle, but sometimes adds a weaker copy
        # (or calls a bus a car as well). Keep only the best of heavily overlapping boxes.
        boxes = result.boxes[nms(result.boxes.xyxy, result.boxes.conf, MAX_OVERLAP)]
        rows = tracker.update(boxes.cpu().numpy(), frame)
        yield frame, [(*map(int, r[:4]), int(r[4]), float(r[5]), model.names[int(r[6])])
                      for r in rows]


def read_frames(capture, stop):
    """Yield frames one by one, so a long video never sits in memory.

    Setting the `stop` event simply ends the video early.
    """
    while not stop.is_set():
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def draw(frame, tracks):
    scale = max(0.45, frame.shape[0] / 1300)
    thick = max(1, round(scale * 2))
    for x1, y1, x2, y2, track_id, score, name in tracks:
        color = COLORS.get(name, (200, 200, 200))
        text = f"#{track_id} {name} {score:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = max(y1, h + 6)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        cv2.rectangle(frame, (x1, top - h - 6), (x1 + w + 4, top), color, -1)
        cv2.putText(frame, text, (x1 + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def h264_writer(path, width, height, fps):
    """Start ffmpeg; raw frames written to its stdin become an H.264 file browsers can play."""
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 needs even sizes
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def first_frame(video):
    """The first picture of a video, or None if it cannot be read."""
    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    capture.release()
    return frame if ok else None


def count_table(counter):
    """The counts so far as a small table: classes down the side, directions across."""
    counts = counter.counts()
    ways = sorted({way for _, way in counts})
    rows = [["Counted", *ways, "total"], ["---"] * (len(ways) + 2)]
    for name in sorted({name for name, _ in counts}):
        numbers = [counts[name, way] for way in ways]
        rows.append([name, *numbers, sum(numbers)])
    rows.append(["**all**", *(sum(n for (_, w), n in counts.items() if w == way) for way in ways),
                 f"**{len(counter.crossings)}**"])
    return "\n\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def process_video(model, source, target, conf, stop, line=None):
    """Write an annotated copy of `source` to `target`, yielding after every frame.

    With a `line` (x1, y1, x2, y2) it also counts the vehicles that cross it.
    Yields (annotated frame, statistics so far). The file is complete once the loop ends.
    """
    # Imported here because track.py itself imports this file.
    from track import SETTINGS, LineCounter, draw_count

    capture = cv2.VideoCapture(str(source))
    writer, finished = None, False
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not 0 < fps <= 1000:
            raise VideoError("This file could not be read as a video. Try another file, such as an MP4.")
        stats = {"frames": 0, "expected": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                 "fps": fps, "ids": set(), "busy": 0.0,
                 "counter": LineCounter(line) if line else None}
        began = time.perf_counter()
        for frame, tracks in track_frames(model, read_frames(capture, stop), **{**SETTINGS, "conf": conf}):
            if writer is None:
                writer = h264_writer(target, frame.shape[1], frame.shape[0], fps)
            if stats["counter"]:
                stats["counter"].update(tracks)
                draw_count(frame, tracks, stats["counter"])
            else:
                draw(frame, tracks)
            writer.stdin.write(frame.tobytes())
            stats["frames"] += 1
            stats["ids"].update(t[4] for t in tracks)
            stats["busy"] += time.perf_counter() - began  # work only, not the caller's waiting
            yield frame, stats
            began = time.perf_counter()
        if writer is None:
            raise VideoError("Stopped before the first frame." if stop.is_set()
                             else "This video has no readable frames.")
        errors = writer.communicate()[1]
        if writer.returncode:
            raise RuntimeError(f"ffmpeg failed: {errors.decode(errors='replace')}")
        finished = True
    finally:
        capture.release()
        if not finished:
            if writer:
                writer.kill()
                writer.wait()
            Path(target).unlink(missing_ok=True)


def play(steps):
    """Pass steps on no faster than the video's own speed, adding whether to show each one.

    A slow PC still processes every frame, but shows only about 15 a second,
    so no time is lost on pictures and none queue up.
    """
    start, shown = None, 0.0
    for frame, stats in steps:
        now = time.perf_counter()
        due = stats["frames"] / stats["fps"]
        if start is None:
            start = now - due
        late = now - start - due
        if late < 0:
            time.sleep(-late)
        elif late > 0.5:
            start += late  # too far behind: carry on from here instead of rushing to catch up
        show = late < 0.1 or now - shown > 0.06
        if show:
            shown = now
        yield frame, stats, show


class LiveView:
    """Holds only the newest picture, so a slow browser skips frames instead of lagging."""

    def __init__(self):
        self.changed = threading.Condition()
        self.jpeg, self.number, self.done = None, 0, False

    def show(self, frame):
        h, w = frame.shape[:2]
        if w > 1280:
            frame = cv2.resize(frame, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self.changed:
            self.jpeg, self.number = jpeg, self.number + 1
            self.changed.notify_all()

    def close(self):
        with self.changed:
            self.done = True
            self.changed.notify_all()

    def stream(self):
        """MJPEG: a never-ending web response in which each JPEG replaces the last."""
        seen = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.done or self.number > seen)
                if self.number == seen:
                    return
                jpeg, seen = self.jpeg, self.number
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


def build_site(model):
    # Imported here, so that other scripts can use this file without the website.
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from track import SETTINGS

    site = FastAPI()
    stop = threading.Event()
    live = LiveView()  # replaced for each run; only one video is processed at a time

    @site.get("/live")
    def live_stream():
        return StreamingResponse(live.stream(), media_type="multipart/x-mixed-replace; boundary=frame")

    def show_line(video, points):
        """The first frame with the points clicked so far, or no picture without a video."""
        frame = first_frame(video) if video else None
        if frame is None:
            return gr.update(value=None, visible=False)
        size = max(1, round(frame.shape[0] / 270))
        for point in points:
            cv2.circle(frame, point, 3 * size, (0, 0, 255), -1)
        if len(points) == 2:
            cv2.line(frame, *points, (0, 0, 255), size)
        return gr.update(value=frame[:, :, ::-1], visible=True)

    def clear_line(video):
        return [], show_line(video, [])

    def click(video, points, event: gr.SelectData):
        point = int(event.index[0]), int(event.index[1])
        if len(points) == 2:
            points = []  # a third click starts a new line
        if point not in points:
            points = points + [point]
        return points, show_line(video, points)

    def run(video, conf, points):
        nonlocal live
        if not video:
            raise gr.Error("Please upload a video first.")
        if len(points) == 1:
            raise gr.Error("The line needs a second point. Click it, or press Clear line.")
        line = (*points[0], *points[1]) if points else None
        out_dir = BASE / "outputs"
        out_dir.mkdir(exist_ok=True)
        target = out_dir / f"{Path(video).stem[:60]}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        stop.clear()
        live = LiveView()
        # The changing address makes the browser open a new stream for each run.
        picture = f'<img src="/live?{time.time_ns()}" style="width:100%;max-height:480px;object-fit:contain">'
        yield gr.update(value=picture, visible=True), gr.update(value=None, visible=False), "Starting..."

        def ms_per_frame():
            return 1000 * stats["busy"] / stats["frames"]

        steps = process_video(model, video, target, conf, stop, line)

        def counts():
            return count_table(stats["counter"]) if stats["counter"] else ""

        told, told_frames = time.perf_counter(), 0
        try:
            for frame, stats, show in play(steps):
                if show:
                    live.show(frame)
                now = time.perf_counter()
                if now - told > 0.5:
                    playing = (stats["frames"] - told_frames) / (now - told)
                    told, told_frames = now, stats["frames"]
                    yield gr.skip(), gr.skip(), (
                        f"Frame {stats['frames']} of about {stats['expected']}. Playing at **{playing:.0f} FPS** "
                        f"(the video is {stats['fps']:.0f}). Work per frame: {ms_per_frame():.0f} ms." + counts())
        except VideoError as e:
            raise gr.Error(str(e))
        finally:
            steps.close()
            live.close()

        if not stop.is_set() and stats["frames"] < 0.95 * stats["expected"]:
            gr.Warning(f"Only {stats['frames']} of about {stats['expected']} frames could be read. "
                       "The file may be damaged.")
        yield gr.update(visible=False), gr.update(value=str(target), visible=True), (
            f"**{'Stopped early' if stop.is_set() else 'Done'}.** {stats['frames']} frames at {stats['fps']:.2f} fps. "
            f"The work took {ms_per_frame():.1f} ms per frame. "
            f"{len(stats['ids'])} track IDs were used; this is not a vehicle count, because one vehicle "
            f"can get a new ID if it is lost and found again.\n\nSaved as `outputs/{target.name}`" + counts())

    with gr.Blocks(title="Vehicle detection", analytics_enabled=False,
                   delete_cache=(3600, 86400)) as page:  # drop day-old uploads
        gr.Markdown("# Vehicle detection and tracking\n"
                    "Upload a traffic video and press the button. To count vehicles, first click two points "
                    "on the first frame to draw a line. Everything runs on this PC.")
        points = gr.State([])
        with gr.Row():
            with gr.Column():
                source = gr.Video(label="Original", sources=["upload"], height=300)
                picker = gr.Image(label="Counting line (optional): click two points", interactive=False,
                                  visible=False, height=400, buttons=[])
                clear_button = gr.Button("Clear line")
            with gr.Column():
                conf = gr.Slider(0.1, 0.9, value=SETTINGS["conf"], step=0.05, label="Confidence",
                                 info="How sure the model must be before it starts following a vehicle. "
                                      "Lower finds more vehicles but makes more mistakes.")
                with gr.Row():
                    start_button = gr.Button("Find vehicles", variant="primary")
                    stop_button = gr.Button("Stop", variant="stop")
                view = gr.HTML(visible=False)
                result = gr.Video(label="Result", interactive=False, height=480, buttons=["download"])
                status = gr.Markdown()
        # A new video needs a new line; so does pressing the button.
        gr.on([source.change, clear_button.click], clear_line, source, [points, picker])
        picker.select(click, [source, points], [points, picker], trigger_mode="multiple")
        start_button.click(run, [source, conf, points], [view, result, status],
                           concurrency_limit=1, show_progress="hidden")
        stop_button.click(stop.set, queue=False)
    return gr.mount_gradio_app(site, page, path="/")


if __name__ == "__main__":
    import uvicorn
    from track import weights_path

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg was not found. Install it with: winget install ffmpeg")
    yolo = YOLO(weights_path())
    yolo.predict(np.zeros((540, 960, 3), np.uint8), imgsz=960, verbose=False)  # slow first call, done now
    print("Open http://127.0.0.1:7860  (Ctrl+C stops the site)", flush=True)
    uvicorn.run(build_site(yolo), host=os.environ.get("APP_HOST", "127.0.0.1"), port=7860, log_level="warning")
