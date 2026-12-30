<div align="center">

# VeCount

**Real-time vehicle detection, tracking and line counting for traffic video**

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg)
![Detector](https://img.shields.io/badge/detector-YOLO26s-00A3E0.svg)
![Tracker](https://img.shields.io/badge/tracker-ByteTrack-6f42c1.svg)
![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)

**96.5% counting accuracy** on 20 held-out UA-DETRAC videos · **~10.5 ms / frame** on an RTX 4060 Ti

<img src="assets/demo.gif" width="720" alt="VeCount tracking and counting vehicles as they cross the line">

<sub>Each vehicle keeps its track ID; the line turns red when one crosses it, and the live count is at the top left.
Video: UA-DETRAC <code>MVI_39401</code>.</sub>

</div>

VeCount counts the vehicles that cross a line you draw on a traffic video. A fine-tuned **YOLO26s** finds every
car and bus in each frame, **ByteTrack** follows each one across frames, and a line counter counts each track
once, with its class and direction. It comes as a local web app (Gradio), a command-line tool and a Docker image,
and it runs offline once the model weights have been downloaded.

## Highlights

- **Accurate:** 957 counted against 961 true crossings on the held-out test videos (96.5% counting accuracy).
- **Fast:** detection + tracking in about 10.5 ms per frame on a consumer GPU.
- **Counts by class and direction:** `car`, `bus`, `others`; `up` / `down` or `left` / `right` of the line.
- **Draw the line yourself:** two clicks on the first frame, then watch the live view and the count table.
- **Private by design:** videos never leave your PC and telemetry is off (`YOLO_OFFLINE=true`, Gradio analytics
  off). The only download is the weights, once: at first run, or at build time with Docker. Then they are cached.

## Results

UA-DETRAC's 40 official test sequences were split into 20 `dev` videos (used to choose the checkpoint and the
tracker settings) and 20 `final` videos, scored once with the released `best.pt`
(called `freeze_10.pt` in the result files).

| Class | True | Counted | Error | Sum of \|error\| per video | Counting accuracy |
|---|---:|---:|---:|---:|---:|
| car | 863 | 862 | -1 | 33 | 96.2% |
| bus | 85 | 86 | +1 | 5 | 94.1% |
| others | 13 | 9 | -4 | 6 | 53.8% |
| **all** | **961** | **957** | **-4** | **34** | **96.5%** |

```text
counting accuracy = 1 - (sum over videos of |counted - true|) / (total true crossings) = 1 - 34 / 961
```

Errors are summed per video, so an under-count in one video cannot cancel an over-count in another.
Matched one by one (same direction, within 25 frames and 50 pixels): **935** crossings correct (8 of them with the
wrong class), **26** missed, **22** extra. `others` has only 13 vehicles in the test videos, too few to judge.

Per-video tables and a comparison with an earlier checkpoint: [`results/`](results/compare_models.md).

<p align="center">
  <img src="assets/result.jpg" width="720" alt="Final frame of MVI_39401: 78 vehicles counted, 72 cars and 6 buses">
  <br>
  <sub>The last frame of <code>MVI_39401</code> (55 s): 78 vehicles counted going down, 72 cars and 6 buses.
  Made with <code>python track.py MVI_39401.mp4 --line 0,425,960,430 --save out.mp4</code>.</sub>
</p>

## Installation

VeCount needs an NVIDIA GPU with CUDA 12.6 for the pinned PyTorch wheels (a CPU option is below, not
benchmarked). It was developed on Windows with an RTX 4060 Ti 16 GB, and in Docker on `python:3.13.1-slim-bookworm`.

### Docker (recommended)

Needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
git clone https://github.com/quoocnhaan/VeCount.git
cd VeCount
docker compose up --build
```

Open http://127.0.0.1:7860. Annotated videos are saved to `./outputs`.

No NVIDIA GPU? Add the CPU override, which drops the GPU reservation (slower):

```bash
docker compose -f compose.yaml -f compose.cpu.yaml up --build
```

### Python

Needs Python 3.13 and `ffmpeg` on your `PATH` (Windows: `winget install ffmpeg`).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Linux/macOS: .venv/bin/pip
.venv/Scripts/python app.py
```

## Download the weights

The model (`best.pt`, about 20 MB) is on Hugging Face:
[quoocnhaan/VeCount](https://huggingface.co/quoocnhaan/VeCount). You do not need to fetch it yourself: `app.py` and
`track.py` download it at first run and Docker does so at build time. After that it is read from the local cache
without using the network. To download it ahead of time, or to use it in your own code:

```bash
hf download quoocnhaan/VeCount best.pt
```

The weights are for non-commercial use only (see [License](#license)).

## Usage

### Web app

1. Upload a traffic video in the **Original** box; its first frame appears below.
2. Click two points on the frame to draw the red counting line. A third click starts a new line; **Clear line**
   removes it. Without a line, VeCount still detects and tracks.
3. Set **Confidence** if needed (default `0.45`) and press **Find vehicles**.
4. Watch the live view and the count table. When it finishes, download the annotated H.264 MP4 or open it in
   `outputs/`.

### Command line

```bash
python track.py path/to/video.mp4 --line 0,400,1280,400 --save outputs/count.mp4
```

`--line x1,y1,x2,y2` is the counting line in pixels; without it, a horizontal line is drawn 60% of the way down.
`--save` is optional and needs `ffmpeg`.

### Tests

```bash
pip install pytest
python -m pytest        # 10 tests, no GPU, dataset or internet needed
```

## How it works

```text
video frame ──> YOLO26s detector ──> ByteTrack tracker ──> LineCounter ──> counts + annotated video
                (car / bus / others)  (one ID per vehicle)   (crossings by class and direction)
```

1. **Detection:** YOLO26s fine-tuned on UA-DETRAC at `imgsz=960`, with the first 10 layers frozen
   (`best.pt`). Three classes: `car` (with `van` merged in), `bus`, `others`. Class-agnostic NMS at IoU 0.7
   removes the odd duplicate or double-classed box.
2. **Tracking:** Ultralytics `BYTETracker` starts tracks at confidence 0.45, keeps existing tracks down to 0.10,
   holds lost tracks for 60 frames and matches at 0.8.
3. **Counting:** `LineCounter` notes when each track's box centre first crosses the line segment, counts each ID
   once, records the direction and gives the track the class it was seen as most often.
4. **Web app:** Gradio on FastAPI streams live MJPEG frames at `/live` while `ffmpeg` (`libx264`, `yuv420p`,
   `+faststart`) writes a browser-playable H.264 video.

## Reproducing the model

The dataset is not included. Get [UA-DETRAC](https://www.albany.edu/cnse/research/computer-vision-machine-learning-lab)
into `archive/`, then:

| Step | Script | What it does |
|---|---|---|
| 1 | `prepare.py` | Converts UA-DETRAC XML and images to YOLO format in `data/` |
| 2 | `training/dedup.py` | Builds a smaller train set (`data_dedup.zip`): drops near-duplicate frames, caps frames per sequence |
| 3 | `training/train_colab.py` | Fine-tunes YOLO26s on local `data_dedup.zip` (no keys needed; checkpoints go to `outputs/vehicle-counter/`) |
| 4 | `evaluate.py` | Runs the `tune`, `dev` and `final` line-count benchmarks |

```bash
python training/train_colab.py
```

Optional flags: `--data PATH` for another local dataset, `--data-repo` / `--model-repo` (with `HF_TOKEN`) for Hugging Face sync, and `--wandb` (or `WANDB_API_KEY`) for W&B logging.

## Project structure

```text
VeCount/
├── app.py               Gradio + FastAPI web app
├── track.py             LineCounter, model settings and download, command-line runner
├── prepare.py           UA-DETRAC -> YOLO format
├── evaluate.py          line-count benchmarks
├── training/            dedup.py, train_colab.py
├── tests/               LineCounter and weights download unit tests
├── results/             dev / final tables, model comparison
├── assets/              README pictures
├── docs/                study notes (Vietnamese): RT-DETR, YOLOv10/YOLO26, UCMCTrack, TrackEval; tuning a detector
├── Dockerfile, compose.yaml, compose.cpu.yaml
└── requirements.txt     pinned packages (PyTorch for CUDA 12.6)
```

## Limitations

- **Three classes only:** no motorbikes, bicycles or pedestrians (UA-DETRAC's merged vehicle classes).
- **One dataset:** trained and tested only on UA-DETRAC (fixed, elevated cameras in Beijing and Tianjin,
  960x540, 25 fps). Other angles, lighting or countries may do worse.
- **Dense traffic:** heavy occlusion causes most misses, e.g. `MVI_40903` (57 of 66 counted).
- **One user at a time:** the web app handles one video at a time on port 7860.

## Citation

If VeCount helps your work, please cite the dataset it was trained on:

```bibtex
@article{wen2020detrac,
  title   = {{UA-DETRAC}: A New Benchmark and Protocol for Multi-Object Detection and Tracking},
  author  = {Wen, Longyin and Du, Dawei and Cai, Zhaowei and Lei, Zhen and Chang, Ming-Ching and
             Qi, Honggang and Lim, Jongwoo and Yang, Ming-Hsuan and Lyu, Siwei},
  journal = {Computer Vision and Image Understanding},
  year    = {2020}
}
```

## Acknowledgements

[Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26 and ByteTrack), [ByteTrack](https://github.com/ifzhang/ByteTrack),
PyTorch, OpenCV, Gradio, FastAPI and FFmpeg.

## License

VeCount is released under the [GNU AGPL-3.0](LICENSE), because it builds on Ultralytics (AGPL-3.0).

The weights in `best.pt` were trained on UA-DETRAC, which its authors released for academic use under
CC BY-NC-SA 3.0 (non-commercial, attribution, share-alike). Check those terms before any commercial use.
