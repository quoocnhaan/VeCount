"""Train YOLO26s on the deduplicated UA-DETRAC set (locally, or on Colab/Kaggle).

- Data: reads local data_dedup/data.yaml or data_dedup.zip by default (from prepare.py +
  training/dedup.py). Pass --data PATH for another local file/folder, or --data-repo REPO
  (env DATA_REPO) to pull data_dedup.zip from Hugging Face.
- W&B: logs only if WANDB_API_KEY is set or --wandb is passed; otherwise skipped.
- Checkpoints: saved locally (best.pt, last.pt) and resumed from local last.pt if unfinished.
  Pass --model-repo REPO (env MODEL_REPO) with HF_TOKEN to also upload and resume on a private
  Hugging Face model repo.
- Optional .env next to this script, in the repo root, or under /kaggle/input/**/*.env is loaded
  if present (HF_TOKEN / HUGGINGFACE_KEY, WANDB_API_KEY / WANDB_KEY). Never printed.

Usage:
  python training/train_colab.py [RUN_NAME]
  python training/train_colab.py aug_strong --data path/to/data_dedup.zip
  python training/train_colab.py aug_strong --data-repo USER/DATASET --model-repo USER/MODEL
"""
import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

KAGGLE = Path("/kaggle/working")
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
HERE = KAGGLE if KAGGLE.exists() else SCRIPT_DIR
DEFAULT_RUN = "aug_strong"

# Per-run overrides on top of the base settings below; the run name picks one.
PRESETS = {
    "dedup_musgd_lr002": {},  # the base run
    "aug_strong": {"scale": 0.8, "translate": 0.2, "mixup": 0.1},
}


def load_env():
    """Load optional .env files without overwriting existing environment variables."""
    candidates = [HERE / ".env", REPO_ROOT / ".env", *sorted(Path("/kaggle/input").glob("**/*.env"))]
    seen = set()
    for path in candidates:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.split("#", 1)[0].strip().strip('"').strip("'"))
    # Accept the project's alias names as well as the standard ones.
    for std, alias in (("HF_TOKEN", "HUGGINGFACE_KEY"), ("WANDB_API_KEY", "WANDB_KEY"),
                       ("DATA_REPO", "DATASET_REPO")):
        if not os.environ.get(std) and os.environ.get(alias):
            os.environ[std] = os.environ[alias]


def prepare_yaml(yaml_path):
    """Ensure 'path: .' in data.yaml resolves relative to the yaml file, not cwd."""
    text = yaml_path.read_text()
    lines = text.splitlines()
    if any(line.strip() == "path: ." for line in lines):
        lines = [f"path: {yaml_path.parent.resolve()}" if line.strip() == "path: ." else line for line in lines]
        yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def extract_zip(zpath):
    extract_root = KAGGLE if KAGGLE.exists() else REPO_ROOT / "outputs"
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(extract_root)
    candidate = extract_root / "data_dedup" / "data.yaml"
    if candidate.is_file():
        return prepare_yaml(candidate)
    yamls = sorted(extract_root.rglob("data.yaml"))
    if yamls:
        return prepare_yaml(yamls[0])
    raise SystemExit(f"No data.yaml found inside {zpath}")


def resolve_data(data_arg, data_repo, token):
    if data_arg:
        p = Path(data_arg)
        if p.is_file() and p.suffix.lower() == ".zip":
            return extract_zip(p)
        if p.is_file():
            return prepare_yaml(p)
        if p.is_dir() and (p / "data.yaml").is_file():
            return prepare_yaml(p / "data.yaml")
        raise SystemExit(f"Dataset not found at {p} (expected a data.yaml, folder with data.yaml, or .zip)")

    for candidate in (
        Path.cwd() / "data_dedup" / "data.yaml",
        REPO_ROOT / "data_dedup" / "data.yaml",
        HERE / "data_dedup" / "data.yaml",
        REPO_ROOT / "outputs" / "data_dedup" / "data.yaml",
    ):
        if candidate.is_file():
            return prepare_yaml(candidate)

    for candidate in (
        Path.cwd() / "data_dedup.zip",
        REPO_ROOT / "data_dedup.zip",
        HERE / "data_dedup.zip",
    ):
        if candidate.is_file():
            return extract_zip(candidate)

    if data_repo:
        from huggingface_hub import hf_hub_download
        zpath = hf_hub_download(data_repo, "data_dedup.zip", repo_type="dataset", token=token or False)
        return extract_zip(zpath)

    raise SystemExit(
        "Dataset not found locally (expected data_dedup/data.yaml or data_dedup.zip). "
        "Run prepare.py and training/dedup.py first, or pass --data PATH / --data-repo REPO."
    )


def is_resumable(pt_path):
    """True if an Ultralytics checkpoint was saved mid-training (epoch >= 0)."""
    import torch
    try:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(ckpt, dict) and ckpt.get("epoch", -1) >= 0


def parse_args():
    # Kaggle may run scripts through ipykernel, whose argv starts with "-f"; ignore that.
    argv = [] if sys.argv[1:2] == ["-f"] else sys.argv[1:]
    p = argparse.ArgumentParser(description="Fine-tune YOLO26s on the deduplicated UA-DETRAC dataset.")
    p.add_argument("run", nargs="?", default=os.environ.get("RUN_NAME", DEFAULT_RUN), choices=list(PRESETS),
                   help=f"training preset (default: {DEFAULT_RUN})")
    p.add_argument("--data", default=os.environ.get("DATA_PATH"),
                   help="local data_dedup.zip, data_dedup/ directory, or data.yaml")
    p.add_argument("--data-repo", default=os.environ.get("DATA_REPO"),
                   help="optional Hugging Face dataset repo containing data_dedup.zip (env: DATA_REPO)")
    p.add_argument("--model-repo", default=os.environ.get("MODEL_REPO"),
                   help="optional private Hugging Face model repo for checkpoint upload/resume (env: MODEL_REPO)")
    p.add_argument("--project", default=None,
                   help="output directory for runs/checkpoints (default: outputs/vehicle-counter)")
    p.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    p.add_argument("--batch", type=int, default=None, help="override batch size")
    p.add_argument("--imgsz", type=int, default=None, help="override image size")
    p.add_argument("--workers", type=int, default=None, help="override dataloader workers")
    p.add_argument("--device", default=None, help="override device (e.g. cpu, 0)")
    p.add_argument("--wandb", action="store_true", help="enable Weights & Biases logging")
    return p.parse_args(argv)


def main():
    load_env()
    opts = parse_args()
    run_name = opts.run
    token = os.environ.get("HF_TOKEN")
    wandb_key = os.environ.get("WANDB_API_KEY")
    use_wandb = (bool(wandb_key) or opts.wandb) and os.environ.get("WANDB_MODE") != "disabled"
    use_hf_upload = bool(opts.model_repo and token)

    if KAGGLE.exists() or Path("/content").exists():
        pkgs = ["ultralytics==8.4.250"]
        if opts.data_repo or use_hf_upload:
            pkgs.append("huggingface_hub")
        if use_wandb:
            pkgs.append("wandb")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

    from ultralytics import YOLO, settings

    data = resolve_data(opts.data, opts.data_repo, token)
    project_dir = Path(opts.project).resolve() if opts.project else (
        KAGGLE / "vehicle-counter" if KAGGLE.exists() else REPO_ROOT / "outputs" / "vehicle-counter"
    )
    save_dir = project_dir / run_name
    local_last = save_dir / "weights" / "last.pt"

    if use_wandb:
        import wandb
        if wandb_key:
            wandb.login(key=wandb_key)
        settings.update({"wandb": True})
    else:
        os.environ["WANDB_MODE"] = "disabled"
        settings.update({"wandb": False})
        print("W&B disabled (no WANDB_API_KEY set)", flush=True)

    api = None
    resume_pt = None
    if use_hf_upload:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=token)
        api.create_repo(opts.model_repo, private=True, exist_ok=True)
        assert api.model_info(opts.model_repo).private, "model repo must be private"
        if f"{run_name}/last.pt" in set(api.list_repo_files(opts.model_repo)):
            dl = Path(hf_hub_download(opts.model_repo, f"{run_name}/last.pt", token=token,
                                      local_dir=save_dir / "resume"))
            if is_resumable(dl):
                resume_pt = dl
                print(f"Resuming from uploaded {opts.model_repo}/{run_name}/last.pt", flush=True)
    else:
        if opts.model_repo and not token:
            print(f"HF upload disabled (HF_TOKEN not set for {opts.model_repo}); saving locally to {save_dir}",
                  flush=True)
        else:
            print(f"HF upload disabled (no --model-repo / MODEL_REPO set); saving locally to {save_dir}", flush=True)

    if resume_pt is None and local_last.exists() and is_resumable(local_last):
        resume_pt = local_last
        print(f"Resuming from local {local_last}", flush=True)

    def push(trainer):
        for name in ("last.pt", "best.pt"):
            f = Path(trainer.wdir) / name
            if f.exists():
                api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{run_name}/{name}",
                                repo_id=opts.model_repo,
                                commit_message=f"{run_name} epoch {trainer.epoch + 1}: {name}")
        csv_path = Path(trainer.save_dir) / "results.csv"
        if csv_path.exists():
            api.upload_file(path_or_fileobj=str(csv_path), path_in_repo=f"{run_name}/results.csv",
                            repo_id=opts.model_repo)

    model = YOLO(str(resume_pt) if resume_pt else "yolo26s.pt")
    if use_hf_upload:
        model.add_callback("on_fit_epoch_end", push)

    if resume_pt:
        print("resuming from:", resume_pt, flush=True)
        model.train(resume=True)
        return

    # One combined run: deduplicated data + smaller LR + cosine decay + mosaic closed for the
    # last 8 epochs. patience equals epochs on purpose: early stopping must not end the run
    # before the close_mosaic phase (it starts at epoch epochs - close_mosaic = 22).
    # best.pt is still the epoch with the best val fitness.
    args = dict(
        data=str(data), imgsz=960, epochs=30, batch=16, workers=0 if os.name == "nt" else 2, seed=0,
        optimizer="MuSGD", lr0=0.002, lrf=0.1, cos_lr=True, momentum=0.937,
        weight_decay=0.0005, warmup_epochs=3,
        freeze=10, patience=30,
        mosaic=1.0, close_mosaic=8,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.5, scale=0.5, translate=0.1, fliplr=0.5,
        project=str(project_dir), name=run_name, exist_ok=True,
    )
    args.update(PRESETS[run_name])
    for key in ("epochs", "batch", "imgsz", "workers", "device"):
        val = getattr(opts, key)
        if val is not None:
            args[key] = val
    print("train args:", args, flush=True)
    model.train(**args)


if __name__ == "__main__":
    main()
