"""Train YOLO26s on the deduplicated UA-DETRAC set, on a Colab or Kaggle GPU.

- Reads WANDB_API_KEY and HF_TOKEN from a .env file: next to this script on Colab (uploaded
  with `colab upload`), or in an attached private dataset under /kaggle/input on Kaggle.
  The keys never appear in executed code or logs.
- Downloads data_dedup.zip from a private Hugging Face dataset repo.
- Logs losses and metrics to Weights & Biases (Ultralytics' built-in integration).
- After every epoch, pushes last.pt and best.pt to a private Hugging Face model repo.

Usage: python train_colab.py [DATASET_REPO MODEL_REPO [RUN_NAME]]
(Kaggle script kernels take no arguments, so the defaults below are used there.)
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

KAGGLE = Path("/kaggle/working")
HERE = KAGGLE if KAGGLE.exists() else Path(__file__).resolve().parent
DEFAULTS = ["quoocnhaan/ua-detrac-dedup", "quoocnhaan/vehicle-counter-yolo26s", "aug_strong"]


def find_env():
    # Kaggle's uploader skips dotfiles, so the attached dataset holds the keys as vc.env.
    candidates = [HERE / ".env", *sorted(Path("/kaggle/input").glob("**/*.env"))]
    return next(p for p in candidates if p.exists())


def load_env(path):
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.split("#", 1)[0].strip().strip('"').strip("'")
    # Accept the names used in this project's .env as well as the standard ones.
    for std, alias in (("HF_TOKEN", "HUGGINGFACE_KEY"), ("WANDB_API_KEY", "WANDB_KEY")):
        if not os.environ.get(std) and os.environ.get(alias):
            os.environ[std] = os.environ[alias]


def main():
    # Kaggle may run scripts through ipykernel, whose argv starts with "-f"; ignore that.
    argv = sys.argv[1:] if len(sys.argv) > 2 and not sys.argv[1].startswith("-") else DEFAULTS
    dataset_repo, model_repo = argv[0], argv[1]
    run_name = argv[2] if len(argv) > 2 else DEFAULTS[2]
    load_env(find_env())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.250", "wandb",
                    "huggingface_hub"], check=True)

    import wandb
    from huggingface_hub import HfApi, hf_hub_download
    from ultralytics import YOLO, settings

    token = os.environ["HF_TOKEN"]
    zpath = hf_hub_download(dataset_repo, "data_dedup.zip", repo_type="dataset", token=token)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(HERE)
    data = HERE / "data_dedup" / "data.yaml"
    # "path: ." would be read relative to the working directory, not the yaml file.
    data.write_text(data.read_text().replace("path: .", f"path: {data.parent}", 1))

    wandb.login(key=os.environ["WANDB_API_KEY"])
    settings.update({"wandb": True})
    api = HfApi(token=token)
    api.create_repo(model_repo, private=True, exist_ok=True)

    def push(trainer):
        for name in ("last.pt", "best.pt"):
            f = Path(trainer.wdir) / name
            if f.exists():
                api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{run_name}/{name}",
                                repo_id=model_repo,
                                commit_message=f"{run_name} epoch {trainer.epoch + 1}: {name}")
        csv = Path(trainer.save_dir) / "results.csv"
        if csv.exists():
            api.upload_file(path_or_fileobj=str(csv), path_in_repo=f"{run_name}/results.csv",
                            repo_id=model_repo)

    model = YOLO("yolo26s.pt")
    model.add_callback("on_fit_epoch_end", push)
    # One combined run: deduplicated data + smaller LR + cosine decay + mosaic closed for the
    # last 8 epochs. patience equals epochs on purpose: early stopping must not end the run
    # before the close_mosaic phase (it starts at epoch epochs - close_mosaic = 22).
    # best.pt is still the epoch with the best val fitness.
    args = dict(
        data=str(data), imgsz=960, epochs=30, batch=16, workers=2, seed=0,  # sized for a Colab T4
        optimizer="MuSGD", lr0=0.002, lrf=0.1, cos_lr=True, momentum=0.937,
        weight_decay=0.0005, warmup_epochs=3,
        freeze=10, patience=30,
        mosaic=1.0, close_mosaic=8,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.5, scale=0.5, translate=0.1, fliplr=0.5,
        project="vehicle-counter", name=run_name, exist_ok=True,
    )
    args.update(PRESETS[run_name])  # unknown run names fail here, before any GPU time is spent
    print("train args:", args, flush=True)
    model.train(**args)


# Per-run overrides on top of the base settings above; the run name picks one.
PRESETS = {
    "dedup_musgd_lr002": {},  # the base run
    "aug_strong": {"scale": 0.8, "translate": 0.2, "mixup": 0.1},
}


if __name__ == "__main__":
    main()
