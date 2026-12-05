"""
14_scaling_study.py   (SARA - task 3)

Trains YOLO11n-cls with 0 / 100 / 500 / 1000 synthetic scenes x 3 seeds = 12 runs.
Needs: 13_export_synthetic_train_scenes.py already run (it makes the 1000-scene pool).

Scene label rule (used to put a scene into the Fresh or Defect folder):
    Defect if ANY tomato in the scene is Defect, else Fresh.
    -> If your old 06_prepare_experiment_data.py used a different rule, change scene_class().

Val folder = original val images only (used for early stopping only).
Re-running skips runs that already have weights, so you can stop and resume.

Run:  python 14_scaling_study.py
"""
import csv
import argparse
import os
import random
import shutil
from pathlib import Path

from tomato_scene_lib import DATASETS, PROJECT, TOMATO, CLASS_NAMES, get_device, list_images

SEEDS = [0, 1, 2]
SIZES = [0, 100, 500, 1000]
EPOCHS = 30          # lower (e.g. 15) if it is too slow on the Mac
PATIENCE = 10
IMGSZ = 224
BATCH = 32

POOL = DATASETS / "synthetic_train_scenes"
WORK = DATASETS / "scaling"
RUNS = PROJECT / "runs" / "scaling"


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def scene_class(row):
    return row["scene_label"]          # "Defect" if any tomato Defect, else "Fresh"


def build_dataset(n, seed):
    out = WORK / f"n{n}_seed{seed}"
    if out.exists():
        shutil.rmtree(out)
    if n > 0:
        if not (POOL / "scenes.csv").exists():
            raise FileNotFoundError(
                f"Missing {POOL / 'scenes.csv'}; run 13_export_synthetic_train_scenes.py first"
            )
        with open(POOL / "scenes.csv") as f:
            pool_rows = list(csv.DictReader(f))
        if n > len(pool_rows):
            raise ValueError(
                f"Requested {n} synthetic scenes, but the pool has only {len(pool_rows)}"
            )
    for split in ("train", "val"):
        for cls in CLASS_NAMES:
            for p in list_images(TOMATO / split / cls):
                link(p, out / split / cls / p.name)
    if n > 0:
        chosen = random.Random(seed).sample(pool_rows, n)       # different subset per seed
        for r in chosen:
            link(POOL / "images" / f"{r['scene']}.jpg", out / "train" / scene_class(r) / f"{r['scene']}.jpg")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    args = ap.parse_args()
    if any(seed < 0 for seed in args.seeds):
        ap.error("--seeds must contain non-negative integers")
    if any(n < 0 for n in args.sizes):
        ap.error("--sizes must contain non-negative integers")

    from ultralytics import YOLO
    device = get_device()
    print("device:", device)
    for seed in args.seeds:
        for n in args.sizes:
            name = f"n{n}_seed{seed}"
            best = RUNS / name / "weights" / "best.pt"
            if best.exists():
                print(f"[skip] {name} already trained")
                continue
            print(f"\n===== training {name} =====")
            ds = build_dataset(n, seed)
            last = RUNS / name / "weights" / "last.pt"
            if last.exists():
                print(f"[resume] {name} from {last}")
                model = YOLO(str(last))
                model.train(resume=True)
            else:
                model = YOLO("yolo11n-cls.pt")
                model.train(data=str(ds), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH,
                            seed=seed, device=device, project=str(RUNS), name=name, exist_ok=True,
                            workers=2, verbose=False)
            print("saved:", best)


if __name__ == "__main__":
    main()
