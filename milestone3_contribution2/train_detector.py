"""
Task 2: train a one-class tomato detector (YOLO11n-detect, single_cls=True).

    python train_detector.py --data belt_train_standin
    python train_detector.py --data /path/to/sara/belt_train --name detector_sara

belt_train is split into train / val frames (default 85 / 15 %, seeded), so
early stopping never looks at belt_test. Class labels (0 Fresh, 1 Defect)
are merged into one class "tomato" by single_cls=True; the classifier
decides Fresh/Defect later.

Settings: imgsz 640, 50 epochs, patience 10, seed 42, batch 8, 2 workers, device mps with CPU fallback.

Outputs:
    runs/<name>/weights/best.pt      (default name: detector)
    runs/<name>_data/{train,val}.txt, data.yaml
    results/train_<name>.json, results/runtime_log.csv
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

import m3_common as M


def write_split(data_dir, name, val_frac):
    frames = [img for img, _ in M.frames(data_dir)]
    rng = np.random.default_rng(M.SEED)
    idx = rng.permutation(len(frames))
    n_val = max(1, int(round(val_frac * len(frames))))
    out = M.RUNS_DIR / f"{name}_data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "val.txt").write_text("\n".join(str(frames[i].resolve()) for i in sorted(idx[:n_val])) + "\n")
    (out / "train.txt").write_text("\n".join(str(frames[i].resolve()) for i in sorted(idx[n_val:])) + "\n")
    yaml = out / "data.yaml"
    yaml.write_text(f"train: {out / 'train.txt'}\nval: {out / 'val.txt'}\nnames:\n  0: Fresh\n  1: Defect\n")
    return yaml, len(frames) - n_val, n_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="belt_train folder with images/ and labels/")
    ap.add_argument("--name", default="detector")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--batch", type=int, default=8, help="8 fits an 8 GB Mac; 16 swaps heavily")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    from ultralytics import YOLO
    yaml, n_tr, n_val = write_split(Path(args.data), args.name, args.val_frac)
    run = M.RUNS_DIR / args.name
    for device in (M.C.pick_device(), "cpu"):
        if run.exists():
            shutil.rmtree(run)
        model = YOLO("yolo11n.pt")  # COCO-pretrained detector (downloaded once by Ultralytics)
        t0 = time.time()
        try:
            model.train(data=str(yaml), single_cls=True, imgsz=640, epochs=args.epochs, patience=10,
                        batch=args.batch, workers=args.workers, seed=M.SEED, deterministic=True, device=device,
                        project=str(M.RUNS_DIR), name=args.name, exist_ok=True, verbose=False)
        except Exception as exc:
            if device == "cpu":
                raise
            print(f"[M3] detector training on {device} failed ({exc!r}); retrying on CPU")
            continue
        secs = time.time() - t0
        info = {"data": str(Path(args.data).resolve()), "train_frames": n_tr, "val_frames": n_val,
                "device": device, "seconds": secs, "epochs_run": model.trainer.epoch + 1,
                "best_epoch": getattr(model.trainer.stopper, "best_epoch", -1) + 1,
                "weights": str(run / "weights" / "best.pt")}
        (M.RESULTS_DIR / f"train_{args.name}.json").write_text(json.dumps(info, indent=2))
        M.log_runtime(f"train_{args.name}", secs, f"device={device}")
        print(f"[M3] {args.name}: {secs / 60:.1f} min on {device}, best epoch {info['best_epoch']}")
        return
    raise RuntimeError("detector training failed on every device")


if __name__ == "__main__":
    main()
