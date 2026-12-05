"""
Fix for the belt domain gap: fine-tune the M1 baseline classifier on belt crops.

    python finetune_belt_classifier.py --data belt_train_standin
    python finetune_belt_classifier.py --data /path/to/sara/belt_train --name belt_classifier_sara

1. Cut every labelled tomato out of belt_train with the same 10 % padding the
   pipeline uses, into a Fresh/Defect folder dataset.
2. Frames are split with the detector's train/val split (runs/<detector>_data),
   so early stopping and the threshold only see belt_train validation frames.
   belt_test is never used.
3. Fine-tune from the M1 baseline weights with the M1 settings (imgsz 224,
   batch 32, 30 epochs, patience 10, seed 42, device mps with CPU fallback).
4. Pick the Defect threshold on the validation crops with the M2 rule
   (highest Defect recall with Fresh recall >= 0.95).

Outputs:
    datasets/<name>_crops/{train,val}/{Fresh,Defect}/*.jpg
    runs/<name>/weights/best.pt
    results/<name>.json      weights, threshold, validation metrics, runtime
The pipeline uses it as classifier "belt_ft".
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import m3_common as M
import pipeline as P
import train_detector as TD

C = M.C
NAMES = {0: "Fresh", 1: "Defect"}


def build_crops(data_dir, split_dir, out):
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for split in ("train", "val"):
        frames = [Path(p) for p in (split_dir / f"{split}.txt").read_text().splitlines() if p.strip()]
        for img_path in frames:
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            lab = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
            for i, b in enumerate(M.read_labels(lab)):
                d = out / split / NAMES[b[0]]
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{img_path.stem}_{i:02d}.jpg"), P.crop(img, M.to_xyxy(b, w, h)))
                counts[(split, b[0])] = counts.get((split, b[0]), 0) + 1
    print("  crops: " + ", ".join(f"{s}/{NAMES[c]} {n}" for (s, c), n in sorted(counts.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="belt_train folder")
    ap.add_argument("--name", default="belt_classifier")
    ap.add_argument("--detector-name", default="detector", help="reuse this detector run's frame split")
    args = ap.parse_args()

    split_dir = M.RUNS_DIR / f"{args.detector_name}_data"
    if not (split_dir / "train.txt").is_file():
        TD.write_split(Path(args.data), args.detector_name, 0.15)
    out = M.M3_DIR / "datasets" / f"{args.name}_crops"
    build_crops(Path(args.data), split_dir, out)

    from ultralytics import YOLO
    run = M.RUNS_DIR / args.name
    secs, device_used = None, None
    for device in (C.pick_device(), "cpu"):
        if run.exists():
            shutil.rmtree(run)
        model = YOLO(str(C.BASELINE_WEIGHTS))   # start from the M1 baseline
        t0 = time.time()
        try:
            model.train(data=str(out), epochs=30, imgsz=224, batch=32, patience=10, seed=M.SEED,
                        deterministic=True, device=device, workers=2, project=str(M.RUNS_DIR),
                        name=args.name, exist_ok=True, verbose=False)
        except Exception as exc:
            if device == "cpu":
                raise
            print(f"[M3] fine-tune on {device} failed ({exc!r}); retrying on CPU")
            continue
        secs, device_used = time.time() - t0, device
        break
    M.log_runtime(f"train_{args.name}", secs, f"device={device_used}")

    # Threshold on the validation crops (belt_train frames only).
    best = run / "weights" / "best.pt"
    clf = P.Classifier("belt_ft", [best], 0.5, C.pick_device())
    paths, y = [], []
    for cls, name in NAMES.items():
        for p in sorted((out / "val" / name).glob("*.jpg")):
            paths.append(p)
            y.append(cls)
    p_val = clf.p_defect([cv2.imread(str(p)) for p in paths])
    y = np.array(y)
    t = C.choose_threshold(y, p_val)
    info = {"weights": str(best), "threshold": t, "data": str(Path(args.data).resolve()),
            "device": device_used, "seconds": secs,
            "val_at_threshold": C.metrics(y, p_val, t), "val_at_0.5": C.metrics(y, p_val, 0.5)}
    (M.RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(info, indent=2, default=float))
    v = info["val_at_threshold"]
    print(f"[M3] {args.name}: {secs / 60:.1f} min on {device_used}; threshold {t:.3f}; "
          f"val Defect R {v['defect_recall']:.3f}, Fresh R {v['fresh_recall']:.3f}")


if __name__ == "__main__":
    main()
