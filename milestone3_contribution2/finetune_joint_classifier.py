"""
One classifier for both domains: fine-tune the M1 baseline on belt crops AND original photos.

    python finetune_joint_classifier.py --data belt_train_standin
    python finetune_joint_classifier.py --data /path/to/sara/belt_train --detector-name detector_sara

Training set:  belt_train crops (detector's train frames) + original TRAINING split images.
Validation:    belt_train crops (detector's val frames)   + original VALIDATION split images.
               Used for early stopping and for the threshold. Neither test set is touched.
Settings:      start from the M1 baseline weights; M1 settings (imgsz 224, batch 32, 30 epochs,
               patience 10, seed 42), device mps with CPU fallback.
Threshold:     M2 rule on the combined validation set (highest Defect recall with Fresh
               recall >= 0.95).

Original images are symlinked, belt crops are cut with the pipeline's 10 % padding.

Outputs:
    datasets/joint_crops/{train,val}/{Fresh,Defect}/
    runs/joint_classifier/weights/best.pt
    results/joint_classifier.json   weights, threshold, validation metrics (combined and per domain), runtime
The pipeline uses it as classifier "joint".
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import finetune_belt_classifier as FB
import m3_common as M
import pipeline as P
import train_detector as TD

C = M.C
NAME = "joint_classifier"


def build_dataset(belt_data, split_dir):
    out = M.M3_DIR / "datasets" / "joint_crops"
    FB.build_crops(belt_data, split_dir, out)  # belt crops into out/{train,val}/{Fresh,Defect}
    n = {}
    for split in ("train", "val"):
        for cls in ("Fresh", "Defect"):
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for p in sorted((C.DATASET_DIR / split / cls).iterdir()):
                if p.suffix.lower() in C.IMAGE_EXTENSIONS:
                    os.symlink(p, d / p.name)
            n[(split, cls)] = len(list(d.iterdir()))
    print("  joint dataset: " + ", ".join(f"{s}/{c} {k}" for (s, c), k in sorted(n.items())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="belt_train folder")
    ap.add_argument("--detector-name", default="detector", help="reuse this detector run's frame split")
    args = ap.parse_args()

    split_dir = M.RUNS_DIR / f"{args.detector_name}_data"
    if not (split_dir / "train.txt").is_file():
        TD.write_split(Path(args.data), args.detector_name, 0.15)
    data = build_dataset(Path(args.data), split_dir)

    from ultralytics import YOLO
    run = M.RUNS_DIR / NAME
    secs, device_used = None, None
    for device in (C.pick_device(), "cpu"):
        if run.exists():
            shutil.rmtree(run)
        model = YOLO(str(C.BASELINE_WEIGHTS))
        t0 = time.time()
        try:
            model.train(data=str(data), epochs=30, imgsz=224, batch=32, patience=10, seed=M.SEED,
                        deterministic=True, device=device, workers=2, project=str(M.RUNS_DIR),
                        name=NAME, exist_ok=True, verbose=False)
        except Exception as exc:
            if device == "cpu":
                raise
            print(f"[M3] joint fine-tune on {device} failed ({exc!r}); retrying on CPU")
            continue
        secs, device_used = time.time() - t0, device
        break
    M.log_runtime(f"train_{NAME}", secs, f"device={device_used}")

    # Threshold on the combined validation set; also report each domain separately.
    best = run / "weights" / "best.pt"
    clf = P.Classifier("joint", [best], 0.5, C.pick_device())
    paths, y, dom = [], [], []
    for label, cls in ((0, "Fresh"), (1, "Defect")):
        for p in sorted((data / "val" / cls).iterdir()):
            paths.append(p)
            y.append(label)
            dom.append("original" if p.is_symlink() else "belt")
    p_val = np.concatenate([clf.p_defect([cv2.imread(str(q)) for q in paths[i:i + 64]])
                            for i in range(0, len(paths), 64)])
    y, dom = np.array(y), np.array(dom)
    t = C.choose_threshold(y, p_val)
    info = {"weights": str(best), "threshold": t, "device": device_used, "seconds": secs,
            "belt_data": str(Path(args.data).resolve()),
            "val_combined": C.metrics(y, p_val, t),
            "val_belt": C.metrics(y[dom == "belt"], p_val[dom == "belt"], t),
            "val_original": C.metrics(y[dom == "original"], p_val[dom == "original"], t)}
    (M.RESULTS_DIR / f"{NAME}.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"[M3] {NAME}: {secs / 60:.1f} min on {device_used}; threshold {t:.3f}; "
          f"val Defect R belt {info['val_belt']['defect_recall']:.3f}, "
          f"original {info['val_original']['defect_recall']:.3f}")


if __name__ == "__main__":
    main()
