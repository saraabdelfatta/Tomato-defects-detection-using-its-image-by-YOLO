"""
Step 2: scaling study. Train yolo11n-cls on real train + N v2 scenes.

    python step2_train_scaling.py              # N = 100, 250, 500, 1000 (4 runs)
    python step2_train_scaling.py --n 250      # one run

N = 0 is the M1 baseline (reused, not retrained). Scenes are added half
Fresh, half Defect, as nested subsets (the 100-scene set is inside the
250-scene set, and so on). Validation and test are the untouched real
splits. Settings match M1 (02_train_baseline.py): plain cross-entropy,
imgsz 224, batch 32, 30 epochs, patience 10, seed 42, deterministic,
device mps with CPU fallback. A run whose best.pt exists is not retrained.

Outputs:
    datasets/mixes/n<N>/{train,val,test}     symlinks only
    runs/scenes_<N>/weights/best.pt, results.csv
    results/preds_scenes_<N>.csv             val/test Defect probabilities
    results/train_scenes_<N>.json, results/runtime_log.csv
"""

import argparse
import json
import os
import shutil
import time

import c1_common as K

EPOCHS, IMGSZ, BATCH, PATIENCE = 30, 224, 32, 10


def build_mix(n):
    mix = K.MIXES / f"n{n}"
    if (mix / "complete.txt").is_file():
        return mix
    if mix.exists():
        shutil.rmtree(mix)
    for cls in ("Fresh", "Defect"):
        out = mix / "train" / cls
        out.mkdir(parents=True)
        for p in sorted((K.DATASET_DIR / "train" / cls).iterdir()):
            if p.suffix.lower() in K.C.IMAGE_EXTENSIONS:
                os.symlink(p, out / p.name)
        for i in range(n // 2):
            p = K.SCENES / cls / f"v2_{cls}_{i:04d}.jpg"
            if not p.is_file():
                raise FileNotFoundError(f"{p} missing; run step1_scenes_v2.py first")
            os.symlink(p, out / p.name)
    for split in ("val", "test"):
        os.symlink(K.DATASET_DIR / split, mix / split, target_is_directory=True)
    (mix / "complete.txt").write_text("ok\n")
    return mix


def train(n):
    from ultralytics import YOLO
    name = f"scenes_{n}"
    run = K.RUNS_DIR / name
    best = run / "weights" / "best.pt"
    if best.is_file():
        print(f"[C1] {best} exists, not retraining.")
    else:
        mix = build_mix(n)
        for device in (K.C.pick_device(), "cpu"):
            if run.exists():
                shutil.rmtree(run)
            model = YOLO(str(K.C.PRETRAINED))
            t0 = time.time()
            try:
                model.train(data=str(mix), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=PATIENCE,
                            seed=K.SEED, deterministic=True, device=device, project=str(K.RUNS_DIR),
                            name=name, exist_ok=True, verbose=False)
            except Exception as exc:
                if device == "cpu":
                    raise
                print(f"[C1] {device} failed ({exc!r}); retrying on CPU")
                continue
            secs = time.time() - t0
            info = {"scenes_added": n, "device": device, "seconds": secs,
                    "epochs_run": model.trainer.epoch + 1,
                    "best_epoch": getattr(model.trainer.stopper, "best_epoch", -1) + 1,
                    "best_val_top1": float(model.trainer.best_fitness or 0)}
            (K.RESULTS_DIR / f"train_{name}.json").write_text(json.dumps(info, indent=2))
            K.log_runtime(f"train_{name}", secs, f"device={device}")
            print(f"[C1] {name}: {secs / 60:.1f} min on {device}")
            break
    t0 = time.time()
    K.cache_predictions(name, best, force=True)
    K.log_runtime(f"predict_{name}", time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=K.SCALES)
    for n in ap.parse_args().n:
        train(n)


if __name__ == "__main__":
    main()
