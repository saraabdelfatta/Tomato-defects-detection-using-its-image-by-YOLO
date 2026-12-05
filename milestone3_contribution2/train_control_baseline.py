"""
Control: retrain the plain M1 baseline on this Mac (no synthetic scenes, no loss change).

    python train_control_baseline.py

Why: the M1 baseline was trained on Windows and stopped at epoch 18 (best epoch 8),
while every Milestone 2 run was trained on this Mac. This run uses the exact M1
settings (yolo11n-cls, imgsz 224, batch 32, 30 epochs, patience 10, seed 42,
plain cross-entropy) on the same M1 split, so comparing it with the C1 model
separates the effect of the synthetic scenes from the effect of retraining.

Outputs: runs/control_baseline_mac/weights/best.pt, results/preds_control_baseline_mac.csv
"""

import csv
import shutil
import time

import m3_common as M

C = M.C
NAME = "control_baseline_mac"


def main():
    from ultralytics import YOLO
    run = M.RUNS_DIR / NAME
    best = run / "weights" / "best.pt"
    if not best.is_file():
        for device in (C.pick_device(), "cpu"):
            if run.exists():
                shutil.rmtree(run)
            model = YOLO(str(C.PRETRAINED))
            t0 = time.time()
            try:
                model.train(data=str(C.DATASET_DIR), epochs=30, imgsz=224, batch=32, patience=10,
                            seed=M.SEED, deterministic=True, device=device,
                            project=str(M.RUNS_DIR), name=NAME, exist_ok=True, verbose=False)
            except Exception as exc:
                if device == "cpu":
                    raise
                print(f"[M3] control on {device} failed ({exc!r}); retrying on CPU")
                continue
            M.log_runtime(f"train_{NAME}", time.time() - t0, f"device={device}")
            break
    with (M.RESULTS_DIR / f"preds_{NAME}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "image", "label_defect", "logit_margin", "p_defect"])
        for split in ("val", "test"):
            paths, y = C.list_split(split)
            for p, t, m in zip(paths, y, C.logit_margins(best, paths)):
                w.writerow([split, p.name, int(t), f"{m:.6f}", f"{C.sigmoid(m):.8f}"])
    print(f"[M3] {NAME}: predictions cached")


if __name__ == "__main__":
    main()
