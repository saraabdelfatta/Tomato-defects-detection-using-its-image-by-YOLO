"""
Task 3: detect -> crop -> classify, with plug-in classifiers.

    python pipeline.py --data belt_test_standin
    python pipeline.py --data /path/to/sara/belt_test --detector runs/detector_sara/weights/best.pt
    python pipeline.py --data belt_test_standin --mode gt        # classify ground-truth boxes instead

For every frame: the detector finds tomatoes (one class), each box is cropped
with 10 % padding, and every classifier labels each crop Fresh or Defect.

Classifiers (threshold on the Defect probability):
    baseline     M1 baseline, runs/classify/runs/baseline (0.5)
    ensemble     5 fold models, mean Defect probability, out-of-fold threshold from Task 1
    ensemble_m2  same ensemble with the M2 validation threshold (0.451), for comparison
    sara         Sara's synthetic model runs/experiment_scaling/N100 (0.5), if present
    syn100_s0    Sara's scaling-study model runs/scaling/n100_seed0 (0.5), if present
    belt_ft      M1 baseline fine-tuned on belt_train crops (finetune_belt_classifier.py), threshold from belt val crops
    joint        M1 baseline fine-tuned on belt crops + original photos (finetune_joint_classifier.py)

Output: results/pipeline_<mode>_<data name>.csv, one row per (box, classifier):
    frame, box, x0, y0, x1, y1, det_conf, classifier, threshold, p_defect, pred,
    plus per-frame timings det_ms and cls_ms (same value on every row of a frame).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

import m3_common as M

C = M.C
PAD = 0.10


class Classifier:
    """One or more YOLO-cls models; the Defect probability is averaged over members."""

    def __init__(self, name, weights, threshold, device):
        from ultralytics import YOLO
        self.name, self.threshold, self.device = name, threshold, device
        self.models = [YOLO(str(w)) for w in weights]
        self.idx = [{v: int(k) for k, v in m.names.items()}["Defect"] for m in self.models]

    def p_defect(self, crops):
        if not crops:
            return np.zeros(0)
        ps = []
        for m, d in zip(self.models, self.idx):
            res = m.predict(crops, imgsz=224, verbose=False, device=self.device)
            ps.append([float(r.probs.data[d]) for r in res])
        return np.mean(ps, axis=0)


def build_classifiers(names, device):
    oof = json.loads((M.RESULTS_DIR / "oof_threshold.json").read_text())
    spec = {
        "baseline": ([C.BASELINE_WEIGHTS], 0.5),
        "ensemble": (C.FOLD_WEIGHTS, oof["threshold_oof"]),
        "ensemble_m2": (C.FOLD_WEIGHTS, oof["threshold_m2_val"]),
        "sara": ([M.SARA_N100], 0.5),
        "syn100_s0": ([M.PROJECT_DIR / "runs" / "scaling" / "n100_seed0" / "weights" / "best.pt"], 0.5),
    }
    for name, js in (("belt_ft", "belt_classifier.json"), ("joint", "joint_classifier.json")):
        ft = M.RESULTS_DIR / js
        if ft.is_file():
            info = json.loads(ft.read_text())
            spec[name] = ([info["weights"]], info["threshold"])
    out = []
    for n in names:
        weights, t = spec.get(n, ([], None))
        if not weights or not all(Path(w).is_file() for w in weights):
            print(f"  skipping classifier '{n}': weights not found")
            continue
        out.append(Classifier(n, weights, t, device))
    return out


def crop(img, box):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(w, x1 + px)), int(min(h, y1 + py))
    return img[y0:y1, x0:x1]


def run(data_dir, detector_weights, classifier_names, mode="detect", conf=0.25, device=None):
    from ultralytics import YOLO
    device = device or C.pick_device()
    det = YOLO(str(detector_weights)) if mode == "detect" else None
    clfs = build_classifiers(classifier_names, device)
    frames = M.frames(data_dir)
    rows = []
    for fi, (img_path, lab_path) in enumerate(frames):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        if mode == "detect":
            r = det.predict(img, imgsz=640, conf=conf, verbose=False, device=device)[0]
            boxes = r.boxes.xyxy.cpu().numpy().tolist()
            confs = r.boxes.conf.cpu().numpy().tolist()
        else:
            boxes = [M.to_xyxy(b, w, h) for b in M.read_labels(lab_path)]
            confs = [1.0] * len(boxes)
        det_ms = (time.perf_counter() - t0) * 1000
        crops = [crop(img, b) for b in boxes]
        for clf in clfs:
            t1 = time.perf_counter()
            p = clf.p_defect(crops)
            cls_ms = (time.perf_counter() - t1) * 1000
            for bi, (b, c, pp) in enumerate(zip(boxes, confs, p)):
                rows.append([img_path.name, bi, *[f"{v:.1f}" for v in b], f"{c:.4f}", clf.name,
                             f"{clf.threshold:.6g}", f"{pp:.6f}", int(pp >= clf.threshold),
                             f"{det_ms:.2f}", f"{cls_ms:.2f}"])
            if not boxes:  # keep the frame's timing even when nothing was found
                rows.append([img_path.name, -1, "", "", "", "", "", clf.name, f"{clf.threshold:.6g}",
                             "", "", f"{det_ms:.2f}", f"{cls_ms:.2f}"])
        if fi % 25 == 0:
            print(f"  {mode}: frame {fi + 1}/{len(frames)}")
    out = M.RESULTS_DIR / f"pipeline_{mode}_{Path(data_dir).name}.csv"
    with out.open("w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["frame", "box", "x0", "y0", "x1", "y1", "det_conf", "classifier", "threshold",
                      "p_defect", "pred_defect", "det_ms", "cls_ms"])
        wtr.writerows(rows)
    print(f"  saved {out.relative_to(M.PROJECT_DIR)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="belt dataset folder with images/ and labels/")
    ap.add_argument("--detector", default=str(M.DEFAULT_DETECTOR))
    ap.add_argument("--classifiers", nargs="+", default=["baseline", "sara", "ensemble_m2", "belt_ft", "joint"])
    ap.add_argument("--mode", choices=["detect", "gt"], default="detect")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    run(args.data, args.detector, args.classifiers, args.mode, args.conf)


if __name__ == "__main__":
    main()
