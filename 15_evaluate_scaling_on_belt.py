"""
15_evaluate_scaling_on_belt.py   (SARA - task 4a)

Scores every model from 14_scaling_study.py on:
  (A) the BELT test set, per tomato  <- main result
        each tomato is cut out with its ground-truth box, then classified
  (B) the BELT test set, per scene   (scene = Defect if any tomato is Defect)
  (C) the ORIGINAL 300-image test set (sanity check)

Output: results/scaling_results.csv
Run:  python 15_evaluate_scaling_on_belt.py
"""
import csv
import re
from pathlib import Path

import cv2

from tomato_scene_lib import DATASETS, PROJECT, TOMATO, CLASS_NAMES, IMG_SIZE, get_device, list_images

RUNS = PROJECT / "runs" / "scaling"
BELT = DATASETS / "belt_test"
OUT = PROJECT / "results"
IMGSZ = 224


def predict_names(model, imgs, device, batch=64):
    out = []
    for i in range(0, len(imgs), batch):
        batch_imgs = imgs[i:i + batch]
        if not batch_imgs:
            continue
        for r in model.predict(batch_imgs, imgsz=IMGSZ, device=device, verbose=False):
            out.append(model.names[int(r.probs.top1)])
    return out


def metrics(gt, pred, prefix):
    tp = sum(g == "Defect" and p == "Defect" for g, p in zip(gt, pred))
    fn = sum(g == "Defect" and p == "Fresh" for g, p in zip(gt, pred))
    fp = sum(g == "Fresh" and p == "Defect" for g, p in zip(gt, pred))
    tn = sum(g == "Fresh" and p == "Fresh" for g, p in zip(gt, pred))
    rec = tp / (tp + fn) if tp + fn else float("nan")
    far = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {f"{prefix}_defect_recall": rec, f"{prefix}_false_alarm": far, f"{prefix}_precision": prec,
            f"{prefix}_f1": f1, f"{prefix}_acc": (tp + tn) / len(gt), f"{prefix}_missed": fn}


def load_belt():
    """per-tomato crops + labels, and per-scene images + labels"""
    crops, crop_gt, scenes, scene_gt = [], [], [], []
    for img_path in list_images(BELT / "images"):
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Could not read belt test image: {img_path}")
        H, W = img.shape[:2]
        lab = (BELT / "labels_cls" / f"{img_path.stem}.txt").read_text().split("\n")
        any_def = False
        for line in lab:
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            pad = 0.10
            x1, y1 = int(max(0, cx - w / 2 * (1 + pad))), int(max(0, cy - h / 2 * (1 + pad)))
            x2, y2 = int(min(W, cx + w / 2 * (1 + pad))), int(min(H, cy + h / 2 * (1 + pad)))
            crops.append(img[y1:y2, x1:x2])
            crop_gt.append(CLASS_NAMES[int(c)])
            any_def |= c == "1"
        scenes.append(str(img_path))
        scene_gt.append("Defect" if any_def else "Fresh")
    return crops, crop_gt, scenes, scene_gt


def main():
    from ultralytics import YOLO
    device = get_device()
    crops, crop_gt, scenes, scene_gt = load_belt()
    orig, orig_gt = [], []
    for cls in CLASS_NAMES:
        for p in list_images(TOMATO / "test" / cls):
            orig.append(str(p)); orig_gt.append(cls)
    print(f"belt: {len(crops)} tomatoes, {len(scenes)} scenes | original test: {len(orig)} images")

    rows = []
    for d in sorted(RUNS.iterdir()):
        m = re.fullmatch(r"n(\d+)_seed(\d+)", d.name)
        w = d / "weights" / "best.pt"
        if not (m and w.exists()):
            continue
        from ultralytics import YOLO
        model = YOLO(str(w))
        row = {"n_scenes": int(m.group(1)), "seed": int(m.group(2))}
        row.update(metrics(crop_gt, predict_names(model, crops, device), "belt"))
        row.update(metrics(scene_gt, predict_names(model, scenes, device), "scene"))
        row.update(metrics(orig_gt, predict_names(model, orig, device), "orig"))
        rows.append(row)
        print(f"{d.name}: belt Defect recall={row['belt_defect_recall']:.3f}  "
              f"false alarm={row['belt_false_alarm']:.3f}  orig acc={row['orig_acc']:.3f}")

    OUT.mkdir(exist_ok=True)
    if not rows:
        raise RuntimeError("No completed scaling models with weights/best.pt were found")
    rows.sort(key=lambda r: (r["n_scenes"], r["seed"]))
    with open(OUT / "scaling_results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print("saved", OUT / "scaling_results.csv")


if __name__ == "__main__":
    main()
