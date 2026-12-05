"""
Plot F: test prediction grid for the best C2 setup (5-fold ensemble + val threshold).

    python plot_f_prediction_grid.py      (seconds; uses cached predictions only)

Top row: 4 correct predictions (2 Defect, 2 Fresh, picked with a fixed seed).
Bottom row: every misclassified test image, padded with the lowest-confidence
correct predictions. Confidence = probability of the predicted class.

Input:  results/preds_ensemble.csv, results/best_setup.json
Output: plots/F_prediction_grid.png
"""

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import c2_common as C

GREEN, RED = "#008300", "#e34948"   # reference palette status-like slots
INK, INK2 = "#0b0b0b", "#52514e"
NAMES = {1: "Defect", 0: "Fresh"}


def letterbox(path, size=360):
    img = cv2.imread(str(path))[:, :, ::-1]
    s = size / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def main():
    best = C.read_json("best_setup.json")
    t = best["threshold"]
    d = C.load_predictions("ensemble")["test"]
    y, p, names = d["y"], d["p"], np.array(d["image"])
    pred = (p >= t).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = pred == y

    rng = np.random.default_rng(C.SEED)
    top = []
    for cls in (1, 0):
        idx = np.flatnonzero(correct & (y == cls))
        top += list(rng.choice(idx, 2, replace=False))
    wrong = list(np.flatnonzero(~correct)[np.argsort(conf[~correct])])
    pad = [i for i in np.argsort(conf) if correct[i]][:max(0, 4 - len(wrong))]
    bottom = (wrong + pad)[:4]
    if len(wrong) > 4:
        print(f"  note: {len(wrong)} errors, only 4 shown")

    fig, axes = plt.subplots(2, 4, figsize=(12, 7.8))
    for ax, i in zip(axes.flat, top + bottom):
        ax.imshow(letterbox(C.DATASET_DIR / "test" / NAMES[y[i]] / names[i]))
        ok = bool(correct[i])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(GREEN if ok else RED)
            s.set_linewidth(5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"True: {NAMES[y[i]]}   Pred: {NAMES[pred[i]]}\nconfidence {conf[i]:.3f}",
                     fontsize=9.5, color=INK if ok else RED, fontweight="bold" if not ok else "normal")
    axes[0, 0].set_ylabel("Correct", fontsize=11, fontweight="bold", color=INK2)
    axes[1, 0].set_ylabel(f"Errors ({len(wrong)})\n+ least confident", fontsize=11,
                          fontweight="bold", color=INK2)
    fig.suptitle(f"F. Test predictions: 5-fold ensemble + validation threshold (t = {t:.3f})",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.01, "Green border = correct, red = wrong. Confidence = probability of the predicted class "
             "(mean of the 5 fold models).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.subplots_adjust(hspace=0.32)
    out = C.PLOTS_DIR / "F_prediction_grid.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"  saved {out.relative_to(C.PROJECT_DIR)}")
    for i in wrong:
        print(f"  wrong: {names[i]} true={NAMES[y[i]]} pred={NAMES[pred[i]]} p_defect={p[i]:.4f}")


if __name__ == "__main__":
    main()
