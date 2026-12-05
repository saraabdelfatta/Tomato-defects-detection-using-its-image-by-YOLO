"""
P5: why the baseline fails on the belt (domain-gap diagnostic).

    python domain_gap_diagnostic.py      (about 20 s; run after evaluate_belt.py)

The Baseline classifier is applied to the 30 single-tomato Defect cut-outs from the
TEST split (the ones used in belt_test_standin), changing one thing at a time:
  1. pale background (like the original photos), original size
  2. dark background (like the belt), original size
  3. dark background, shrunk to belt size (110 px wide)
  4. inside full belt frames (rotation, shadows, blur, neighbours): baseline Defect
     recall on ground-truth crops, read from results/belt_metrics.csv
Bars 1-3 use the Baseline at threshold 0.5.

Outputs: results/domain_gap_diagnostic.json, plots/P5_domain_gap.png
"""

import csv
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import evaluate_belt as E   # plot style
import m3_common as M
import make_standin_belt as B
from pipeline import Classifier

C = M.C


def composite(path, bg, width=None):
    c = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if width:
        c = cv2.resize(c, (width, int(c.shape[0] * width / c.shape[1])), interpolation=cv2.INTER_AREA)
    a = c[:, :, 3:] / 255.0
    h, w = a.shape[:2]
    s = int(max(h, w) * 1.2)
    canvas = np.full((s, s, 3), bg, np.float32)
    y, x = (s - h) // 2, (s - w) // 2
    canvas[y:y + h, x:x + w] = c[:, :, :3] * a + canvas[y:y + h, x:x + w] * (1 - a)
    return canvas.astype(np.uint8)


def main():
    crops = [p for p in sorted((M.M3_DIR / "datasets" / "crop_cache_test" / "Defect").glob("*.png"))
             if B.single_blob(p)]
    clf = Classifier("baseline", [C.BASELINE_WEIGHTS], 0.5, C.pick_device())
    steps = []
    for name, bg, width in (("Pale background\n(like the photos)", 215, None),
                            ("Dark background\n(like the belt)", 60, None),
                            ("Dark background\n+ belt size", 60, 110)):
        p = clf.p_defect([composite(c, bg, width) for c in crops])
        steps.append({"step": name, "defect_recall": float(np.mean(p >= 0.5)), "n": len(crops)})
    with (M.RESULTS_DIR / "belt_metrics.csv").open() as f:
        r = next(r for r in csv.DictReader(f) if r["classifier"] == "baseline" and r["mode"] == "gt_crops")
    steps.append({"step": "Full belt frames\n(perfect boxes)", "defect_recall": float(r["defect_recall"]),
                  "n": int(r["gt_defect"])})
    (M.RESULTS_DIR / "domain_gap_diagnostic.json").write_text(json.dumps(steps, indent=2))

    fig, ax = plt.subplots(figsize=(11, 5.6))
    vals = [s["defect_recall"] for s in steps]
    bars = ax.bar(range(len(steps)), vals, 0.6, color=E.BLUE)
    E.bar_labels(ax, bars, "{:.2f}")
    ax.set_xticks(range(len(steps)), [s["step"] for s in steps])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Baseline Defect recall")
    ax.set_title("P5. Why the baseline misses defects on the belt", loc="left", fontsize=16)
    fig.text(0.01, -0.02, f"Same {len(crops)} Defect tomatoes from the test split, one change at a time "
             f"(last bar: {steps[-1]['n']} belt Defect tomatoes).", fontsize=11, color=E.INK2)
    E.save(fig, "P5_domain_gap.png")
    for s in steps:
        print(f"  {s['step'].replace(chr(10), ' '):45s} {s['defect_recall']:.3f}")


if __name__ == "__main__":
    main()
