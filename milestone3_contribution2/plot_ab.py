"""
P1 and P4 with both belt test sets side by side.

    python plot_ab.py          (seconds; run after evaluate_belt.py on both test sets)

Belt test A (ours)                  = belt_test_standin  -> results/belt_metrics.csv
Belt test B (independent generator) = Sara's belt_test   -> results/belt_metrics_sara_testset.csv
Original test photos                                      -> results/original_test_metrics.csv

Test set B labels one box per tomato GROUP (2-3 tomatoes on a tabletop patch), while the
detector boxes single tomatoes, so the standard IoU >= 0.5 match undercounts there.
P1 therefore shows three bars per classifier: detector + classifier with the standard IoU
match, detector + classifier with the group-aware centre match, and perfect boxes.
P4 compares classifiers on equal terms: perfect boxes on both belt sets.
"""

import csv

import numpy as np

import evaluate_belt as E
import m3_common as M

plt = E.plt
GRAY = "#8a8984"
SETS = (("Belt test A (ours)", "belt_metrics.csv"),
        ("Belt test B (independent generator)", "belt_metrics_sara_testset.csv"))


def read(name):
    with (M.RESULTS_DIR / name).open() as f:
        return [dict(r) for r in csv.DictReader(f)]


def value(rows, clf, mode, key):
    return float(next(r[key] for r in rows if r["classifier"] == clf and r["mode"] == mode))


def plot_p1(data, clfs):
    modes = (("pipeline", E.BLUE, "Detector + classifier (IoU ≥ 0.5 match)"),
             ("pipeline_center", GRAY, "Detector + classifier (box centre in tomato group)"),
             ("gt_crops", E.ORANGE, "Perfect boxes (ground truth)"))
    x, w = np.arange(len(clfs)), 0.27
    fig, axes = plt.subplots(2, 2, figsize=(21, 11))
    for row, (set_name, rows) in enumerate(data):
        for col, (key, title, fmt) in enumerate((("defect_recall", "Defect recall (higher is better)", "{:.2f}"),
                                                 ("false_alarms", "False alarms (lower is better)", "{:.0f}"))):
            ax = axes[row, col]
            for k, (mode, color, name) in enumerate(modes):
                vals = [value(rows, c, mode, key) for c in clfs]
                E.bar_labels(ax, ax.bar(x + (k - 1) * w, vals, w - 0.02, color=color, label=name), fmt, fontsize=9.5)
            ax.set_xticks(x, [E.label(c) for c in clfs], fontsize=11)
            n_def = int(rows[0]["gt_defect"])
            n_fresh = int(rows[0]["gt_fresh"])
            ax.set_title(f"{set_name}: {title}", fontsize=13)
            if col == 0:
                ax.set_ylim(0, 1.12)
                ax.set_ylabel(f"Share of {n_def} Defect boxes caught")
            else:
                top = max(value(rows, c, m, key) for c in clfs for m, _, _ in modes)
                ax.set_ylim(0, top * 1.15 + 1)
                ax.set_ylabel(f"Boxes wrongly called Defect ({n_fresh} Fresh)")
    fig.suptitle("P1. Belt Defect recall and false alarms on two independent belt test sets",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035))
    fig.text(0.01, -0.06, "Test set B labels one box per tomato group; the detector boxes single tomatoes, "
             "so the IoU match undercounts there. Perfect boxes compare classifiers on equal terms.",
             fontsize=11, color=E.INK2)
    fig.tight_layout()
    E.save(fig, "P1_belt_recall_false_alarms.png")


def plot_p4(data, orig, clfs):
    series = [("Original test photos (96 Defect)", E.BLUE, [float(orig[c]["defect_recall"]) for c in clfs])]
    for (set_name, rows), color in zip(data, (E.ORANGE, GRAY)):
        series.append((f"{set_name}, perfect boxes ({rows[0]['gt_defect']} Defect)", color,
                       [value(rows, c, "gt_crops", "defect_recall") for c in clfs]))
    x, w = np.arange(len(clfs)), 0.27
    fig, ax = plt.subplots(figsize=(14, 6))
    for k, (name, color, vals) in enumerate(series):
        E.bar_labels(ax, ax.bar(x + (k - 1) * w, vals, w - 0.02, color=color, label=name), "{:.2f}")
    ax.set_xticks(x, [E.label(c) for c in clfs])
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Defect recall")
    ax.set_title("P4. Defect recall on close-up photos vs on two belt test sets", loc="left", fontsize=16)
    ax.legend(loc="upper left", ncol=2, fontsize=11)
    E.save(fig, "P4_original_vs_belt_recall.png")


def main():
    data = [(name, read(f)) for name, f in SETS]
    orig = {r["classifier"]: r for r in read("original_test_metrics.csv")}
    present = [set(r["classifier"] for r in rows) for _, rows in data]
    clfs = [c for c in E.DEFAULT if all(c in p for p in present) and c in orig]
    plot_p1(data, clfs)
    plot_p4(data, orig, clfs)


if __name__ == "__main__":
    main()
