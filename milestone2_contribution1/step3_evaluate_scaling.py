"""
Step 3: scaling metrics, Plot E, C1 model choice, Plot G.

    python step3_evaluate_scaling.py     (about a minute the first time for pilot inference, then seconds)

* N = 0 reuses the C2 cache of the M1 baseline (milestone2_contribution2/results/preds_baseline.csv).
* The M1 pilot (20 v1 scenes) is evaluated once with its existing weights. It
  was trained with different settings (20 epochs, batch 16, patience 5), so it
  is shown as a separate marked point, not part of the curve.
* C1 model = scaling run (100-1000 scenes) with the highest VALIDATION Defect
  recall at threshold 0.5 (ties: validation Fresh recall, then validation
  accuracy). Test is not used for the choice.

Outputs:
    results/scaling_metrics.csv      test, same columns as C2 results/metrics.csv
    results/scaling_metrics_val.csv  validation
    results/c1_model.json            chosen run and path to its best.pt
    plots/E_scaling_recall.png
    plots/G_training_curves.png
"""

import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import c1_common as K
C = K.C

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})
COLS = ["step", "model", "role", "threshold", "accuracy",
        "defect_precision", "defect_recall", "defect_f1",
        "fresh_precision", "fresh_recall", "fresh_f1", "roc_auc", "tp", "fn", "fp", "tn"]


def load_all():
    entries = [(0, "Baseline M1 (0 scenes)", "scaling",
                K.load_predictions(C.RESULTS_DIR / "preds_baseline.csv"))]
    if not K.preds_path("pilot_m1").is_file():
        t0 = time.time()
        K.cache_predictions("pilot_m1", K.PILOT_WEIGHTS)
        K.log_runtime("predict_pilot_m1", time.time() - t0)
    entries.append((20, "M1 pilot (20 v1 scenes)", "pilot", K.load_predictions(K.preds_path("pilot_m1"))))
    for n in K.SCALES:
        path = K.preds_path(f"scenes_{n}")
        if path.is_file():
            entries.append((n, f"Real train + {n} v2 scenes", "scaling", K.load_predictions(path)))
        else:
            print(f"  missing {path.name}; run step2_train_scaling.py --n {n}")
    return entries


def rows_for(split, entries):
    rows = []
    for n, model, role, preds in entries:
        d = preds[split]
        rows.append(dict(C.metrics(d["y"], d["p"], 0.5), step=n, model=model, role=role))
    return rows


def write_csv(rows, path):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([f"{r[c]:.4f}" if isinstance(r[c], float) and c != "threshold" else r[c] for c in COLS])
    print(f"  saved {path.relative_to(K.PROJECT_DIR)}")


def choose_c1(val_rows):
    cands = [r for r in val_rows if r["role"] == "scaling" and r["step"] > 0]
    best = max(cands, key=lambda r: (r["defect_recall"], r["fresh_recall"], r["accuracy"]))
    info = {"scenes_added": best["step"],
            "weights": str(K.RUNS_DIR / f"scenes_{best['step']}" / "weights" / "best.pt"),
            "rule": "max val Defect recall at 0.5; ties: val Fresh recall, val accuracy",
            "val": {k: best[k] for k in ("accuracy", "defect_recall", "fresh_recall")}}
    (K.RESULTS_DIR / "c1_model.json").write_text(json.dumps(info, indent=2))
    print(f"  C1 model (validation): {best['step']} scenes -> {info['weights']}")
    return best["step"]


def plot_e(test_rows, c1_n):
    curve = [r for r in test_rows if r["role"] == "scaling"]
    pilot = next(r for r in test_rows if r["role"] == "pilot")
    x = [r["step"] for r in curve]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, color, name, off in (("defect_recall", BLUE, "Defect recall", -14),
                                  ("fresh_recall", ORANGE, "Fresh recall", 8)):
        y = [r[key] for r in curve]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name, zorder=3)
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.3f}", (xi, yi), xytext=(0, off), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
        ax.scatter([pilot["step"]], [pilot[key]], marker="D", s=70, facecolor="white",
                   edgecolor=color, linewidth=2, zorder=4)
        ax.annotate(f"{pilot[key]:.3f}", (pilot["step"], pilot[key]), xytext=(9, -3),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.scatter([], [], marker="D", s=50, facecolor="white", edgecolor=INK2, linewidth=1.5,
               label="M1 pilot (20 v1 scenes, M1 pilot settings)")
    c1 = next(r for r in curve if r["step"] == c1_n)
    ax.scatter([c1_n], [c1["defect_recall"]], s=260, facecolor="none", edgecolor=INK, linewidth=1.3, zorder=5)
    ax.scatter([], [], s=120, facecolor="none", edgecolor=INK, linewidth=1.3, label="C1 model (chosen on validation)")
    ax.axhline(0.91, ls="--", lw=1.1, color=MUTED, label="MobileNetV2 Defect recall (0.91)")
    ax.set_xscale("symlog", linthresh=100, linscale=1.3)
    ax.set_xticks([0, 20, 100, 250, 500, 1000], ["0\n(baseline)", "20\n(pilot)", "100", "250", "500", "1000"])
    ax.minorticks_off()
    ax.set_xlim(-8, 1300)
    lo = min(0.88, min(r["defect_recall"] for r in test_rows) - 0.02)
    ax.set_ylim(lo, 1.01)
    ax.set_xlabel("Synthetic v2 scenes added to the real training set (half Fresh, half Defect)")
    ax.set_ylabel(f"Recall on test (y-axis starts at {lo:.2f})")
    ax.set_title("E. Does adding synthetic scenes help? Test recall vs number of scenes", loc="left", pad=40)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8.5, borderaxespad=0.2)
    out = K.PLOTS_DIR / "E_scaling_recall.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.relative_to(K.PROJECT_DIR)}")


def read_results(path):
    with open(path) as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def plot_g(c1_n):
    runs = [("Baseline (M1)", K.PROJECT_DIR / "runs/classify/runs/baseline/results.csv", BLUE),
            (f"C1 model ({c1_n} v2 scenes)", K.RUNS_DIR / f"scenes_{c1_n}" / "results.csv", ORANGE)]
    panels = [("train/loss", "Train loss"), ("val/loss", "Validation loss"),
              ("metrics/accuracy_top1", "Validation accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for name, path, color in runs:
        r = read_results(path)
        best = int(np.argmax(r["metrics/accuracy_top1"]))
        for ax, (key, title) in zip(axes, panels):
            ax.plot(r["epoch"], r[key], color=color, lw=2, label=name)
            ax.scatter([r["epoch"][best]], [r[key][best]], s=45, color=color, edgecolor="white", zorder=3)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Epoch")
    axes[2].set_ylim(0.8, 1.005)
    fig.suptitle("G. Training curves: baseline vs C1 model (dot = best epoch by validation accuracy)",
                 x=0.02, ha="left", fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    out = K.PLOTS_DIR / "G_training_curves.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.relative_to(K.PROJECT_DIR)}")


def main():
    entries = load_all()
    test_rows, val_rows = rows_for("test", entries), rows_for("val", entries)
    write_csv(test_rows, K.RESULTS_DIR / "scaling_metrics.csv")
    write_csv(val_rows, K.RESULTS_DIR / "scaling_metrics_val.csv")
    c1_n = choose_c1(val_rows)
    plot_e(test_rows, c1_n)
    plot_g(c1_n)
    print()
    for v, t in zip(val_rows, test_rows):
        print(f"  {t['step']:>5}  val DefR={v['defect_recall']:.4f} FreshR={v['fresh_recall']:.4f} | "
              f"test acc={t['accuracy']:.4f} DefR={t['defect_recall']:.4f} FreshR={t['fresh_recall']:.4f}")


if __name__ == "__main__":
    main()
