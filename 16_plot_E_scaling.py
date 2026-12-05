"""
16_plot_E_scaling.py   (SARA - task 4b)

Redraws plot E: mean +/- std over 3 seeds (dots = individual seeds), on the BELT test set.
Input : results/scaling_results.csv
Output: results/plot_E_scaling.png   + a table printed in the terminal

Run:  pip install matplotlib   (once)
      python 16_plot_E_scaling.py
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tomato_scene_lib import PROJECT

with open(PROJECT / "results" / "scaling_results.csv", newline="") as f:
    rows = list(csv.DictReader(f))
sizes = sorted({int(r["n_scenes"]) for r in rows})
expected_sizes = {0, 100, 500, 1000}
expected_seeds = {0, 1, 2}
if set(sizes) != expected_sizes:
    raise RuntimeError(
        f"Incomplete scaling results: found scene counts {sizes}, expected {sorted(expected_sizes)}"
    )
for n in sizes:
    seeds = {int(r["seed"]) for r in rows if int(r["n_scenes"]) == n}
    if seeds != expected_seeds:
        raise RuntimeError(
            f"Incomplete scaling results for {n} scenes: found seeds {sorted(seeds)}, expected {sorted(expected_seeds)}"
        )

panels = [("belt_defect_recall", "Defect recall (higher = better)"),
          ("belt_false_alarm", "False alarm rate (lower = better)"),
          ("orig_acc", "Accuracy on original 300-image test")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
print(f"{'scenes':>7} | " + " | ".join(f"{k:>26}" for k, _ in panels))
table = defaultdict(dict)
for ax, (key, title) in zip(axes, panels):
    means, stds = [], []
    for i, n in enumerate(sizes):
        v = np.array([float(r[key]) for r in rows if int(r["n_scenes"]) == n])
        means.append(v.mean()); stds.append(v.std(ddof=1) if len(v) > 1 else 0)
        ax.scatter([i] * len(v), v, color="gray", alpha=.6, zorder=3, s=22)
        table[n][key] = f"{v.mean():.3f} +/- {stds[-1]:.3f}"
    ax.errorbar(range(len(sizes)), means, yerr=stds, marker="o", capsize=5, lw=2, color="C0", zorder=2)
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels(sizes)
    ax.set_xlabel("number of synthetic scenes"); ax.set_title(title); ax.grid(alpha=.3)
fig.suptitle("Effect of synthetic training scenes (mean +/- std over seeds; dots = single seeds)")
plt.tight_layout()
out = PROJECT / "results" / "plot_E_scaling.png"
plt.savefig(out, dpi=200)
for n in sizes:
    print(f"{n:>7} | " + " | ".join(f"{table[n][k]:>26}" for k, _ in panels))
print("saved", out)
