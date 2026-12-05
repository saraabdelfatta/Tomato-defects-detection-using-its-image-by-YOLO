"""
Shared paths and helpers for Milestone 2 / Contribution 1 (synthetic scenes v2).

Inference, metrics and threshold code are reused from
milestone2_contribution2/c2_common.py, so both contributions compute
every number the same way.
"""

from pathlib import Path
import csv
import sys
import time

C1_DIR = Path(__file__).resolve().parent
PROJECT_DIR = C1_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "milestone2_contribution2"))

import c2_common as C  # noqa: E402

DATASET_DIR = C.DATASET_DIR            # leakage-free M1 split (train/val/test)
DATA_V2 = C1_DIR / "datasets"          # generated data (git-ignored)
BACKGROUNDS = DATA_V2 / "backgrounds_v2"
CROPS = DATA_V2 / "crop_cache_v2"
SCENES = DATA_V2 / "scenes_v2"
MIXES = DATA_V2 / "mixes"              # real train + N scenes, as symlinks
RUNS_DIR = C1_DIR / "runs"
RESULTS_DIR = C1_DIR / "results"
PLOTS_DIR = C1_DIR / "plots"
for _d in (RESULTS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PILOT_WEIGHTS = PROJECT_DIR / "runs" / "experiment_synthetic" / "yolo11n_synthetic_pilot" / "weights" / "best.pt"
SCALES = [100, 250, 500, 1000]         # scenes added (half Fresh, half Defect)
SEED = 42
RUNTIME_LOG = RESULTS_DIR / "runtime_log.csv"


def preds_path(name):
    return RESULTS_DIR / f"preds_{name}.csv"


def cache_predictions(name, weights, force=False):
    """Cache val/test Defect probabilities for one model in C1's results/."""
    path = preds_path(name)
    if not path.is_file() or force:
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "image", "label_defect", "logit_margin", "p_defect"])
            for split in ("val", "test"):
                paths, y = C.list_split(split)
                m = C.logit_margins(weights, paths)
                for p, t, mm in zip(paths, y, m):
                    w.writerow([split, p.name, int(t), f"{mm:.6f}", f"{C.sigmoid(mm):.8f}"])
        print(f"  saved {path.relative_to(PROJECT_DIR)}")
    return load_predictions(path)


def load_predictions(path):
    import numpy as np
    data = {}
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            d = data.setdefault(r["split"], {"image": [], "y": [], "p": []})
            d["image"].append(r["image"])
            d["y"].append(int(r["label_defect"]))
            d["p"].append(float(r["p_defect"]))
    for d in data.values():
        d["y"], d["p"] = np.asarray(d["y"]), np.asarray(d["p"])
    return data


def log_runtime(step, seconds, note=""):
    new = not RUNTIME_LOG.is_file()
    with RUNTIME_LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step", "seconds", "minutes", "note", "logged_at"])
        w.writerow([step, f"{seconds:.1f}", f"{seconds / 60:.2f}", note, time.strftime("%Y-%m-%d %H:%M:%S")])
