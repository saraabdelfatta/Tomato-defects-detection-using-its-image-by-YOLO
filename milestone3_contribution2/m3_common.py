"""
Shared paths and helpers for Milestone 3 / Contribution 2.

Reads (never writes) existing code, weights and predictions from:
  milestone2_contribution2/   c2_common (metrics, threshold rule), cached ensemble predictions
  milestone2_contribution1/   v2 scene generator and its train-only crop cache
  contribution_2/             fold models and their out-of-fold scores
  runs/                       M1 baseline, Sara's scaling models
All outputs go to this folder.
"""

from pathlib import Path
import csv
import sys
import time

M3_DIR = Path(__file__).resolve().parent
PROJECT_DIR = M3_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "milestone2_contribution2"))
sys.path.insert(0, str(PROJECT_DIR / "milestone2_contribution1"))

import c2_common as C  # noqa: E402

RESULTS_DIR = M3_DIR / "results"
PLOTS_DIR = M3_DIR / "plots"
RUNS_DIR = M3_DIR / "runs"
for _d in (RESULTS_DIR, PLOTS_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

OOF_SCORES = PROJECT_DIR / "contribution_2" / "runs" / "out_of_fold_calibration" / "oof_scores.csv"
FOLD_ASSIGNMENT = PROJECT_DIR / "contribution_2" / "datasets" / "tomato_folds" / "fold_assignment.csv"
SARA_N100 = PROJECT_DIR / "runs" / "experiment_scaling" / "N100" / "weights" / "best.pt"
DEFAULT_DETECTOR = RUNS_DIR / "detector" / "weights" / "best.pt"
RUNTIME_LOG = RESULTS_DIR / "runtime_log.csv"
SEED = 42


def log_runtime(step, seconds, note=""):
    new = not RUNTIME_LOG.is_file()
    with RUNTIME_LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step", "seconds", "minutes", "note", "logged_at"])
        w.writerow([step, f"{seconds:.1f}", f"{seconds / 60:.2f}", note, time.strftime("%Y-%m-%d %H:%M:%S")])


def read_labels(path):
    """YOLO label file -> list of (cls, xc, yc, w, h) in normalised units."""
    if not Path(path).is_file():
        return []
    out = []
    for line in Path(path).read_text().split("\n"):
        parts = line.split()
        if len(parts) == 5:
            out.append((int(parts[0]), *map(float, parts[1:])))
    return out


def frames(data_dir):
    """Sorted (image_path, label_path) pairs of a belt dataset folder."""
    data_dir = Path(data_dir)
    imgs = sorted(p for p in (data_dir / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not imgs:
        raise FileNotFoundError(f"No images in {data_dir / 'images'}")
    return [(p, data_dir / "labels" / f"{p.stem}.txt") for p in imgs]


def to_xyxy(box, w, h):
    _, xc, yc, bw, bh = box
    return ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
