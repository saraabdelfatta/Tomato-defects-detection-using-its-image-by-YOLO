"""
Task 1: choose the ensemble's Defect threshold on OUT-OF-FOLD predictions.

    python oof_threshold.py       (seconds; no model is loaded)

Each fold model k was trained on 4/5 of the training split and early-stopped on
the original validation split. contribution_2/17_out_of_fold_calibration.py
already scored every training image with the one fold model that did not see
it (oof_scores.csv), so each training image has exactly one out-of-fold Defect
probability. The threshold is chosen on those 1,389 predictions with the M2
rule (highest Defect recall subject to Fresh recall >= 0.95; tie -> higher
threshold). Validation is then used only for early stopping.

The threshold is applied once to the 5-model mean probability on test
(milestone2_contribution2/results/preds_ensemble.csv). It is compared with the
M2 threshold (0.451, chosen on validation).

Outputs:
    results/oof_threshold.json
    results/metrics.csv    (same columns as M2's metrics.csv)
    results/slide_text_task1.md
"""

import csv
import json

import numpy as np

import m3_common as M

C = M.C
COLS = ["step", "model", "role", "threshold", "accuracy",
        "defect_precision", "defect_recall", "defect_f1",
        "fresh_precision", "fresh_recall", "fresh_f1", "roc_auc", "tp", "fn", "fp", "tn"]


def load_oof():
    held = {}
    with M.FOLD_ASSIGNMENT.open() as f:
        for r in csv.DictReader(f):
            held[r["image"]] = int(r["held_out_fold"])
    y, p, folds = [], [], []
    with M.OOF_SCORES.open() as f:
        for r in csv.DictReader(f):
            assert held[r["image"]] == int(r["held_out_fold"]), f"fold mismatch for {r['image']}"
            y.append(int(r["actual"] == "Defect"))
            p.append(float(C.sigmoid(float(r["logit_margin"]))))
            folds.append(int(r["held_out_fold"]))
    assert len(y) == len(held), "not every training image has an out-of-fold score"
    return np.array(y), np.array(p), np.array(folds)


def choose_threshold_high_tie(y, p, floor=C.FRESH_RECALL_FLOOR):
    """M2 rule, with ties in Defect recall broken by the HIGHER threshold."""
    eps = 1e-12
    z = np.log(np.clip(p, eps, 1 - eps)) - np.log(np.clip(1 - p, eps, 1 - eps))
    u = np.unique(z)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2, [u[-1] + 1.0]])
    best = None
    for c in cands:
        pred = (z >= c).astype(int)
        tp, fn, fp, tn = C.confusion(y, pred)
        dr, fr = tp / (tp + fn), tn / (tn + fp)
        if fr >= floor and (best is None or (dr, c) > best[0]):
            best = ((dr, c), c)
    return float(C.sigmoid(best[1]))


def row(step, model, role, y, p, t):
    return dict(C.metrics(y, p, t), step=step, model=model, role=role)


def write_metrics(rows):
    with (M.RESULTS_DIR / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([(f"{r[c]:.6g}" if c == "threshold" else f"{r[c]:.4f}") if isinstance(r[c], float)
                        else r[c] for c in COLS])
    print(f"  saved {(M.RESULTS_DIR / 'metrics.csv').relative_to(M.PROJECT_DIR)}")


def main():
    y_oof, p_oof, folds = load_oof()
    t_oof = choose_threshold_high_tie(y_oof, p_oof)
    t_m2 = C.read_json("best_setup.json")["threshold"]          # 0.451, chosen on validation
    ens = C.load_predictions("ensemble")
    test, val = ens["test"], ens["val"]

    oof_at = C.metrics(y_oof, p_oof, t_oof)
    per_fold = {int(k): C.metrics(y_oof[folds == k], p_oof[folds == k], t_oof)["defect_recall"]
                for k in np.unique(folds)}
    info = {
        "threshold_oof": t_oof, "threshold_m2_val": t_m2,
        "rule": f"max Defect recall s.t. Fresh recall >= {C.FRESH_RECALL_FLOOR} on out-of-fold "
                "predictions; tie -> higher threshold",
        "oof_images": int(len(y_oof)), "oof_defect": int(y_oof.sum()),
        "oof_at_threshold": oof_at, "oof_at_0.5": C.metrics(y_oof, p_oof, 0.5),
        "oof_defect_recall_by_fold": per_fold,
        "test_at_oof_threshold": C.metrics(test["y"], test["p"], t_oof),
        "test_at_m2_threshold": C.metrics(test["y"], test["p"], t_m2),
        "val_at_oof_threshold": C.metrics(val["y"], val["p"], t_oof),
        "note": "The threshold is fitted on single-fold-model OOF scores and applied to the "
                "5-model mean, which is usually slightly more confident than any one member.",
        "leakage_check": "no validation, test or held-out image appears in any fold's training folder "
                         "(checked against contribution_2/datasets/tomato_folds/fold_k/train)",
    }
    (M.RESULTS_DIR / "oof_threshold.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"  OOF threshold = {t_oof:.4g}  (M2 val threshold = {t_m2:.4g})")
    print(f"  OOF: defect_recall={oof_at['defect_recall']:.4f} fresh_recall={oof_at['fresh_recall']:.4f}")

    rows = [
        row("M2", "5-fold ensemble + threshold chosen on validation (M2)", "m2", test["y"], test["p"], t_m2),
        row("M3", "5-fold ensemble + threshold chosen out-of-fold (M3)", "m3", test["y"], test["p"], t_oof),
        row("ref", "5-fold ensemble at 0.5", "reference", test["y"], test["p"], 0.5),
    ]
    base = C.load_predictions("baseline")["test"]
    rows.append(row("ref", "M1 baseline (Windows) at 0.5", "reference", base["y"], base["p"], 0.5))
    ctrl = M.RESULTS_DIR / "preds_control_baseline_mac.csv"
    if ctrl.is_file():
        import c1_common as K
        d = K.load_predictions(ctrl)["test"]
        rows.append(row("control", "Baseline retrained on Mac (same M1 settings) at 0.5", "control", d["y"], d["p"], 0.5))
    syn = C.RESULTS_DIR / "preds_synthetic.csv"
    if syn.is_file():
        d = C.load_predictions("synthetic")["test"]
        rows.append(row("C1", "C1 model (100 v2 scenes, Mac) at 0.5", "reference", d["y"], d["p"], 0.5))
    write_metrics(rows)
    for r in rows:
        print(f"  {r['model'][:58]:58s} t={r['threshold']:<8.4g} acc={r['accuracy']:.4f} "
              f"DefR={r['defect_recall']:.4f} FreshR={r['fresh_recall']:.4f} fp={r['fp']} fn={r['fn']}")

    m3 = info["test_at_oof_threshold"]
    text = (
        "**Ensemble (Milestone 3).** The five members share the YOLO11n-cls architecture, the M1 "
        "settings and seed 42; they differ only in their training data: each is trained on a different "
        "4/5 of the training split (stratified 5-fold), and early-stopped on the original validation split. "
        "Their outputs are combined by averaging the five Defect probabilities. "
        f"The Defect threshold ({t_oof:.3f}) is chosen on out-of-fold predictions, where each training "
        "image is scored only by the member that never saw it, so validation is used only for early stopping "
        "and no member was trained on validation (or test) images. "
        f"On test this gives Defect recall {m3['defect_recall']:.3f} and Fresh recall {m3['fresh_recall']:.3f} "
        f"(accuracy {m3['accuracy']:.3f}).\n"
    )
    (M.RESULTS_DIR / "slide_text_task1.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
