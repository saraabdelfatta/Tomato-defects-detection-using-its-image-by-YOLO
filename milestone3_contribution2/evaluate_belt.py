"""
Task 4: evaluate detection and per-tomato classification on a belt test set,
and every classifier on the original (close-up photo) test split.

    python evaluate_belt.py --data belt_test_standin
    python evaluate_belt.py --data /path/to/sara/belt_test --detector runs/detector_sara/weights/best.pt
    (add --rerun to recompute cached predictions)

1. Detection: mAP50 and mAP50-95 (Ultralytics val, one class), and tomato
   recall at IoU 0.5 for the boxes the pipeline uses (conf 0.25).
2. Per tomato, per classifier: predicted boxes are matched one-to-one to
   ground-truth boxes at IoU >= 0.5 (highest detector confidence first).
     Defect recall    = GT Defect tomatoes matched AND predicted Defect / all GT Defect
                        (an undetected Defect tomato counts as missed)
     Defect precision = correct Defect predictions / all boxes predicted Defect
     false alarms     = boxes predicted Defect that are not a GT Defect tomato
                        (a Fresh tomato, a background box, or a duplicate)
   The same is computed on ground-truth crops (perfect detection).
3. Speed: mean ms per frame on this Mac, detector + classifier (first 3 frames skipped).
4. Original test split (96 Defect / 204 Fresh photos): each classifier at its own threshold.

Outputs: results/belt_metrics.csv, results/original_test_metrics.csv, results/detector_metrics.json,
         plots/P1_belt_recall_false_alarms.png, P2_example_frames.png, P3_speed_vs_recall.png,
         P4_original_vs_belt_recall.png
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import m3_common as M
import pipeline as P

C = M.C
BLUE, ORANGE = "#2a78d6", "#eb6834"
GREEN, RED = "#008300", "#e34948"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.labelsize": 13,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 14, "legend.frameon": False, "legend.fontsize": 12,
})
# Slide names (no person names). Order = plot order.
LABELS = {"baseline": "Baseline", "sara": "Synthetic 100\n(earlier run)",
          "syn100_s0": "Synthetic 100\n(seed 0)", "ensemble_m2": "5-model\nensemble",
          "belt_ft": "Belt\nfine-tuned", "joint": "Joint\nfine-tuned",
          "ensemble": "Ensemble\n(OOF threshold)"}
DEFAULT = ["baseline", "sara", "syn100_s0", "ensemble_m2", "belt_ft", "joint"]


def label(c, oneline=False):
    s = LABELS.get(c, c)
    return s.replace("\n", " ") if oneline else s


def load_gt(data_dir):
    gt = {}
    for img, lab in M.frames(data_dir):
        h, w = cv2.imread(str(img)).shape[:2]
        gt[img.name] = [(b[0], M.to_xyxy(b, w, h)) for b in M.read_labels(lab)]
    return gt


def load_preds(path):
    """{classifier: {frame: [(box, det_conf, pred, p)]}}, {classifier: {frame: (det_ms, cls_ms)}}"""
    preds = defaultdict(lambda: defaultdict(list))
    timing = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            timing[r["classifier"]][r["frame"]] = (float(r["det_ms"]), float(r["cls_ms"]))
            if r["box"] != "-1":
                box = tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1"))
                preds[r["classifier"]][r["frame"]].append((box, float(r["det_conf"]), int(r["pred_defect"]),
                                                           float(r["p_defect"])))
    return preds, timing


def match(gt_boxes, pred_boxes, thr=0.5):
    """Greedy one-to-one matching, highest confidence first. Returns {pred_index: gt_index}."""
    order = np.argsort([-p[1] for p in pred_boxes])
    used, out = set(), {}
    for i in order:
        best, best_iou = None, thr
        for j, (_, g) in enumerate(gt_boxes):
            if j not in used:
                v = M.iou(pred_boxes[i][0], g)
                if v >= best_iou:
                    best, best_iou = j, v
        if best is not None:
            used.add(best)
            out[i] = best
    return out


def score(gt, preds_by_frame):
    n_def = n_fresh = caught = fresh_ok = pred_def = undetected_def = 0
    for frame, g in gt.items():
        pb = preds_by_frame.get(frame, [])
        m = match(g, pb)
        matched_gt = set(m.values())
        n_def += sum(c == 1 for c, _ in g)
        n_fresh += sum(c == 0 for c, _ in g)
        undetected_def += sum(c == 1 and j not in matched_gt for j, (c, _) in enumerate(g))
        for i, (_, _, pred, _) in enumerate(pb):
            pred_def += pred
            if i in m:
                cls = g[m[i]][0]
                caught += pred == 1 and cls == 1
                fresh_ok += pred == 0 and cls == 0
    return {"gt_defect": n_def, "gt_fresh": n_fresh,
            "defect_recall": caught / n_def if n_def else 0.0,
            "defect_precision": caught / pred_def if pred_def else 0.0,
            "false_alarms": pred_def - caught, "fresh_recall": fresh_ok / n_fresh if n_fresh else 0.0,
            "missed_defect_undetected": undetected_def,
            "missed_defect_misclassified": n_def - caught - undetected_def}


def score_center(gt, preds_by_frame):
    """Group-aware variant for label sets where one GT box can hold several tomatoes
    (Sara's belt_test): each detection belongs to the smallest GT box containing its centre.
    A GT Defect box is caught if any of its detections is called Defect; a detection called
    Defect is a false alarm if its centre is in no GT box or in a Fresh box."""
    n_def = n_fresh = caught = fresh_ok = pred_def = fa = 0
    for frame, g in gt.items():
        pb = preds_by_frame.get(frame, [])
        n_def += sum(c == 1 for c, _ in g)
        n_fresh += sum(c == 0 for c, _ in g)
        owner = []
        for b, _, pred, _ in pb:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            inside = [(gb[2] - gb[0]) * (gb[3] - gb[1]) for _, gb in g]
            cand = [j for j, (_, gb) in enumerate(g) if gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]]
            owner.append(min(cand, key=lambda j: inside[j]) if cand else None)
            pred_def += pred
            fa += pred == 1 and (owner[-1] is None or g[owner[-1]][0] == 0)
        for j, (c, _) in enumerate(g):
            preds_j = [pb[i][2] for i, o in enumerate(owner) if o == j]
            if c == 1 and any(preds_j):
                caught += 1
            if c == 0 and preds_j and not any(preds_j):
                fresh_ok += 1
    return {"gt_defect": n_def, "gt_fresh": n_fresh,
            "defect_recall": caught / n_def if n_def else 0.0,
            "defect_precision": (pred_def - fa) / pred_def if pred_def else 0.0,
            "false_alarms": fa, "fresh_recall": fresh_ok / n_fresh if n_fresh else 0.0,
            "missed_defect_undetected": "", "missed_defect_misclassified": ""}


def detector_metrics(data_dir, weights, pipe_preds, gt):
    from ultralytics import YOLO
    out = M.RUNS_DIR / f"eval_{Path(data_dir).name}"
    out.mkdir(parents=True, exist_ok=True)
    lst = out / "test.txt"
    # absolute(), not resolve(): keep symlinked paths so Ultralytics finds the adapter's labels/ folder
    lst.write_text("\n".join(str(i.absolute()) for i, _ in M.frames(data_dir)) + "\n")
    yaml = out / "data.yaml"
    yaml.write_text(f"train: {lst}\nval: {lst}\nnames:\n  0: Fresh\n  1: Defect\n")
    r = YOLO(str(weights)).val(data=str(yaml), single_cls=True, imgsz=640, batch=16, device=C.pick_device(),
                               project=str(out), name="val", exist_ok=True, plots=False, verbose=False)
    any_clf = next(iter(pipe_preds.values()))
    n_gt = found = 0
    for frame, g in gt.items():
        n_gt += len(g)
        found += len(match(g, any_clf.get(frame, [])))
    return {"map50": float(r.box.map50), "map50_95": float(r.box.map),
            "recall_iou50_conf025": found / n_gt, "gt_tomatoes": n_gt, "frames": len(gt)}


def original_test(classifiers, rerun):
    """Each classifier on the original test photos, at its own threshold (cached)."""
    cache = M.RESULTS_DIR / "original_test_preds.csv"
    have = defaultdict(dict)
    if cache.is_file() and not rerun:
        with cache.open() as f:
            for r in csv.DictReader(f):
                have[r["classifier"]][r["image"]] = (int(r["label_defect"]), float(r["p_defect"]), float(r["threshold"]))
    paths, y = C.list_split("test")
    missing = [c for c in classifiers if c not in have]
    if missing:
        imgs = [cv2.imread(str(p)) for p in paths]
        for clf in P.build_classifiers(missing, C.pick_device()):
            p = np.concatenate([clf.p_defect(imgs[i:i + 32]) for i in range(0, len(imgs), 32)])
            have[clf.name] = {q.name: (int(t), float(pp), clf.threshold) for q, t, pp in zip(paths, y, p)}
        with cache.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["classifier", "image", "label_defect", "p_defect", "threshold"])
            for c, d in have.items():
                for img, (t, pp, thr) in d.items():
                    w.writerow([c, img, t, f"{pp:.6f}", f"{thr:.6g}"])
    rows = []
    for c in classifiers:
        if c not in have:
            continue
        d = list(have[c].values())
        yy, pp, thr = np.array([v[0] for v in d]), np.array([v[1] for v in d]), d[0][2]
        rows.append(dict(classifier=c, name=label(c, True), **C.metrics(yy, pp, thr)))
    cols = ["classifier", "name", "threshold", "accuracy", "defect_precision", "defect_recall", "defect_f1",
            "fresh_precision", "fresh_recall", "fresh_f1", "roc_auc", "tp", "fn", "fp", "tn"]
    with (M.RESULTS_DIR / "original_test_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[k]:.4f}" if isinstance(r[k], float) else r[k] for k in cols])
    print("  saved results/original_test_metrics.csv")
    return {r["classifier"]: r for r in rows}


# ------------------------------------------------------------ plots

def bar_labels(ax, bars, fmt, fontsize=11):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom",
                fontsize=fontsize, color=INK, fontweight="bold")


def plot_p1(rows, clfs):
    x, w = np.arange(len(clfs)), 0.38
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax, key, title, fmt in ((axes[0], "defect_recall", "Defect recall (higher is better)", "{:.2f}"),
                                (axes[1], "false_alarms", "False alarms (lower is better)", "{:.0f}")):
        for off, mode, color, name in ((-w / 2, "pipeline", BLUE, "Detector + classifier"),
                                       (w / 2, "gt_crops", ORANGE, "Perfect boxes (ground truth)")):
            vals = [next(r[key] for r in rows if r["classifier"] == c and r["mode"] == mode) for c in clfs]
            bar_labels(ax, ax.bar(x + off, vals, w - 0.03, color=color, label=name), fmt)
        ax.set_xticks(x, [label(c) for c in clfs])
        ax.set_title(title)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("Share of Defect tomatoes caught")
    axes[1].set_ylabel("Boxes wrongly called Defect")
    axes[1].set_ylim(0, max(r["false_alarms"] for r in rows) * 1.18 + 1)
    r0 = rows[0]
    fig.suptitle(f"P1. Belt test: {r0['gt_defect']} Defect and {r0['gt_fresh']} Fresh tomatoes",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "P1_belt_recall_false_alarms.png")


def plot_p2(data_dir, gt, preds, clf):
    """6 frames: 3 with at least one error, 3 without (seeded), boxes from the pipeline."""
    errs = {}
    for frame, g in gt.items():
        pb = preds.get(frame, [])
        m = match(g, pb)
        errs[frame] = sum(1 for i, p in enumerate(pb) if i not in m or p[2] != g[m[i]][0]) + len(g) - len(m)
    rng = np.random.default_rng(M.SEED)
    bad = [f for f in sorted(errs) if errs[f] > 0]
    good = [f for f in sorted(errs) if errs[f] == 0]
    pick = list(rng.choice(bad, min(3, len(bad)), replace=False)) if bad else []
    pick += list(rng.choice(good, min(6 - len(pick), len(good)), replace=False)) if good else []
    pick += [f for f in bad if f not in pick][:6 - len(pick)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, frame in zip(axes.flat, pick):
        ax.imshow(cv2.imread(str(Path(data_dir) / "images" / frame))[:, :, ::-1])
        g, pb = gt[frame], preds.get(frame, [])
        m = match(g, pb)
        for i, (b, _, pred, p) in enumerate(pb):
            ok = i in m and pred == g[m[i]][0]
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                       ec=GREEN if ok else RED, lw=2.5))
            ax.text(b[0] + 3, b[1] + 3, "D" if pred else "F", fontsize=10, color="white", va="top",
                    fontweight="bold", bbox=dict(fc=GREEN if ok else RED, ec="none", pad=1.2))
        for j, (c, b) in enumerate(g):
            if j not in set(m.values()):
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                           ec=RED, lw=2, ls="--"))
        n_def = sum(c == 1 for c, _ in g)
        ax.set_title(f"{len(g)} tomatoes ({n_def} Defect): "
                     + ("all correct" if errs[frame] == 0 else f"{errs[frame]} wrong"), fontsize=13, pad=8)
        ax.axis("off")
    fig.suptitle(f"P2. Belt test frames: detector + {label(clf, True)} classifier",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.005, "D = predicted Defect, F = predicted Fresh. Green = correct, red = wrong class or "
             "false box, dashed red = tomato not detected.", fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.subplots_adjust(hspace=0.12)
    save(fig, "P2_example_frames.png")


def plot_p3(rows, clfs):
    rs = [r for r in rows if r["mode"] == "pipeline" and r["classifier"] in clfs]
    fig, ax = plt.subplots(figsize=(10, 6))
    offsets = {"baseline": (10, 8), "sara": (10, 6), "ensemble_m2": (10, 8), "belt_ft": (10, -18),
               "joint": (10, 8)}
    for r in rs:
        ens = r["classifier"].startswith("ensemble")
        ax.scatter(r["ms_total"], r["defect_recall"], s=170, color=ORANGE if ens else BLUE,
                   edgecolor="white", linewidth=2, zorder=3)
        dx, dy = offsets.get(r["classifier"], (10, 6))
        ax.annotate(f"{label(r['classifier'], True)}  ({r['defect_recall']:.2f}, {r['ms_total']:.0f} ms)",
                    (r["ms_total"], r["defect_recall"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=12, color=INK, ha="right" if dx < 0 else "left")
    ax.scatter([], [], s=90, color=BLUE, label="1 classifier model")
    ax.scatter([], [], s=90, color=ORANGE, label="5 classifier models")
    ax.set_xlabel("Time per frame on a MacBook Air M2 (ms), detector + classifier")
    ax.set_ylabel("Belt Defect recall")
    ax.set_xlim(0, max(r["ms_total"] for r in rs) * 1.7)
    ax.set_ylim(-0.03, 1.08)
    ax.grid(axis="x", visible=True)
    ax.set_title("P3. Speed vs Defect recall, belt test A (ours)", loc="left", fontsize=16)
    ax.legend(loc="center right")
    save(fig, "P3_speed_vs_recall.png")


def plot_p4(rows, orig, clfs):
    clfs = [c for c in clfs if c in orig]
    x, w = np.arange(len(clfs)), 0.38
    fig, ax = plt.subplots(figsize=(12, 5.6))
    vo = [orig[c]["defect_recall"] for c in clfs]
    vb = [next(r["defect_recall"] for r in rows if r["classifier"] == c and r["mode"] == "pipeline") for c in clfs]
    bar_labels(ax, ax.bar(x - w / 2, vo, w - 0.03, color=BLUE, label="Original test photos (96 Defect)"), "{:.2f}")
    bar_labels(ax, ax.bar(x + w / 2, vb, w - 0.03, color=ORANGE,
                          label=f"Belt test, detector + classifier ({rows[0]['gt_defect']} Defect)"), "{:.2f}")
    ax.set_xticks(x, [label(c) for c in clfs])
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Defect recall")
    ax.set_title("P4. Defect recall on close-up photos vs on the belt", loc="left", fontsize=16)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "P4_original_vs_belt_recall.png")


def save(fig, name):
    path = M.PLOTS_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {path.relative_to(M.PROJECT_DIR)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--detector", default=str(M.DEFAULT_DETECTOR))
    ap.add_argument("--classifiers", nargs="+", default=DEFAULT)
    ap.add_argument("--p2-classifier", default="joint")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--suffix", default="", help="e.g. _sara_testset: writes belt_metrics<suffix>.csv, "
                    "detector_metrics<suffix>.json and skips the plots (see plot_ab.py)")
    args = ap.parse_args()
    name = Path(args.data).name
    paths = {}
    for mode in ("detect", "gt"):
        p = M.RESULTS_DIR / f"pipeline_{mode}_{name}.csv"
        if args.rerun or not p.is_file():
            P.run(args.data, args.detector, args.classifiers, mode)
        paths[mode] = p

    gt = load_gt(args.data)
    pipe, timing = load_preds(paths["detect"])
    gtc, _ = load_preds(paths["gt"])
    det = detector_metrics(args.data, args.detector, pipe, gt)
    (M.RESULTS_DIR / f"detector_metrics{args.suffix}.json").write_text(json.dumps(det, indent=2))
    with open(paths["detect"]) as f:
        thresholds = {r["classifier"]: float(r["threshold"]) for r in csv.DictReader(f)}

    clfs = [c for c in args.classifiers if c in pipe]
    rows = []
    for clf in clfs:
        frames_t = list(timing[clf].values())[3:] or list(timing[clf].values())
        det_ms = float(np.mean([t[0] for t in frames_t]))
        cls_ms = float(np.mean([t[1] for t in frames_t]))
        for mode, src, fn in (("pipeline", pipe, score), ("pipeline_center", pipe, score_center),
                              ("gt_crops", gtc, score)):
            rows.append(dict(classifier=clf, name=label(clf, True), mode=mode, threshold=thresholds[clf],
                             **fn(gt, src[clf]),
                             ms_detector=det_ms if mode != "gt_crops" else 0.0,
                             ms_classifier=cls_ms if mode != "gt_crops" else 0.0,
                             ms_total=det_ms + cls_ms if mode != "gt_crops" else 0.0,
                             det_map50=det["map50"], det_map50_95=det["map50_95"],
                             det_recall_iou50=det["recall_iou50_conf025"], data=name))
    with (M.RESULTS_DIR / f"belt_metrics{args.suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  saved results/belt_metrics{args.suffix}.csv")
    orig = original_test(clfs, args.rerun)

    print(f"  detector: mAP50={det['map50']:.3f} mAP50-95={det['map50_95']:.3f} "
          f"recall@IoU0.5={det['recall_iou50_conf025']:.3f}")
    for r in rows:
        print(f"  {r['classifier']:12s} {r['mode']:9s} DefR={r['defect_recall']:.3f} DefP={r['defect_precision']:.3f} "
              f"FA={r['false_alarms']:3d} FreshR={r['fresh_recall']:.3f} ms={r['ms_total']:.1f}")
    for c, r in orig.items():
        print(f"  original test {c:12s} t={r['threshold']:.3f} acc={r['accuracy']:.3f} DefR={r['defect_recall']:.3f} "
              f"FreshR={r['fresh_recall']:.3f} fp={r['fp']} fn={r['fn']}")
    if args.suffix:
        return
    plot_p1(rows, clfs)
    p2 = args.p2_classifier if args.p2_classifier in pipe else max(
        (r for r in rows if r["mode"] == "pipeline"), key=lambda r: r["defect_recall"])["classifier"]
    plot_p2(args.data, gt, pipe[p2], p2)
    plot_p3(rows, clfs)
    plot_p4(rows, orig, clfs)


if __name__ == "__main__":
    main()
