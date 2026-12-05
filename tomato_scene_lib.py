"""
tomato_scene_lib.py  -  shared helpers (NO need to run this file directly).

Used by 12_build_belt_testset.py and 13_export_synthetic_train_scenes.py.

What it does:
  1. Cuts each tomato out of its photo (GrabCut) -> transparent PNG "crop" (cached on disk).
  2. Builds a belt-like background.
  3. Pastes 3-6 tomatoes on it and SAVES the box of every tomato (YOLO format),
     together with the Fresh/Defect label of every tomato.

Leakage rule: crops for a scene set come ONLY from the split you ask for
(test scenes -> test crops, train scenes -> train crops, val scenes -> val crops).
"""
import csv
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- paths
# Assumes the layout from your README:  project/  and  datasets/  are siblings.
# If your datasets folder is somewhere else, set the env var TOMATO_DATASETS
# or edit the DATASETS line below.
PROJECT = Path(__file__).resolve().parent
DATASETS = Path(os.environ.get("TOMATO_DATASETS", PROJECT.parent / "datasets"))
TOMATO = DATASETS / "tomato"                      # has train/ val/ test/ -> Fresh/ Defect/
CROP_CACHE = DATASETS / "tomato_crop_cache_v2"    # new cache, will not touch your old one

CLASS_NAMES = ["Fresh", "Defect"]                 # id 0 = Fresh, id 1 = Defect (in labels_cls)
IMG_SIZE = 640                                    # scene size (YOLO detector default)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_device():
    """Mac -> 'mps', NVIDIA -> 0, otherwise 'cpu'."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return "cpu"


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)


# ---------------------------------------------------------------- 1. crops
def extract_tomato(img_bgr):
    """Return a tight BGRA crop (tomato opaque, background transparent)."""
    h, w = img_bgr.shape[:2]
    s = 300 / max(h, w)
    if s < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img_bgr.shape[:2]

    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * .04), int(h * .04), int(w * .92), int(h * .92))
    try:
        cv2.grabCut(img_bgr, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((h, w), np.uint8)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)       # keep biggest blob only
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(lab == k, 255, 0).astype(np.uint8)

    area = fg.mean() / 255
    if area < 0.10 or area > 0.90:                                # GrabCut failed -> use an ellipse
        fg = np.zeros((h, w), np.uint8)
        cv2.ellipse(fg, (w // 2, h // 2), (int(w * .4), int(h * .4)), 0, 0, 360, 255, -1)

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fg = cv2.erode(fg, np.ones((3, 3), np.uint8))
    fg = cv2.GaussianBlur(fg, (0, 0), 1.2)
    rgba = np.dstack([img_bgr, fg])
    ys, xs = np.where(fg > 30)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def load_crops(split):
    """All crops of one split ('train' / 'val' / 'test'). Cached as PNG."""
    crops = []
    for cls in CLASS_NAMES:
        files = list_images(TOMATO / split / cls)
        for i, p in enumerate(files):
            cp = CROP_CACHE / split / cls / (p.stem + ".png")
            if cp.exists():
                rgba = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED)
            else:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                rgba = extract_tomato(img)
                cp.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cp), rgba)
            crops.append({"rgba": rgba, "cls": cls, "src": f"{split}/{cls}/{p.name}"})
            if (i + 1) % 200 == 0:
                print(f"  [{split}/{cls}] cropped {i + 1}/{len(files)}")
    print(f"Loaded {len(crops)} crops from split '{split}'")
    return crops


# ---------------------------------------------------------------- 2. background
def make_background(rng, size=IMG_SIZE):
    dark = rng.random() < 0.75
    base = rng.integers(40, 110) if dark else rng.integers(150, 210)
    bg = np.full((size, size, 3), base, np.float32) + rng.integers(-10, 10, 3)
    period = float(rng.integers(25, 90))
    wave = np.sin(np.arange(size) / period * 2 * np.pi) * rng.uniform(3, 12)
    bg += wave[:, None, None] if rng.random() < 0.5 else wave[None, :, None]
    bg += rng.normal(0, 4, bg.shape)
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(bg, (0, 0), 1.0)


# ---------------------------------------------------------------- 3. compose
def _rotate_rgba(rgba, angle):
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _prepare(rgba, rng, size_range):
    t = _rotate_rgba(rgba, rng.uniform(0, 360))
    ys, xs = np.where(t[..., 3] > 30)
    t = t[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # tight box after rotation
    target = rng.integers(size_range[0], size_range[1] + 1)
    s = target / max(t.shape[:2])
    t = cv2.resize(t, (max(8, int(t.shape[1] * s)), max(8, int(t.shape[0] * s))), interpolation=cv2.INTER_AREA)
    t = t.copy()
    t[..., :3] = np.clip(t[..., :3].astype(np.float32) * rng.uniform(.75, 1.25), 0, 255).astype(np.uint8)
    return t


def _blend(canvas, rgb, a, x, y):
    H, W = canvas.shape[:2]
    h, w = a.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    sa = a[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    sc = rgb[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (roi * (1 - sa) + sc * sa).astype(np.uint8)


def _paste(canvas, t, x, y):
    alpha = t[..., 3].astype(np.float32) / 255
    shadow = cv2.GaussianBlur(alpha, (0, 0), 5) * 0.4
    _blend(canvas, np.zeros_like(t[..., :3], np.float32), shadow, x + 6, y + 8)
    _blend(canvas, t[..., :3].astype(np.float32), alpha, x, y)


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return ix * iy / max(1, min(area(a), area(b)))


def build_scenes(split, n, out_dir, seed, n_range=(3, 6), size_range=(100, 190), prefix=None):
    """
    Make n scenes from the crops of `split` only.
    Half of the scenes are all-Fresh, half are mixed (45% Defect) -> scene labels stay balanced.
    Writes into out_dir:
        images/       scene jpgs
        labels_det/   YOLO boxes, class 0 = tomato          (for the detector)
        labels_cls/   YOLO boxes, class 0 = Fresh, 1 = Defect (ground truth for evaluation)
        tomatoes.csv  one row per tomato (scene, class, box, source photo)
        scenes.csv    one row per scene (scene label = Defect if ANY tomato is Defect)
    """
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    for sub in ("images", "labels_det", "labels_cls"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    crops = load_crops(split)
    by_cls = {c: [x for x in crops if x["cls"] == c] for c in CLASS_NAMES}
    rng = np.random.default_rng(seed)
    prefix = prefix or f"{split}_scene"
    t_rows, s_rows = [], []

    for i in range(n):
        name = f"{prefix}_{i:05d}"
        p_def = 0.0 if rng.random() < 0.5 else 0.45
        canvas = make_background(rng)
        placed = []
        for _ in range(int(rng.integers(n_range[0], n_range[1] + 1))):
            cls = "Defect" if rng.random() < p_def else "Fresh"
            item = by_cls[cls][int(rng.integers(len(by_cls[cls])))]
            t = _prepare(item["rgba"], rng, size_range)
            h, w = t.shape[:2]
            if w >= IMG_SIZE or h >= IMG_SIZE:
                continue
            for _try in range(40):
                x, y = int(rng.integers(0, IMG_SIZE - w)), int(rng.integers(0, IMG_SIZE - h))
                box = (x, y, x + w, y + h)
                if all(_overlap(box, b["box"]) < 0.08 for b in placed):
                    _paste(canvas, t, x, y)
                    placed.append({"box": box, "cls": cls, "src": item["src"]})
                    break

        canvas = np.clip(canvas.astype(np.float32) * rng.uniform(.85, 1.15) + rng.uniform(-10, 10)
                         + rng.normal(0, rng.uniform(0, 4), canvas.shape), 0, 255).astype(np.uint8)
        if rng.random() < 0.3:
            canvas = cv2.GaussianBlur(canvas, (0, 0), 1.2)
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

        det, cl = [], []
        for k, b in enumerate(placed):
            x1, y1, x2, y2 = b["box"]
            cx, cy, bw, bh = (x1 + x2) / 2 / IMG_SIZE, (y1 + y2) / 2 / IMG_SIZE, (x2 - x1) / IMG_SIZE, (y2 - y1) / IMG_SIZE
            geo = f"{cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            det.append(f"0 {geo}")
            cl.append(f"{CLASS_NAMES.index(b['cls'])} {geo}")
            t_rows.append([name, k, b["cls"], x1, y1, x2, y2, b["src"]])
        (out / "labels_det" / f"{name}.txt").write_text("\n".join(det) + "\n")
        (out / "labels_cls" / f"{name}.txt").write_text("\n".join(cl) + "\n")
        n_def = sum(b["cls"] == "Defect" for b in placed)
        s_rows.append([name, len(placed), n_def, "Defect" if n_def else "Fresh"])
        if (i + 1) % 100 == 0:
            print(f"  scenes: {i + 1}/{n}")

    with open(out / "tomatoes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "idx", "class", "x1", "y1", "x2", "y2", "source_crop"])
        w.writerows(t_rows)
    with open(out / "scenes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "n_tomatoes", "n_defect", "scene_label"])
        w.writerows(s_rows)

    nd = sum(r[2] == "Defect" for r in t_rows)
    print(f"DONE {out}: {n} scenes, {len(t_rows)} tomatoes ({nd} Defect, {len(t_rows) - nd} Fresh)")
    save_preview(out)


def save_preview(out, k=8):
    """Draw boxes on k scenes -> out/preview/ . LOOK AT THESE before trusting the data."""
    out = Path(out)
    (out / "preview").mkdir(exist_ok=True)
    for p in sorted((out / "images").glob("*.jpg"))[:k]:
        img = cv2.imread(str(p))
        for line in (out / "labels_cls" / f"{p.stem}.txt").read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * IMG_SIZE, float(cy) * IMG_SIZE, float(w) * IMG_SIZE, float(h) * IMG_SIZE
            col = (0, 200, 0) if c == "0" else (0, 0, 255)
            cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), col, 2)
            cv2.putText(img, CLASS_NAMES[int(c)], (int(cx - w / 2), int(cy - h / 2) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imwrite(str(out / "preview" / p.name), img)
