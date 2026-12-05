"""
Step 1: synthetic conveyor-belt scenes, version 2 (extends 05_create_synthetic_scenes.py).

    python step1_scenes_v2.py            # crops + backgrounds + 500 Fresh / 500 Defect scenes + plot E0

What is new compared with the M1 pilot (05_create_synthetic_scenes.py):
  * Cleaner cut-out masks: GrabCut is seeded from a saturation mask (the
    tomatoes are saturated red/orange/green, the wood/paper background is
    pale), then holes are filled, specks removed and the edge feathered.
    All tomatoes in a source image stay in one crop, so the image label
    (Defect if any tomato is defective) still holds for the crop.
  * Random brightness / contrast / colour temperature per scene and per tomato.
  * Soft drop shadows with one light direction per scene.
  * Partial occlusion: by other tomatoes of the same class (each tomato at most
    ~35 % covered) and by belt side rails drawn over the scene edges.
  * Slight motion blur or Gaussian blur, sensor noise and JPEG compression.
  * Belt backgrounds reuse create_belt_background() from 04_create_synthetic_data.py,
    with extra tint and brightness variation.

Leakage: crops come from the TRAIN split only. Val and test are never read.
Scenes are generated independently per index (seed = 42 + index), so the
first N scenes of each class form nested subsets for the scaling study.

Outputs (git-ignored):
    datasets/crop_cache_v2/{Fresh,Defect}/*.png    RGBA crops
    datasets/backgrounds_v2/*.png
    datasets/scenes_v2/{Fresh,Defect}/v2_<class>_<idx>.jpg
    plots/E0_example_scenes.png
"""

import importlib.util
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

import c1_common as K

CLASSES = ("Fresh", "Defect")
SCENES_PER_CLASS = max(K.SCALES) // 2
W, H = 640, 480
N_BACKGROUNDS = 30
MAX_SIDE = 480                 # crops are extracted at this resolution
MIN_TOMATOES, MAX_TOMATOES = 3, 8
TOMATO_WIDTH = (110, 210)      # px in a 640x480 scene (pilot used 45-105)
MAX_OCCLUDED = 0.35


# ------------------------------------------------------------
# 1. Cut-out masks
# ------------------------------------------------------------

def extract_crop(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    s = MAX_SIDE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    thr, _ = cv2.threshold(cv2.GaussianBlur(sat, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, 60)
    seed = ((sat > thr) & (val > 35)).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if seed.mean() < 0.01:
        return None

    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[seed == 1] = cv2.GC_PR_FGD
    gc[cv2.erode(seed, np.ones((15, 15), np.uint8)) == 1] = cv2.GC_FGD
    gc[(sat < 0.5 * thr) & (cv2.dilate(seed, np.ones((25, 25), np.uint8)) == 0)] = cv2.GC_BGD
    border = 4
    gc[:border, :] = gc[-border:, :] = cv2.GC_BGD
    gc[:, :border] = gc[:, -border:] = cv2.GC_BGD
    try:
        cv2.grabCut(img, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)

    # Keep every sizeable blob (several tomatoes may share an image), drop specks.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= 0.15 * areas.max())
    fg = np.isin(lab, keep).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # Fill holes (e.g. pale stem scars or specular highlights).
    flood = fg.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    fg = fg | (1 - flood)

    frac = fg.mean()
    if not 0.02 <= frac <= 0.70:
        return None
    x, y, bw, bh = cv2.boundingRect(fg)
    if bw < 30 or bh < 30:
        return None
    pad = 6
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
    alpha = cv2.GaussianBlur((fg * 255).astype(np.uint8), (0, 0), 1.2)  # feathered edge
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    return rgba[y0:y1, x0:x1]


def _crop_job(args):
    src, dst = args
    if dst.is_file():
        return True
    crop = extract_crop(src)
    return crop is not None and cv2.imwrite(str(dst), crop)


def build_crops():
    jobs = []
    for c in CLASSES:
        (K.CROPS / c).mkdir(parents=True, exist_ok=True)
        srcs = sorted(p for p in (K.DATASET_DIR / "train" / c).iterdir()
                      if p.suffix.lower() in K.C.IMAGE_EXTENSIONS)
        jobs += [(p, K.CROPS / c / f"{p.stem}.png") for p in srcs]
    with Pool(6) as pool:
        ok = pool.map(_crop_job, jobs, chunksize=8)
    crops = {c: sorted((K.CROPS / c).glob("*.png")) for c in CLASSES}
    print(f"  crops: " + ", ".join(f"{c} {len(v)}" for c, v in crops.items()) +
          f"  (rejected {len(ok) - sum(ok)} of {len(ok)} train images)")
    return crops


# ------------------------------------------------------------
# 2. Backgrounds (reuse 04_create_synthetic_data.py)
# ------------------------------------------------------------

def build_backgrounds():
    K.BACKGROUNDS.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("bg04", K.PROJECT_DIR / "04_create_synthetic_data.py")
    bg04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bg04)
    rng = np.random.default_rng(K.SEED)
    for i in range(N_BACKGROUNDS):
        out = K.BACKGROUNDS / f"belt_{i:03d}.png"
        if out.is_file():
            continue
        img = np.asarray(bg04.create_belt_background(K.SEED + i))[:, :, ::-1].astype(np.float32)
        img = img * rng.uniform(0.7, 1.6)                              # darker / lighter belts
        img = img * np.array(rng.uniform(0.85, 1.15, 3), np.float32)  # slight belt tint
        cv2.imwrite(str(out), np.clip(img, 0, 255).astype(np.uint8))
    return sorted(K.BACKGROUNDS.glob("*.png"))


# ------------------------------------------------------------
# 3. Scene composition
# ------------------------------------------------------------

def _prep_crop(crop, width, rng):
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    h, w = crop.shape[:2]
    crop = cv2.resize(crop, (width, max(20, int(h * width / w))), interpolation=cv2.INTER_AREA)
    # Rotate on a padded canvas so corners are not cut.
    h, w = crop.shape[:2]
    d = int(np.ceil(np.hypot(h, w)))
    canvas = np.zeros((d, d, 4), np.uint8)
    canvas[(d - h) // 2:(d - h) // 2 + h, (d - w) // 2:(d - w) // 2 + w] = crop
    M = cv2.getRotationMatrix2D((d / 2, d / 2), rng.uniform(0, 360), 1.0)
    canvas = cv2.warpAffine(canvas, M, (d, d), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(canvas[:, :, 3] > 10)
    canvas = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rgb = canvas[:, :, :3].astype(np.float32) * rng.uniform(0.85, 1.15)  # per-tomato brightness
    return np.clip(rgb, 0, 255), canvas[:, :, 3].astype(np.float32) / 255


def _paste(scene, occ, rgb, a, x, y, shadow_vec, rng):
    """Alpha-blend one tomato (with a soft drop shadow) into scene; update occupancy map."""
    h, w = a.shape
    # Shadow: blurred, offset alpha that darkens the belt.
    # Pad before blurring so the soft edge is not clipped at the crop's bounding box.
    sigma = max(2.0, 0.08 * w)
    p = int(3 * sigma) + 1
    sh = cv2.GaussianBlur(np.pad(a, p), (0, 0), sigma) * rng.uniform(0.35, 0.55)
    ox, oy = x + int(shadow_vec[0] * w) - p, y + int(shadow_vec[1] * h) - p
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(W, ox + sh.shape[1]), min(H, oy + sh.shape[0])
    if x1 > x0 and y1 > y0:
        s = sh[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        scene[y0:y1, x0:x1] *= (1 - s)[:, :, None]
    # Tomato.
    a3 = a[:, :, None]
    scene[y:y + h, x:x + w] = rgb * a3 + scene[y:y + h, x:x + w] * (1 - a3)
    idx = occ["next"]
    occ["map"][y:y + h, x:x + w][a > 0.5] = idx
    occ["area"][idx] = float((a > 0.5).sum())
    occ["next"] += 1


def make_scene(cls, index, crops, backgrounds):
    rng = np.random.default_rng(K.SEED * 100000 + index * 2 + (cls == "Defect"))
    scene = cv2.imread(str(backgrounds[rng.integers(len(backgrounds))])).astype(np.float32)
    scene = cv2.resize(scene, (W, H))
    occ = {"map": np.zeros((H, W), np.int32), "area": {}, "next": 1}
    light = rng.uniform(0, 2 * np.pi)
    shadow_vec = 0.10 * np.array([np.cos(light), np.sin(light)])

    n = rng.integers(MIN_TOMATOES, MAX_TOMATOES + 1)
    pool = crops[cls]
    for _ in range(n):
        crop = cv2.imread(str(pool[rng.integers(len(pool))]), cv2.IMREAD_UNCHANGED)
        rgb, a = _prep_crop(crop, int(rng.integers(*TOMATO_WIDTH)), rng)
        h, w = a.shape
        if h >= H or w >= W:
            continue
        for _try in range(30):
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            # Allow overlap with earlier tomatoes, but never hide more than MAX_OCCLUDED of any of them.
            under = occ["map"][y:y + h, x:x + w][a > 0.5]
            ids, counts = np.unique(under[under > 0], return_counts=True)
            if all(c <= MAX_OCCLUDED * occ["area"][i] for i, c in zip(ids, counts)):
                _paste(scene, occ, rgb, a, x, y, shadow_vec, rng)
                break

    # Belt side rails drawn over the edges (partial occlusion by belt edges).
    if rng.random() < 0.5:
        for top in (True, False):
            if rng.random() < 0.6:
                t = int(rng.integers(18, 45))
                band = np.linspace(60, 130, t)[:, None, None] * rng.uniform(0.8, 1.2)
                if top:
                    scene[:t] = band[::-1]
                else:
                    scene[H - t:] = band

    # Photometric jitter: brightness/contrast, colour temperature.
    scene = scene * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)
    k = rng.uniform(-0.12, 0.12)               # >0 warmer, <0 cooler
    scene[:, :, 2] *= 1 + k                    # R (BGR order)
    scene[:, :, 0] *= 1 - k                    # B
    scene = np.clip(scene, 0, 255).astype(np.uint8)

    # Slight motion blur or Gaussian blur.
    r = rng.random()
    if r < 0.3:
        L = int(rng.integers(5, 12))
        kern = np.zeros((L, L), np.float32)
        kern[L // 2, :] = 1 / L
        kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), rng.uniform(0, 180), 1), (L, L))
        scene = cv2.filter2D(scene, -1, kern / max(kern.sum(), 1e-6))
    elif r < 0.6:
        scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.5, 1.5))
    noise = rng.normal(0, rng.uniform(1, 4), scene.shape)
    scene = np.clip(scene + noise, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 96))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), occ["next"] - 1


def _scene_job(args):
    cls, i, crops, bgs = args
    out = K.SCENES / cls / f"v2_{cls}_{i:04d}.jpg"
    if out.is_file():
        return 0
    img, n = make_scene(cls, i, crops, bgs)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return n


def build_scenes(crops, bgs):
    for c in CLASSES:
        (K.SCENES / c).mkdir(parents=True, exist_ok=True)
    jobs = [(c, i, crops, bgs) for c in CLASSES for i in range(SCENES_PER_CLASS)]
    with Pool(6) as pool:
        counts = [n for n in pool.map(_scene_job, jobs, chunksize=10) if n]
    if counts:
        print(f"  scenes: {len(counts)} new, {np.mean(counts):.1f} tomatoes on average")


# ------------------------------------------------------------
# 4. Plot E0: 2x2 example scenes
# ------------------------------------------------------------

def plot_examples():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picks = [("Fresh", 0), ("Defect", 0), ("Fresh", 3), ("Defect", 5)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (c, i) in zip(axes.flat, picks):
        img = cv2.imread(str(K.SCENES / c / f"v2_{c}_{i:04d}.jpg"))[:, :, ::-1]
        ax.imshow(img)
        ax.set_title(f"{c} scene", fontsize=11, fontweight="bold", color="#0b0b0b")
        ax.axis("off")
    fig.suptitle("E0. Example synthetic conveyor-belt scenes (v2)", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.02, 0.005, "Crops from training images only; one class per scene; lighting, shadows, "
             "occlusion, blur and colour temperature randomised.", fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = K.PLOTS_DIR / "E0_example_scenes.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"  saved {out.relative_to(K.PROJECT_DIR)}")


def main():
    t0 = time.time()
    crops = build_crops()
    bgs = build_backgrounds()
    build_scenes(crops, bgs)
    plot_examples()
    K.log_runtime("generate_scenes_v2", time.time() - t0)
    print(f"  done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
