"""
Task 0: stand-in belt data in Sara's delivery format, so Tasks 2-4 can run now.

    python make_standin_belt.py                         # 300 train + 100 test frames
    python make_standin_belt.py --train 300 --test 100

Reuses the v2 scene generator (milestone2_contribution1/step1_scenes_v2.py):
its cut-out masks, belt backgrounds, rotation, soft shadows, occlusion limit,
belt rails, lighting, colour temperature, blur, noise and JPEG settings.
Differences for detection:
  * Fresh and Defect tomatoes are mixed in one frame (about 35 % Defect).
  * Only single-tomato crops are used, so each box holds exactly one tomato.
  * Each tomato's box is the bounding box of its VISIBLE pixels (after
    occlusion by later tomatoes and rails). Tomatoes less than 40 % visible
    are drawn but not labelled.

Leakage: belt_train_standin uses crops from TRAINING images only (the C1
train-only crop cache). belt_test_standin uses crops cut from TEST images
only, cached in this folder. Validation images are never used.

Output (format described in README.md):
    belt_train_standin/images/*.jpg, labels/*.txt
    belt_test_standin/images/*.jpg,  labels/*.txt
    One label line per tomato: "<cls> <xc> <yc> <w> <h>", cls 0 = Fresh, 1 = Defect.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import m3_common as M
import step1_scenes_v2 as V   # milestone2_contribution1, read-only reuse
import c1_common as K

W, H = V.W, V.H
TOMATO_WIDTH = (70, 150)
N_TOMATOES = (4, 11)
P_DEFECT = 0.35
MIN_VISIBLE = 0.40


def single_blob(path, min_solidity=0.95, max_aspect=1.35):
    """True if the crop holds one tomato: one convex, roughly round blob.
    Touching groups of tomatoes form one blob but are clearly less convex."""
    a = (cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:, :, 3] > 127).astype(np.uint8)
    cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return False
    c = max(cs, key=cv2.contourArea)
    if sum(cv2.contourArea(o) >= 0.15 * cv2.contourArea(c) for o in cs) != 1:
        return False  # two or more separate tomatoes in the crop
    solidity = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
    _, (w, h), _ = cv2.minAreaRect(c)
    return solidity >= min_solidity and max(w, h) / max(min(w, h), 1) <= max_aspect


def crop_pool(split):
    """{0: Fresh crops, 1: Defect crops} for 'train' (reused cache) or 'test' (built here)."""
    pool = {}
    for cls, name in ((0, "Fresh"), (1, "Defect")):
        if split == "train":
            paths = sorted((K.CROPS / name).glob("*.png"))
        else:
            out = M.M3_DIR / "datasets" / "crop_cache_test" / name
            out.mkdir(parents=True, exist_ok=True)
            for src in sorted((K.DATASET_DIR / "test" / name).iterdir()):
                dst = out / f"{src.stem}.png"
                if not dst.is_file():
                    crop = V.extract_crop(src)
                    if crop is not None:
                        cv2.imwrite(str(dst), crop)
            paths = sorted(out.glob("*.png"))
        pool[cls] = [p for p in paths if single_blob(p)]
        if split == "train":
            assert all("_train_" in p.name for p in pool[cls]), "non-train crop in train pool"
        else:
            assert all("_test_" in p.name for p in pool[cls]), "non-test crop in test pool"
    return pool


def make_frame(index, pool, backgrounds, rng):
    scene = cv2.resize(cv2.imread(str(backgrounds[rng.integers(len(backgrounds))])), (W, H)).astype(np.float32)
    occ = {"map": np.zeros((H, W), np.int32), "area": {}, "next": 1}
    light = rng.uniform(0, 2 * np.pi)
    shadow_vec = 0.10 * np.array([np.cos(light), np.sin(light)])
    classes = {}
    for _ in range(rng.integers(N_TOMATOES[0], N_TOMATOES[1] + 1)):
        cls = int(rng.random() < P_DEFECT)
        crops = pool[cls]
        crop = cv2.imread(str(crops[rng.integers(len(crops))]), cv2.IMREAD_UNCHANGED)
        rgb, a = V._prep_crop(crop, int(rng.integers(*TOMATO_WIDTH)), rng)
        h, w = a.shape
        if h >= H or w >= W:
            continue
        for _try in range(30):
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            under = occ["map"][y:y + h, x:x + w][a > 0.5]
            ids, counts = np.unique(under[under > 0], return_counts=True)
            if all(c <= V.MAX_OCCLUDED * occ["area"][i] for i, c in zip(ids, counts)):
                classes[occ["next"]] = cls
                V._paste(scene, occ, rgb, a, x, y, shadow_vec, rng)
                break

    if rng.random() < 0.4:  # belt rails hide the frame edges
        for top in (True, False):
            if rng.random() < 0.6:
                t = int(rng.integers(18, 40))
                band = np.linspace(60, 130, t)[:, None, None] * rng.uniform(0.8, 1.2)
                if top:
                    scene[:t], occ["map"][:t] = band[::-1], 0
                else:
                    scene[H - t:], occ["map"][H - t:] = band, 0

    scene = scene * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    k = rng.uniform(-0.1, 0.1)
    scene[:, :, 2] *= 1 + k
    scene[:, :, 0] *= 1 - k
    scene = np.clip(scene, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.5, 1.2))
    scene = np.clip(scene + rng.normal(0, 2, scene.shape), 0, 255).astype(np.uint8)

    labels = []
    for tid, cls in classes.items():
        ys, xs = np.nonzero(occ["map"] == tid)
        if len(xs) < MIN_VISIBLE * occ["area"][tid] or len(xs) == 0:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        labels.append(f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return scene, labels


def build(split, n, seed_offset):
    out = M.M3_DIR / f"belt_{split}_standin"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    pool = crop_pool(split)
    bgs = sorted(K.BACKGROUNDS.glob("*.png"))
    counts = [0, 0]
    for i in range(n):
        rng = np.random.default_rng(M.SEED * 1000 + seed_offset + i)
        img, labels = make_frame(i, pool, bgs, rng)
        name = f"{split}_{i:04d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / f"{name}.txt").write_text("\n".join(labels) + ("\n" if labels else ""))
        for line in labels:
            counts[int(line[0])] += 1
    print(f"  {out.name}: {n} frames, {counts[0]} Fresh + {counts[1]} Defect tomatoes "
          f"(crop pool: {len(pool[0])} Fresh, {len(pool[1])} Defect)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--test", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    build("train", args.train, 0)
    build("test", args.test, 500000)
    M.log_runtime("make_standin_belt", time.time() - t0)


if __name__ == "__main__":
    main()
