"""
Adapter: Sara's belt scene format -> the belt format used here (images/ + labels/).

    python adapt_sara_belt.py                                       # default paths below
    python adapt_sara_belt.py --src /path/to/datasets/belt_test --out belt_test_sara

Sara's format (12_build_belt_testset.py / tomato_scene_lib.build_scenes):
    images/*.jpg
    labels_det/*.txt   YOLO boxes, class 0 = tomato (detector)
    labels_cls/*.txt   YOLO boxes, class 0 = Fresh, 1 = Defect   <- same as our labels/
    tomatoes.csv, scenes.csv, preview/
Her files are not modified: images are symlinked and labels_cls is copied to labels/.
The script checks that labels_cls and labels_det hold the same boxes and that
the per-class counts match tomatoes.csv.

Her belt_test is not in git (it lives in ../datasets/belt_test on her machine). It can be
rebuilt deterministically with her unmodified script, writing only into this folder:
    TOMATO_DATASETS="$PWD/milestone3_contribution2/datasets/sara" python 12_build_belt_testset.py
(with milestone3_contribution2/datasets/sara/tomato -> contribution_2/datasets/tomato).
"""

import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

import m3_common as M

DEFAULT_SRC = M.M3_DIR / "datasets" / "sara" / "belt_test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="Sara's belt folder (images/, labels_cls/, ...)")
    ap.add_argument("--out", default=str(M.M3_DIR / "belt_test_sara"))
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out)
    if not (src / "images").is_dir() or not (src / "labels_cls").is_dir():
        raise FileNotFoundError(f"{src} must contain images/ and labels_cls/")
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()

    counts = Counter()
    for img in sorted((src / "images").glob("*.jpg")):
        cls_lines = (src / "labels_cls" / f"{img.stem}.txt").read_text().split("\n")
        det_lines = (src / "labels_det" / f"{img.stem}.txt").read_text().split("\n")
        cls_boxes = [l.split()[1:] for l in cls_lines if l.strip()]
        det_boxes = [l.split()[1:] for l in det_lines if l.strip()]
        assert cls_boxes == det_boxes, f"labels_cls and labels_det disagree for {img.name}"
        os.symlink(img, out / "images" / img.name)
        shutil.copy2(src / "labels_cls" / f"{img.stem}.txt", out / "labels" / f"{img.stem}.txt")
        counts.update(int(l.split()[0]) for l in cls_lines if l.strip())

    if (src / "tomatoes.csv").is_file():
        with (src / "tomatoes.csv").open() as f:
            csv_counts = Counter(r["class"] for r in csv.DictReader(f))
        assert csv_counts["Fresh"] == counts[0] and csv_counts["Defect"] == counts[1], "count mismatch with tomatoes.csv"
    n = len(list((out / "images").iterdir()))
    print(f"  {out.name}: {n} frames, {counts[0]} Fresh + {counts[1]} Defect boxes (from {src})")


if __name__ == "__main__":
    main()
