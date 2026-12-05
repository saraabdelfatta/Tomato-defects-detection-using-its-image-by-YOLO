"""
13_export_synthetic_train_scenes.py   (SARA - task 2)

Makes the synthetic TRAINING scenes WITH box labels (from train crops only),
plus a small validation scene set (from val crops only) and packs everything
for Abdelrahman's detector.

Output:
  datasets/synthetic_train_scenes/   1000 scenes (pool used by the scaling study)
  datasets/synthetic_val_scenes/     150 scenes
  datasets/detector_data/            images/ labels/ data.yaml   <- zip sent to Abdelrahman
  datasets/detector_data.zip

Run:  python 13_export_synthetic_train_scenes.py
"""
import argparse
import shutil
from tomato_scene_lib import DATASETS, build_scenes

ap = argparse.ArgumentParser()
ap.add_argument("--train-n", type=int, default=1000)
ap.add_argument("--val-n", type=int, default=150)
args = ap.parse_args()
if args.train_n <= 0 or args.val_n <= 0:
    ap.error("--train-n and --val-n must be greater than 0")

TRAIN = DATASETS / "synthetic_train_scenes"
VAL = DATASETS / "synthetic_val_scenes"
DET = DATASETS / "detector_data"

build_scenes(split="train", n=args.train_n, out_dir=TRAIN, seed=1000, prefix="syn_train")
build_scenes(split="val", n=args.val_n, out_dir=VAL, seed=1001, prefix="syn_val")

# ---- detector dataset in the layout YOLO expects
if DET.exists():
    shutil.rmtree(DET)
for split, src in (("train", TRAIN), ("val", VAL)):
    (DET / "images" / split).mkdir(parents=True)
    (DET / "labels" / split).mkdir(parents=True)
    for p in (src / "images").glob("*.jpg"):
        shutil.copy2(p, DET / "images" / split / p.name)
        shutil.copy2(src / "labels_det" / f"{p.stem}.txt", DET / "labels" / split / f"{p.stem}.txt")

(DET / "data.yaml").write_text(
    "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: tomato\n")

shutil.make_archive(str(DATASETS / "detector_data"), "zip", DET)
print(f"\nSEND THIS TO ABDELRAHMAN: {DATASETS / 'detector_data.zip'}")
print("In data.yaml, 'path: .' must be changed to the folder's full path on his machine "
      "(or he runs training from inside detector_data/).")
