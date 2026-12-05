"""
12_build_belt_testset.py   (SARA - task 1)

Builds the belt-style TEST set: ~200 scenes with several tomatoes each,
made ONLY from crops of datasets/tomato/test  (no leakage).

Output: datasets/belt_test/
    images/  labels_det/  labels_cls/  tomatoes.csv  scenes.csv  preview/

Run:  python 12_build_belt_testset.py
"""
import argparse
from tomato_scene_lib import DATASETS, build_scenes

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
args = ap.parse_args()
if args.n <= 0:
    ap.error("--n must be greater than 0")

# split="test" -> crops come from the test folder ONLY. Fixed seed -> same set every time.
build_scenes(split="test", n=args.n, out_dir=DATASETS / "belt_test", seed=2026)
print("Now open datasets/belt_test/preview/ and check the boxes look right.")
