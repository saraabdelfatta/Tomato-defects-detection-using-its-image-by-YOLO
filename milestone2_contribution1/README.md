# Milestone 2 – Contribution 1: Synthetic conveyor-belt scenes v2

Do realistic synthetic scenes help the YOLO11n-cls Fresh/Defect classifier, and how many should
be added? This folder extends the M1 pilot (`05_create_synthetic_scenes.py`, 20 scenes) into a
v2 generator, then runs a scaling study with 0 / 100 / 250 / 500 / 1000 scenes.

## Ground rules

- Same leakage-free M1 70/15/15 split (`../contribution_2/datasets/tomato`). Test has 96 Defect and 204 Fresh images.
- Synthetic crops come from **train images only**. Val and test are never touched by the generator, and contain no synthetic images.
- **No tuning on test.** The C1 model is chosen on validation Defect recall, and the C2 threshold is chosen on validation.
- Training settings are the same as M1: yolo11n-cls, imgsz 224, batch 32, 30 epochs, patience 10, seed 42,
  `deterministic=True`, plain cross-entropy, device `mps` with CPU fallback.
- Reused without retraining: the M1 baseline (N = 0) and the M1 pilot weights, which are shown as a separate point.

## How to run

```bash
cd milestone2_contribution1
PY=../contribution_2/.venv/bin/python
```

| # | Command | What it does | Produces |
|---|---|---|---|
| 1 | `$PY step1_scenes_v2.py` | Cuts out tomatoes from train images, makes belt backgrounds, generates 500 Fresh + 500 Defect scenes, and draws plot E0. Takes about 1 min. | `datasets/` (git-ignored), `plots/E0_example_scenes.png` |
| 2 | `$PY step2_train_scaling.py` | 4 training runs: real train + 100 / 250 / 500 / 1000 scenes. Runs that already have `best.pt` are skipped. | `runs/scenes_N/`, `results/preds_scenes_N.csv`, `results/train_scenes_N.json` |
| 3 | `$PY step3_evaluate_scaling.py` | Builds the scaling metrics table, picks the C1 model on validation, and draws plots E and G. | `results/scaling_metrics*.csv`, `results/c1_model.json`, `plots/E_scaling_recall.png`, `plots/G_training_curves.png` |
| 4 | see below | Applies the best C2 setup to the C1 model. | C2's `results/metrics.csv` and plot A gain "+ C1" and "+ C1 + C2" rows |

Step 4, from `milestone2_contribution2/`:

```bash
$PY step6_synthetic.py --weights ../milestone2_contribution1/runs/scenes_<N>/weights/best.pt
```

```bash
$PY evaluate.py
```

`<N>` is the number in `results/c1_model.json`.

## What v2 changes compared with the M1 pilot

| | M1 pilot (`05`) | v2 (`step1_scenes_v2.py`) |
|---|---|---|
| Source images | 30 random train images per class | all 1,389 train images (1,387 usable crops) |
| Cut-out mask | GrabCut from a fixed rectangle | GrabCut seeded by a saturation mask (tomato vs. pale wood/paper), holes filled, specks removed, feathered edge |
| Tomatoes per scene | 5–12, 45–105 px wide | 3–8, 110–210 px wide, randomly rotated and flipped |
| Lighting | none | per-scene brightness/contrast (±25 %), colour temperature (±12 % R/B), per-tomato brightness |
| Shadows | none | soft drop shadow, one light direction per scene |
| Occlusion | uncontrolled overlap | other tomatoes of the same class (each at most 35 % hidden) and belt side rails over the edges |
| Camera effects | none | motion blur (30 %) or Gaussian blur (30 %), sensor noise, JPEG quality 80–95 |
| Backgrounds | 20 from `04` | 30 from `04`'s `create_belt_background()`, with brightness and tint variation |

Each scene contains one class only, as in M1. All tomatoes in a source image stay together in one
crop, so a Defect crop keeps the defective tomato that gave the image its label. The scenes are
nested: the 100-scene set is a subset of the 250-scene set, and so on. Each set is half Fresh,
half Defect.

## Results (test, threshold 0.5 unless noted)

| Scenes added | Acc | Defect P | Defect R | Defect F1 | Fresh R | Fresh F1 |
|---|---|---|---|---|---|---|
| 0 (M1 baseline) | 0.967 | 0.939 | 0.958 | 0.949 | 0.971 | 0.975 |
| 20 (M1 pilot, v1) | 0.970 | 1.000 | 0.906 | 0.951 | 1.000 | 0.978 |
| **100 (C1 model)** | **0.990** | 0.990 | **0.979** | 0.984 | 0.995 | 0.993 |
| 250 | 0.987 | 0.989 | 0.969 | 0.979 | 0.995 | 0.990 |
| 500 | 0.983 | 0.979 | 0.969 | 0.974 | 0.990 | 0.988 |
| 1000 | 0.983 | 0.969 | 0.979 | 0.974 | 0.985 | 0.988 |
| C1 + C2 (val threshold 0.570) | 0.990 | 0.990 | 0.979 | 0.984 | 0.995 | 0.993 |

The 100- and 250-scene runs tie on validation (Defect recall 0.989, Fresh recall 1.000,
accuracy 0.998). The tie-break keeps the smaller set. Training took 50 min for the 4 runs,
plus about 1 min for scene generation and inference.

**Confound:** the M1 baseline was trained on Windows. It early-stopped at epoch 18, with its
best epoch at 8. All v2 runs were trained on this Mac (MPS) and reached their best epochs at 20–24.
Part of the gain over N = 0 may come from the training run itself rather than from the
scenes: the C2 weighted-CE run, also trained on the Mac with no scenes, reached 0.969 Defect
recall. A Mac retrain of the plain baseline would separate the two effects.

## Notes and caveats

- GrabCut uses OpenCV's internal random generator. The crop cache is built once and reused,
  but a rebuild from scratch can differ by a crop or two. Scenes are deterministic given the cache.
- Occlusion can still hide the defect spot of a Defect crop (up to 35 % of a crop can be
  covered). That is label noise, and it can only push the model towards Fresh.
- The pilot was trained with different settings (20 epochs, batch 16, patience 5) on v1 scenes.
  It is plotted as a separate point, not as part of the curve.
- One seed per configuration. One Defect test image is worth 1.04 pp of recall.
