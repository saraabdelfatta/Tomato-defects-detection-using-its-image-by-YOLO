# Milestone 3 – Contribution 2 (Abdelrahman): ensemble threshold and belt pipeline

All new work lives in this folder. Existing code, weights and predictions are only read from
their current places (`milestone2_contribution2/`, `milestone2_contribution1/`,
`contribution_2/`, `runs/`).

```bash
cd milestone3_contribution2
PY=../contribution_2/.venv/bin/python
```

## Belt data format (for Sara)

```text
belt_train/                      built from TRAINING-split crops only
├── images/  frame_0000.jpg ...
└── labels/  frame_0000.txt ...  one file per image, same stem (empty file = no tomatoes)
belt_test/                       built from TEST-split crops only
├── images/
└── labels/
```

Each label line describes one tomato in YOLO format, with coordinates normalised to 0–1 by the
image width and height:

```text
<class> <x_center> <y_center> <width> <height>
1 0.412500 0.318750 0.153125 0.204167
```

`class` is 0 for Fresh and 1 for Defect. The box should cover the visible tomato. Validation
images must not be used in either folder. Any image size works; the detector resizes to 640.

## Scripts

| Step | Command | What it does | Output |
|---|---|---|---|
| 0 | `$PY make_standin_belt.py` | Stand-in belt data in the format above, built with the v2 scene generator (milestone2_contribution1). Makes 300 train frames from training crops and 100 test frames from test crops, using single-tomato crops only and mixing Fresh and Defect tomatoes. | `belt_train_standin/`, `belt_test_standin/` |
| 1 | `$PY oof_threshold.py` | Chooses the ensemble's Defect threshold on out-of-fold predictions (the M2 rule), then applies it once to test. | `results/oof_threshold.json`, `results/metrics.csv`, `results/slide_text_task1.md` |
| 2 | `$PY train_detector.py --data <belt_train>` | Trains YOLO11n-detect with `single_cls=True`, imgsz 640, 50 epochs, patience 10, seed 42, batch 8, on MPS. 15 % of belt_train frames are held out for early stopping. | `runs/detector/`, `results/train_detector.json` |
| 3a | `$PY finetune_belt_classifier.py --data <belt_train>` | Fine-tunes the M1 baseline on belt_train crops only. | `runs/belt_classifier/`, `results/belt_classifier.json` |
| 3b | `$PY finetune_joint_classifier.py --data <belt_train>` | Fine-tunes the M1 baseline on belt_train crops plus the original training photos. It early-stops on belt validation crops plus the original validation photos, and chooses the threshold there too. | `runs/joint_classifier/`, `results/joint_classifier.json` |
| 4 | `$PY pipeline.py --data <belt_test>` | Detect, crop (10 % padding), classify. Classifiers: `baseline`, `sara` (`runs/experiment_scaling/N100`), `ensemble_m2` (M2 threshold 0.451), `belt_ft`, `joint`; plus `ensemble` (out-of-fold threshold), which runs only when asked for by name. | `results/pipeline_detect_<name>.csv` |
| 5 | `$PY evaluate_belt.py --data <belt_test>` | Runs step 4 with detector boxes and with ground-truth boxes, and evaluates every classifier on the original test photos. Scores detection, per-tomato classification and speed. | `results/belt_metrics.csv`, `results/original_test_metrics.csv`, `results/detector_metrics.json`, `plots/P1–P4` |
| 6 | `$PY domain_gap_diagnostic.py` | Measures the baseline on the same 30 test Defect cut-outs, changing one thing at a time. | `results/domain_gap_diagnostic.json`, `plots/P5_domain_gap.png` |
| B1 | `$PY adapt_sara_belt.py --src <sara>/belt_test --out belt_test_sara` | Adapter for Sara's belt format (`images/`, `labels_det/`, `labels_cls/`, `tomatoes.csv`). It links her images and copies `labels_cls/` to `labels/`, then checks her two label files and `tomatoes.csv` agree. Her files are not changed. | `belt_test_sara/` |
| B2 | `$PY evaluate_belt.py --data belt_test_sara --suffix _sara_testset` | Steps 4–5 on test set B, without overwriting test set A's results or plots. | `results/belt_metrics_sara_testset.csv`, `results/detector_metrics_sara_testset.json` |
| B3 | `$PY plot_ab.py` | Redraws P1 and P4 with both belt test sets side by side. | `plots/P1`, `plots/P4` |
| control | `$PY train_control_baseline.py` | Retrains the plain M1 baseline on this Mac with the M1 settings (Milestone 2 question). | `runs/control_baseline_mac/`, a row in `results/metrics.csv` |

Plot names (no person names): Baseline = M1 baseline; Synthetic 100 (earlier run) =
`runs/experiment_scaling/N100`; Synthetic 100 (seed 0) = `runs/scaling/n100_seed0`; 5-model ensemble =
fold ensemble at the M2 threshold; Belt fine-tuned = step 3a; Joint fine-tuned = step 3b.

### Test set B: Sara's belt test

Her `belt_test` is not in git; it lives in `../datasets/belt_test` on her machine. It was rebuilt here
with her unmodified script and fixed seed, writing only into this folder:

```bash
mkdir -p milestone3_contribution2/datasets/sara
ln -sfn "$PWD/contribution_2/datasets/tomato" milestone3_contribution2/datasets/sara/tomato
TOMATO_DATASETS="$PWD/milestone3_contribution2/datasets/sara" contribution_2/.venv/bin/python 12_build_belt_testset.py
```

Run these from the project root. The rebuild gives 200 scenes and 915 tomatoes (171 Defect,
744 Fresh). Her README reports 912; her cut-out step depends on the OpenCV version and platform,
so a few crops differ. It is the same generator, with test-split crops only.

### When Sara delivers belt_train / belt_test

```bash
$PY train_detector.py --data /path/to/belt_train --name detector_sara
```

```bash
$PY finetune_belt_classifier.py --data /path/to/belt_train --detector-name detector_sara
```

```bash
$PY finetune_joint_classifier.py --data /path/to/belt_train --detector-name detector_sara
```

```bash
$PY evaluate_belt.py --data /path/to/belt_test --detector runs/detector_sara/weights/best.pt --rerun
```

```bash
$PY domain_gap_diagnostic.py
```

These commands overwrite the stand-in classifier runs, results and plots. Copy `runs/`, `results/` and
`plots/` first if you want to keep the stand-in versions.

## Matching and metrics

- **Matching.** Detector boxes are matched one-to-one to ground-truth boxes at IoU ≥ 0.5,
  highest detector confidence first.
- **Defect recall** is the number of Defect tomatoes that are matched *and* classified Defect,
  divided by all ground-truth Defect tomatoes. A Defect tomato the detector misses counts as a
  missed defect.
- **Defect precision** is the number of correct Defect predictions divided by all boxes
  predicted Defect.
- **False alarms** are boxes predicted Defect that are not a Defect tomato: a Fresh tomato, a
  background box or a duplicate.
- **Perfect boxes (ground truth)** runs every classifier on the ground-truth boxes instead.
  This separates detector errors from classifier errors.
- **Speed** is the mean ms per frame on a MacBook Air M2 (MPS), detector plus classifier,
  skipping the first 3 frames as warm-up. The ensemble runs 5 classifier models per crop.
- **Original test.** The original test split has 96 Defect and 204 Fresh photos. Each
  classifier is scored at its own threshold.

## Results on stand-in data (Dec 2026)

### One classifier for both domains

| Classifier | Threshold | Original test: Acc | Original: Defect R | Original: Fresh R | Belt: Defect R | Belt: false alarms | Belt: Fresh R | ms/frame |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.5 | 0.967 | 0.958 | 0.971 | 0.016 | 0 | 1.000 | 34 |
| Synthetic 100 (earlier run) | 0.5 | 0.983 | 0.979 | 0.985 | 0.149 | 2 | 0.996 | 29 |
| Synthetic 100 (seed 0) | 0.5 | 0.983 | 0.979 | 0.985 | 0.270 | 17 | 0.963 | 29 |
| 5-model ensemble | 0.451 | **0.990** | 0.979 | 0.995 | 0.044 | 0 | 1.000 | 88 |
| Belt fine-tuned | 0.393 | 0.870 | 0.708 | 0.946 | 0.984 | 24 | 0.952 | 29 |
| **Joint fine-tuned** | 0.274 | 0.983 | 0.969 | 0.990 | **0.988** | 26 | 0.950 | 29 |

The belt columns are the full pipeline (detector + classifier) on 100 frames with 708 tomatoes
(248 Defect, 460 Fresh). With perfect boxes the joint classifier gets the same Defect recall
(0.988) with 22 false alarms. Full tables are in `results/original_test_metrics.csv` and
`results/belt_metrics.csv`.

- **Joint fine-tune.** 3,337 training images (1,948 belt crops and 1,389 original photos) and
  607 validation images (310 belt crops and 297 original photos). Started from the M1 baseline
  with the M1 settings; 14.9 min on MPS (30 epochs). The threshold, 0.274, was chosen on the
  combined validation set. There it gives Defect recall 0.980 on belt crops and 0.989 on the
  original photos.
- **Result.** Only the joint classifier works on both domains. On the belt it matches the belt
  specialist (Defect recall 0.988 vs 0.984). On the original photos it stays close to the
  baseline (acc 0.983 vs 0.967, Defect recall 0.969 vs 0.958). The belt-only model drops to
  0.71 Defect recall there.
- **Detector.** Trained on 255 frames in 17.9 min on MPS (batch 8), best epoch 48 of 50. On
  belt_test_standin it scores mAP50 0.995 and mAP50-95 0.988, and finds every tomato at IoU 0.5.
  Pipeline and perfect-box results are almost identical, so the classifier, not the detector,
  decides the belt result.

### Belt test B (independent generator: Sara's belt_test)

The table above is belt test A, made by our own generator. Test set B is Sara's: 200 frames
and 915 tomatoes (171 Defect, 744 Fresh) from test-split crops. It differs from A in a way that
matters: **each box holds a tomato group** (often 2–3 tomatoes) with a patch of the original
pale tabletop still attached, while A has one tomato per box.

| Classifier | Perfect boxes: Defect R | Perfect boxes: false alarms | Perfect boxes: Fresh R | Detector, centre match: Defect R | Detector, centre match: false alarms | Detector, IoU match: Defect R |
|---|---|---|---|---|---|---|
| Baseline | 0.152 | 0 | 1.000 | 0.012 | 0 | 0.012 |
| Synthetic 100 (earlier run) | 0.409 | 3 | 0.996 | 0.117 | 4 | 0.088 |
| Synthetic 100 (seed 0) | 0.515 | 33 | 0.956 | 0.222 | 72 | 0.170 |
| 5-model ensemble | 0.228 | 0 | 1.000 | 0.029 | 0 | 0.023 |
| Belt fine-tuned | 0.901 | 102 | 0.863 | 0.959 | 164 | 0.374 |
| **Joint fine-tuned** | **0.918** | 60 | 0.919 | 0.959 | 276 | 0.415 |

All rows, including precision, are in `results/belt_metrics_sara_testset.csv`.

- **Perfect boxes are the fair classifier comparison on B.** The ranking matches test set A:
  only the two belt-trained classifiers catch most defects, and the joint classifier is best,
  catching 0.918 of Defect groups with 60 false alarms among 744 Fresh. The photo-trained
  models catch 0.15–0.52 (more than on A, probably because the pale tabletop patches make B's
  crops look more like the original photos).
- **The detector was trained on single tomatoes (test set A style).** On B it boxes tomatoes
  one by one (2,071 boxes for 915 labelled groups). That gives mAP50 0.35, mAP50-95 0.16 and
  recall 0.66 at IoU 0.5 against her group boxes. It is a labelling mismatch, not missed
  tomatoes. Under the standard IoU match, Defect groups look missed and correct Defect calls
  inside them count as false alarms.
- **Centre match** assigns each detection to the labelled group containing its centre. A Defect
  group counts as caught if any detection inside it is called Defect. With it, detector + joint
  catches 0.959 of Defect groups, but 276 Fresh groups get at least one Defect call. That
  matches how a sorter would act (reject the group), but it is a looser metric than A's.
- **Fix if B is the target.** Train the detector on Sara's group-style scenes
  (`13_export_synthetic_train_scenes.py`) so its boxes match her labels.

### Why the photo-trained classifiers fail on the belt (P5)

The baseline was measured on the same 30 single-tomato Defect cut-outs from the test split,
changing one thing at a time:

| Setting | Baseline Defect recall |
|---|---|
| Pale background (like the photos), original size | 0.97 |
| Dark background (like the belt) | 0.63 |
| Dark background + belt size (110 px) | 0.27 |
| Full belt frames, perfect boxes (248 Defect tomatoes) | 0.02 |

### Task 1: out-of-fold ensemble threshold (original test split)

| Ensemble threshold | t | Acc | Defect R | Fresh R | False alarms | Missed Defect |
|---|---|---|---|---|---|---|
| M2: chosen on validation | 0.451 | 0.990 | 0.979 | 0.995 | 1 | 2 |
| M3: chosen out-of-fold | 0.045 | 0.937 | 0.990 | 0.912 | 18 | 1 |

On the out-of-fold predictions this threshold gives Defect recall 0.989 and Fresh recall
0.954. It is low because the single-member out-of-fold scores are less confident than the
5-model mean. The rule therefore slides the threshold down to rescue a few hard training
Defects, until Fresh recall reaches the 0.95 floor. Applied to the mean on test, it gains
1 Defect and costs 17 extra false alarms. On the belt (stand-in) it reaches Defect recall 0.29
with 11 false alarms. It is left out of the plots; the M2 threshold is used instead.

**Control (Milestone 2 question).** The baseline retrained on this Mac with the M1 settings
gets acc 0.970, Defect recall 0.979 and Fresh recall 0.966 on the original test set. That is
the same Defect recall as the C1 model (0.979). So C1's Defect-recall gain over the Windows
baseline (0.958) comes from retraining, not from the scenes. What the scenes add is on the
Fresh side: Fresh recall 0.995 vs 0.966, with 1 false alarm instead of 7.

## Plots

| Plot | Message |
|---|---|
| `P1_belt_recall_false_alarms.png` | Belt Defect recall and false alarms per classifier on belt tests A and B: detector (IoU match), detector (centre match), perfect boxes |
| `P2_example_frames.png` | 6 belt test frames with the joint classifier's boxes (green correct, red wrong) |
| `P3_speed_vs_recall.png` | Speed vs belt Defect recall (test A) |
| `P4_original_vs_belt_recall.png` | Defect recall on the original photos vs belt tests A and B (perfect boxes), per classifier |
| `P5_domain_gap.png` | How the baseline's Defect recall falls as the image moves from photo to belt |

## Caveats

- **Optimistic on stand-in data.** The stand-in train and test frames come from the same
  generator. The test tomatoes are different photos, but the frames look alike, so the fine-tuned
  classifiers' belt numbers are likely optimistic. Sara's real belt data is the fair test.
- **Small test pool.** The stand-in test set reuses a small pool of test crops (127 Fresh,
  30 Defect single-tomato crops), so the same tomatoes appear several times.
- **Joint threshold.** The joint threshold (0.274) is shared by both domains. On the belt it
  costs about 5 % of Fresh tomatoes as false alarms (Fresh recall 0.950).
- **Task 1 approximation.** The out-of-fold threshold is fitted on single-member predictions and
  applied to the 5-model mean.
