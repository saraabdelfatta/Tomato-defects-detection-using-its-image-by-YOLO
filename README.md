# Tomato Fresh/Defect Classification — ML Project

## 1. Project overview

This project explores automatic image classification of tomatoes into two classes:

- **Fresh**
- **Defect** (the original `Rotten` class was mapped to `Defect` during preparation)

The initial baseline uses a pretrained **Ultralytics YOLO11n-cls** image-classification model fine-tuned on the prepared tomato dataset. Later milestone work adds synthetic-data scaling, defect-recall thresholding, and a YOLO11n detection → crop → classification pipeline evaluated on generated belt scenes and Sara's belt-style test set.

**Important:** this remains an offline research prototype, not a deployed live conveyor sorter. The detector was trained on single-tomato boxes, while Sara's test scenes label tomato groups; the resulting box/label mismatch substantially affects standard detection metrics. See the Milestone 3 section and its README for evaluation details and limitations.

## Sara's belt-test and synthetic-scaling contribution

Sara's implementation adds the following end-to-end workflow:

1. Build a leakage-free belt-style test set from the original test split.
2. Export YOLO detection labels for synthetic training and validation scenes.
3. Train YOLO11n-cls at 0, 100, 500, and 1,000 synthetic scenes with seeds 0, 1, and 2.
4. Evaluate all 12 trained classifiers on the belt test set and the original test set.
5. Plot the belt-test Defect recall, false-alarm rate, and original-test accuracy with mean and standard deviation across seeds.

### Belt-test and scaling artifacts

| Artifact | Location |
|---|---|
| Belt test generator | `12_build_belt_testset.py` |
| Synthetic scene and detector exporter | `13_export_synthetic_train_scenes.py` |
| Three-seed scaling trainer | `14_scaling_study.py` |
| Belt-test evaluator | `15_evaluate_scaling_on_belt.py` |
| Mean and standard-deviation plot generator | `16_plot_E_scaling.py` |
| Shared scene/crop helpers | `tomato_scene_lib.py` |
| Belt-test images and labels | `../datasets/belt_test/` |
| Synthetic training scenes | `../datasets/synthetic_train_scenes/` |
| Synthetic validation scenes | `../datasets/synthetic_val_scenes/` |
| Detector dataset and ZIP | `../datasets/detector_data/`, `../datasets/detector_data.zip` |
| Scaling model runs | `runs/scaling/` |
| Per-model metrics | `results/scaling_results.csv` |
| Final Plot E | `results/plot_E_scaling.png` |

The belt test set contains 200 scenes and 912 tomato instances. It uses test-split crops only, so it has no source-crop overlap with the synthetic training set. The detector export contains 1,000 synthetic training images and 150 synthetic validation images; it is packaged for Abdelrahman's YOLO11n detector work.

The completed 12-run scaling study was evaluated on 912 ground-truth belt crops. The mean belt Defect-recall results across the three seeds were:

| Synthetic scenes | Mean belt Defect recall | Standard deviation |
|---:|---:|---:|
| 0 | 17.2% | 9.0 percentage points |
| 100 | 29.2% | 15.2 percentage points |
| 500 | 33.3% | 14.3 percentage points |
| 1,000 | 32.2% | 8.4 percentage points |

These results are from one belt-test set and three seeds. Run 500 achieved the highest mean belt Defect recall, while 1,000 was slightly lower with less variation. Therefore, 500 scenes is the leading candidate on this completed study, but the result should be reported with its seed spread rather than as a single guaranteed winner.

## Milestones 2 and 3: partner contributions and integrated belt pipeline

The partner's `contribution-2` branch is now included locally. It adds the Milestone 2 synthetic-scaling and defect-recall work, plus a Milestone 3 detector/classifier pipeline. Detailed scripts, commands, results, and caveats are documented in the contribution-specific READMEs:

- [Milestone 2 Contribution 1](milestone2_contribution1/README.md): v2 synthetic-scene generation and classifier scaling at 0, 100, 250, 500, and 1,000 scenes.
- [Milestone 2 Contribution 2](milestone2_contribution2/README.md): weighted/focal losses, validation and out-of-fold ensemble thresholds, and C1/C2 evaluation.
- [Milestone 3 Contribution 2](milestone3_contribution2/README.md): YOLO11n detection, tomato crop classification, stand-in and Sara belt-test evaluation, thresholding, domain-gap diagnostics, and plots.

### Milestone 2 headline results

On the original 300-image test split, the C1 model trained with 100 v2 synthetic scenes achieved 99.0% accuracy and 97.9% Defect recall. The five-fold C2 ensemble with a validation-selected threshold also achieved 99.0% accuracy and 97.9% Defect recall. These are one fixed test split and one training seed per configuration; consult the M2 READMEs for all rows, confusion counts, and selection details.

### Milestone 3 belt pipeline results

The implemented workflow detects tomatoes, crops each detection with padding, and passes crops to interchangeable classifiers. On the stand-in belt test (100 frames, 708 tomatoes), the joint fine-tuned classifier achieved 98.8% Defect recall with 26 false alarms in the detector pipeline; detector mAP50 was 0.995. These stand-in frames share the training generator and may overstate generalization.

On Sara's independent belt test B (200 scenes, 915 labelled tomato groups in the partner's rebuilt copy), the detector was trained on single tomatoes but evaluated against group boxes. Under strict IoU matching, detector mAP50 was 0.351, mAP50-95 was 0.157, and recall was 0.659. With ground-truth boxes, the joint classifier achieved 91.8% Defect-group recall and 60 false alarms among 744 Fresh groups. The group-vs-single-tomato box mismatch means these numbers should not be interpreted as a like-for-like detector comparison. Centre matching gave 95.9% group recall but also 276 Fresh groups with a Defect call. Training a detector with group-style boxes is needed for a fair end-to-end test.

The M3 out-of-fold threshold was 0.0453. On the original test set it achieved 99.0% Defect recall but reduced Fresh recall to 91.2% (18 false alarms); the M2 validation threshold (0.4508) remains the preferred operating point in the M3 plots. The threshold is based on single-member out-of-fold scores and applied to the five-model mean, so treat it as an experiment, not a final deployment threshold.

The repository includes source code, result tables, plots, training curves, and selected best model weights. Generated training datasets and raw image assets may remain outside Git; follow each contribution README for dataset setup and paths.

## 2. Results from the earlier synthetic-data pilot

Both models were evaluated on the same original test split of 300 images.

| Metric | Baseline | Synthetic-data experiment |
|---|---:|---:|
| Top-1 test accuracy | 96.67% (290/300) | 97.00% (291/300) |
| Defect recall | 95.83% (92/96) | 90.63% (87/96) |
| Fresh recall | 97.06% (198/204) | 100.00% (204/204) |
| Defect images predicted as Fresh | 4 | 9 |
| Fresh images predicted as Defect | 6 | 0 |

The experimental model improved overall test accuracy by one correct prediction, but it missed more Defect tomatoes. Therefore, the 0.33-percentage-point accuracy increase is not enough to conclude that synthetic data improved the system overall. For a sorting application, Defect recall is especially important.

The earlier synthetic-data experiment is a small pilot, not a final result. The separate conveyor-photo pilot results are reported below.

### Conveyor-photo pilot

The pilot contains 10 Fresh and 10 Defect synthetic scenes, with 5–9 class-matched tomato crops per scene. These 20 scenes were added to the training split only; the validation and 300-image test splits are unchanged. Training stopped early after 11 epochs, with the best checkpoint from epoch 6 (97.64% validation accuracy). This is one run with seed 42.

| Test metric | Baseline | Conveyor-photo experiment |
|---|---:|---:|
| Top-1 accuracy | 96.67% (290/300) | 98.00% (294/300) |
| Defect precision | 93.88% | 96.88% |
| Defect recall | 95.83% (92/96) | 96.88% (93/96) |
| Defect F1 | 94.85% | 96.88% |
| Fresh precision | 98.02% | 98.53% |
| Fresh recall | 97.06% (198/204) | 98.53% (201/204) |
| Fresh F1 | 97.54% | 98.53% |
| Defect images predicted as Fresh | 4 | 3 |
| Fresh images predicted as Defect | 6 | 3 |

On this test set, the conveyor-photo model made four more correct predictions overall; among the eight images where predictions differed, six changed from wrong to correct and two changed from correct to wrong. This is an encouraging pilot result, not proof of general improvement: it uses one training seed and a small set of synthetic scenes, and the color-mask crop boundaries remain approximate. The model is still an image classifier, not an individual-tomato detector for a live conveyor.

Detailed test outputs are under `runs/comparison_test_conveyor/`; per-image disagreements and confidence values are under `runs/prediction_analysis_conveyor/`.

### Earlier one-seed synthetic-data scaling and configuration comparison (historical)

This is an earlier one-seed experiment, retained for historical context. Its metrics and model runs are separate from the later Milestone 2 retraining and three-seed belt-test study documented below.

| Test configuration | Models | Accuracy | Defect recall | Fresh recall | Missed Defects | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11 baseline | 1 | 96.67% (290/300) | 95.83% (92/96) | 97.06% (198/204) | 4 | 6 |
| + C1 (N=100 synthetic scenes) | 1 | 98.33% (295/300) | 97.92% (94/96) | 98.53% (201/204) | 2 | 3 |
| + C2 (five-fold ensemble) | 5 | 98.33% (295/300) | 95.83% (92/96) | 99.51% (203/204) | 4 | 1 |
| + C1 + C2 | 6 | 97.00% (291/300) | 97.92% (94/96) | 96.57% (197/204) | 2 | 7 |

The C1 and C2 rows use a 0.5 threshold. The combined C1+C2 threshold (0.125) was selected on validation data. These are results from the available trained models and one fixed test split; they do not establish that the changes generalize across training seeds or datasets. In particular, C2 reduced false alarms but did not improve Defect recall over the baseline, while the combined configuration had more false alarms than C1 alone.

## 3. Repository and dataset layout

The project was developed on Windows. The paths below describe the current development layout; change them if the project is moved to another computer.

```text
project/
├── 01_prepare_data.py
├── 02_train_baseline.py
├── 03_evaluate_baseline.py
├── 05_create_synthetic_scenes.py
├── 06_prepare_experiment_data.py
├── 07_train_synthetic_experiment.py
├── 08_compare_test_results.py
├── 09_analyze_model_predictions.py
├── 10_review_changed_predictions.py
├── 11_analyze_prediction_confidence.py
├── 12_evaluate_test_performance.py
├── 13_build_scaling_datasets.py
├── 14_plot_E_scaling.py
├── 15_train_scaling_runs.py
├── 16_plot_synthetic_examples.py
├── 17_plot_prediction_grid.py
├── 18_evaluate_all_configs.py
├── 19_plot_A_B_updated.py
├── 20_plot_training_curves.py
├── tomato_utils.py
├── milestone2_contribution1/       # synthetic scaling (v2)
├── milestone2_contribution2/       # defect-recall losses and thresholding
├── milestone3_contribution2/       # detector → crop → classifier pipeline
├── assets/
│   └── industrial_conveyor.png
├── README.md
├── .venv/                         # local Python virtual environment
└── runs/                          # generated model weights and reports

datasets/
├── tomato/
│   ├── train/
│   │   ├── Fresh/
│   │   └── Defect/
│   ├── val/
│   │   ├── Fresh/
│   │   └── Defect/
│   └── test/
│       ├── Fresh/
│       └── Defect/
├── synthetic_backgrounds/
├── synthetic_multi_scenes_pilot/
├── tomato_crop_cache/
├── tomato_experiment_v1/
│   ├── train/
│   │   ├── Fresh/
│   │   └── Defect/
│   ├── val/
│   │   ├── Fresh/
│   │   └── Defect/
│   └── test/
│       ├── Fresh/
│       └── Defect/
├── synthetic_conveyor_scenes_pilot/
│   └── train/
│       ├── Fresh/
│       └── Defect/
├── synthetic_scenes_v2/
│   ├── Fresh/
│   └── Defect/
├── tomato_scaling_N100/
├── tomato_scaling_N250/
├── tomato_scaling_N500/
├── tomato_scaling_N1000/
├── tomato_conveyor_crop_cache_v7/
│   ├── Fresh/
│   └── Defect/
└── tomato_conveyor_experiment_v1/
    ├── train/
    │   ├── Fresh/
    │   └── Defect/
    ├── val/
    │   ├── Fresh/
    │   └── Defect/
    └── test/
        ├── Fresh/
        └── Defect/
```

The dataset folders are outside the `project/` directory in the current setup. Some generated folders may not exist if they have been moved or cleaned up.

### Dataset split

The original prepared dataset contains 1,986 images:

| Split | Fresh | Defect | Total |
|---|---:|---:|---:|
| Train | 944 | 445 | 1,389 |
| Validation | 202 | 95 | 297 |
| Test | 204 | 96 | 300 |
| **Total** | **1,350** | **636** | **1,986** |

The original validation and test sets were kept free of synthetic images. The experiment adds synthetic scenes to the training split only. The original test split is used for both models so the comparison is on the same images.

## 4. Python scripts and their purposes

| File | Purpose |
|---|---|
| `01_prepare_data.py` | Organizes the source images into Fresh/Defect train, validation, and test splits. The source `Rotten` class is mapped to `Defect`. It also records a split manifest. |
| `02_train_baseline.py` | Fine-tunes the baseline YOLO11n-cls model on the original prepared training data. |
| `03_evaluate_baseline.py` | Evaluates the baseline model and reports classification metrics on the held-out test set. |
| `05_create_synthetic_scenes.py` | Extracts class-specific tomato groups from training images with a saturation mask and composites them onto `assets/industrial_conveyor.png`. Masks are approximate and must be reviewed. |
| `06_prepare_experiment_data.py` | Builds a separate conveyor experiment dataset with synthetic scenes in training only; validation and test remain original. |
| `07_train_synthetic_experiment.py` | Trains a separate YOLO11n-cls conveyor experiment without overwriting baseline or earlier pilot weights. |
| `08_compare_test_results.py` | Evaluates the baseline and conveyor experiment on the same original test split. |
| `09_analyze_model_predictions.py` | Computes per-class precision, recall, F1-score, confusion matrices, and the list of images where baseline and conveyor-model predictions differ. |
| `10_review_changed_predictions.py` | Creates a contact sheet of disagreement images, showing the actual class and both models' predictions. |
| `11_analyze_prediction_confidence.py` | Compares the predicted class and confidence values for disagreement images and saves a CSV report. |
| `12_evaluate_test_performance.py` | Evaluates the baseline model on the held-out test set, saving per-image Defect probabilities, a confusion matrix, and an ROC curve. |
| `13_build_scaling_datasets.py` | Builds nested training datasets with 100, 250, 500, or 1,000 synthetic scenes; real validation and test images are kept unchanged. |
| `14_plot_E_scaling.py` | Compares the baseline and scaling-run recall on validation data and saves the values used to select the synthetic-data amount. |
| `15_train_scaling_runs.py` | Trains the four scaling datasets using the baseline's image size, batch size, epoch limit, patience, and seed. |
| `16_plot_synthetic_examples.py` | Creates a contact sheet of historical pilot scenes and the larger v2 scenes. |
| `17_plot_prediction_grid.py` | Visualizes all errors and selected correct/borderline test predictions from the five-fold calibrated ensemble. |
| `18_evaluate_all_configs.py` | Selects the synthetic-data amount using validation recall, then compares the baseline, C1, C2, and combined models on the held-out test set. |
| `19_plot_A_B_updated.py` | Creates accuracy/Defect-recall and confusion-matrix plots from the metrics produced by script 18. |
| `20_plot_training_curves.py` | Plots baseline and selected scaling-model training curves. |
| `tomato_utils.py` | Provides shared paths, image listing, inference, metrics, and validation-based scaling-size selection. Importing it does not create output folders. |

## 5. Important output files and folders

The current runs are saved under `project/runs/`.

- Baseline weights: `runs/classify/runs/baseline/weights/best.pt`
- Baseline last checkpoint: `runs/classify/runs/baseline/weights/last.pt`
- Synthetic experiment best weights: `runs/experiment_synthetic/yolo11n_synthetic_pilot/weights/best.pt`
- Conveyor experiment best weights: `runs/experiment_conveyor/yolo11n_conveyor_synthetic_pilot/weights/best.pt`
- Conveyor synthetic scenes: `../datasets/synthetic_conveyor_scenes_pilot/train/`
- Earlier pilot comparison outputs: `runs/comparison_test/`
- Conveyor comparison outputs: `runs/comparison_test_conveyor/`
- Conveyor prediction analysis CSV: `runs/prediction_analysis_conveyor/changed_predictions.csv`
- Conveyor disagreement contact sheet: `runs/prediction_analysis_conveyor/changed_predictions_contact_sheet.jpg`
- Conveyor confidence analysis CSV: `runs/prediction_analysis_conveyor/prediction_confidence.csv`
- Baseline test evaluation: `runs/slide7_baseline/`
- Scaling validation results and plot: `runs/milestone2_plots/plotE_scaling_validation.csv` and `E_synthetic_scaling_validation.png`
- All-configuration test metrics: `runs/milestone2_plots/metrics_all.csv`
- Configuration comparison plots: `runs/milestone2_plots/A_accuracy_defect_recall.png` and `B_confusion_all.png`

Ultralytics may create nested run directories depending on the `project` setting and installed version. If a path is missing, inspect the actual run output printed by the script rather than assuming the folder layout.

## 6. Milestone 1 presentation: what to fill and where to find it

The current slide deck is `../Presentation2.pptx` (relative to this repository). The main incomplete slides are 6–11. Use the following checklist to fill the existing slides; it is not necessary to add every detail if it makes the talk exceed seven minutes.

| Slide | Information to add | Local file or folder to use |
|---|---|---|
| 2 — Problem | A visual example of Fresh and Defect tomatoes, alongside the proposed sorting workflow. Make clear the live conveyor-belt system is the goal, not the current implementation. | `Original Dataset/Fresh/` and `Original Dataset/Rotten/` |
| 4 — Dataset | Dataset source, split sizes, class imbalance, and (optionally) example images. The prepared split has 1,986 images: train 1,389, validation 297, test 300. | `../datasets/tomato/`; examples in `Original Dataset/` |
| 5 — Proposed work | For the original M1 deck, describe the baseline and initial synthetic pilots. Later milestones also implement a synthetic scaling study, calibration work, and an offline detect-crop-classify pipeline; distinguish these from a deployed conveyor sorter. | `05_create_synthetic_scenes.py`–`08_compare_test_results.py`; `milestone2_contribution1/`; `milestone2_contribution2/`; `milestone3_contribution2/` |
| 6 — Baseline progress | Report that YOLO11n-cls was fine-tuned and evaluated offline. Settings: 224-pixel input, batch 32, maximum 30 epochs, patience 10, seed 42. Hardware is not recorded in the run configuration. | `runs/classify/runs/baseline/args.yaml`, `results.csv`, and `results.png` |
| 7 — Initial results | On the original 300-image test set: accuracy 96.67%, Defect recall 95.83%, Fresh recall 97.06%. Add the test confusion matrix and ROC curve. | `runs/slide7_baseline/confusion_matrix_test.png`, `runs/slide7_baseline/roc_curve_test.png`, and `runs/slide7_baseline/test_predictions.csv` |
| 8 — Proposed-solution progress | The M1 slide can retain the conveyor-photo pilot numbers. If presenting later work, include the M3 pipeline and Sara belt-test results, clearly noting the box-format mismatch and that this is offline evaluation, not a live system. | `../datasets/synthetic_conveyor_scenes_pilot/train/`; `milestone3_contribution2/results/`; `milestone3_contribution2/plots/` |
| 9 — Findings | Compare the conveyor model with the baseline using its measured metrics; do not assume the previous pilot's result carries over. | `runs/prediction_analysis_conveyor/changed_predictions_contact_sheet.jpg`, `changed_predictions.csv`, and `prediction_confidence.csv` |
| 10 — Next steps | Add actual dates and owners for remaining experiments and final deliverables. These must be agreed by the team; do not invent them. | Team schedule (not recorded in the current run files) |
| 11 — Team contributions | List each member's actual technical work only. Do not count slide design; the code/history alone cannot establish who personally completed each task. | Confirm responsibilities with each team member |

### Confusion matrix path clarification

The example path `auc/basline.matrix.png` is not present in this project. The baseline **test-set** confusion matrix to use is:

```text
runs/slide7_baseline/confusion_matrix_test.png
```

Other matrices exist, but check their purpose before using them: `runs/classify/runs/baseline/confusion_matrix.png` is a training/validation run plot. The earlier pilot uses `runs/comparison_test/`; the conveyor experiment uses `runs/comparison_test_conveyor/baseline_on_original_test/confusion_matrix.png` and `runs/comparison_test_conveyor/conveyor_on_original_test/confusion_matrix.png`.

### Milestone deliverables and time limit

Submit the completed slides, a recorded presentation of **5–7 minutes**, and be ready for the live presentation of no more than **7 minutes** (the remaining two minutes are reserved for instructor questions/feedback). Rehearse with a timer. The deck should report observed work honestly: this project currently classifies tomato images and is not a deployed detector/sorter for a live conveyor belt.

## 7. Requirements and installation

Use **Python 3.10 or 3.11** as a practical starting point, and use the same Python environment for all scripts. Exact compatibility depends on the installed PyTorch and Ultralytics versions.

### Main libraries

- **ultralytics** — YOLO model loading, training, prediction, and evaluation.
- **torch** — model training and inference backend; normally installed as an Ultralytics dependency.
- **opencv-python** — image loading, resizing, image composition, and contact-sheet generation.
- **numpy** — array and image operations.

The scripts also use Python standard-library modules such as `pathlib`, `csv`, `math`, and `random`; these do not need separate installation. Pandas is not required by the scripts described here.

### Create and activate a virtual environment (Windows PowerShell)

Run these commands from the `project` directory:


If Python 3.11 is not installed, install a compatible Python version first or use an already installed supported version.

### Install libraries

```powershell
python -m pip install ultralytics opencv-python Pillow numpy
```

PyTorch installation can vary by operating system and whether GPU acceleration is needed. The command above normally installs compatible dependencies, but for a CUDA-enabled setup, follow the official PyTorch installation selector and verify the installed configuration.

Check the environment:

```powershell
python --version
python -m pip show ultralytics torch opencv-python Pillow numpy
python -c "import ultralytics, torch, cv2, PIL, numpy; print('Imports successful'); print('Ultralytics:', ultralytics.__version__); print('PyTorch:', torch.__version__)"
```

For reproducibility, record the versions used in the working environment:


## 8. How to run the workflow

Run the scripts from the `project` directory, with `.venv` activated.

```powershell
python 01_prepare_data.py
python 02_train_baseline.py
python 03_evaluate_baseline.py
python 05_create_synthetic_scenes.py
python 06_prepare_experiment_data.py
python 07_train_synthetic_experiment.py
python 08_compare_test_results.py
python 09_analyze_model_predictions.py
python 10_review_changed_predictions.py
python 11_analyze_prediction_confidence.py
python 12_evaluate_test_performance.py
```

**Do not blindly rerun all scripts in order.** Some scripts may refuse to overwrite existing output folders, retrain models, or regenerate datasets. In this workspace, the baseline and both synthetic pilots have already been run; the conveyor experiment's dataset, model, test comparison, and analyses are saved in their separate folders. For a fresh run, use scripts 05–08 for the conveyor experiment and scripts 09–11 for its prediction analysis.

The earlier generated-background pilot is retained as a historical experiment. The current conveyor-photo workflow uses the supplied `assets/industrial_conveyor.png` background directly.

To run the optional scaling experiment, generate and build its separate synthetic datasets first (the existing conveyor pilot contains only 10 scenes per class):

```powershell
python 05_create_synthetic_scenes.py --scenes-per-class 500 --output-dir ..\datasets\synthetic_scenes_v2
python 13_build_scaling_datasets.py
python 15_train_scaling_runs.py
python 14_plot_E_scaling.py
python 16_plot_synthetic_examples.py
python 20_plot_training_curves.py
```

This writes the larger scenes to `../datasets/synthetic_scenes_v2/` without replacing the existing pilot. The generator uses the existing training images and crop cache. Inspect generated scenes before using them in training. Script 14 records validation results used to select the C1 dataset size; the held-out test set is reserved for the final comparison.

Scripts 17–19 also require the five fold-model weights and out-of-fold calibration summary created by `contribution_2/16_train_calibration_folds.py` and `contribution_2/17_out_of_fold_calibration.py`. After the scaling models and calibration files are available, run:

```powershell
python 17_plot_prediction_grid.py
python 18_evaluate_all_configs.py
python 19_plot_A_B_updated.py
```

Script 18 selects the C1 size from script 14's validation results and uses the out-of-fold calibration values for C2. The C1+C2 threshold is selected from validation probabilities; the test set is only used for reporting final metrics. `tomato_utils.py` contains shared functions and does not create its output directory merely by being imported.

If a script reports that a dataset or model path cannot be found, compare the path in the error with the actual folder layout on your machine.

## 9. Methodology

1. Prepare a class-folder dataset with train, validation, and test splits.
2. Train a YOLO11n-cls baseline on the original training images.
3. Evaluate the baseline on the original held-out test set.
4. The earlier pilot generated belt-like backgrounds; those outputs are retained for historical comparison.
5. Composite class-matched tomato crops onto the provided industrial conveyor photo for the new pilot.
6. Add the new synthetic scenes to training only; preserve original validation and test sets.
7. Train a separate conveyor synthetic-data classifier.
8. Evaluate the baseline and conveyor experiment on the same original test images.
9. Inspect per-class errors, disagreement images, confidence values, and the generated scenes.

The conveyor scene-generation step uses a saturation mask, not a trained tomato detector or validated instance-segmentation model. It is tailored to the pale tabletop in these source photos; inspect every generated crop/scene for missing tomato pixels or background fragments before treating the experiment as evidence.

## 10. Limitations and next steps

- The detect-crop-classify workflow is an offline prototype, not a live or deployed conveyor sorter.
- The detector's single-tomato boxes do not match Sara's group-style test labels; retrain with group boxes before drawing detector conclusions from test set B.
- Synthetic scene generation is a small pilot, and crop boundaries are imperfect.
- Small fixed test sets and few seeds limit certainty; report seed spread and avoid treating small differences as proof of improvement.
- The experimental model has lower Defect recall than the baseline, which is important for a sorting use case.
- Confidence scores are not guarantees of correctness and do not prove the cause of an error.
- Test images should not be used to tune a threshold repeatedly; keep them as a final evaluation set.

Recommended future work:

1. Inspect the original dataset's labeling criteria and ambiguous examples.
2. Improve tomato localization and foreground segmentation before compositing.
3. Generate more varied, realistic synthetic scenes while keeping labels unambiguous.
4. Compare several training seeds and report mean and variability.
5. Consider precision-recall curves and threshold selection on validation data, especially if missing a Defect tomato is costly.
6. Train and evaluate the detector with labels that match the target scene (individual tomatoes or tomato groups), then validate on real conveyor imagery.

## 11. References

- Dataset: Tomato Maturity Detection and Quality Grading, Kaggle  
  https://www.kaggle.com/datasets/sujaykapadnis/tomato-maturity-detection-and-quality-grading
- Ultralytics documentation: https://docs.ultralytics.com/
- PyTorch installation guide: https://pytorch.org/get-started/locally/

---
NOTE 
- you will find a text called requirements-lock will have all the instualtion you need.
- there is a folder called otehrs this is a screenshots from the VC in order to track the model.

**Project status:** baseline classification and a small synthetic-data experiment have been completed. The README should be updated whenever paths, dependencies, scripts, or results change.
