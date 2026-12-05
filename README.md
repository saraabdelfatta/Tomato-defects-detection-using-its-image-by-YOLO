# Tomato Freshness and Defect Detection

[![Website](https://img.shields.io/badge/Website-GitHub%20Pages-red)](https://github.com/saraabdelfatta/Tomato-defects-detection-using-its-image-by-YOLO/tree/website)
[![YOLO](https://img.shields.io/badge/Model-YOLO11n-cls-blue)](https://docs.ultralytics.com/models/yolo11/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)

An offline computer-vision project that explores tomato freshness and defect classification using a YOLO11n-cls model. The project also compares synthetic conveyor scenes and a detect-crop-classify pipeline for belt-style images.

> This is a research prototype. It is not a deployed industrial sorting system.

## Team

- Sara Ali - 900204902
- Abdelrahman Bayoumy - 900223218

## Project website

The project report is a static website located in [`website/team-specific/`](website/team-specific/index.html).

### View locally

From the repository root:

```powershell
python -m http.server 8000
```

Open <http://127.0.0.1:8000/>.

The root page redirects to the project website. You can also open <http://127.0.0.1:8000/team-specific/>.

### Publish with GitHub Pages

1. Open **Settings** in the GitHub repository.
2. Select **Pages**.
3. Set **Source** to **Deploy from a branch**.
4. Select the `website` branch and `/ (root)` folder.
5. Save and wait for GitHub to publish the site.

## Highlights

- **Prepared dataset:** 1,986 images
  - 1,389 training images
  - 297 validation images
  - 300 test images
- **Baseline:** Pretrained YOLO11n-cls fine-tuned for Fresh and Defect classification
- **Baseline test accuracy:** 96.67%
- **Baseline Defect recall:** 95.83%
- **Extended five-model ensemble:** 99.0% accuracy and 97.9% Defect recall on the original test split
- **Synthetic scenes:** 0, 100, 500, and 1,000-scene experiments across three seeds
- **Belt pipeline:** YOLO11n detector followed by tomato crop classification

Detailed images, metrics, methodology, and conclusions are available on the [project website](website/team-specific/index.html).

## Repository structure

```text
.
├── index.html                 # Redirect to the project report
├── website/
│   ├── team-specific/
│   │   ├── index.html         # Main project website
│   │   └── resources/
│   │       └── images/        # Figures and evaluation plots
│   └── vendor/                # Local Bootstrap and jQuery assets
├── milestone2_contribution1/  # Synthetic scaling experiments
├── milestone2_contribution2/  # Defect-recall and threshold experiments
├── milestone3_contribution2/  # Detector and crop-classifier pipeline
├── *.py                       # Data preparation, training, evaluation, and plotting scripts
└── README.md
```

## Dataset

The original dataset has two classes:

| Class | Meaning |
|---|---|
| Fresh | Tomato with no defective region |
| Defect | Rotten or visibly defective tomato |

The original `Rotten` label was renamed to `Defect`. Synthetic scenes are used only with the training split so that the original validation and test images remain independent.

## Training environment

The experiments use:

- Python 3.10 or 3.11
- PyTorch
- Ultralytics YOLO11
- OpenCV
- NumPy

For a fresh Python environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install ultralytics opencv-python Pillow numpy
```

GPU requirements differ by environment. For CUDA support, install the PyTorch build that matches your CUDA driver.

## Running the project

Run experiments from the repository root:

```powershell
python 01_prepare_data.py
python 02_train_baseline.py
python 03_evaluate_baseline.py
```

Additional scripts cover synthetic scene generation, scaling studies, threshold evaluation, detector training, belt-scene evaluation, and plotting. Each contribution folder contains its own detailed documentation.

## Limitations

- Synthetic scenes do not fully represent real conveyor footage.
- The detector was trained on individual-tomato boxes but some independent test labels describe tomato groups.
- A single test split and limited seed counts do not prove generalization.
- The website presents offline research results, not a real-time deployed sorting system.
- Generated datasets and model weights may not be included in Git; consult the contribution README files for setup details.

## References

- [Tomato Maturity Detection and Quality Grading dataset](https://www.kaggle.com/datasets/sujaykapadnis/tomato-maturity-detection-and-quality-grading)
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [PyTorch](https://pytorch.org/)
