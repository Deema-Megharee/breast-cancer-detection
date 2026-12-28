# Binary Classification for Breast Cancer Detection

Machine Learning course project: classifying tumours as **malignant** or **benign** with the
Breast Cancer Wisconsin (Diagnostic) dataset (569 samples, 30 features, bundled with scikit-learn).

Two models, **Logistic Regression** and an **Artificial Neural Network** (`MLPClassifier`, 32-16 hidden units),
are trained in two stages on the same stratified 80/20 train/test split:

1. **Stage 1:** original (imbalanced: 37 % malignant) training data
2. **Stage 2:** training data rebalanced with **SMOTE** (training set only; test set untouched)

## Files

| File | Content |
|---|---|
| `breast_cancer_classification.ipynb` | All code, outputs, plots and the written discussion |
| `breast_cancer_3d.html` | Interactive 3D app that runs the trained models (open it in a browser) |
| `build_3d.py` | Runs the notebook code and rebuilds the 3D page from the trained models |
| `web/` | Page template and the three.js library used by `build_3d.py` |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## Setup

Requires Python 3.9 or newer.

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## How to run

```bash
jupyter notebook breast_cancer_classification.ipynb
```

Then choose **Run → Run All Cells**. The whole notebook runs in under a minute on a laptop,
and no download is needed (the dataset ships with scikit-learn). All random seeds are fixed (`SEED = 42`),
so the results are reproducible.

## The 3D app

Open `breast_cancer_3d.html` in a browser. It needs no server and no Python. It has three tabs, in Arabic or English:

* **Examine a patient:** 3D cells drawn from the patient's measurements. Change any of the 30 measurements and
  all four trained models score the patient again, with the measurements that drove the decision.
* **Patient file:** score a CSV of patients (scikit-learn or Kaggle column names, or the original `wdbc.data`) and
  download the predictions. The file stays on the computer.
* **How it works:** eight 3D steps, from the data to the verdict, each beside its notebook code.

The app uses the notebook's own scaler and weights. The drawing of the cells is illustrative, and the app is a
course project, not a diagnostic tool.

To rebuild the 3D page after changing the notebook:

```bash
python build_3d.py
```

## Notebook structure

1. **Data and preparation:** class balance, feature scale, stratified split, standardisation
2. **Models and evaluation helpers:** pipelines and metrics (positive class = malignant)
3. **Stage 1:** training, test metrics, confusion matrices, overfitting check (train vs test, 5-fold CV)
4. **Stage 2:** SMOTE rebalancing, retraining, and a 10-seed robustness check for the ANN
5. **Comparison:** Stage 1 vs Stage 2 table, metric bar chart, ROC curves
6. **Discussion:** answers to every question in the assignment

## Key results (test set, 114 patients)

| Model | Accuracy | Recall (malignant) | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| S1 Logistic Regression | 0.982 | 0.976 | 0.976 | 0.976 | 0.995 |
| S1 ANN | 0.956 | 0.976 | 0.911 | 0.943 | 0.992 |
| S2 Logistic Regression + SMOTE | 0.965 | 0.976 | 0.932 | 0.954 | 0.995 |
| S2 ANN + SMOTE | 0.956 | 0.976 | 0.911 | 0.943 | 0.993 |

Logistic regression is the best model. The ANN slightly overfits (100 % train accuracy).
SMOTE did not improve test recall, because the imbalance is mild and the classes are well separated.
