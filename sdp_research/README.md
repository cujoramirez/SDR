# Software Defect Prediction Research Pipeline

> **Title**: "Predicting Software Defects Using Lightweight Machine Learning on Repository Metrics"

A complete, reproducible research pipeline for Software Defect Prediction (SDP) using lightweight machine learning classifiers on the Jureczko and AEEEM benchmark datasets.

---

## Research Questions

| ID  | Question |
|-----|----------|
| RQ1 | How effectively can lightweight ML models (LR, RF, GBT) predict defect-prone modules using simple repository metrics? |
| RQ2 | Which metric subset (SIZE / STAT / PROC / ALL) yields the highest predictive performance across diverse datasets? |
| RQ3 | Do tree-based ensemble methods significantly outperform Logistic Regression for lightweight defect prediction? |
| RQ4 | How well do models trained on one project generalise to previously unseen projects (cross-project prediction)? |

## Models

| Abbreviation | Model | Rationale |
|---|---|---|
| LR | Logistic Regression | Interpretable linear baseline |
| RF | Random Forest | Robust ensemble, no feature scaling needed |
| GBT | Gradient Boosted Trees (XGBoost) | Typically best performer in tabular tasks |

## Datasets

**Jureczko Collection** (9 Java OSS projects):
ant-1.7, camel-1.6, xerces-1.4, log4j-1.2, jedit-4.3, lucene-2.4, xalan-2.7, poi-3.0, velocity-1.6
— CK metrics + binary defect label.

**AEEEM Collection** (5 Eclipse/Mylyn projects):
EQ (Equinox), JDT, LC (Lucene), ML (Mylyn), PDE
— 61 metrics including process metrics.

---

## Environment Setup

### Prerequisites
- Python 3.9 or later
- pip (or conda)

### Installation

```bash
# 1. Clone or download the sdp_research/ directory

# 2. Create a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Step-by-Step Reproduction Guide

Execute these steps **in order** from the `sdp_research/` directory:

### Step 1 — Download datasets
```bash
python data/download_data.py
```
Downloads Jureczko (CK metrics) and AEEEM (process metrics) datasets from the [awsm-research/Large-Defect-Prediction-Benchmark](https://github.com/awsm-research/Large-Defect-Prediction-Benchmark) GitHub repository.  Generates `data/processed/data_inventory.csv`.

### Step 2 — Run tests (all must pass before experiments)
```bash
python -m pytest tests/ -v
```
Validates preprocessing correctness, metric computation, data-leakage prevention, and reproducibility.

### Step 3 — Within-project experiments
```bash
python -m src.experiments_wp
```
Runs stratified 10-fold CV for every dataset × feature group × model.  Results: `results/tables/wp_results_raw.csv` and `wp_results_summary.csv`.

### Step 4 — Cross-project experiments
```bash
python -m src.experiments_cp
```
Runs Leave-One-Project-Out (LOPO) cross-project prediction.  Results: `results/tables/cp_results_raw.csv`.

### Step 5 — Statistical analysis
```bash
python -m src.stats
```
Generates Wilcoxon signed-rank tests and Cliff's delta for all model/feature-group comparisons.  Results: `results/tables/model_comparison_stats.csv`, `feature_group_stats.csv`, `wp_vs_cp_stats.csv`.

### Step 6 — SHAP explainability
```bash
python -m src.shap_analysis
```
Produces beeswarm plots and a cross-dataset feature importance heatmap for the best-performing model.  Results: `results/figures/shap_*.png`.

### Step 7 — Analysis notebooks
Open the Jupyter notebooks in `notebooks/` for interactive exploration:
```bash
jupyter notebook notebooks/
```

---

## Project Structure

```
sdp_research/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── jureczko/        ← original CSVs (never modified)
│   │   └── aeeem/           ← original CSVs
│   ├── processed/           ← cleaned outputs, data_inventory.csv
│   └── download_data.py     ← automated downloader
│
├── src/
│   ├── __init__.py
│   ├── config.py            ← all constants, paths, hyperparameter grids
│   ├── preprocess.py        ← DatasetLoader + stateful Preprocessor
│   ├── features.py          ← feature group definitions per dataset
│   ├── models.py            ← imblearn pipeline builders (LR/RF/GBT)
│   ├── metrics.py           ← all evaluation metrics + dummy baseline
│   ├── experiments_wp.py    ← within-project stratified k-fold
│   ├── experiments_cp.py    ← cross-project LOPO
│   ├── stats.py             ← Wilcoxon + Cliff's delta
│   └── shap_analysis.py     ← SHAP beeswarm + heatmap
│
├── results/
│   ├── tables/              ← CSV result outputs
│   └── figures/             ← PNG/PDF plots
│
├── notebooks/
│   ├── 00_data_exploration.ipynb
│   ├── 01_wp_results_analysis.ipynb
│   ├── 02_cp_results_analysis.ipynb
│   └── 03_shap_interpretation.ipynb
│
└── tests/
    ├── test_preprocess.py
    ├── test_metrics.py
    └── test_pipeline_no_leakage.py   ← validates no data leakage
```

## Results Directory

| File | Description |
|------|-------------|
| `wp_results_raw.csv` | Per-fold metrics for every WP experiment |
| `wp_results_summary.csv` | Mean ± std per (dataset, feature_group, model) |
| `wp_baseline.csv` | Dummy-classifier baseline metrics |
| `cp_results_raw.csv` | LOPO cross-project results |
| `cp_vs_wp_comparison.csv` | Performance gap analysis |
| `model_comparison_stats.csv` | Wilcoxon + Cliff's delta for RQ3 |
| `feature_group_stats.csv` | Feature group comparison for RQ2 |
| `table1_dataset_summary.csv` | Dataset overview (Table 1 in thesis) |

---

## How to Add a New Dataset

1. Place the CSV in `data/raw/jureczko/` or `data/raw/aeeem/`.
2. Ensure the file has a target column named one of: `bug`, `bugs`, `defects`, `class`, `Defective`, `isDefective`.
3. Add appropriate feature candidate names to `src/config.py` if they use novel column conventions.
4. Re-run `python data/download_data.py` to regenerate the inventory.
5. The experiment scripts will automatically pick up new datasets.

---

## Citations

### Jureczko Datasets
```
M. Jureczko and L. Madeyski, "Towards identifying software project
clusters with regard to defect prediction," in Proc. PROMISE '10, 2010.
Available via: https://github.com/awsm-research/Large-Defect-Prediction-Benchmark
```

### AEEEM Dataset
```
M. D'Ambros, M. Lanza, and R. Robbes, "Evaluating defect prediction
approaches: a benchmark and an extensive comparison," Empirical
Software Engineering, vol. 17, no. 4-5, pp. 531–577, 2012.
Zenodo DOI: 10.5281/zenodo.6342328
```

### Tools
- scikit-learn: Pedregosa et al., JMLR 2011
- XGBoost: Chen & Guestrin, KDD 2016
- SHAP: Lundberg & Lee, NeurIPS 2017
- imbalanced-learn: Lemaître et al., JMLR 2017

---

## Known Issues & Notes

1. **Jureczko column naming**: The download script automatically cleans identifier columns (`name`, `version`). The target column `bug` is detected and binarised by `TARGET_COLUMN_CANDIDATES` in `config.py`.

2. **AEEEM format**: Raw AEEEM files use semicolons as separators with colons in column names. The download script normalises these to standard CSV format automatically.

3. **AEEEM process metrics**: Process metrics (`PROC` group) are only available in AEEEM datasets. For Jureczko, only `SIZE`, `STAT`, and `ALL` are tested.

4. **SMOTE minimum neighbours**: SMOTE requires `k_neighbors + 1` minority samples. For very small or highly imbalanced folds, SMOTE may fail; such folds are logged and skipped.

5. **Recall@20%LOC**: This effort-aware metric requires a LOC column. It returns `NaN` for datasets/folds where LOC is unavailable.

---

## License

This research pipeline is provided for academic use.  Please cite the relevant dataset papers (listed above) in any publications.
