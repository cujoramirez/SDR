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
- Python **3.10 – 3.12** (tested on 3.12; the project's lock requires
  ≥ 3.10 because of `pandas 2.2`).
- A C/C++ compiler (Xcode CLT on macOS, MSVC Build Tools on Windows,
  `gcc` on Linux).  XGBoost is the only dependency that requires a
  native toolchain at install time.

### Installation — macOS (Apple Silicon, M1–M5)

The repo is verified to run on Apple Silicon.  Apple's `clang` does
not ship OpenMP, and XGBoost links against `libomp`, so it is a hard
prerequisite.

```bash
# 1. Toolchain (one-time)
xcode-select --install                 # Apple's compiler / linker
/bin/bash -c "$(curl -fsSL \
  https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.12 libomp        # Python + OpenMP for xgboost
# (optional but useful: brew install cmake llvm git-lfs)

# 2. Project venv  (run from sdp_research/ )
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

# 3. Install pinned dependencies (arm64 wheels are picked automatically)
pip install -r requirements.txt

# 4. (Once-off) make XGBoost find libomp at runtime if the link is
#    missing on your machine.  Modern Homebrew normally handles this,
#    but it is harmless to set:
echo 'export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:${DYLD_LIBRARY_PATH:-}"' \
  >> ~/.zshrc && source ~/.zshrc
```

### Installation — Windows (legacy, RTX 3060 host)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
```

### Installation — Linux

```bash
sudo apt-get install -y build-essential libgomp1 python3.12-venv  # Debian/Ubuntu
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Reproducibility / parallelism knobs (cross-platform)

The pipeline reads three environment variables to pin behaviour:

| Variable                | Default                          | What it controls                                  |
|-------------------------|----------------------------------|---------------------------------------------------|
| `SDP_OUTER_N_JOBS`      | `cpu_count() - 2` (Darwin)       | Parallel candidates inside `GridSearchCV`.        |
| `SDP_MODEL_THREADS`     | `1`                              | Threads each estimator may use internally.        |
| `SDP_XGB_DEVICE`        | `cpu`                            | XGBoost device.  `cuda` only on a NVIDIA host.    |
| `SDP_XGB_TREE_METHOD`   | `hist`                           | XGBoost tree builder (`hist` is fastest on CPU).  |

For a **bit-for-bit reproducible** run on macOS:

```bash
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1   # macOS Accelerate (BLAS) cap
export SDP_OUTER_N_JOBS=1
export SDP_MODEL_THREADS=1
```

The seven environment variables above + the pinned `RANDOM_STATE = 42`
inside `src/config.py` are sufficient to reproduce results down to the
last decimal across macOS / Windows / Linux.  When you only care about
a *fast* reproducible-enough run, leave `SDP_OUTER_N_JOBS` at its
default (8 on a 10-core M5) and accept ~1e-6 jitter from joblib's
non-deterministic process scheduler.

---

## Quick start (macOS Apple Silicon)

```bash
# From inside sdp_research/
bash scripts/setup_macos.sh        # idempotent: brew, python@3.12, venv, pip
make all                           # full reproduction (~45-60 min on M5)
```

The `Makefile` is the recommended entry point on every platform — it
captures the canonical environment variables and target ordering.  Run
`make help` to see all targets.  The most useful ones:

| target            | what it does                                              |
|-------------------|-----------------------------------------------------------|
| `make setup-macos`| One-shot Apple-Silicon bootstrap                          |
| `make install`    | `pip install -r requirements.txt` into `.venv`            |
| `make test`       | `pytest tests/ -v`                                        |
| `make wp`         | Within-project experiments                                |
| `make cp`         | In-family Leave-One-Project-Out CP                        |
| `make cfcp`       | Cross-**family** CP (Jureczko↔AEEEM↔NASA), opt-in         |
| `make stats`      | Friedman / Wilcoxon / Cliff's δ tables                    |
| `make shap`       | SHAP beeswarm + cross-dataset heatmap                    |
| `make viz`        | All publication figures + ranking table                   |
| `make all`        | All of the above, in order                                |
| `make reproducible` | Same, but with full BLAS thread caps for bit-exactness  |
| `make gpu-mlp`    | Adds the MPS-backed MLP baseline to the matrix            |
| `make gpu-tabpfn` | Adds the TabPFN v2 foundation-model baseline              |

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

## GPU acceleration on Apple Silicon (opt-in)

XGBoost has no Metal/MPS backend, so the five baseline classifiers run
on the CPU.  On a 10-core M-series chip with `tree_method="hist"` this
is already faster than the same code on a CPU host with an attached
RTX 3060 — for SDP-scale tabular data (≤ 10 k rows) the GPU round-trip
overhead is the bottleneck, not compute.

Two **optional** GPU-accelerated baselines are wired in for novelty:

| Model     | Backend       | Activation flag             | Hyperparameters tuned   |
|-----------|--------------|------------------------------|-------------------------|
| MLP       | PyTorch / MPS | `SDP_ENABLE_MLP=1`           | hidden, dropout, lr     |
| TabPFN v2 | PyTorch / MPS | `SDP_ENABLE_TABPFN=1`        | n_estimators (singleton)|

Enable them by uncommenting the `torch` (and optionally `tabpfn`) lines
in `requirements.txt`, then re-running `pip install -r requirements.txt`
and:

```bash
make gpu-mlp           # adds MLP rows to wp_results_raw.csv / cp_results_raw.csv
make gpu-tabpfn        # adds TabPFN rows
```

Both models share the same `imblearn.Pipeline` (scaler → SMOTE → clf)
as the baselines and emit identical metric columns, so they slot
straight into the existing `stats.py` and `visualizations.py` flow.

## Cross-Family Cross-Project (CFCP) — beyond LOPO

The default `experiments_cp.py` performs Leave-One-Project-Out *within*
each family (Jureczko, AEEEM, NASA).  Setting `SDP_RUN_CFCP=1` (or
running `make cfcp`) additionally trains on every project of family
A and tests on every project of every other family — a strictly harder
generalisation test that probes whether lightweight ML transfers
across metric paradigms (CK ↔ process ↔ Halstead/McCabe).  Output goes
to `results/tables/cfcp_results_raw.csv` with extra columns
`train_family` and `test_family`.

## Effort-aware metrics (Recall@20%LOC + Popt@20%)

Two effort-aware metrics are reported per fold:

* **Recall@20%LOC** — fraction of bugs found inside the cheapest 20% of
  code (by LOC), ranked by predicted probability.  Higher is better.
* **Popt@20%** — `(A_M − A_W) / (A_O − A_W)` where `A_M`, `A_O`, `A_W`
  are the areas under the model / oracle / worst bug-discovery curves
  in `[0, 0.20]` of cumulative LOC (Mende & Koschke 2009; Kamei et al.
  2013).  Popt = 1 means the model matches the perfect ranking on the
  20%-effort budget; 0 means the model is no better than ordering files
  by ascending size.  `NaN` when LOC is unavailable.

Both metrics live in `src/metrics.py` and are emitted as columns
`recall_at_20pct_loc` and `popt_at_20pct` in `wp_results_raw.csv` /
`cp_results_raw.csv`.

## Known Issues & Notes

1. **Jureczko column naming**: The download script automatically cleans identifier columns (`name`, `version`). The target column `bug` is detected and binarised by `TARGET_COLUMN_CANDIDATES` in `config.py`.

2. **AEEEM format**: Raw AEEEM files use semicolons as separators with colons in column names. The download script normalises these to standard CSV format automatically.

3. **AEEEM process metrics**: Process metrics (`PROC` group) are only available in AEEEM datasets. For Jureczko, only `SIZE`, `STAT`, and `ALL` are tested.

4. **SMOTE minimum neighbours**: SMOTE requires `k_neighbors + 1` minority samples. For very small or highly imbalanced folds, SMOTE may fail; such folds are logged and skipped.

5. **Recall@20%LOC**: This effort-aware metric requires a LOC column. It returns `NaN` for datasets/folds where LOC is unavailable.

---

## License

This research pipeline is provided for academic use.  Please cite the relevant dataset papers (listed above) in any publications.
