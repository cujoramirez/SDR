"""
config.py — Central configuration for the SDP research pipeline.

All constants, paths, hyperparameter grids, and dataset definitions are
stored here so that no magic numbers appear elsewhere in the codebase.

Author: SDP Research Pipeline
"""

import os
import platform
from pathlib import Path

# ==============================================================================
# Paths — resolved relative to the project root (sdp_research/)
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
JURECZKO_RAW_DIR = RAW_DIR / "jureczko"
AEEEM_RAW_DIR = RAW_DIR / "aeeem"
NASA_RAW_DIR = RAW_DIR / "nasa"
JIT_RAW_DIR = RAW_DIR / "jit"
BUGHUNTER_RAW_DIR = RAW_DIR / "bughunter"
MJ12A_RAW_DIR = RAW_DIR / "mj12a"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
LOG_FILE = PROJECT_ROOT / "results" / "experiment_log.txt"

# Ensure output directories exist at import time
for _d in [PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Reproducibility
# ==============================================================================
RANDOM_STATE: int = 42
CV_FOLDS: int = 10
TEST_SIZE: float = 0.2

# ==============================================================================
# Parallelism — single source of truth for ``n_jobs``
# ==============================================================================
# ``OUTER_N_JOBS`` parallelises the GridSearchCV (one fit per candidate).
# ``MODEL_THREADS`` is read by ``models.py`` and pins each estimator to
# this many internal threads (avoiding oversubscription).
#
# The product ``OUTER_N_JOBS * MODEL_THREADS`` should be ≤ logical cores.
# On Apple Silicon, we leave 2 logical cores free for the OS / Spotlight
# / Time-Machine background work — otherwise CV jobs are paused mid-run
# and runtime variance explodes.
# ==============================================================================

_LOGICAL_CORES = os.cpu_count() or 4
_RESERVE = 2 if platform.system() == "Darwin" else 1
OUTER_N_JOBS: int = int(os.environ.get(
    "SDP_OUTER_N_JOBS", max(1, _LOGICAL_CORES - _RESERVE)
))
# MODEL_THREADS is also read directly by models.py via the env var.
os.environ.setdefault("SDP_MODEL_THREADS", "1")

# ==============================================================================
# Dataset lists
# ==============================================================================
JURECZKO_DATASETS: list[str] = [
    "ant-1.7",
    "camel-1.6",
    "xerces-1.4",
    "log4j-1.2",
    "jedit-4.3",
    "lucene-2.4",
    "xalan-2.7",
    "poi-3.0",
    "velocity-1.6",
]

AEEEM_DATASETS: list[str] = ["equinox", "jdt", "lucene", "mylyn", "pde"]

NASA_DATASETS: list[str] = [
    "CM1",
    "JM1",
    "KC1",
    "KC3",
    "MC2",
    "MW1",
    "PC1",
    "PC3",
    "PC4",
]

# Populated dynamically by download_data.py at first run; kept here so
# experiments are reproducible if the raw dir is wiped.
JIT_DATASETS: list[str] = []        # filled in by downloader
BUGHUNTER_DATASETS: list[str] = []  # filled in by downloader
MJ12A_DATASETS: list[str] = []      # filled in by downloader

# ==============================================================================
# Download URLs — primary source: awsm-research/Large-Defect-Prediction-Benchmark
# ==============================================================================
GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/awsm-research/"
    "Large-Defect-Prediction-Benchmark/main"
)
JURECZKO_URL_TEMPLATE = f"{GITHUB_RAW_BASE}/TeraPromise-defect-dataset/ck/{{name}}.csv"
AEEEM_URL_TEMPLATE = f"{GITHUB_RAW_BASE}/AEEEM-defect-dataset/{{name}}.csv"
NASA_URL_TEMPLATE = (
    f"{GITHUB_RAW_BASE}/NASA-defect-dataset/"
    "CleanedData/MDP/D%27%27/{name}.arff"
)

# Liu et al. ISSTA 2021 — JIT-Defects4J / GHPR
# URL is resolved by data/download_data.py at runtime (Task 7); see plan.
JIT_GITHUB_BASE = "https://raw.githubusercontent.com/ZZR0/ISSTA21-JIT-DP/master"

# Ferenc et al. SQJ 2020 — BugHunter Unified Bug Dataset
# Specific URL is resolved by data/download_data.py at runtime (Task 5).
BUGHUNTER_BASE = "https://zenodo.org/record/3693512"

# Madeyski & Jureczko SQJ 2015 — MJ12A / PropProjects
# Specific URL is resolved by data/download_data.py at runtime (Task 6).
MJ12A_BASE = "https://madeyski.e-informatyka.pl/download"

# ==============================================================================
# Metric (feature) group definitions
# ==============================================================================
# These are CANDIDATE column names.  At runtime, each list is intersected
# with the actual columns present in a given dataset (case-insensitive match
# handled by features.py).

SIZE_FEATURES: list[str] = [
    "loc",
    "linesOfCode",
    "numberOfLinesOfCode",
    "numberOfMethods",
    "numberOfAttributes",
    "sloc",
    "TLOC",
    "MLOC",
    "NBD",
    "npm",                  # number of public methods — size proxy (Jureczko)
    "amc",                  # average method complexity — size proxy (Jureczko)
    # NASA PROMISE — line count / size metrics
    "LOC_BLANK",
    "LOC_CODE_AND_COMMENT",
    "LOC_COMMENTS",
    "LOC_EXECUTABLE",
    "LOC_TOTAL",
    "NUMBER_OF_LINES",
    "CALL_PAIRS",
    "PARAMETER_COUNT",
]

STAT_FEATURES: list[str] = [
    # Jureczko CK / QMOOD metrics
    "wmc",
    "dit",
    "noc",
    "cbo",
    "rfc",
    "lcom",
    "lcom3",
    "npm",
    "dam",
    "moa",
    "mfa",
    "cam",
    "ic",
    "cbm",
    "amc",
    "ce",
    "ca",
    "cc",
    "max_cc",
    "avg_cc",
    "cyclomatic_complexity",
    # NASA PROMISE — McCabe / cyclomatic complexity metrics
    "BRANCH_COUNT",
    "CONDITION_COUNT",
    # CYCLOMATIC_COMPLEXITY already covered by cyclomatic_complexity above (case-insensitive)
    # "CYCLOMATIC_COMPLEXITY",
    "CYCLOMATIC_DENSITY",
    "DECISION_COUNT",
    "DECISION_DENSITY",
    "DESIGN_COMPLEXITY",
    "DESIGN_DENSITY",
    "EDGE_COUNT",
    "ESSENTIAL_COMPLEXITY",
    "ESSENTIAL_DENSITY",
    "MAINTENANCE_SEVERITY",
    "MODIFIED_CONDITION_COUNT",
    "MULTIPLE_CONDITION_COUNT",
    "NODE_COUNT",
    "NORMALIZED_CYLOMATIC_COMPLEXITY",
    "PERCENT_COMMENTS",
    # NASA PROMISE — Halstead metrics
    "HALSTEAD_CONTENT",
    "HALSTEAD_DIFFICULTY",
    "HALSTEAD_EFFORT",
    "HALSTEAD_ERROR_EST",
    "HALSTEAD_LENGTH",
    "HALSTEAD_LEVEL",
    "HALSTEAD_PROG_TIME",
    "HALSTEAD_VOLUME",
    "NUM_OPERANDS",
    "NUM_OPERATORS",
    "NUM_UNIQUE_OPERANDS",
    "NUM_UNIQUE_OPERATORS",
]

# Kamei et al. 2013 — 14 commit-level metrics for just-in-time defect prediction.
# These metrics are ORTHOGONAL to SIZE/STAT/PROC and only available on the
# `jit` family. See features.py: only JIT-typed datasets expose this group.
JIT_FEATURES: list[str] = [
    "NS",     # Number of modified subsystems
    "NM",     # Number of modified directories
    "ND",     # Number of modified files
    "LA",     # Lines added
    "LD",     # Lines deleted
    "LT",     # Lines of code total at commit time (effort proxy)
    "AGE",    # Average time interval between last and current change
    "NUC",    # Number of unique changes to modified files
    "EXP",    # Developer experience (number of prior changes)
    "REXP",   # Recent developer experience
    "SEXP",   # Subsystem experience
    "NDEV",   # Number of developers who changed modified files
    "FIX",    # Whether commit is a bug fix
    "ENT",    # Entropy / change scatter
]

PROC_FEATURES: list[str] = [
    # Generic names (community conventions)
    "numberOfRevisions",
    "numberOfBugFixes",
    "numberOfBugsFixes",
    "numberOfAuthors",
    "linesAdded",
    "linesRemoved",
    "codeChurn",
    "churn",
    "changeEntropy",
    "priorDefects",
    "FOUT",
    "MLOC_churn",
    "NOM_churn",
    # AEEEM-specific process metrics (after header cleanup)
    "numberOfVersionsUntil",
    "numberOfFixesUntil",
    "numberOfRefactoringsUntil",
    "numberOfAuthorsUntil",
    "linesAddedUntil",
    "maxLinesAddedUntil",
    "avgLinesAddedUntil",
    "linesRemovedUntil",
    "maxLinesRemovedUntil",
    "avgLinesRemovedUntil",
    "codeChurnUntil",
    "maxCodeChurnUntil",
    "avgCodeChurnUntil",
    "ageWithRespectTo",
    "weightedAgeWithRespectTo",
]

# Candidate target column names (tried in order)
TARGET_COLUMN_CANDIDATES: list[str] = [
    "bug",
    "bugs",
    "defects",
    "defect",        # added — singular form for some JIT datasets
    "defective",     # added — explicit name for some Java datasets
    "problems",
    "class",
    "label",
    "isDefective",
    "isBuggy",
    "buggy",         # added — common JIT/BugHunter form
    "contains_bug",  # added — GHPR target column
    "RealBugs",
]

# ==============================================================================
# Hyperparameter grids (used inside nested GridSearchCV)
# ==============================================================================
LR_PARAM_GRID: dict = {
    "clf__C": [0.01, 0.1, 1.0, 10.0],
    "clf__max_iter": [1000],
    "clf__class_weight": ["balanced"],
}

RF_PARAM_GRID: dict = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [None, 5, 10],
    "clf__min_samples_leaf": [1, 5],
    "clf__class_weight": ["balanced"],
}

GBT_PARAM_GRID: dict = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [3, 5],
    "clf__learning_rate": [0.05, 0.1],
    "clf__subsample": [0.8, 1.0],
    "clf__scale_pos_weight": [1, 5, 10],
}

NB_PARAM_GRID: dict = {
    "clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
}

SVM_PARAM_GRID: dict = {
    "clf__C": [0.1, 1.0, 10.0],
    "clf__kernel": ["rbf"],
    "clf__gamma": ["scale", "auto"],
}

# Singleton grid used in place of SVM_PARAM_GRID when n_train exceeds
# SVM_LARGE_DATASET_THRESHOLD. RBF-kernel SVC is O(n^2) - O(n^3) per
# fit; a 6-point hyperparameter search × 3-fold inner CV × 10 outer
# folds = 180 fits per (dataset, group, model), which on
# BugHunter (elasticsearch 26k, hazelcast 21k) and the large JIT
# projects (qt 24k, openstack 23k, go 19k, gerrit 15k, platform 11k)
# extends a single (dataset, group, model) to >2h of wall clock.
# Falling back to sklearn defaults (C=1.0, gamma='scale') keeps SVM
# in the model matrix while bounding compute. Documented in the
# paper's threats-to-validity.
SVM_PARAM_GRID_LIGHT: dict = {
    "clf__C": [1.0],
    "clf__kernel": ["rbf"],
    "clf__gamma": ["scale"],
}

SVM_LARGE_DATASET_THRESHOLD = int(
    os.environ.get("SDP_SVM_LARGE_DATASET_THRESHOLD", "5000")
)

PARAM_GRIDS: dict[str, dict] = {
    "LR": LR_PARAM_GRID,
    "RF": RF_PARAM_GRID,
    "GBT": GBT_PARAM_GRID,
    "NB": NB_PARAM_GRID,
    "SVM": SVM_PARAM_GRID,
}


def resolve_param_grid(model_name: str, n_train: int) -> dict:
    """
    Return the appropriate GridSearchCV grid for a (model, train-size) pair.

    SVM falls back to the singleton ``SVM_PARAM_GRID_LIGHT`` when
    ``n_train`` exceeds ``SVM_LARGE_DATASET_THRESHOLD`` (default 5000,
    overridable via ``SDP_SVM_LARGE_DATASET_THRESHOLD``). All other
    models always use their full grid.
    """
    if model_name == "SVM" and n_train > SVM_LARGE_DATASET_THRESHOLD:
        return SVM_PARAM_GRID_LIGHT
    return PARAM_GRIDS[model_name]


# TabPFN's attention is O(n^2) in samples; on a 24 GB Apple Silicon
# unified-memory machine the MPS backend OOMs on the larger
# BugHunter/JIT/MJ12A datasets (e.g., elasticsearch 26k, hazelcast 21k,
# qt 24k, openstack 23k). Skip TabPFN entirely above this threshold;
# the remaining 5 baselines (LR/RF/GBT/NB/SVM) still cover those
# datasets. Documented in the paper's threats-to-validity.
TABPFN_LARGE_DATASET_THRESHOLD = int(
    os.environ.get("SDP_TABPFN_LARGE_DATASET_THRESHOLD", "5000")
)


def should_skip_model(model_name: str, n_train: int) -> bool:
    """True iff (model, dataset-size) is excluded for compute/memory reasons."""
    if model_name == "TabPFN" and n_train > TABPFN_LARGE_DATASET_THRESHOLD:
        return True
    return False

# ------------------------------------------------------------------
# Optional GPU baselines (registered at experiment-time when the
# respective SDP_ENABLE_* env flag is set; see models.get_all_pipelines).
# ------------------------------------------------------------------
MLP_PARAM_GRID: dict = {
    "clf__hidden": [32, 64, 128],
    "clf__dropout": [0.0, 0.2, 0.4],
    "clf__lr": [1e-3, 3e-4],
    "clf__epochs": [80],
}
PARAM_GRIDS["MLP"] = MLP_PARAM_GRID

# TabPFN is used zero-shot (no per-dataset gradient training); a
# singleton grid keeps GridSearchCV happy without doing real tuning.
TABPFN_PARAM_GRID: dict = {
    "clf__n_estimators": [4],
}
PARAM_GRIDS["TabPFN"] = TABPFN_PARAM_GRID

# ==============================================================================
# Statistical testing thresholds
# ==============================================================================
ALPHA: float = 0.05

CLIFF_THRESHOLDS: dict[str, float] = {
    "negligible": 0.147,
    "small": 0.330,
    "medium": 0.474,
}

# ==============================================================================
# Logging format
# ==============================================================================
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATEFMT: str = "%Y-%m-%d %H:%M:%S"
