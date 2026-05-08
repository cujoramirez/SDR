"""
download_data.py — Automated dataset acquisition for SDP research.

Acquisition strategy
--------------------
1. **Jureczko (CK metrics)**: GitHub raw files from
   awsm-research/Large-Defect-Prediction-Benchmark → TeraPromise-defect-dataset/ck/
2. **AEEEM (process metrics)**: Same repository → AEEEM-defect-dataset/

After downloading, a ``data_inventory.csv`` is generated summarising
every dataset with row counts, defect rates, and available metric groups.

Usage
-----
    python data/download_data.py

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
import sys
from io import StringIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Resolve paths relative to *this* file so the script works regardless
# of the caller's working directory.
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AEEEM_DATASETS,
    AEEEM_RAW_DIR,
    AEEEM_URL_TEMPLATE,
    JURECZKO_DATASETS,
    JURECZKO_RAW_DIR,
    JURECZKO_URL_TEMPLATE,
    NASA_DATASETS,
    NASA_RAW_DIR,
    NASA_URL_TEMPLATE,
    PROCESSED_DIR,
    LOG_FORMAT,
    LOG_DATEFMT,
    TARGET_COLUMN_CANDIDATES,
)

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATEFMT,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ==============================================================================
# Jureczko — GitHub raw download (TeraPromise CK metrics)
# ==============================================================================

# Columns to DROP from Jureczko CSVs (identifier / metadata cols)
JURECZKO_DROP_COLS = {"name", "version"}


def download_jureczko_csv(name: str, dest_dir: Path) -> Optional[Path]:
    """
    Download a single Jureczko CK-metric CSV from the
    awsm-research/Large-Defect-Prediction-Benchmark repository.

    The Jureczko CSVs contain CK / QMOOD static metrics plus a ``bug``
    target column (defect count).  Identifier columns (``name``,
    ``version``) are dropped; the ``bug`` column is left as-is for
    later binarisation by the preprocessor.

    Parameters
    ----------
    name : str
        Dataset slug, e.g. ``'ant-1.7'``.
    dest_dir : Path
        Directory to save the cleaned CSV.

    Returns
    -------
    Path or None
        Path to the saved CSV, or ``None`` on failure.
    """
    url = JURECZKO_URL_TEMPLATE.format(name=name)
    try:
        logger.info("Downloading Jureczko %s from GitHub …", name)
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()

        df = pd.read_csv(StringIO(resp.text))

        # Drop identifier columns (name, version — sometimes duplicated)
        cols_to_drop = [c for c in df.columns if c.lower() in JURECZKO_DROP_COLS]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            logger.info("  Dropped id columns: %s", cols_to_drop)

        out_path = dest_dir / f"{name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("  → saved %s  (%d rows, %d cols)", out_path.name, *df.shape)
        return out_path
    except Exception as exc:
        logger.warning("Download failed for Jureczko %s: %s", name, exc)
        return None


def download_all_jureczko() -> list[Path]:
    """Download all Jureczko datasets.  Returns list of saved CSV paths."""
    JURECZKO_RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for name in JURECZKO_DATASETS:
        dest = JURECZKO_RAW_DIR / f"{name}.csv"
        if dest.exists():
            logger.info("Already exists: %s — skipping download.", dest.name)
            saved.append(dest)
            continue

        path = download_jureczko_csv(name, JURECZKO_RAW_DIR)
        if path is not None:
            saved.append(path)

    return saved


# ==============================================================================
# AEEEM — GitHub raw download (process / change metrics)
# ==============================================================================

# Additional target-variant columns to drop (keep only 'bugs')
AEEEM_EXTRA_TARGET_COLS = {
    "nontrivialbugs",
    "majorbugs",
    "criticalbugs",
    "highprioritybugs",
}


def _clean_aeeem_header(col: str) -> str:
    """Strip whitespace and trailing colons from AEEEM column names."""
    return col.strip().rstrip(":")


def download_aeeem_csv(name: str, dest_dir: Path) -> Optional[Path]:
    """
    Download and clean a single AEEEM CSV.

    The raw AEEEM files use ``;`` as a separator and have colons / spaces
    in column names.  This function normalises them to standard CSV with
    clean column names.

    Extra target-variant columns (``nonTrivialBugs``, ``majorBugs``, etc.)
    are dropped, leaving only ``bugs`` as the target.

    Parameters
    ----------
    name : str
        Dataset slug (e.g. ``'equinox'``).
    dest_dir : Path
        Output directory.

    Returns
    -------
    Path or None
    """
    url = AEEEM_URL_TEMPLATE.format(name=name)
    try:
        logger.info("Downloading AEEEM %s from GitHub …", name)
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()

        # AEEEM uses " ; " as separator
        df = pd.read_csv(StringIO(resp.text), sep=r"\s*;\s*", engine="python")

        # Clean column names: strip whitespace and trailing ":"
        df.columns = [_clean_aeeem_header(c) for c in df.columns]

        # Remove empty trailing column that arises from trailing ";"
        empty_cols = [c for c in df.columns if c == "" or c.startswith("Unnamed")]
        if empty_cols:
            df = df.drop(columns=empty_cols)

        # Drop the classname / identifier column
        classname_cols = [c for c in df.columns if c.lower() == "classname"]
        if classname_cols:
            df = df.drop(columns=classname_cols)

        # Drop extra target-variant columns (keep only 'bugs')
        extra = [c for c in df.columns if c.lower() in AEEEM_EXTRA_TARGET_COLS]
        if extra:
            df = df.drop(columns=extra)
            logger.info("  Dropped extra target cols: %s", extra)

        out_path = dest_dir / f"{name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("  → saved %s  (%d rows, %d cols)", out_path.name, *df.shape)
        return out_path
    except Exception as exc:
        logger.warning("Download failed for AEEEM %s: %s", name, exc)
        return None


def download_all_aeeem() -> list[Path]:
    """Download all AEEEM datasets.  Returns list of saved CSV paths."""
    AEEEM_RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for name in AEEEM_DATASETS:
        dest = AEEEM_RAW_DIR / f"{name}.csv"
        if dest.exists():
            logger.info("Already exists: %s — skipping download.", dest.name)
            saved.append(dest)
            continue

        path = download_aeeem_csv(name, AEEEM_RAW_DIR)
        if path is not None:
            saved.append(path)

    return saved

# ==============================================================================
# NASA PROMISE — GitHub raw download (Halstead / McCabe metrics, ARFF format)
# ==============================================================================


def _parse_arff(text: str) -> pd.DataFrame:
    """
    Parse a simple ARFF file into a pandas DataFrame.

    Handles numeric and nominal (``{...}``) attribute types.
    """
    lines = text.strip().split("\n")
    attributes: list[str] = []
    data_start = False
    data_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped.lower().startswith("@relation"):
            continue
        if stripped.lower().startswith("@attribute"):
            # e.g.  @attribute LOC_BLANK numeric
            # or    @attribute Defective {Y,N}
            parts = stripped.split()
            attr_name = parts[1]
            attributes.append(attr_name)
        elif stripped.lower().startswith("@data"):
            data_start = True
        elif data_start:
            data_lines.append(stripped)

    data_text = "\n".join(data_lines)
    df = pd.read_csv(StringIO(data_text), header=None, names=attributes)
    return df


def download_nasa_arff(name: str, dest_dir: Path) -> Optional[Path]:
    """
    Download a single NASA PROMISE ARFF from the D'' (cleaned) directory
    of the awsm-research/Large-Defect-Prediction-Benchmark repository,
    parse the ARFF, and save as CSV.

    The ``Defective`` column (``{Y,N}``) is mapped to ``Defective``
    with values 1 / 0 for consistency with the pipeline's binarisation.

    Parameters
    ----------
    name : str
        Dataset slug in UPPERCASE, e.g. ``'CM1'``.
    dest_dir : Path
        Directory to save the resulting CSV.

    Returns
    -------
    Path or None
        Path to the saved CSV, or ``None`` on failure.
    """
    url = NASA_URL_TEMPLATE.format(name=name)
    try:
        logger.info("Downloading NASA %s from GitHub (ARFF) …", name)
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()

        df = _parse_arff(resp.text)

        # Convert nominal target columns (Y/N) to binary (1/0)
        for col_name in ["Defective", "label"]:
            if col_name in df.columns:
                df[col_name] = df[col_name].map({"Y": 1, "N": 0}).astype(int)

        # Save with lowercase name for consistency
        out_name = name.lower()
        out_path = dest_dir / f"{out_name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("  → saved %s  (%d rows, %d cols)", out_path.name, *df.shape)
        return out_path
    except Exception as exc:
        logger.warning("Download failed for NASA %s: %s", name, exc)
        return None


def download_all_nasa() -> list[Path]:
    """Download all NASA PROMISE datasets.  Returns list of saved CSV paths."""
    NASA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for name in NASA_DATASETS:
        dest = NASA_RAW_DIR / f"{name.lower()}.csv"
        if dest.exists():
            logger.info("Already exists: %s — skipping download.", dest.name)
            saved.append(dest)
            continue

        path = download_nasa_arff(name, NASA_RAW_DIR)
        if path is not None:
            saved.append(path)

    return saved

# ==============================================================================
# Dataset inventory
# ==============================================================================


def _detect_target(df: pd.DataFrame) -> Optional[str]:
    """Detect the target column name (case-insensitive)."""
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in TARGET_COLUMN_CANDIDATES:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def _detect_metric_groups(df: pd.DataFrame, ds_type: str) -> str:
    """Return a string summarising available metric groups."""
    from src.features import get_feature_groups

    target_col = _detect_target(df)
    if target_col is None:
        return "?"
    groups = get_feature_groups(df, ds_type, target_col)
    available = [g for g, cols in groups.items() if cols is not None]
    return ",".join(available)


def build_inventory(
    jureczko_paths: list[Path],
    aeeem_paths: list[Path],
    nasa_paths: Optional[list[Path]] = None,
) -> pd.DataFrame:
    """
    Build a summary DataFrame for all downloaded datasets.

    Columns: dataset_name, source, n_samples, n_features,
             defect_rate, missing_pct, available_metric_groups
    """
    if nasa_paths is None:
        nasa_paths = []
    rows: list[dict] = []

    for path in jureczko_paths:
        try:
            df = pd.read_csv(path)
            target = _detect_target(df)
            defect_rate = np.nan
            if target:
                col = df[target]
                if col.dtype == object or col.dtype.name == "category":
                    binary = (
                        col.astype(str).str.strip().str.lower()
                        .map({"true": 1, "false": 0, "yes": 1, "no": 0,
                              "1": 1, "0": 0})
                        .fillna(0)
                    )
                else:
                    binary = (col.fillna(0).astype(float) > 0).astype(int)
                defect_rate = binary.mean()
            rows.append(
                {
                    "dataset_name": path.stem,
                    "source": "Jureczko (TeraPromise CK)",
                    "n_samples": len(df),
                    "n_features": df.shape[1] - 1,
                    "defect_rate": round(defect_rate, 4),
                    "missing_pct": round(df.isnull().mean().mean() * 100, 4),
                    "available_metric_groups": _detect_metric_groups(df, "jureczko"),
                }
            )
        except Exception as exc:
            logger.warning("Inventory: failed to process %s: %s", path.name, exc)

    for path in aeeem_paths:
        try:
            df = pd.read_csv(path)
            target = _detect_target(df)
            defect_rate = np.nan
            if target:
                col = df[target]
                if col.dtype == object or col.dtype.name == "category":
                    binary = (
                        col.astype(str).str.strip().str.lower()
                        .map({"true": 1, "false": 0, "yes": 1, "no": 0,
                              "1": 1, "0": 0})
                        .fillna(0)
                    )
                else:
                    binary = (col.fillna(0).astype(float) > 0).astype(int)
                defect_rate = binary.mean()
            rows.append(
                {
                    "dataset_name": path.stem,
                    "source": "AEEEM (D'Ambros et al.)",
                    "n_samples": len(df),
                    "n_features": df.shape[1] - 1,
                    "defect_rate": round(defect_rate, 4),
                    "missing_pct": round(df.isnull().mean().mean() * 100, 4),
                    "available_metric_groups": _detect_metric_groups(df, "aeeem"),
                }
            )
        except Exception as exc:
            logger.warning("Inventory: failed to process %s: %s", path.name, exc)

    for path in nasa_paths:
        try:
            df = pd.read_csv(path)
            target = _detect_target(df)
            defect_rate = np.nan
            if target:
                col = df[target]
                if col.dtype == object or col.dtype.name == "category":
                    binary = (
                        col.astype(str).str.strip().str.lower()
                        .map({"true": 1, "false": 0, "yes": 1, "no": 0,
                              "1": 1, "0": 0})
                        .fillna(0)
                    )
                else:
                    binary = (col.fillna(0).astype(float) > 0).astype(int)
                defect_rate = binary.mean()
            rows.append(
                {
                    "dataset_name": path.stem,
                    "source": "NASA (PROMISE)",
                    "n_samples": len(df),
                    "n_features": df.shape[1] - 1,
                    "defect_rate": round(defect_rate, 4),
                    "missing_pct": round(df.isnull().mean().mean() * 100, 4),
                    "available_metric_groups": _detect_metric_groups(df, "nasa"),
                }
            )
        except Exception as exc:
            logger.warning("Inventory: failed to process %s: %s", path.name, exc)

    return pd.DataFrame(rows)


# ==============================================================================
# Main
# ==============================================================================


def main() -> None:
    logger.info("=" * 60)
    logger.info("DATASET DOWNLOAD  started")
    logger.info("=" * 60)

    jureczko_paths = download_all_jureczko()
    aeeem_paths = download_all_aeeem()
    nasa_paths = download_all_nasa()

    total = len(jureczko_paths) + len(aeeem_paths) + len(nasa_paths)
    logger.info("Downloaded %d datasets total.", total)

    if total == 0:
        logger.error(
            "No datasets were downloaded.  Check your internet connection "
            "or the URLs in this script."
        )
        return

    # --- Print summary for each dataset ---
    for path in jureczko_paths + aeeem_paths + nasa_paths:
        try:
            df = pd.read_csv(path)
            target = _detect_target(df)
            logger.info(
                "  %s: shape=%s, target=%s, missing=%.2f%%",
                path.stem,
                df.shape,
                target,
                df.isnull().mean().mean() * 100,
            )
        except Exception:
            pass

    # --- Build and save inventory ---
    inventory = build_inventory(jureczko_paths, aeeem_paths, nasa_paths)
    inv_path = PROCESSED_DIR / "data_inventory.csv"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(inv_path, index=False)
    logger.info("Data inventory → %s", inv_path)
    print("\n" + inventory.to_string(index=False))

    logger.info("=" * 60)
    logger.info("DATASET DOWNLOAD  completed")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
