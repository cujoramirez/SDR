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
import re
import sys
import tempfile
import zipfile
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
    JIT_RAW_DIR,
    BUGHUNTER_RAW_DIR,
    MJ12A_RAW_DIR,
    JIT_GITHUB_BASE,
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
# Shared helpers
# ==============================================================================


def _github_api_json(url: str) -> object:
    """Return parsed JSON from a GitHub API endpoint."""
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    return resp.json()


def _strip_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty or unnamed columns from a DataFrame."""
    empty_cols = [
        c
        for c in df.columns
        if not str(c).strip() or str(c).strip().lower().startswith("unnamed")
    ]
    if empty_cols:
        df = df.drop(columns=empty_cols)
    return df


def _drop_columns_case_insensitive(df: pd.DataFrame, drop_cols: set[str]) -> pd.DataFrame:
    """Drop columns if their lowercase names appear in drop_cols."""
    drop_now = [c for c in df.columns if c.strip().lower() in drop_cols]
    if drop_now:
        df = df.drop(columns=drop_now)
        logger.info("  Dropped id columns: %s", drop_now)
    return df


def _rename_target_column(
    df: pd.DataFrame,
    target_name: str,
    candidates: list[str],
) -> pd.DataFrame:
    """Rename the first matching target candidate to target_name."""
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower()
        if key in cols_lower:
            current = cols_lower[key]
            if current != target_name:
                df = df.rename(columns={current: target_name})
            return df
    return df


def _find_column_case_insensitive(columns: list[str], target: str) -> Optional[str]:
    """Return the first column matching target (case-insensitive)."""
    target_lower = target.strip().lower()
    for col in columns:
        if col.strip().lower() == target_lower:
            return col
    return None


# ==============================================================================
# BugHunter (Ferenc et al. SQJ 2020) - Java class-level bug dataset
# ==============================================================================

BUGHUNTER_REPO = "Emre-Kahveci/bughunter-dataset"
BUGHUNTER_REF = "main"
BUGHUNTER_RAW_BASE = f"https://raw.githubusercontent.com/{BUGHUNTER_REPO}/{BUGHUNTER_REF}"
BUGHUNTER_TREE_URL = (
    f"https://api.github.com/repos/{BUGHUNTER_REPO}/git/trees/{BUGHUNTER_REF}?recursive=1"
)

BUGHUNTER_DROP_COLS = {"longname", "name", "parent", "component", "path"}
BUGHUNTER_TARGET_CANDIDATES = [
    "number of bugs",
    "numberofbugs",
    "number_of_bugs",
    "bugs",
    "buggy",
    "bug",
]


def _is_bughunter_class_path(path: str) -> bool:
    parts = Path(path).parts
    return len(parts) == 3 and parts[0] == "data" and parts[2].lower() == "class.csv"


def _filter_bughunter_class_paths(paths: list[str]) -> list[str]:
    """Keep only class-level CSV paths from BugHunter."""
    return sorted([p for p in paths if _is_bughunter_class_path(p)])


def _discover_bughunter_class_paths() -> list[str]:
    """Discover class-level CSV paths from the BugHunter GitHub tree."""
    data = _github_api_json(BUGHUNTER_TREE_URL)
    tree = data.get("tree", []) if isinstance(data, dict) else []
    paths = [item.get("path", "") for item in tree if item.get("type") == "blob"]
    return _filter_bughunter_class_paths(paths)


def download_bughunter_csv(path: str, dest_dir: Path) -> Optional[Path]:
    """Download one BugHunter class-level CSV given a repo-relative path."""
    project = Path(path).parts[1]
    url = f"{BUGHUNTER_RAW_BASE}/{path}"
    try:
        logger.info("Downloading BugHunter %s (class-level) ...", project)
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))

        df.columns = [c.strip() for c in df.columns]
        df = _strip_empty_columns(df)
        df = _drop_columns_case_insensitive(df, BUGHUNTER_DROP_COLS)
        df = _rename_target_column(df, "bug", BUGHUNTER_TARGET_CANDIDATES)

        out_path = dest_dir / f"{project}.csv"
        df.to_csv(out_path, index=False)
        logger.info("  -> saved %s  (%d rows, %d cols)", out_path.name, *df.shape)
        return out_path
    except Exception as exc:
        logger.warning("Download failed for BugHunter %s: %s", project, exc)
        return None


def download_all_bughunter() -> list[Path]:
    """Download all BugHunter class-level datasets."""
    BUGHUNTER_RAW_DIR.mkdir(parents=True, exist_ok=True)
    class_paths = _discover_bughunter_class_paths()
    if not class_paths:
        logger.error("BugHunter: no class-level paths discovered.")
        return []

    saved: list[Path] = []
    for rel_path in class_paths:
        project = Path(rel_path).parts[1]
        dest = BUGHUNTER_RAW_DIR / f"{project}.csv"
        if dest.exists():
            logger.info("Already exists: %s - skipping.", dest.name)
            saved.append(dest)
            continue
        path = download_bughunter_csv(rel_path, BUGHUNTER_RAW_DIR)
        if path is not None:
            saved.append(path)
    return saved


# ==============================================================================
# Madeyski-Jureczko MJ12A (SQJ 2015) - file/class-level with process metrics
# ==============================================================================

MJ12A_ARCHIVE_URL = "https://madeyski.e-informatyka.pl/download/metrics/DatasetsMJ12A.zip"
MJ12A_DROP_COLS = {"name", "project", "version", "release", "class"}
MJ12A_TARGET_CANDIDATES = [
    "bug",
    "bugs",
    "buggy",
    "defect",
    "defects",
    "defective",
    "number of bugs",
]
MJ12A_GENERIC_SHEETS = {"sheet1", "sheet2", "sheet3", "data", "dataset", "sheet"}


def _is_generic_sheet_name(name: str) -> bool:
    return name.strip().lower() in MJ12A_GENERIC_SHEETS


def _excel_slug_from_sheet(path: Path, sheet_name: str) -> str:
    if _is_generic_sheet_name(sheet_name):
        return path.stem.strip()
    return sheet_name.strip()


def _parse_project_and_version(slug: str) -> tuple[str, Optional[tuple[int, ...]]]:
    """Parse 'ant-1.7' -> ('ant', (1, 7))."""
    match = re.match(r"^(.+?)-(\d+(?:\.\d+)*)$", slug)
    if not match:
        return slug, None
    project = match.group(1)
    version_str = match.group(2)
    try:
        version = tuple(int(p) for p in version_str.split("."))
    except ValueError:
        return project, None
    return project, version


def _filter_latest_version(slugs: list[str]) -> list[str]:
    """Keep the highest version per project (avoid version leakage)."""
    by_project: dict[str, list[tuple[Optional[tuple[int, ...]], str]]] = {}
    for slug in slugs:
        project, version = _parse_project_and_version(slug)
        by_project.setdefault(project, []).append((version, slug))

    keep: list[str] = []
    for project, entries in by_project.items():
        versioned = [e for e in entries if e[0] is not None]
        if versioned:
            versioned.sort(key=lambda t: t[0], reverse=True)
            keep.append(versioned[0][1])
        else:
            keep.append(entries[0][1])
    return sorted(keep)


def _collect_mj12a_sources(root: Path) -> dict[str, tuple[Path, Optional[str]]]:
    """Map slug -> (path, sheet_name) for CSV/XLSX sources."""
    sources: dict[str, tuple[Path, Optional[str]]] = {}

    for path in root.rglob("*.csv"):
        slug = path.stem.strip()
        if slug and slug not in sources:
            sources[slug] = (path, None)

    for path in root.rglob("*.xlsx"):
        try:
            xl = pd.ExcelFile(path)
        except Exception as exc:
            logger.warning("MJ12A: failed to read %s: %s", path.name, exc)
            continue
        sheets = xl.sheet_names
        if not sheets:
            continue
        if len(sheets) == 1:
            sheet = sheets[0]
            slug = _excel_slug_from_sheet(path, sheet)
            sources.setdefault(slug, (path, sheet))
            continue

        non_generic = [s for s in sheets if not _is_generic_sheet_name(s)]
        if non_generic:
            for sheet in non_generic:
                slug = sheet.strip()
                if slug and slug not in sources:
                    sources[slug] = (path, sheet)
        else:
            slug = path.stem.strip()
            sources.setdefault(slug, (path, sheets[0]))

    return sources


def _load_mj12a_source(path: Path, sheet_name: Optional[str]) -> Optional[pd.DataFrame]:
    """Load a MJ12A source from CSV or XLSX."""
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        if path.suffix.lower() == ".xlsx":
            return pd.read_excel(path, sheet_name=sheet_name)
    except Exception as exc:
        logger.warning("MJ12A: failed to load %s: %s", path.name, exc)
    return None


def _load_mj12a_txt(path: Path) -> Optional[pd.DataFrame]:
    """Load MJ12A data from the archived TXT format."""
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            header_line = handle.readline().strip()

        raw_cols = [c.strip() for c in header_line.split(";") if c.strip()]
        if raw_cols and "," in raw_cols[0]:
            first = [c.strip() for c in raw_cols[0].split(",") if c.strip()]
            cols = first + raw_cols[1:]
        else:
            cols = raw_cols

        df = pd.read_csv(
            path,
            sep=";",
            header=None,
            skiprows=1,
            names=cols,
            na_values=["-", "?"],
            engine="python",
        )
        return df
    except Exception as exc:
        logger.warning("MJ12A: failed to load TXT %s: %s", path.name, exc)
        return None


def _download_to_file(url: str, dest_path: Path) -> bool:
    """Stream-download a URL to dest_path."""
    try:
        resp = requests.get(url, timeout=300, stream=True)
        resp.raise_for_status()
        with open(dest_path, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        return True
    except Exception as exc:
        logger.warning("Download failed: %s", exc)
        return False


def download_all_mj12a() -> list[Path]:
    """Download MJ12A datasets and keep the latest version per project."""
    MJ12A_RAW_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = tmp_path / "mj12a.zip"
        if not _download_to_file(MJ12A_ARCHIVE_URL, archive_path):
            logger.error("MJ12A download failed from %s", MJ12A_ARCHIVE_URL)
            return []

        extract_root = tmp_path / "mj12a_extract"
        try:
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(extract_root)
        except Exception as exc:
            logger.error("MJ12A unzip failed: %s", exc)
            return []

        sources = _collect_mj12a_sources(extract_root)
        if not sources:
            txt_sources = sorted(extract_root.rglob("*.txt"))
            if not txt_sources:
                logger.error("MJ12A: no sources discovered in archive.")
                return []
            return _download_mj12a_from_txt(txt_sources[0])

        selected = _filter_latest_version(list(sources.keys()))
        logger.info(
            "MJ12A: discovered %d slugs, selected %d after version filter.",
            len(sources),
            len(selected),
        )

        saved: list[Path] = []
        for slug in selected:
            dest = MJ12A_RAW_DIR / f"{slug}.csv"
            if dest.exists():
                saved.append(dest)
                continue

            source = sources.get(slug)
            if source is None:
                logger.warning("MJ12A: missing source for %s", slug)
                continue
            src_path, sheet = source
            df = _load_mj12a_source(src_path, sheet)
            if df is None:
                continue

            df.columns = [c.strip() for c in df.columns]
            df = _strip_empty_columns(df)
            df = _drop_columns_case_insensitive(df, MJ12A_DROP_COLS)
            df = _rename_target_column(df, "bug", MJ12A_TARGET_CANDIDATES)

            df.to_csv(dest, index=False)
            logger.info("  -> saved %s  (%d rows, %d cols)", dest.name, *df.shape)
            saved.append(dest)

        return saved


def _download_mj12a_from_txt(path: Path) -> list[Path]:
    """Parse MJ12A TXT archive into per-project CSVs."""
    df = _load_mj12a_txt(path)
    if df is None or df.empty:
        logger.error("MJ12A: TXT source %s is empty or unreadable.", path.name)
        return []

    df.columns = [c.strip() for c in df.columns]
    project_col = _find_column_case_insensitive(list(df.columns), "project")
    version_col = _find_column_case_insensitive(list(df.columns), "version")

    if not project_col or not version_col:
        logger.error("MJ12A: missing project/version columns in %s.", path.name)
        return []

    df = df.dropna(subset=[project_col, version_col])
    df[project_col] = df[project_col].astype(str).str.strip()
    df[version_col] = df[version_col].astype(str).str.strip()

    groups: dict[str, pd.DataFrame] = {}
    for (project, version), group in df.groupby([project_col, version_col], sort=False):
        if not project or not version:
            continue
        slug = f"{project}-{version}"
        groups[slug] = group

    if not groups:
        logger.error("MJ12A: no project/version groups discovered in %s.", path.name)
        return []

    selected = _filter_latest_version(list(groups.keys()))
    logger.info(
        "MJ12A: discovered %d slugs in %s, selected %d after version filter.",
        len(groups),
        path.name,
        len(selected),
    )

    saved: list[Path] = []
    for slug in selected:
        dest = MJ12A_RAW_DIR / f"{slug}.csv"
        if dest.exists():
            saved.append(dest)
            continue

        group = groups[slug].copy()
        group = _strip_empty_columns(group)
        group = _drop_columns_case_insensitive(group, MJ12A_DROP_COLS)
        group = _rename_target_column(group, "bug", MJ12A_TARGET_CANDIDATES)

        group.to_csv(dest, index=False)
        logger.info("  -> saved %s  (%d rows, %d cols)", dest.name, *group.shape)
        saved.append(dest)

    return saved


# ==============================================================================
# Liu et al. ISSTA 2021 - GHPR (just-in-time / commit-level defect prediction)
# ==============================================================================

JIT_REPO = "ZZR0/ISSTA21-JIT-DP"
JIT_CONTENTS_URL = (
    f"https://api.github.com/repos/{JIT_REPO}/contents/"
    "Data_Extraction/git_base/datasets?ref=master"
)

JIT_DROP_COLS = {"_id", "date", "__"}
JIT_RENAME_MAP = {
    "ns": "NS",
    "nd": "NM",
    "nf": "ND",
    "entrophy": "ENT",
    "la": "LA",
    "ld": "LD",
    "lt": "LT",
    "fix": "FIX",
    "ndev": "NDEV",
    "age": "AGE",
    "nuc": "NUC",
    "exp": "EXP",
    "rexp": "REXP",
    "sexp": "SEXP",
    "bug": "contains_bug",
}


def _rename_columns_case_insensitive(
    df: pd.DataFrame, rename_map: dict[str, str]
) -> pd.DataFrame:
    cols_lower = {c.lower(): c for c in df.columns}
    for src_lower, dst in rename_map.items():
        if src_lower in cols_lower:
            df = df.rename(columns={cols_lower[src_lower]: dst})
    return df


def _discover_jit_projects() -> list[str]:
    data = _github_api_json(JIT_CONTENTS_URL)
    if not isinstance(data, list):
        logger.error("JIT: unexpected listing response from GitHub.")
        return []
    return sorted([item["name"] for item in data if item.get("type") == "dir"])


def download_jit_csv(project: str, dest_dir: Path) -> Optional[Path]:
    """Download one JIT project CSV from ISSTA21-JIT-DP."""
    url = (
        f"{JIT_GITHUB_BASE}/Data_Extraction/git_base/datasets/"
        f"{project}/{project}_k_feature.csv"
    )
    try:
        logger.info("Downloading JIT %s ...", project)
        resp = requests.get(url, timeout=300)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))

        df.columns = [c.strip() for c in df.columns]
        df = _strip_empty_columns(df)
        df = _drop_columns_case_insensitive(df, JIT_DROP_COLS)
        df = _rename_columns_case_insensitive(df, JIT_RENAME_MAP)

        out_path = dest_dir / f"{project}.csv"
        df.to_csv(out_path, index=False)
        logger.info("  -> saved %s  (%d rows, %d cols)", out_path.name, *df.shape)
        return out_path
    except Exception as exc:
        logger.warning("Download failed for JIT %s: %s", project, exc)
        return None


def download_all_jit() -> list[Path]:
    """Download all JIT projects from ISSTA21-JIT-DP."""
    JIT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    projects = _discover_jit_projects()
    if not projects:
        logger.error("JIT: no projects discovered from GitHub.")
        return []

    saved: list[Path] = []
    for project in projects:
        dest = JIT_RAW_DIR / f"{project}.csv"
        if dest.exists():
            logger.info("Already exists: %s - skipping.", dest.name)
            saved.append(dest)
            continue
        path = download_jit_csv(project, JIT_RAW_DIR)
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


def _inventory_row(
    path: Path,
    source_label: str,
    ds_type: str,
    dataset_name: Optional[str] = None,
) -> Optional[dict]:
    """Build one inventory row for a dataset CSV.

    ``dataset_name`` falls back to ``path.stem``; callers responsible for
    cross-family disambiguation should pass an explicit value.
    """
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
        return {
            "dataset_name": dataset_name if dataset_name is not None else path.stem,
            "source": source_label,
            "n_samples": len(df),
            "n_features": df.shape[1] - 1,
            "defect_rate": round(defect_rate, 4),
            "missing_pct": round(df.isnull().mean().mean() * 100, 4),
            "available_metric_groups": _detect_metric_groups(df, ds_type),
        }
    except Exception as exc:
        logger.warning("Inventory: failed to process %s: %s", path.name, exc)
        return None


def build_inventory(
    jureczko_paths: list[Path],
    aeeem_paths: list[Path],
    nasa_paths: Optional[list[Path]] = None,
    jit_paths: Optional[list[Path]] = None,
    bughunter_paths: Optional[list[Path]] = None,
    mj12a_paths: Optional[list[Path]] = None,
) -> pd.DataFrame:
    """
    Build a summary DataFrame for all downloaded datasets.

    Cross-family CSV-stem collisions are disambiguated by prefixing the
    later-loaded family's entry with ``{family}_``, matching the rule
    used by ``experiments_wp._load_all_datasets``. The Jureczko family
    loads first, so e.g. Jureczko ``ant-1.7`` keeps the bare name and
    the MJ12A counterpart becomes ``mj12a_ant-1.7``.

    Columns: dataset_name, source, n_samples, n_features,
             defect_rate, missing_pct, available_metric_groups
    """
    families: list[tuple[list[Path], str, str]] = [
        (jureczko_paths, "Jureczko (TeraPromise CK)", "jureczko"),
        (aeeem_paths, "AEEEM (D'Ambros et al.)", "aeeem"),
        (nasa_paths or [], "NASA (PROMISE)", "nasa"),
        (jit_paths or [], "Liu GHPR (JIT, ISSTA 2021)", "jit"),
        (bughunter_paths or [], "BugHunter (Ferenc, SQJ 2020)", "bughunter"),
        (mj12a_paths or [], "MJ12A (Madeyski-Jureczko, 2015)", "mj12a"),
    ]

    stem_count: dict[str, int] = {}
    for paths, _, _ in families:
        for path in paths:
            stem_count[path.stem] = stem_count.get(path.stem, 0) + 1

    claimed_stems: set[str] = set()
    rows: list[dict] = []
    for paths, label, ds_type in families:
        for path in paths:
            stem = path.stem
            if stem_count.get(stem, 1) > 1 and stem in claimed_stems:
                ds_name = f"{ds_type}_{stem}"
            else:
                ds_name = stem
                claimed_stems.add(stem)
            row = _inventory_row(path, label, ds_type, dataset_name=ds_name)
            if row:
                rows.append(row)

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
    jit_paths = download_all_jit()
    bughunter_paths = download_all_bughunter()
    mj12a_paths = download_all_mj12a()

    total = sum(
        len(paths)
        for paths in [
            jureczko_paths,
            aeeem_paths,
            nasa_paths,
            jit_paths,
            bughunter_paths,
            mj12a_paths,
        ]
    )
    logger.info("Downloaded %d datasets total.", total)

    if total == 0:
        logger.error(
            "No datasets were downloaded.  Check your internet connection "
            "or the URLs in this script."
        )
        return

    # --- Print summary for each dataset ---
    all_paths = (
        jureczko_paths
        + aeeem_paths
        + nasa_paths
        + jit_paths
        + bughunter_paths
        + mj12a_paths
    )
    for path in all_paths:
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
    inventory = build_inventory(
        jureczko_paths,
        aeeem_paths,
        nasa_paths,
        jit_paths=jit_paths,
        bughunter_paths=bughunter_paths,
        mj12a_paths=mj12a_paths,
    )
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
