"""Tests for new-family loader helpers."""

import pandas as pd

from data.download_data import (
    _filter_bughunter_class_paths,
    _filter_latest_version,
    _parse_project_and_version,
)
from src.preprocess import DatasetLoader


def test_filter_latest_version_basic():
    slugs = [
        "ant-1.5",
        "ant-1.7",
        "ant-1.6.1",
        "camel-1.0",
        "camel-1.6",
        "xerces-1.4",
    ]
    keep = _filter_latest_version(slugs)
    assert "ant-1.7" in keep
    assert "ant-1.5" not in keep
    assert "ant-1.6.1" not in keep
    assert "camel-1.6" in keep
    assert "camel-1.0" not in keep
    assert "xerces-1.4" in keep
    assert len(keep) == 3


def test_filter_latest_version_handles_unversioned():
    slugs = ["proj_a", "proj_b-2.0", "proj_b-1.0", "single"]
    keep = _filter_latest_version(slugs)
    assert "proj_a" in keep
    assert "proj_b-2.0" in keep
    assert "proj_b-1.0" not in keep
    assert "single" in keep


def test_parse_project_and_version():
    project, version = _parse_project_and_version("ant-1.7")
    assert project == "ant"
    assert version == (1, 7)
    assert _parse_project_and_version("single") == ("single", None)


def test_bughunter_class_only_filter():
    paths = [
        "data/proj/class.csv",
        "data/proj/file.csv",
        "data/proj/method.csv",
        "data/other/class.csv",
        "data/other/README.md",
        "docs/class.csv",
    ]
    filtered = _filter_bughunter_class_paths(paths)
    assert filtered == ["data/other/class.csv", "data/proj/class.csv"]


def test_jit_csv_loads_with_target(tmp_path):
    df = pd.DataFrame({
        "NS": [1, 2, 1],
        "NM": [1, 2, 3],
        "ND": [2, 4, 1],
        "LA": [10, 20, 30],
        "LD": [5, 10, 15],
        "LT": [100, 200, 300],
        "AGE": [1.0, 2.0, 3.0],
        "NUC": [2, 4, 6],
        "EXP": [10, 20, 30],
        "REXP": [1, 2, 3],
        "SEXP": [5, 10, 15],
        "NDEV": [1, 2, 3],
        "FIX": [0, 1, 0],
        "ENT": [0.5, 0.6, 0.4],
        "contains_bug": [0, 1, 1],
    })
    path = tmp_path / "test_proj.csv"
    df.to_csv(path, index=False)

    loader = DatasetLoader()
    loaded = loader.load(path, source="csv")
    target = loader.detect_target_column(loaded)
    assert target == "contains_bug"
    assert "NS" in loaded.columns
    assert len(loaded) == 3