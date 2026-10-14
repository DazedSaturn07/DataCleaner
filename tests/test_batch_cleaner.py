import argparse
import shutil
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from batch_cleaner import (
    build_cleaner_config,
    clean_single_file,
    resolve_worker_count,
    find_data_files,
)


def _workspace_tmp(name: str) -> Path:
    path = Path("Archive/verification/work") / f"{name}_{uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_resolve_worker_count_caps_to_file_count():
    assert resolve_worker_count("8", file_count=3) == 3
    assert resolve_worker_count("1", file_count=3) == 1


def test_folder_discovery_skips_archive_and_output(tmp_path, monkeypatch):
    from src import utils

    archive = tmp_path / "Archive"
    output = tmp_path / "reports"
    inputs = tmp_path / "inputs"
    for folder in (archive / "nested", output, inputs):
        folder.mkdir(parents=True)
    (archive / "nested" / "old.csv").write_text("a\n1\n")
    (output / "cleaned.csv").write_text("a\n1\n")
    active = inputs / "source.CSV"
    active.write_text("a\n1\n")
    monkeypatch.setattr(utils, "ARCHIVE_DIR", archive)
    assert find_data_files(tmp_path, excluded_dir=output) == [active]
    assert utils.discover_dataset_files(archive) == []
    assert utils.discover_dataset_files(archive / "nested" / "old.csv") == [
        archive / "nested" / "old.csv"
    ]


def test_resolve_worker_count_rejects_invalid_values():
    with pytest.raises(ValueError):
        resolve_worker_count("0", file_count=3)

    with pytest.raises(ValueError):
        resolve_worker_count("many", file_count=3)


def test_build_cleaner_config_disables_expensive_steps_for_stats_only():
    args = argparse.Namespace(
        stats_only=True,
        no_rules=False,
        no_ml=False,
        no_dl=False,
        with_reports=True,
    )

    config = build_cleaner_config(args)

    assert config["apply_rules"] is False
    assert config["apply_ml"] is False
    assert config["apply_dl"] is False
    assert config["generate_report"] is False
    assert config["generate_markdown_report"] is False


def test_clean_single_file_returns_structured_worker_telemetry():
    work_dir = _workspace_tmp("batch_cleaner")
    try:
        input_csv = work_dir / "sample.csv"
        output_dir = work_dir / "out"
        pd.DataFrame({"name": [" Alice ", "Bob"], "amount": [1, 2]}).to_csv(
            input_csv,
            index=False,
        )

        result = clean_single_file(
            str(input_csv),
            str(output_dir),
            {
                "apply_ml": False,
                "apply_dl": False,
                "apply_validation": False,
                "generate_report": False,
                "generate_markdown_report": False,
                "export": {"export_mode": "single"},
            },
        )

        assert result["success"] is True
        assert result["file"] == str(input_csv)
        assert result["worker_pid"] is not None
        assert result["started_at"]
        assert result["finished_at"]
        assert "actions" in result
        assert "output_csv" in result
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
