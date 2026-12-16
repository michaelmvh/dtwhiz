"""Unit tests for where the harness puts its temporary files and its kept output."""

from typing import TYPE_CHECKING

import test_utils

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_write_data_puts_the_temporary_files_outside_the_repository() -> None:
    """The data files of a run must not appear in the source tree."""
    repository_root = test_utils.SCRIPT_DIR.parent

    ref_data_file, queries_data_file = test_utils.write_data(
        [1.0, 2.0], [[3.0, 4.0]], test_utils.QueryFormat.BINARY
    )

    for data_file in (ref_data_file, queries_data_file):
        assert data_file.is_file()
        assert repository_root not in data_file.resolve().parents


def test_output_directory_is_created_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing has to create the output directory by hand before a plot is saved."""
    wanted_directory = tmp_path / "not_there_yet" / "test_output"
    monkeypatch.setattr(test_utils, "OUTPUT_DIR", wanted_directory)

    assert test_utils.output_directory() == wanted_directory
    assert wanted_directory.is_dir()
    # Asking again when it already exists is not an error.
    assert test_utils.output_directory() == wanted_directory
