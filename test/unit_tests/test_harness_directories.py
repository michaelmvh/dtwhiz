"""Unit tests for where the harness puts its temporary files and its kept output."""

from typing import TYPE_CHECKING

import test_utils

if TYPE_CHECKING:
    from pathlib import Path


def test_write_data_puts_the_temporary_files_outside_the_repository() -> None:
    """The data files of a run must not appear in the source tree."""
    repository_root = test_utils.SCRIPT_DIR.parent

    data_files = test_utils.write_data([1.0, 2.0], [[3.0, 4.0]], test_utils.QueryFormat.BINARY)

    for data_file in (data_files.reference_file, data_files.query_file):
        assert data_file.is_file()
        assert repository_root not in data_file.resolve().parents


def test_output_directory_is_created_on_demand(tmp_path: Path) -> None:
    """Nothing has to create the output directory by hand before a plot is saved."""
    wanted_directory = tmp_path / "not_there_yet" / "test_output"
    settings = test_utils.HarnessSettings(output_directory=wanted_directory)

    assert test_utils.output_directory(settings) == wanted_directory
    assert wanted_directory.is_dir()
    # Asking again when it already exists is not an error.
    assert test_utils.output_directory(settings) == wanted_directory


def test_the_default_output_directory_is_ignored_by_git() -> None:
    """Plots and saved cases must not show up as untracked files."""
    default_directory = test_utils.HarnessSettings().output_directory
    ignore_rules = (test_utils.REPOSITORY_ROOT / ".gitignore").read_text().splitlines()

    assert default_directory == test_utils.SCRIPT_DIR / "test_output"
    assert "test/test_output/" in ignore_rules
