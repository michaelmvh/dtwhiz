"""Unit tests that the stand-in DTWax keeps to the interface of the real binary.

The end-to-end tests of the harness are only as good as the stand-in, so its
command line, its exit codes and its insistence on the built shape are tested here.
"""

import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fake_dtwax_toolchain import fake_toolchain

import test_utils
from test_utils import DataShape, DTWaxToolchain, QueryFormat

if TYPE_CHECKING:
    from pathlib import Path

SHAPE = DataShape(ref_len=64, query_len=64, num_queries=2)


def _build(toolchain: DTWaxToolchain, *build_arguments: str) -> subprocess.CompletedProcess[str]:
    # The command is this repository's own stand-in build script.
    return subprocess.run(  # noqa: S603
        [*toolchain.build_command, *build_arguments], capture_output=True, text=True, check=False
    )


def _run(toolchain: DTWaxToolchain, *run_arguments: str) -> subprocess.CompletedProcess[str]:
    # The command is this repository's own stand-in binary.
    return subprocess.run(  # noqa: S603
        [*toolchain.run_command, *run_arguments], capture_output=True, text=True, check=False
    )


@pytest.fixture
def built_toolchain(tmp_path: Path) -> DTWaxToolchain:
    """Return a stand-in toolchain that has been "built" for SHAPE."""
    toolchain = fake_toolchain(tmp_path / "fake_build")
    build = _build(toolchain, "-ref_len", "64", "-query_len", "64", "-num_reads", "2")
    assert build.returncode == 0, build.stderr
    return toolchain


@pytest.fixture
def data_files(tmp_path: Path) -> test_utils.DataFiles:
    """Return binary input files of SHAPE holding all ones."""
    files = test_utils.DataFiles(
        tmp_path / "reference.data", tmp_path / "queries.data", QueryFormat.BINARY
    )
    test_utils.write_reference_data(np.ones(64), files.reference_file)
    test_utils.write_query_data(np.ones((2, 64)), files.query_file, QueryFormat.BINARY)
    return files


def test_build_rejects_what_the_build_script_rejects(tmp_path: Path) -> None:
    """Unknown and missing arguments fail the build with exit code 1, as in the shell script."""
    toolchain = fake_toolchain(tmp_path / "fake_build")

    unknown_argument = _build(toolchain, "-ref_len", "64", "-no_such_option")
    assert unknown_argument.returncode == 1
    assert "Unknown argument '-no_such_option'" in unknown_argument.stderr
    missing_arguments = _build(toolchain, "-ref_len", "64")
    assert missing_arguments.returncode == 1
    assert "Missing required arguments" in missing_arguments.stderr


def test_binary_that_was_not_built_does_not_run(
    tmp_path: Path, data_files: test_utils.DataFiles
) -> None:
    """Running before building fails, like a missing executable."""
    toolchain = fake_toolchain(tmp_path / "never_built")

    run = _run(toolchain, str(data_files.reference_file), str(data_files.query_file))

    assert run.returncode != 0
    assert "not built" in run.stderr


def test_query_format_defaults_to_binary_and_text_is_read_when_stated(
    built_toolchain: DTWaxToolchain, data_files: test_utils.DataFiles, tmp_path: Path
) -> None:
    """The same queries give the same output through either reader."""
    text_query_file = tmp_path / "queries.txt"
    test_utils.write_query_data(np.ones((2, 64)), text_query_file, QueryFormat.TEXT)
    reference_file = str(data_files.reference_file)

    default_format = _run(built_toolchain, reference_file, str(data_files.query_file))
    stated_binary = _run(
        built_toolchain, reference_file, str(data_files.query_file), "--query-format", "binary"
    )
    stated_text = _run(
        built_toolchain, reference_file, str(text_query_file), "--query-format", "text"
    )
    # The option may come first and may be joined to its value with "=".
    text_with_equals_sign_first = _run(
        built_toolchain, "--query-format=text", reference_file, str(text_query_file)
    )
    assert text_with_equals_sign_first.returncode == 0
    assert text_with_equals_sign_first.stdout == stated_text.stdout

    assert default_format.returncode == stated_binary.returncode == stated_text.returncode == 0
    assert default_format.stdout == stated_binary.stdout == stated_text.stdout
    assert test_utils.parse_dtwax_stdout(default_format.stdout, SHAPE).scores == [0.0, 0.0]


@pytest.mark.parametrize(
    "arguments_after_the_files",
    [
        ["--query-format", "json"],
        ["--query-format=json"],
        ["--query-format"],
        ["--no-such-option"],
        ["a_third_file"],
    ],
)
def test_usage_errors_exit_with_code_2(
    arguments_after_the_files: list[str],
    built_toolchain: DTWaxToolchain,
    data_files: test_utils.DataFiles,
) -> None:
    """A wrong command line is exit code 2 and prints the usage."""
    run = _run(
        built_toolchain,
        str(data_files.reference_file),
        str(data_files.query_file),
        *arguments_after_the_files,
    )

    assert run.returncode == 2
    assert "Usage: main <reference_file> <query_file>" in run.stderr


def test_too_few_arguments_is_a_usage_error(built_toolchain: DTWaxToolchain) -> None:
    """One file instead of two is exit code 2."""
    assert _run(built_toolchain, "only_one_file").returncode == 2


def test_input_errors_exit_with_code_1(
    built_toolchain: DTWaxToolchain, data_files: test_utils.DataFiles, tmp_path: Path
) -> None:
    """Missing files, and files that do not hold the built shape, are exit code 1."""
    reference_file, query_file = str(data_files.reference_file), str(data_files.query_file)
    short_reference_file = tmp_path / "short_reference.data"
    test_utils.write_reference_data(np.ones(63), short_reference_file)
    three_queries_file = tmp_path / "three_queries.data"
    test_utils.write_query_data(np.ones((3, 64)), three_queries_file, QueryFormat.BINARY)

    assert _run(built_toolchain, str(tmp_path / "missing"), query_file).returncode == 1
    assert _run(built_toolchain, reference_file, str(tmp_path / "missing")).returncode == 1
    assert _run(built_toolchain, str(short_reference_file), query_file).returncode == 1
    assert _run(built_toolchain, reference_file, str(three_queries_file)).returncode == 1
    # A binary file read as text, and a text file read as binary.
    assert (
        _run(built_toolchain, reference_file, query_file, "--query-format", "text").returncode == 1
    )
    assert _run(built_toolchain, reference_file, reference_file).returncode == 1
