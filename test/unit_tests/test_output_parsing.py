"""Unit tests for reading what DTWax prints."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import sample_dtwax_output as samples

import test_utils
from test_utils import DataShape


def test_scores_and_timings_are_read_from_a_normal_build() -> None:
    """One score per query in order, and every TIMING line by its label."""
    output = test_utils.parse_dtwax_stdout(samples.NORMAL_BUILD_STDOUT, samples.NORMAL_BUILD_SHAPE)

    assert output.scores == samples.NORMAL_BUILD_SCORES
    assert output.timings_in_ms == {
        "malloc": 0.412,
        "load_data": 1.87,
        "concurrent_DTW_kernel_launch": 35.25,
        "print_results": 0.031,
        "free": 0.5,
    }
    assert output.debug_matrix_file is None


def test_debug_build_output_gives_the_debug_file_and_ignores_the_echoed_input() -> None:
    """Lines of numbers printed before `Results:` are not result rows."""
    output = test_utils.parse_dtwax_stdout(samples.DEBUG_BUILD_STDOUT, samples.DEBUG_BUILD_SHAPE)

    assert output.scores == samples.DEBUG_BUILD_SCORES
    assert output.debug_matrix_file == Path("./debug_output/debug_matrices_48213.bin")
    assert output.timings_in_ms["concurrent_DTW_kernel_launch"] == 950.5


def test_output_without_a_results_line_is_an_error() -> None:
    """A run that ended before printing its results has no scores."""
    stdout_cut_short = samples.NORMAL_BUILD_STDOUT.split("Results:")[0]

    with pytest.raises(test_utils.DTWaxError, match='did not print a "Results:" line'):
        test_utils.parse_dtwax_stdout(stdout_cut_short, samples.NORMAL_BUILD_SHAPE)


def test_a_missing_result_row_is_an_error() -> None:
    """Fewer rows than queries must not be compared as if the rest had matched."""
    stdout_without_last_row = samples.NORMAL_BUILD_STDOUT.replace(
        "2\t64\t128\t1234567.1250000\n", ""
    )

    with pytest.raises(test_utils.DTWaxError, match="2 result rows for 3 queries"):
        test_utils.parse_dtwax_stdout(stdout_without_last_row, samples.NORMAL_BUILD_SHAPE)


def test_an_extra_result_row_is_an_error() -> None:
    """More rows than queries means the binary was built for more reads."""
    stdout_with_extra_row = samples.NORMAL_BUILD_STDOUT.replace(
        "TIMING: 0.031 ms (print_results)\n", "3\t64\t128\t1.0000000\n"
    )

    with pytest.raises(test_utils.DTWaxError, match="4 result rows for 3 queries"):
        test_utils.parse_dtwax_stdout(stdout_with_extra_row, samples.NORMAL_BUILD_SHAPE)


@pytest.mark.parametrize(
    "shape_the_harness_asked_for",
    [
        dataclasses.replace(samples.NORMAL_BUILD_SHAPE, ref_len=256),
        dataclasses.replace(samples.NORMAL_BUILD_SHAPE, query_len=128),
    ],
)
def test_rows_of_a_binary_built_for_another_shape_are_an_error(
    shape_the_harness_asked_for: DataShape,
) -> None:
    """The lengths in each row must be the ones the harness built DTWax for."""
    with pytest.raises(test_utils.DTWaxError, match="built for another shape"):
        test_utils.parse_dtwax_stdout(samples.NORMAL_BUILD_STDOUT, shape_the_harness_asked_for)


def test_rows_out_of_order_are_an_error() -> None:
    """Scores are matched to queries by position, so the numbering must be 0, 1, 2."""
    stdout_with_swapped_rows = samples.NORMAL_BUILD_STDOUT.replace(
        "0\t64\t128\t12.3456789\n1\t64\t128\t0.0000000\n",
        "1\t64\t128\t0.0000000\n0\t64\t128\t12.3456789\n",
    )

    with pytest.raises(test_utils.DTWaxError, match="should start with query number 0"):
        test_utils.parse_dtwax_stdout(stdout_with_swapped_rows, samples.NORMAL_BUILD_SHAPE)


@pytest.mark.parametrize(
    ("printed_score", "is_expected"),
    [("inf", np.isposinf), ("-inf", np.isneginf), ("nan", np.isnan), ("-nan", np.isnan)],
)
def test_a_score_of_infinity_or_nan_is_kept_as_a_row(
    printed_score: str, is_expected: np.ufunc
) -> None:
    """Such a row used to be dropped silently; now the comparison sees and rejects it."""
    stdout = samples.NORMAL_BUILD_STDOUT.replace("0.0000000", printed_score)

    output = test_utils.parse_dtwax_stdout(stdout, samples.NORMAL_BUILD_SHAPE)

    assert len(output.scores) == 3
    assert is_expected(output.scores[1])


def test_a_score_that_is_not_a_number_is_an_error() -> None:
    """Garbage in the score column is reported with the row it came from."""
    stdout = samples.NORMAL_BUILD_STDOUT.replace("0.0000000", "0.00.00")

    with pytest.raises(test_utils.DTWaxError, match="score is not a number"):
        test_utils.parse_dtwax_stdout(stdout, samples.NORMAL_BUILD_SHAPE)


def test_debug_matrices_are_read_from_the_named_file_which_is_then_deleted(
    tmp_path: Path,
) -> None:
    """The debug file named in the output is loaded with the shape's layout and removed."""
    shape = DataShape(ref_len=64, query_len=64, num_queries=2)
    num_floats = 2 * 64 * 64 * test_utils.FLOATS_PER_DEBUG_CELL
    debug_file = tmp_path / "debug_matrices_1.bin"
    debug_file.write_bytes(np.arange(num_floats, dtype="<f4").tobytes())
    output = test_utils.DTWaxOutput(
        scores=[0.0, 0.0], timings_in_ms={}, debug_matrix_file=debug_file
    )

    matrices = test_utils.read_and_delete_debug_matrices(output, shape)

    assert matrices.shape == (2, 64, 64, 4)
    assert matrices[1, 63, 63, 3] == num_floats - 1
    assert not debug_file.exists()


def test_asking_a_normal_build_for_debug_matrices_is_an_error() -> None:
    """Without a `Writing debug data to` line there is nothing to read."""
    output = test_utils.DTWaxOutput(scores=[0.0], timings_in_ms={}, debug_matrix_file=None)

    with pytest.raises(test_utils.DTWaxError, match="Only the debug build"):
        test_utils.read_and_delete_debug_matrices(
            output, DataShape(ref_len=64, query_len=64, num_queries=1)
        )


def test_a_debug_file_of_the_wrong_size_is_an_error(tmp_path: Path) -> None:
    """A truncated file, or one written for another shape, is not reshaped into something."""
    debug_file = tmp_path / "debug_matrices_1.bin"
    debug_file.write_bytes(np.zeros(2 * 3 * 5 * 4 - 4, dtype="<f4").tobytes())

    with pytest.raises(test_utils.DTWaxError, match="holds 464 bytes, but 2 cost"):
        test_utils.read_debug_matrix(debug_file, ref_len=5, query_len=3, num_queries=2)


def test_the_older_three_column_header_line_is_skipped_too() -> None:
    """The header is recognised by not starting with a query number, whatever it names."""
    stdout_with_old_header = samples.NORMAL_BUILD_STDOUT.replace(
        "read_index\tQUERY_LEN\tREF_LEN\tDTW-score\n", "QUERY_LEN\tREF_LEN\tDTW-score\n"
    )

    output = test_utils.parse_dtwax_stdout(stdout_with_old_header, samples.NORMAL_BUILD_SHAPE)

    assert output.scores == samples.NORMAL_BUILD_SCORES
