"""Unit tests for the saved regression cases and for saving a failing case."""

from typing import TYPE_CHECKING

import fake_dtwax_main
import numpy as np
import pytest
from fake_dtwax_toolchain import environment_for, fake_settings, fake_toolchain

import run_tests
import score_comparison
import test_utils
import tests
from run_tests import OutcomeStatus
from score_comparison import ComparisonMode
from test_utils import HarnessSettings, RunConfiguration

if TYPE_CHECKING:
    from pathlib import Path

SAVED_CASE_FILES = sorted(test_utils.SAVED_CASES_DIR.glob("*.txt"))

# What each saved case holds: (reference length, query length, segment sizes that fit).
EXPECTED_SAVED_CASES = {
    "128_64.txt": (128, 64, [1, 2]),
    "192_128.txt": (192, 128, [1, 3]),
    "192_64.txt": (192, 64, [1, 3]),
    "64_256.txt": (64, 256, [1]),
    "64_64.txt": (64, 64, [1]),
    "failing_ints.txt": (256, 512, [1, 2, 4]),
    "failing_ints2.txt": (128, 128, [1, 2]),
    "failing_ints3.txt": (256, 128, [1, 2, 4]),
    # Special case: despite its name, a reference of 192 cannot be run at
    # segment size 2, which needs a multiple of 128.
    "failing_ints_seg2.txt": (192, 128, [1, 3]),
    "failing_seg4.txt": (256, 256, [1, 2, 4]),
    "passing_ints.txt": (128, 128, [1, 2]),
    "passing_ints2.txt": (128, 128, [1, 2]),
}


def test_the_saved_cases_are_the_expected_files_with_the_expected_shapes() -> None:
    """Every file in data_files/ is a usable case: one query, valid shape, integer-valued."""
    assert [case_file.name for case_file in SAVED_CASE_FILES] == sorted(EXPECTED_SAVED_CASES)

    for case_file in SAVED_CASE_FILES:
        reference, queries = test_utils.read_saved_case(case_file)
        segment_sizes = test_utils.valid_segment_sizes(len(reference), tests.SWEPT_SEGMENT_SIZES)
        assert (len(reference), queries.shape[1], segment_sizes) == EXPECTED_SAVED_CASES[
            case_file.name
        ], case_file.name
        assert queries.shape[0] == 1
        # Integer-valued, so the test compares them exactly.
        assert score_comparison.exact_arithmetic_problem(reference, queries) is None
        for segment_size in segment_sizes:
            test_utils.validate_data_shape(
                test_utils.DataShape(
                    ref_len=len(reference),
                    query_len=queries.shape[1],
                    num_queries=1,
                    segment_size=segment_size,
                )
            )


def test_a_saved_case_file_reads_back_what_was_written(tmp_path: Path) -> None:
    """The saved-case format round-trips 32-bit floats: reference first, then the queries."""
    random_generator = np.random.default_rng(3)
    reference = random_generator.standard_normal(7).astype(np.float32)
    queries = random_generator.standard_normal((2, 5)).astype(np.float32)

    case_file = test_utils.write_saved_case(reference, queries, tmp_path / "case.txt")

    reference_read_back, queries_read_back = test_utils.read_saved_case(case_file)
    assert case_file.read_text().count("\n") == 3
    assert reference_read_back.tobytes() == reference.tobytes()
    assert queries_read_back.tobytes() == queries.tobytes()
    assert queries_read_back.shape == (2, 5)


def test_a_malformed_saved_case_file_is_an_error(tmp_path: Path) -> None:
    """A file without a query, or with queries of unequal length, is not a case."""
    only_a_reference = tmp_path / "only_a_reference.txt"
    only_a_reference.write_text("1 2 3\n")
    ragged_queries = tmp_path / "ragged_queries.txt"
    ragged_queries.write_text("1 2 3\n1 2\n1 2 3\n")

    with pytest.raises(test_utils.DTWaxError, match="at least one query line"):
        test_utils.read_saved_case(only_a_reference)
    with pytest.raises(test_utils.DTWaxError, match="unequal lengths"):
        test_utils.read_saved_case(ragged_queries)


def test_valid_segment_sizes_are_those_that_tile_the_reference() -> None:
    """A segment size fits when the reference is a whole number of 64 * size tiles."""
    candidates = (1, 2, 3, 4, 8)

    assert test_utils.valid_segment_sizes(64, candidates) == [1]
    assert test_utils.valid_segment_sizes(192, candidates) == [1, 3]
    assert test_utils.valid_segment_sizes(1536, candidates) == [1, 2, 3, 4, 8]
    assert test_utils.valid_segment_sizes(100, candidates) == []


@pytest.mark.parametrize("test_name", ["saved_regression_cases", "saved_regression_cases_thorough"])
def test_the_saved_cases_pass_against_a_correct_stand_in(test_name: str, tmp_path: Path) -> None:
    """Both saved-case tests run every file end to end against the stand-in DTWax."""
    test = next(test for test in tests.REGISTRY.tests if test.name == test_name)

    outcome = run_tests.run_one_test(test.function, fake_settings(tmp_path))

    assert outcome.status is OutcomeStatus.PASSED, outcome.reason


def test_the_saved_cases_fail_against_a_wrong_stand_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A DTW without diagonal steps is caught, and every case still runs."""
    settings = fake_settings(tmp_path, fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP)

    outcome = run_tests.run_one_test(tests.saved_regression_cases, settings)

    output = capsys.readouterr().out
    assert outcome.status is OutcomeStatus.FAILED
    num_runs = sum(len(segment_sizes) for _, _, segment_sizes in EXPECTED_SAVED_CASES.values())
    assert output.count("Saved case ") == num_runs


def test_no_saved_cases_at_all_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty case directory must not pass by having nothing to compare."""
    monkeypatch.setattr(test_utils, "SAVED_CASES_DIR", tmp_path / "empty")

    outcome = run_tests.run_one_test(tests.saved_regression_cases, fake_settings(tmp_path))

    assert outcome.status is OutcomeStatus.FAILED


def _zeros_and_ones(
    ref_len: int, query_len: int, num_queries: int
) -> tuple[test_utils.Float32Signal, test_utils.Float32SignalBatch]:
    random_generator = np.random.default_rng(11)
    reference = random_generator.integers(0, 2, ref_len).astype(np.float32)
    queries = random_generator.integers(0, 2, (num_queries, query_len)).astype(np.float32)
    return reference, queries


def _wrong_settings_that_save(tmp_path: Path) -> HarnessSettings:
    settings = fake_settings(tmp_path, fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP)
    return HarnessSettings(
        toolchain=settings.toolchain,
        output_directory=settings.output_directory,
        save_failing_cases=True,
    )


def test_a_failing_thorough_query_is_saved_with_inputs_matrices_and_plot(tmp_path: Path) -> None:
    """With the flag, each failing query gets a directory that holds all that is known."""
    reference, queries = _zeros_and_ones(ref_len=128, query_len=64, num_queries=2)
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.EXACT, segment_size=2, thorough=True
    )
    settings = _wrong_settings_that_save(tmp_path)

    assert not test_utils.run_test(reference, queries, configuration, settings)

    case_directories = sorted((settings.output_directory / "failing_cases").iterdir())
    assert len(case_directories) == 2
    saved_queries: set[bytes] = set()
    for case_directory in case_directories:
        assert sorted(file.name for file in case_directory.iterdir()) == [
            "case.txt",
            "diffs.png",
            "matrices.npz",
            "summary.txt",
        ]
        saved_reference, saved_query = test_utils.read_saved_case(case_directory / "case.txt")
        assert saved_reference.tobytes() == reference.tobytes()
        saved_queries.add(saved_query[0].tobytes())
        with np.load(case_directory / "matrices.npz") as matrices:
            assert matrices["dtwax_matrices"].shape == (64, 128, 4)
            assert matrices["python_matrices"].shape == (64, 128, 4)
            # The wrong stand-in's costs are too large somewhere, which is what was saved.
            assert not np.array_equal(
                matrices["dtwax_matrices"][:, :, 0], matrices["python_matrices"][:, :, 0]
            )
        summary = (case_directory / "summary.txt").read_text()
        assert "DTWax score:" in summary
        assert "segment_size=2" in summary
        # A PNG file starts with these eight bytes.
        assert (case_directory / "diffs.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert saved_queries == {query.tobytes() for query in queries}


def test_a_failing_score_only_query_is_saved_without_matrices(tmp_path: Path) -> None:
    """A run that compares only scores has no matrices to save, but saves the input."""
    reference, queries = _zeros_and_ones(ref_len=64, query_len=64, num_queries=1)
    configuration = RunConfiguration(comparison_mode=ComparisonMode.EXACT)
    settings = _wrong_settings_that_save(tmp_path)

    assert not test_utils.run_test(reference, queries, configuration, settings)

    (case_directory,) = (settings.output_directory / "failing_cases").iterdir()
    assert sorted(file.name for file in case_directory.iterdir()) == ["case.txt", "summary.txt"]


def test_at_most_ten_failing_queries_of_one_run_are_saved(tmp_path: Path) -> None:
    """A defect that fails every query does not fill the disk."""
    reference, queries = _zeros_and_ones(ref_len=64, query_len=64, num_queries=13)
    settings = _wrong_settings_that_save(tmp_path)

    test_utils.run_test(
        reference, queries, RunConfiguration(comparison_mode=ComparisonMode.EXACT), settings
    )

    assert len(list((settings.output_directory / "failing_cases").iterdir())) == 10


def test_nothing_is_saved_without_the_flag_or_when_the_run_passes(tmp_path: Path) -> None:
    """Saving is opt-in, and a passing run has nothing to save."""
    reference, queries = _zeros_and_ones(ref_len=64, query_len=64, num_queries=2)
    configuration = RunConfiguration(comparison_mode=ComparisonMode.EXACT, thorough=True)
    wrong_without_flag = fake_settings(
        tmp_path / "wrong", fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP
    )
    correct = fake_settings(tmp_path / "correct")
    correct_with_flag = HarnessSettings(
        toolchain=correct.toolchain,
        output_directory=correct.output_directory,
        save_failing_cases=True,
    )

    assert not test_utils.run_test(reference, queries, configuration, wrong_without_flag)
    assert test_utils.run_test(reference, queries, configuration, correct_with_flag)

    assert not wrong_without_flag.output_directory.exists()
    assert not correct_with_flag.output_directory.exists()


def test_the_command_line_flag_turns_saving_on(tmp_path: Path) -> None:
    """`run_tests.py --save-failing-cases` saves under the output directory given."""
    wrong_toolchain = fake_toolchain(
        tmp_path / "fake_build", fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP
    )
    output_directory = tmp_path / "chosen_output"

    exit_code = run_tests.main(
        [
            "text_query_file",
            "--save-failing-cases",
            "--output-directory",
            str(output_directory),
        ],
        environment=environment_for(wrong_toolchain),
    )

    assert exit_code == 1
    # text_query_file has three queries, and the wrong stand-in fails them all.
    assert len(list((output_directory / "failing_cases").iterdir())) == 3


def test_without_the_flag_the_command_line_saves_nothing(tmp_path: Path) -> None:
    """The same failing run without --save-failing-cases leaves no output directory."""
    wrong_toolchain = fake_toolchain(
        tmp_path / "fake_build", fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP
    )
    output_directory = tmp_path / "chosen_output"

    exit_code = run_tests.main(
        ["text_query_file", "--output-directory", str(output_directory)],
        environment=environment_for(wrong_toolchain),
    )

    assert exit_code == 1
    assert not output_directory.exists()
