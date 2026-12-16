"""Unit tests for the three test outcomes, the summary and the exit code of run_tests.py."""

import pytest

import run_tests
import test_utils
from run_tests import HarnessTestOutcome, OutcomeStatus
from test_registry import HarnessTestFunction, RegisteredTest
from test_utils import HarnessSettings

# The stand-in tests below never build or run anything, so any settings will do.
SETTINGS = HarnessSettings()


def passing_test(_settings: HarnessSettings) -> bool:
    """Stand in for a test whose results matched."""
    return True


def failing_test(_settings: HarnessSettings) -> bool:
    """Stand in for a test whose results did not match."""
    return False


def skipped_test(_settings: HarnessSettings) -> bool:
    """Stand in for a test whose prerequisite is absent."""
    message = "the package it needs is not installed"
    raise test_utils.PrerequisiteMissingError(message)


def stand_in_that_cannot_build(_settings: HarnessSettings) -> bool:
    """Stand in for a test for which DTWax does not build."""
    message = "Building DTWax failed. stderr:\nhipcc: command not found"
    raise test_utils.DTWaxError(message)


def stand_in_with_invalid_shape(_settings: HarnessSettings) -> bool:
    """Stand in for a test that asks for a shape DTWax cannot process."""
    message = "ref_len (100) must be a multiple of 64"
    raise test_utils.InvalidShapeError(message)


def stand_in_with_a_defect(_settings: HarnessSettings) -> bool:
    """Stand in for a test that crashes because of a programming error."""
    message = "list index out of range"
    raise IndexError(message)


def test_each_way_a_test_can_end_becomes_the_right_outcome() -> None:
    """Pass and fail come from the return value; skip and errors from the exception type."""
    assert run_tests.run_one_test(passing_test, SETTINGS) == HarnessTestOutcome(
        "passing_test", OutcomeStatus.PASSED
    )
    assert run_tests.run_one_test(failing_test, SETTINGS).status is OutcomeStatus.FAILED
    assert run_tests.run_one_test(skipped_test, SETTINGS) == HarnessTestOutcome(
        "skipped_test", OutcomeStatus.SKIPPED, "the package it needs is not installed"
    )
    build_failure = run_tests.run_one_test(stand_in_that_cannot_build, SETTINGS)
    assert build_failure.status is OutcomeStatus.FAILED
    assert "hipcc: command not found" in build_failure.reason
    invalid_shape = run_tests.run_one_test(stand_in_with_invalid_shape, SETTINGS)
    assert invalid_shape.status is OutcomeStatus.FAILED
    assert "ref_len (100)" in invalid_shape.reason


def test_a_programming_error_is_not_turned_into_an_outcome() -> None:
    """An unexpected exception ends the run with a traceback instead of being counted."""
    with pytest.raises(IndexError):
        run_tests.run_one_test(stand_in_with_a_defect, SETTINGS)


def test_every_selected_test_runs_even_after_a_failure() -> None:
    """One outcome per test, in order: a failure does not stop the run."""
    outcomes = run_tests.run_tests([failing_test, skipped_test, passing_test], SETTINGS)

    assert [outcome.status for outcome in outcomes] == [
        OutcomeStatus.FAILED,
        OutcomeStatus.SKIPPED,
        OutcomeStatus.PASSED,
    ]


@pytest.mark.parametrize(
    ("tests_to_run", "expected_exit_code"),
    [
        ([passing_test], 0),
        ([passing_test, skipped_test], 0),
        ([skipped_test], 0),
        ([], 0),
        ([failing_test], 1),
        ([passing_test, failing_test, skipped_test], 1),
        ([passing_test, stand_in_that_cannot_build], 1),
        ([stand_in_with_invalid_shape], 1),
    ],
)
def test_exit_code_is_non_zero_exactly_when_a_test_failed(
    tests_to_run: list[HarnessTestFunction], expected_exit_code: int
) -> None:
    """Failures, including build failures, give exit code 1; skips alone do not."""
    registered_tests = [RegisteredTest(test, in_default_set=True) for test in tests_to_run]

    assert run_tests.main([], registered_tests, environment={}) == expected_exit_code


def test_summary_names_each_test_that_did_not_pass_with_its_reason(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The summary lists failed and skipped tests with reasons, then the three counts."""
    outcomes = run_tests.run_tests(
        [passing_test, failing_test, skipped_test, stand_in_that_cannot_build], SETTINGS
    )
    capsys.readouterr()

    run_tests.print_summary(outcomes)

    summary = capsys.readouterr().out
    assert "FAILED\033[0m failing_test: DTWax's results did not match" in summary
    assert "SKIPPED\033[0m skipped_test: the package it needs is not installed" in summary
    assert "FAILED\033[0m stand_in_that_cannot_build: Building DTWax failed" in summary
    assert "passing_test" not in summary
    assert "1 passed, 2 failed, 1 skipped (of 4 tests)" in summary
    # Any failure makes the count line red.
    assert f"{run_tests.RED}1 passed" in summary


def test_summary_is_not_green_when_nothing_passed(capsys: pytest.CaptureFixture[str]) -> None:
    """A run in which every test was skipped verified nothing, and must not look like success."""
    run_tests.print_summary([HarnessTestOutcome("skipped_test", OutcomeStatus.SKIPPED, "why")])

    summary = capsys.readouterr().out
    assert f"{run_tests.YELLOW}0 passed, 0 failed, 1 skipped (of 1 tests)" in summary
    assert run_tests.GREEN not in summary
