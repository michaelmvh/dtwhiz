"""Run the selected DTWax tests, print a summary, and exit non-zero if any test failed."""

import dataclasses
import enum
import sys
from typing import TYPE_CHECKING, Protocol

import test_utils
import tests

if TYPE_CHECKING:
    from collections.abc import Sequence

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
END_COLOUR = "\033[0m"

EXIT_CODE_NO_TEST_FAILED = 0
EXIT_CODE_SOME_TEST_FAILED = 1


class TestFunction(Protocol):
    """A test: a named function that takes no arguments and returns whether it passed.

    A test that cannot run here raises test_utils.PrerequisiteMissingError instead.
    """

    __name__: str

    def __call__(self) -> bool:
        """Run the test and return whether it passed."""
        ...


class OutcomeStatus(enum.Enum):
    """The three ways a test can end."""

    PASSED = "passed"
    FAILED = "failed"
    # The test could not run here, which says nothing about DTWax either way.
    SKIPPED = "skipped"


@dataclasses.dataclass(frozen=True)
class HarnessTestOutcome:
    """How one test ended, and why if it did not pass."""

    test_name: str
    status: OutcomeStatus
    # Empty for a test that passed.
    reason: str = ""


def selected_tests() -> list[TestFunction]:
    """Return the tests to run."""
    # Comment out the tests you want to skip here in this list
    return [
        # tests.fast_sweep,
        # tests.text_query_file,
        # tests.thorough_sweep,
        # tests.rlarge_qlarge,
        tests.protein_lookup_test,
        # tests.random_ints_fast,
        # tests.random_ints_thorough,
        # tests.by_data_file,
        # tests.by_data_file_single_query,
        # tests.debug_a_test,
        # tests.performance_test
    ]


def run_one_test(test: TestFunction) -> HarnessTestOutcome:
    """Run one test and turn what happened into an outcome.

    Only the harness's own error types are turned into outcomes. Any other
    exception is a defect in the harness or a test, and is left to end the
    whole run with a traceback and a non-zero exit code.
    """
    try:
        test_passed = test()
    except test_utils.PrerequisiteMissingError as error:
        return HarnessTestOutcome(test.__name__, OutcomeStatus.SKIPPED, str(error))
    except (test_utils.DTWaxError, test_utils.InvalidShapeError) as error:
        # Special case: a test that could not be built or run has not shown
        # that DTWax is right, so it counts as failed, not as skipped.
        return HarnessTestOutcome(test.__name__, OutcomeStatus.FAILED, str(error))
    if test_passed:
        return HarnessTestOutcome(test.__name__, OutcomeStatus.PASSED)
    return HarnessTestOutcome(
        test.__name__, OutcomeStatus.FAILED, "DTWax's results did not match the expected results"
    )


def run_tests(tests_to_run: Sequence[TestFunction]) -> list[HarnessTestOutcome]:
    """Run the tests one after the other and return one outcome for each."""
    outcomes: list[HarnessTestOutcome] = []
    for test_number, test in enumerate(tests_to_run, start=1):
        print("~~~~~~~~")
        print(f"Test {test_number}: {test.__name__}")
        print("~~~~~~~~")
        outcome = run_one_test(test)
        print(f"{test.__name__} {outcome.status.value}" + _reason_suffix(outcome))
        print("\n\n")
        outcomes.append(outcome)
    return outcomes


def _reason_suffix(outcome: HarnessTestOutcome) -> str:
    return f": {outcome.reason}" if outcome.reason else ""


def count_outcomes(outcomes: Sequence[HarnessTestOutcome], status: OutcomeStatus) -> int:
    """Return how many of the outcomes have the given status."""
    return sum(outcome.status is status for outcome in outcomes)


def print_summary(outcomes: Sequence[HarnessTestOutcome]) -> None:
    """Print every test that did not pass with its reason, then the three counts."""
    colour_of_status = {
        OutcomeStatus.PASSED: GREEN,
        OutcomeStatus.FAILED: RED,
        OutcomeStatus.SKIPPED: YELLOW,
    }
    print("Summary")
    for outcome in outcomes:
        if outcome.status is not OutcomeStatus.PASSED:
            colour = colour_of_status[outcome.status]
            print(
                f"{colour}{outcome.status.value.upper()}{END_COLOUR} "
                f"{outcome.test_name}{_reason_suffix(outcome)}"
            )

    num_passed = count_outcomes(outcomes, OutcomeStatus.PASSED)
    num_failed = count_outcomes(outcomes, OutcomeStatus.FAILED)
    num_skipped = count_outcomes(outcomes, OutcomeStatus.SKIPPED)
    # Red if any test failed. Special case: yellow, not green, when no test
    # failed but none passed either, because then nothing was verified.
    if num_failed > 0:
        summary_colour = RED
    elif num_passed == 0:
        summary_colour = YELLOW
    else:
        summary_colour = GREEN
    print(
        f"{summary_colour}{num_passed} passed, {num_failed} failed, {num_skipped} skipped "
        f"(of {len(outcomes)} tests){END_COLOUR}"
    )


def exit_code_for(outcomes: Sequence[HarnessTestOutcome]) -> int:
    """Return the process exit code: non-zero if any test failed. Skipped tests do not count."""
    if count_outcomes(outcomes, OutcomeStatus.FAILED) > 0:
        return EXIT_CODE_SOME_TEST_FAILED
    return EXIT_CODE_NO_TEST_FAILED


def main() -> int:
    """Run the selected tests, print the summary and return the exit code."""
    outcomes = run_tests(selected_tests())
    print_summary(outcomes)
    return exit_code_for(outcomes)


if __name__ == "__main__":
    sys.exit(main())
