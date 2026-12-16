"""Run the selected DTWax tests, print a summary, and exit non-zero if any test failed.

python run_tests.py                 run the default set
python run_tests.py --list          list every test and whether it is in the default set
python run_tests.py NAME [NAME ...] run the named tests, in the order given
python run_tests.py --all           run every test
"""

import argparse
import dataclasses
import enum
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import test_utils
import tests
from test_utils import HarnessSettings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from test_registry import HarnessTestFunction, RegisteredTest

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
END_COLOUR = "\033[0m"

EXIT_CODE_NO_TEST_FAILED = 0
EXIT_CODE_SOME_TEST_FAILED = 1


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


def build_argument_parser() -> argparse.ArgumentParser:
    """Return the command line parser of run_tests.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Build and run DTWax for each selected test and compare its results with dtw-python. "
            "Exits with code 1 if any test failed."
        )
    )
    parser.add_argument(
        "test_names",
        nargs="*",
        metavar="TEST_NAME",
        help="tests to run, in this order (default: the default set, see --list)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="run_all_tests",
        help="run every test, not only the default set",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_tests", help="list every test and exit"
    )
    parser.add_argument(
        "--save-failing-cases",
        action="store_true",
        help=(
            "save each failing query (its input, both scores and, for tests that compare "
            "cost matrices, both sets of matrices and a plot of where they differ) in "
            "failing_cases/ under the output directory"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        dest="random_seed",
        help=(
            "seed for the random signals, to repeat a failure with the seed it printed "
            "(default: a fresh seed for every run)"
        ),
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=test_utils.OUTPUT_DIR,
        help="where saved failing cases go (default: %(default)s)",
    )
    return parser


def select_tests(
    test_names: Sequence[str], *, run_all_tests: bool, registered_tests: Sequence[RegisteredTest]
) -> list[RegisteredTest]:
    """Return the tests that the command line asks for.

    Raises ValueError for a name that is not a test, and for names given together with --all.
    """
    if run_all_tests:
        if test_names:
            message = "Give either test names or --all, not both."
            raise ValueError(message)
        return list(registered_tests)
    if not test_names:
        return [test for test in registered_tests if test.in_default_set]

    test_of_name = {test.name: test for test in registered_tests}
    unknown_names = [name for name in test_names if name not in test_of_name]
    if unknown_names:
        message = (
            f"No test is named {', '.join(unknown_names)}. "
            f"The tests are: {', '.join(test_of_name)}."
        )
        raise ValueError(message)
    return [test_of_name[name] for name in test_names]


def print_test_list(registered_tests: Sequence[RegisteredTest]) -> None:
    """Print every test with its one-line description, marking the default set."""
    name_width = max((len(test.name) for test in registered_tests), default=0)
    for test in registered_tests:
        marker = "default" if test.in_default_set else "       "
        print(f"{test.name:<{name_width}}  {marker}  {test.summary}")


def run_one_test(test: HarnessTestFunction, settings: HarnessSettings) -> HarnessTestOutcome:
    """Run one test and turn what happened into an outcome.

    Only the harness's own error types are turned into outcomes. Any other
    exception is a defect in the harness or a test, and is left to end the
    whole run with a traceback and a non-zero exit code.
    """
    try:
        test_passed = test(settings)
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


def run_tests(
    tests_to_run: Sequence[HarnessTestFunction], settings: HarnessSettings
) -> list[HarnessTestOutcome]:
    """Run the tests one after the other and return one outcome for each."""
    outcomes: list[HarnessTestOutcome] = []
    for test_number, test in enumerate(tests_to_run, start=1):
        print("~~~~~~~~")
        print(f"Test {test_number}: {test.__name__}")
        print("~~~~~~~~")
        outcome = run_one_test(test, settings)
        print(f"{test.__name__} {outcome.status.value}" + _reason_suffix(outcome))
        print("\n\n")
        outcomes.append(outcome)
    return outcomes


def _reason_suffix(outcome: HarnessTestOutcome) -> str:
    return f": {outcome.reason}" if outcome.reason else ""


def count_outcomes(outcomes: Sequence[HarnessTestOutcome], status: OutcomeStatus) -> int:
    """Return how many of the outcomes have the given status."""
    return sum(outcome.status is status for outcome in outcomes)


def print_stand_in_warning(toolchain: test_utils.DTWaxToolchain) -> None:
    """Say, impossible to overlook, that the results are not about the repository's DTWax."""
    print(
        f"{YELLOW}WARNING: this run does NOT build and run the repository's DTWax. "
        f"The environment variables {test_utils.BUILD_COMMAND_VARIABLE}, "
        f"{test_utils.RUN_COMMAND_VARIABLE} or {test_utils.DEBUG_RUN_COMMAND_VARIABLE} "
        f"replace its commands:\n{toolchain}{END_COLOUR}"
    )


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


def main(
    arguments: Sequence[str] | None = None,
    registered_tests: Sequence[RegisteredTest] = tests.REGISTRY.tests,
    environment: Mapping[str, str] = os.environ,
) -> int:
    """Run the tests that the command line selects, print the summary, return the exit code.

    `arguments` defaults to the process's command line. A usage error exits
    with argparse's code 2, which no test outcome produces.
    """
    parser = build_argument_parser()
    options = parser.parse_args(arguments)
    if options.list_tests:
        print_test_list(registered_tests)
        return EXIT_CODE_NO_TEST_FAILED
    try:
        selected_tests = select_tests(
            options.test_names,
            run_all_tests=options.run_all_tests,
            registered_tests=registered_tests,
        )
        settings = HarnessSettings(
            toolchain=test_utils.toolchain_from_environment(environment),
            output_directory=options.output_directory,
            save_failing_cases=options.save_failing_cases,
            random_seed=options.random_seed,
        )
    except ValueError as error:
        parser.error(str(error))

    if not settings.toolchain.is_real_dtwax:
        print_stand_in_warning(settings.toolchain)
    outcomes = run_tests([test.function for test in selected_tests], settings)
    print_summary(outcomes)
    if not settings.toolchain.is_real_dtwax:
        # Repeated after the summary, which is the part that gets read.
        print_stand_in_warning(settings.toolchain)
    return exit_code_for(outcomes)


if __name__ == "__main__":
    sys.exit(main())
