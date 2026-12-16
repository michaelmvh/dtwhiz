"""Unit tests for the test registry and for choosing tests on the command line."""

import inspect
from typing import TYPE_CHECKING

import pytest

import run_tests
import tests
from test_registry import HarnessTestRegistry, RegisteredTest

if TYPE_CHECKING:
    from test_utils import HarnessSettings


def first_stand_in(_settings: HarnessSettings) -> bool:
    """Stand in for a test of the default set."""
    return True


def second_stand_in(_settings: HarnessSettings) -> bool:
    """Stand in for a test outside the default set.

    This second paragraph is not part of its summary.
    """
    return True


def third_stand_in(_settings: HarnessSettings) -> bool:
    """Stand in for another test of the default set."""
    return True


STAND_IN_TESTS = [
    RegisteredTest(first_stand_in, in_default_set=True),
    RegisteredTest(second_stand_in, in_default_set=False),
    RegisteredTest(third_stand_in, in_default_set=True),
]


def _selected_names(test_names: list[str], *, run_all_tests: bool = False) -> list[str]:
    selected = run_tests.select_tests(
        test_names, run_all_tests=run_all_tests, registered_tests=STAND_IN_TESTS
    )
    return [test.name for test in selected]


def test_no_names_selects_the_default_set() -> None:
    """Without arguments only the tests marked as default run, in registry order."""
    assert _selected_names([]) == ["first_stand_in", "third_stand_in"]


def test_names_select_exactly_those_tests_in_the_order_given() -> None:
    """A named test runs whether or not it is in the default set."""
    assert _selected_names(["third_stand_in", "second_stand_in"]) == [
        "third_stand_in",
        "second_stand_in",
    ]


def test_all_selects_every_test() -> None:
    """--all includes the tests outside the default set."""
    assert _selected_names([], run_all_tests=True) == [
        "first_stand_in",
        "second_stand_in",
        "third_stand_in",
    ]


def test_an_unknown_name_is_an_error_that_lists_the_real_names() -> None:
    """A misspelt name must not silently run nothing."""
    with pytest.raises(ValueError, match="No test is named no_such_test") as error:
        _selected_names(["first_stand_in", "no_such_test"])
    assert "second_stand_in" in str(error.value)

    with pytest.raises(ValueError, match="not both"):
        _selected_names(["first_stand_in"], run_all_tests=True)


def test_a_usage_error_exits_with_code_2_and_runs_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit code 2 is argparse's, distinct from 1 for a failed test."""
    with pytest.raises(SystemExit) as exit_info:
        run_tests.main(["no_such_test"], STAND_IN_TESTS, environment={})

    assert exit_info.value.code == 2
    assert "No test is named no_such_test" in capsys.readouterr().err


def test_list_prints_every_test_with_its_summary_and_runs_none(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list shows name, default marker and the first docstring line, then exits 0."""
    assert run_tests.main(["--list"], STAND_IN_TESTS, environment={}) == 0

    listing = capsys.readouterr().out.splitlines()
    assert listing == [
        "first_stand_in   default  Stand in for a test of the default set.",
        "second_stand_in           Stand in for a test outside the default set.",
        "third_stand_in   default  Stand in for another test of the default set.",
    ]


def test_named_tests_are_the_ones_that_run(capsys: pytest.CaptureFixture[str]) -> None:
    """Main runs what was selected: one outcome line per named test."""
    assert run_tests.main(["second_stand_in"], STAND_IN_TESTS, environment={}) == 0

    output = capsys.readouterr().out
    assert "Test 1: second_stand_in" in output
    assert "first_stand_in" not in output
    assert "1 passed, 0 failed, 0 skipped (of 1 tests)" in output


def test_every_public_function_in_tests_py_is_registered_and_described() -> None:
    """A test that is written but not registered could never run."""
    registered_names = [test.name for test in tests.REGISTRY.tests]
    public_functions_defined_in_tests = [
        name
        for name, function in inspect.getmembers(tests, inspect.isfunction)
        if function.__module__ == tests.__name__ and not name.startswith("_")
    ]

    assert sorted(registered_names) == sorted(public_functions_defined_in_tests)
    for test in tests.REGISTRY.tests:
        assert test.summary, f"{test.name} needs a docstring; --list shows its first line"


def test_the_default_set_is_the_quick_tests_that_need_nothing_external() -> None:
    """The default set is stated here so that a change to it is a visible decision."""
    default_names = [test.name for test in tests.REGISTRY.tests if test.in_default_set]

    assert default_names == [
        "fast_sweep",
        "text_query_file",
        "saved_regression_cases",
        "random_ints_fast",
    ]


def test_two_tests_cannot_share_a_name() -> None:
    """Tests are selected by name, so a second test of the same name is an error."""
    registry = HarnessTestRegistry()
    registry.register(in_default_set=True)(first_stand_in)

    with pytest.raises(ValueError, match="both named first_stand_in"):
        registry.register(in_default_set=False)(first_stand_in)
    assert [test.name for test in registry.tests] == ["first_stand_in"]
