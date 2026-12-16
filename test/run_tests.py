"""Run the selected DTWax tests and print how many of them passed."""

import inspect
from typing import Protocol

import tests


class TestFunction(Protocol):
    """A test: a named function that takes no arguments and returns whether it passed."""

    __name__: str

    def __call__(self) -> bool:
        """Run the test and return whether it passed."""
        ...


def get_all_tests() -> list[TestFunction]:
    """Return every test in tests.py, whether or not `main` lists it."""
    all_functions = inspect.getmembers(tests, predicate=inspect.isfunction)
    # There are some helper functions beginning with '_' that shouldn't be included as a test to run
    return [func for name, func in all_functions if not name.startswith("_")]


def main() -> None:
    """Run the tests listed here and print a summary."""
    # Comment out the tests you want to skip here in this list
    tests_to_run: list[TestFunction] = [
        # tests.fast_sweep,
        # tests.text_query_file,
        # tests.thorough_sweep,
        # tests.rlarge_qlarge,
        tests.protein_lookup_test,
        # tests.random_ints_fast,
        # tests.random_ints_thorough,
        # tests.failing_again,
        # tests.random_ints,
        # tests.by_data_file,
        # tests.by_data_file_single_query,
        # tests.debug_a_test,
        # tests.performance_test
    ]

    # Alternately, assign the result of get_all_tests() to tests_to_run to run
    # all tests, even ones not specified above (useful if you've added tests
    # and don't want to copy paste test names).

    passing_tests = 0
    for i, test in enumerate(tests_to_run):
        print("~~~~~~~~")
        print(f"Test {i + 1}: {test.__name__}")
        print("~~~~~~~~")
        result = test()
        if result:
            passing_tests += 1
        print("\n\n")

    total_tests = len(tests_to_run)
    if passing_tests == total_tests:
        # Green if all tests passed
        print(f"\033[92m{passing_tests}/{total_tests} tests passed.\033[0m")
    else:
        # Red if any test failed
        print(f"\033[91m{passing_tests}/{total_tests} tests passed.\033[0m")


if __name__ == "__main__":
    main()
