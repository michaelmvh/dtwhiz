"""The registry of DTWax tests that run_tests.py can run, and the decorator that fills it."""

import dataclasses
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    from test_utils import HarnessSettings


class HarnessTestFunction(Protocol):
    """A test: a named function that takes the run's settings and returns whether it passed.

    A test that cannot run here raises test_utils.PrerequisiteMissingError instead.
    """

    __name__: str
    __doc__: str | None

    def __call__(self, settings: HarnessSettings, /) -> bool:
        """Run the test and return whether it passed."""
        ...


@dataclasses.dataclass(frozen=True)
class RegisteredTest:
    """One test, and whether it runs when no test is named on the command line."""

    function: HarnessTestFunction
    in_default_set: bool

    @property
    def name(self) -> str:
        """The name to select the test by: the name of its function."""
        return self.function.__name__

    @property
    def summary(self) -> str:
        """The first line of the test's docstring."""
        docstring = self.function.__doc__ or ""
        return docstring.strip().split("\n", maxsplit=1)[0]


class HarnessTestRegistry:
    """The tests that run_tests.py can run, in the order they were registered and run in."""

    def __init__(self) -> None:
        """Start with no tests."""
        self.tests: list[RegisteredTest] = []

    def register(
        self, *, in_default_set: bool
    ) -> Callable[[HarnessTestFunction], HarnessTestFunction]:
        """Return a decorator that registers the decorated function as a test.

        The default set is for tests that are quick and need nothing from
        outside the repository. Everything else is run by naming it, or with --all.
        """

        def register_function(function: HarnessTestFunction) -> HarnessTestFunction:
            if any(test.name == function.__name__ for test in self.tests):
                message = f"Two tests are both named {function.__name__}."
                raise ValueError(message)
            self.tests.append(RegisteredTest(function, in_default_set))
            return function

        return register_function
