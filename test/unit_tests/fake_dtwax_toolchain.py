"""Build the harness settings that point at the stand-in DTWax instead of the real one.

The stand-in (fake_dtwax_build.py and fake_dtwax_main.py) is a test double. It
lets the unit tests run the harness end to end on a machine without a GPU.
"""

import shlex
import sys
from pathlib import Path

import fake_dtwax_build

import test_utils
from test_utils import DTWaxToolchain, HarnessSettings

UNIT_TESTS_DIRECTORY = Path(__file__).resolve().parent
FAKE_BUILD_SCRIPT = UNIT_TESTS_DIRECTORY / "fake_dtwax_build.py"
FAKE_MAIN_SCRIPT = UNIT_TESTS_DIRECTORY / "fake_dtwax_main.py"


def fake_toolchain(build_directory: Path, defect: str | None = None) -> DTWaxToolchain:
    """Return the commands of a stand-in DTWax that keeps its "build" in `build_directory`.

    `defect` is one of fake_dtwax_main.KNOWN_DEFECTS, for a stand-in that is
    wrong on purpose, or None for a correct one.
    """
    build_directory.mkdir(parents=True, exist_ok=True)
    defect_arguments = () if defect is None else ("--fake-defect", defect)

    def run_command(binary_name: str) -> tuple[str, ...]:
        return (
            sys.executable,
            str(FAKE_MAIN_SCRIPT),
            "--fake-build-directory",
            str(build_directory),
            "--fake-binary",
            binary_name,
            *defect_arguments,
        )

    return DTWaxToolchain(
        build_command=(
            sys.executable,
            str(FAKE_BUILD_SCRIPT),
            "--fake-build-directory",
            str(build_directory),
        ),
        run_command=run_command(fake_dtwax_build.NORMAL_BINARY_NAME),
        debug_run_command=run_command(fake_dtwax_build.DEBUG_BINARY_NAME),
    )


def fake_settings(directory: Path, defect: str | None = None) -> HarnessSettings:
    """Return harness settings that use the stand-in and keep all output under `directory`."""
    return HarnessSettings(
        toolchain=fake_toolchain(directory / "fake_build", defect),
        output_directory=directory / "test_output",
    )


def environment_for(toolchain: DTWaxToolchain) -> dict[str, str]:
    """Return the environment variables that make run_tests.py use the given commands."""
    return {
        test_utils.BUILD_COMMAND_VARIABLE: shlex.join(toolchain.build_command),
        test_utils.RUN_COMMAND_VARIABLE: shlex.join(toolchain.run_command),
        test_utils.DEBUG_RUN_COMMAND_VARIABLE: shlex.join(toolchain.debug_run_command),
    }
