"""End-to-end tests of the harness against the stand-in DTWax.

The stand-in (fake_dtwax_build.py, fake_dtwax_main.py) is a test double that
computes a plain 32-bit DTW on the CPU. These tests prove that the harness
builds, runs, reads and judges correctly, and that it reports a wrong DTW as
a failure. They prove nothing about the real GPU kernel.
"""

import os
import pickle
import subprocess
import sys
import types
from typing import TYPE_CHECKING

import fake_dtwax_main
import numpy as np
import pytest
from fake_dtwax_toolchain import environment_for, fake_settings, fake_toolchain

import run_tests
import test_utils
import tests
from run_tests import OutcomeStatus
from score_comparison import ComparisonMode
from test_utils import DTWaxToolchain, HarnessSettings, RunConfiguration

if TYPE_CHECKING:
    from pathlib import Path

RUN_TESTS_SCRIPT = test_utils.SCRIPT_DIR / "run_tests.py"


def _default_test_names() -> list[str]:
    return [test.name for test in tests.REGISTRY.tests if test.in_default_set]


def test_the_default_set_passes_against_a_correct_stand_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run_tests.py` with no arguments: every default test passes and the exit code is 0."""
    environment = environment_for(fake_toolchain(tmp_path / "fake_build"))

    exit_code = run_tests.main([], environment=environment)

    output = capsys.readouterr().out
    num_default_tests = len(_default_test_names())
    assert exit_code == 0
    assert (
        f"{num_default_tests} passed, 0 failed, 0 skipped (of {num_default_tests} tests)" in output
    )
    # The run says, before and after the summary, that it was not the real DTWax.
    assert output.count("this run does NOT build and run the repository's DTWax") == 2


def test_the_default_set_fails_against_a_stand_in_that_computes_wrong_scores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every default test notices a DTW without diagonal steps, and the exit code is 1."""
    wrong_toolchain = fake_toolchain(
        tmp_path / "fake_build", fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP
    )

    exit_code = run_tests.main([], environment=environment_for(wrong_toolchain))

    output = capsys.readouterr().out
    num_default_tests = len(_default_test_names())
    assert exit_code == 1
    assert (
        f"0 passed, {num_default_tests} failed, 0 skipped (of {num_default_tests} tests)" in output
    )
    for test_name in _default_test_names():
        assert f"FAILED\033[0m {test_name}: DTWax's results did not match" in output


def test_a_stand_in_that_drops_a_result_row_fails_the_test(tmp_path: Path) -> None:
    """A result table that is one row short is a failure with a reason, not a crash."""
    settings = fake_settings(tmp_path, fake_dtwax_main.DEFECT_DROP_LAST_RESULT_ROW)

    outcome = run_tests.run_one_test(tests.text_query_file, settings)

    assert outcome.status is OutcomeStatus.FAILED
    assert "2 result rows for 3 queries" in outcome.reason


@pytest.mark.parametrize(
    ("defect", "expected_status"),
    [
        (None, OutcomeStatus.PASSED),
        (fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP, OutcomeStatus.FAILED),
    ],
)
def test_a_thorough_exact_test_judges_the_debug_cost_matrices(
    defect: str | None, expected_status: OutcomeStatus, tmp_path: Path
) -> None:
    """random_ints_thorough reads the debug build's matrices and compares them exactly."""
    outcome = run_tests.run_one_test(tests.random_ints_thorough, fake_settings(tmp_path, defect))

    assert outcome.status is expected_status


@pytest.mark.parametrize(
    ("defect", "expected_to_agree"),
    [(None, True), (fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP, False)],
)
@pytest.mark.parametrize("query_format", list(test_utils.QueryFormat))
def test_a_thorough_run_on_real_valued_signals_uses_the_rounding_bound(
    defect: str | None,
    expected_to_agree: bool,  # noqa: FBT001 (a parametrized expectation, not a flag)
    query_format: test_utils.QueryFormat,
    tmp_path: Path,
) -> None:
    """Scores and all four matrices of float signals agree within the bound, in both formats."""
    random_generator = np.random.default_rng(20261216)
    reference = random_generator.standard_normal(384)
    queries = random_generator.standard_normal((3, 128))
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING,
        segment_size=3,
        query_batch_size=128,
        thorough=True,
        query_format=query_format,
    )

    agree = test_utils.run_test(reference, queries, configuration, fake_settings(tmp_path, defect))

    assert agree is expected_to_agree


def test_the_debug_file_is_written_outside_the_repository_and_cleaned_up(tmp_path: Path) -> None:
    """The debug build's file lands in the scratch directory and is deleted after reading."""
    assert (
        run_tests.run_one_test(tests.random_ints_thorough, fake_settings(tmp_path)).status
        is OutcomeStatus.PASSED
    )

    scratch_debug_directory = test_utils.scratch_directory() / "debug_output"
    assert scratch_debug_directory.is_dir()
    assert list(scratch_debug_directory.iterdir()) == []
    assert not (test_utils.SCRIPT_DIR / "debug_output").exists()
    assert not (test_utils.REPOSITORY_ROOT / "debug_output").exists()


def _settings_with_build_command(*build_command: str) -> HarnessSettings:
    return HarnessSettings(
        toolchain=DTWaxToolchain(
            build_command=build_command,
            run_command=("this_program_must_never_run",),
            debug_run_command=("this_program_must_never_run",),
        )
    )


def test_a_failing_build_fails_the_test_and_reports_the_compiler_output() -> None:
    """A build that exits non-zero is a failure whose reason carries the build's stderr."""
    failing_build = (
        sys.executable,
        "-c",
        "import sys; sys.exit('hipcc: error: something does not compile')",
    )

    outcome = run_tests.run_one_test(
        tests.text_query_file, _settings_with_build_command(*failing_build)
    )

    assert outcome.status is OutcomeStatus.FAILED
    assert "Building DTWax failed with exit code 1" in outcome.reason
    assert "hipcc: error: something does not compile" in outcome.reason


def test_a_build_script_or_binary_that_does_not_exist_fails_the_test() -> None:
    """A missing program is reported as a failure of the test, not as a traceback."""
    missing_build_script = run_tests.run_one_test(
        tests.text_query_file, _settings_with_build_command("/no/such/build_script.sh")
    )
    build_that_produces_no_binary = run_tests.run_one_test(
        tests.text_query_file, _settings_with_build_command(sys.executable, "-c", "pass", "--")
    )

    assert missing_build_script.status is OutcomeStatus.FAILED
    assert "Building DTWax could not be started" in missing_build_script.reason
    assert build_that_produces_no_binary.status is OutcomeStatus.FAILED
    assert "Running DTWax could not be started" in build_that_produces_no_binary.reason


def test_every_registered_test_asks_only_for_shapes_dtwax_can_be_built_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run every test up to its first build, which fails: none is stopped by an invalid shape.

    A test with an invalid shape fails with InvalidShapeError's message before
    any build is attempted, so reaching the build proves the shape was valid.
    protein_lookup_test is skipped before it has a shape, as its data is absent.
    """
    # Hide aminoscribe, so that the protein test is skipped even where it is installed.
    monkeypatch.setitem(sys.modules, "aminoscribe", None)
    settings = _settings_with_build_command(
        sys.executable, "-c", "import sys; sys.exit('the build was reached')"
    )

    for test in tests.REGISTRY.tests:
        outcome = run_tests.run_one_test(test.function, settings)
        if test.name == "protein_lookup_test":
            assert outcome.status is OutcomeStatus.SKIPPED
        else:
            assert outcome.status is OutcomeStatus.FAILED
            assert "the build was reached" in outcome.reason, f"{test.name}: {outcome.reason}"


def stand_in_generate_squiggle(**_keyword_arguments: object) -> np.ndarray:
    """Stand in for aminoscribe: return a fixed made-up squiggle of 700 values."""
    return np.random.default_rng(42).standard_normal(700)


@pytest.mark.parametrize(
    ("defect", "expected_status"),
    [
        (None, OutcomeStatus.PASSED),
        (fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP, OutcomeStatus.FAILED),
    ],
)
def test_protein_lookup_runs_and_judges_when_its_prerequisites_are_present(
    defect: str | None,
    expected_status: OutcomeStatus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a stand-in package and made-up templates, the test runs to a verdict.

    The templates are random numbers in the lab pickle's layout. They exercise
    the harness; they are not protein data.
    """
    module = types.ModuleType("aminoscribe.aminoscribe")
    module.__dict__["generate_squiggle"] = stand_in_generate_squiggle
    monkeypatch.setitem(sys.modules, "aminoscribe", types.ModuleType("aminoscribe"))
    monkeypatch.setitem(sys.modules, "aminoscribe.aminoscribe", module)
    data_directory = tmp_path / "protein_lookup_test_data"
    data_directory.mkdir()
    made_up_templates = np.random.default_rng(7).standard_normal((6, 128))
    records = [(f"P{number}", "unused", list(row)) for number, row in enumerate(made_up_templates)]
    with (data_directory / "bucket_0.pickle").open("wb") as bucket_file:
        pickle.dump(("unused", records), bucket_file)
    monkeypatch.setattr(tests, "PROTEIN_LOOKUP_DATA_DIR", data_directory)

    outcome = run_tests.run_one_test(tests.protein_lookup_test, fake_settings(tmp_path, defect))

    assert outcome.status is expected_status, outcome.reason


def _run_the_script(
    arguments: list[str], toolchain: DTWaxToolchain
) -> subprocess.CompletedProcess[str]:
    """Run test/run_tests.py as a separate process, as a person or a CI job would."""
    # The command is this repository's own run_tests.py.
    return subprocess.run(  # noqa: S603
        [sys.executable, str(RUN_TESTS_SCRIPT), *arguments],
        env={**os.environ, **environment_for(toolchain)},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_script_exits_0_when_the_selected_tests_pass(tmp_path: Path) -> None:
    """The process exit code of a passing run is 0."""
    run = _run_the_script(["text_query_file"], fake_toolchain(tmp_path / "fake_build"))

    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed, 0 failed, 0 skipped (of 1 tests)" in run.stdout


def test_the_script_exits_1_when_a_test_fails(tmp_path: Path) -> None:
    """The process exit code of a run with a failure is 1, even if other tests pass or skip."""
    wrong_toolchain = fake_toolchain(
        tmp_path / "fake_build", fake_dtwax_main.DEFECT_IGNORE_DIAGONAL_STEP
    )

    run = _run_the_script(["text_query_file", "protein_lookup_test"], wrong_toolchain)

    assert run.returncode == 1, run.stdout + run.stderr
    assert "0 passed, 1 failed, 1 skipped (of 2 tests)" in run.stdout


def test_the_script_exits_0_when_every_selected_test_is_skipped(tmp_path: Path) -> None:
    """A skip is not a failure: the exit code stays 0 and the summary says nothing passed."""
    run = _run_the_script(["protein_lookup_test"], fake_toolchain(tmp_path / "fake_build"))

    assert run.returncode == 0, run.stdout + run.stderr
    assert "0 passed, 0 failed, 1 skipped (of 1 tests)" in run.stdout


def test_the_script_exits_2_for_a_usage_error_and_0_for_the_list(tmp_path: Path) -> None:
    """Exit code 2 is kept for a wrong command line."""
    toolchain = fake_toolchain(tmp_path / "fake_build")

    assert _run_the_script(["no_such_test"], toolchain).returncode == 2
    listing = _run_the_script(["--list"], toolchain)
    assert listing.returncode == 0
    assert "fast_sweep" in listing.stdout


def test_an_empty_command_in_the_environment_is_a_usage_error() -> None:
    """A set but empty override must not silently fall back to the real DTWax."""
    with pytest.raises(SystemExit) as exit_info:
        run_tests.main(["text_query_file"], environment={test_utils.RUN_COMMAND_VARIABLE: " "})

    assert exit_info.value.code == 2


def test_without_the_environment_variables_the_toolchain_is_the_real_one() -> None:
    """The default is the repository's build script and the two binaries under src/."""
    toolchain = test_utils.toolchain_from_environment({})

    assert toolchain.is_real_dtwax
    assert toolchain.build_command == (
        str(test_utils.REPOSITORY_ROOT / "build" / "build_DTWax_v2.sh"),
    )
    assert toolchain.run_command == (str(test_utils.REPOSITORY_ROOT / "src" / "main"),)
    assert toolchain.debug_run_command == (str(test_utils.REPOSITORY_ROOT / "src" / "main_debug"),)
    assert (test_utils.REPOSITORY_ROOT / "build" / "build_DTWax_v2.sh").is_file()
