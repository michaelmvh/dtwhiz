"""Helpers that build and run DTWax and compare its results with dtw-python."""

import atexit
import dataclasses
import enum
import functools
import multiprocessing as mp
import pickle
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from dtw import dtw
from scipy.stats import spearmanr

import score_comparison
from score_comparison import ComparisonMode

# One signal as a test supplies it: a reference or a single query.
type Signal = Sequence[float] | npt.NDArray[np.floating | np.integer]
# Several queries of equal length, one per row, as a test supplies them.
type SignalBatch = Sequence[Sequence[float]] | npt.NDArray[np.floating | np.integer]
# One signal as DTWax holds it in memory: 32-bit floats.
type Float32Signal = npt.NDArray[np.float32]
# Several queries as DTWax holds them in memory, indexed as [query number, query index].
type Float32SignalBatch = npt.NDArray[np.float32]
# A cost matrix from dtw-python, indexed as [query index, reference index].
type PythonCostMatrix = npt.NDArray[np.float64]
# DTWax debug output. For one query it is indexed as [query index, reference
# index, channel]; for all queries there is one more leading axis, the query
# number. The four channels are the cell's cost and the costs of its left, top
# and diagonal neighbours.
type DebugCostMatrices = npt.NDArray[np.float32]

SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
# The one place where the harness saves anything meant to be looked at later,
# such as plots. It is created on demand and ignored by git.
OUTPUT_DIR = SCRIPT_DIR / "test_output"

# Environment variables that replace the commands that build and run DTWax.
# Each holds a command line, split like a shell would split it. They exist so
# that the harness itself can be tested against a stand-in on a machine
# without a GPU; results obtained that way say nothing about DTWax.
BUILD_COMMAND_VARIABLE = "DTWAX_BUILD_COMMAND"
RUN_COMMAND_VARIABLE = "DTWAX_RUN_COMMAND"
DEBUG_RUN_COMMAND_VARIABLE = "DTWAX_DEBUG_RUN_COMMAND"

# The debug build writes its cost matrices into this directory, relative to
# the directory it is run in, and does not create it.
DEBUG_OUTPUT_DIRECTORY_NAME = "debug_output"

# Where the saved regression cases live: small inputs that once exposed a
# defect, or pin down a basic property, each in one text file.
SAVED_CASES_DIR = REPOSITORY_ROOT / "data_files"

# With --save-failing-cases, at most this many failing queries of one run are
# saved. A defect usually fails every query alike, and a thorough case holds
# eight cost matrices.
MAX_FAILING_CASES_SAVED_PER_RUN = 10

# Colours of the plot that shows where DTWax's cost matrices differ from dtw-python's.
MATCHING_CELL_COLOUR = "#5ab4ac"
MISMATCHING_CELL_COLOUR = "#d8b365"

# Below this many cost matrix cells in total, dtw-python scores the queries
# one after the other: starting worker processes would take longer than the
# work. One 2560 x 320 matrix (819,200 cells) takes about 16 ms.
MIN_CELLS_WORTH_A_PROCESS_POOL = 200_000_000

# Nine significant digits are enough to write any 32-bit float as decimal text
# and read back exactly the same 32-bit float.
FLOAT32_ROUND_TRIP_FORMAT = "{:.9g}"
# The byte layout of a binary query file: little-endian 32-bit floats.
BINARY_QUERY_DTYPE = np.dtype("<f4")

# The number of GPU threads in a warp, which is 64 on AMD hardware. It is
# WARP_SIZE in the generated src/include/data_dims.hpp.
WARP_SIZE = 64

# DTWax prints each score with seven decimal places (`%.7f`), so the printed
# score can be half a unit of the seventh decimal away from the computed one.
PRINTED_SCORE_ROUNDING = 0.5e-7

# DTWax writes one `float4` per cost matrix cell: four 32-bit floats.
FLOATS_PER_DEBUG_CELL = 4
BYTES_PER_DEBUG_CELL = 16
DEBUG_FLOAT_DTYPE = np.dtype("<f4")

# What DTWax prints (see src/main.cpp and the TIMERSTOP macro in hpc_helpers.hpp).
RESULTS_HEADING = "Results:"
# A result row: query number, QUERY_LEN, REF_LEN and score.
NUM_RESULT_COLUMNS = 4
TIMING_LINE_PATTERN = re.compile(r"TIMING: (?P<milliseconds>\S+) ms \((?P<label>\w+)\)")
DEBUG_FILE_LINE_START = "Writing debug data to "
DEBUG_CHANNEL_NAMES = ("cost", "cost of the left neighbour", "cost above", "diagonal cost")


class DTWaxError(RuntimeError):
    """Building or running DTWax failed, or its output was not what the harness expects."""


class PrerequisiteMissingError(Exception):
    """A test cannot run here because something outside the repository is absent.

    A test raises this, with the reason as its message, to be reported as
    skipped instead of as passed or failed. It is for a missing package or
    data set, not for a DTWax that fails to build or run.
    """


class InvalidShapeError(ValueError):
    """A test asked for a data shape that DTWax cannot be built for."""


class QueryFormat(enum.StrEnum):
    """How a query file is encoded. The values are DTWax's `--query-format` arguments."""

    # One query per line, values separated by spaces.
    TEXT = "text"
    # Raw little-endian 32-bit floats, query after query, with no header.
    BINARY = "binary"


@dataclasses.dataclass(frozen=True)
class DTWaxToolchain:
    """The commands that build and run DTWax, each as a program and its first arguments.

    The harness appends the shape arguments to the build command, and the data
    files and query format to a run command.
    """

    build_command: tuple[str, ...]
    # Runs the binary of the normal build.
    run_command: tuple[str, ...]
    # Runs the binary of the debug build, which also writes every cost matrix.
    debug_run_command: tuple[str, ...]

    @property
    def is_real_dtwax(self) -> bool:
        """Whether these are the repository's own build script and binaries."""
        return self == REAL_DTWAX_TOOLCHAIN


REAL_DTWAX_TOOLCHAIN = DTWaxToolchain(
    build_command=(str(REPOSITORY_ROOT / "build" / "build_DTWax_v2.sh"),),
    run_command=(str(REPOSITORY_ROOT / "src" / "main"),),
    debug_run_command=(str(REPOSITORY_ROOT / "src" / "main_debug"),),
)


def toolchain_from_environment(environment: Mapping[str, str]) -> DTWaxToolchain:
    """Return the real toolchain, with each command that the environment replaces replaced."""

    def command(variable: str, real_command: tuple[str, ...]) -> tuple[str, ...]:
        if variable not in environment:
            return real_command
        replacement = tuple(shlex.split(environment[variable]))
        if not replacement:
            message = f"The environment variable {variable} is set but holds no command."
            raise ValueError(message)
        return replacement

    return DTWaxToolchain(
        build_command=command(BUILD_COMMAND_VARIABLE, REAL_DTWAX_TOOLCHAIN.build_command),
        run_command=command(RUN_COMMAND_VARIABLE, REAL_DTWAX_TOOLCHAIN.run_command),
        debug_run_command=command(
            DEBUG_RUN_COMMAND_VARIABLE, REAL_DTWAX_TOOLCHAIN.debug_run_command
        ),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class HarnessSettings:
    """What is the same for every test of one run of the harness."""

    toolchain: DTWaxToolchain = REAL_DTWAX_TOOLCHAIN
    # Where saved failing cases and other kept output go. Created on demand.
    output_directory: Path = OUTPUT_DIR
    # Whether to save the inputs and results of queries that fail, for later debugging.
    save_failing_cases: bool = False
    # The seed for every test's random signals. None draws a fresh seed per
    # run, which each test prints so that a failure can be repeated.
    random_seed: int | None = None


@dataclasses.dataclass(frozen=True)
class DataFiles:
    """The two input files of one DTWax run."""

    # Always one line of text.
    reference_file: Path
    query_file: Path
    query_format: QueryFormat


@dataclasses.dataclass(frozen=True)
class DTWaxOutput:
    """What one run of DTWax printed, as far as the harness uses it."""

    # One score per query, in query order.
    scores: list[float]
    # The time DTWax measured for each of its stages, from its `TIMING:` lines.
    timings_in_ms: dict[str, float]
    # The file a debug build wrote every cost matrix to; None for a normal build.
    debug_matrix_file: Path | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunConfiguration:
    """How one comparison of DTWax with dtw-python is built, run and judged."""

    # There is deliberately no default: each test says how exact it expects DTWax to be.
    comparison_mode: ComparisonMode
    segment_size: int = 1
    query_batch_size: int = WARP_SIZE
    # A thorough run uses the debug build and compares every cost matrix cell as well.
    thorough: bool = False
    query_format: QueryFormat = QueryFormat.BINARY


@dataclasses.dataclass(frozen=True, kw_only=True)
class DataShape:
    """The sizes that DTWax is compiled for: it can only read data of exactly this shape."""

    ref_len: int
    query_len: int
    num_queries: int
    # How many reference values each GPU thread processes per step (SEGMENT_SIZE).
    segment_size: int = 1
    # How many query values are processed per pass over the reference (QUERY_BATCH_SIZE).
    query_batch_size: int = WARP_SIZE


def data_shape_problems(shape: DataShape) -> list[str]:
    """Return every reason why DTWax cannot process this shape; none if it can.

    The kernel gives each of a warp's 64 threads `segment_size` reference
    values and walks the query in batches, so the lengths have to divide
    evenly. DTWax itself checks the first two rules below only at run time,
    after a full build, and does not check that the query batch is whole warps.
    """
    sizes = dataclasses.asdict(shape)
    problems = [
        f"{name} must be at least 1, but is {size}" for name, size in sizes.items() if size < 1
    ]
    if problems:
        # The divisibility rules below mean nothing for sizes that are not positive.
        return problems

    reference_tile_size = WARP_SIZE * shape.segment_size
    if shape.ref_len % reference_tile_size != 0:
        problems.append(
            f"ref_len ({shape.ref_len}) must be a multiple of {WARP_SIZE} * segment_size "
            f"({WARP_SIZE} * {shape.segment_size} = {reference_tile_size})"
        )
    if shape.query_batch_size % WARP_SIZE != 0:
        problems.append(
            f"query_batch_size ({shape.query_batch_size}) must be a multiple of {WARP_SIZE}"
        )
    if shape.query_len % shape.query_batch_size != 0:
        problems.append(
            f"query_len ({shape.query_len}) must be a multiple of "
            f"query_batch_size ({shape.query_batch_size})"
        )
    return problems


def validate_data_shape(shape: DataShape) -> None:
    """Raise InvalidShapeError, naming every problem, if DTWax cannot process this shape."""
    problems = data_shape_problems(shape)
    if problems:
        message = f"DTWax cannot be built for {shape}: " + "; ".join(problems) + "."
        raise InvalidShapeError(message)


@functools.cache
def scratch_directory() -> Path:
    """Return this process's directory for temporary data files, creating it on first use.

    It lives in the system's temporary directory, not in the source tree, and
    is deleted when the process exits.
    """
    directory = Path(tempfile.mkdtemp(prefix="dtwax_test_harness_"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    return directory


def seed_for_random_signals(settings: HarnessSettings) -> int:
    """Return the seed for one run's signals: the one asked for, or a fresh one."""
    if settings.random_seed is not None:
        return settings.random_seed
    return int(np.random.default_rng().integers(10**9))


def output_directory(settings: HarnessSettings) -> Path:
    """Return the directory for saved cases and other kept output, creating it if needed."""
    settings.output_directory.mkdir(parents=True, exist_ok=True)
    return settings.output_directory


def run_test(
    reference: Signal,
    queries: SignalBatch,
    configuration: RunConfiguration,
    settings: HarnessSettings,
) -> bool:
    """Run DTWax and dtw-python on the same signals and report whether they agree."""
    shape = DataShape(
        ref_len=len(reference),
        query_len=len(queries[0]),
        num_queries=len(queries),
        segment_size=configuration.segment_size,
        query_batch_size=configuration.query_batch_size,
    )
    # Checked before anything is written or built, so a bad shape costs nothing.
    validate_data_shape(shape)
    data_files = write_data(reference, queries, configuration.query_format)
    # dtw-python is given what the files hold, which is what DTWax will read.
    reference_in_file, queries_in_file = read_data(data_files, shape.query_len)
    if configuration.comparison_mode is ComparisonMode.EXACT:
        score_comparison.require_exact_arithmetic(reference_in_file, queries_in_file)

    dtwax_output = launch_DTWax(
        data_files, shape, settings.toolchain, thorough=configuration.thorough
    )
    dtwax_matrices: DebugCostMatrices | None = None
    python_matrices: list[PythonCostMatrix] | None = None
    if configuration.thorough:
        python_scores_and_cost_matrices = launch_python_dtw_with_cost_matrices(
            reference_in_file, queries_in_file
        )
        python_scores = [score for score, _matrix in python_scores_and_cost_matrices]
        python_matrices = [
            get_all_python_costs(matrix) for _score, matrix in python_scores_and_cost_matrices
        ]
        dtwax_matrices = read_and_delete_debug_matrices(dtwax_output, shape)
        queries_pass = compare_scores_and_matrices(
            list(zip(dtwax_output.scores, dtwax_matrices, strict=True)),
            list(zip(python_scores, python_matrices, strict=True)),
            configuration.comparison_mode,
        )
    else:
        python_scores = launch_python_dtw(reference_in_file, queries_in_file)
        queries_pass = compare_scores(
            dtwax_output.scores,
            python_scores,
            shape.query_len,
            shape.ref_len,
            configuration.comparison_mode,
        )

    if settings.save_failing_cases:
        failing_query_numbers = [number for number, passes in enumerate(queries_pass) if not passes]
        for query_number in failing_query_numbers[:MAX_FAILING_CASES_SAVED_PER_RUN]:
            case_directory = save_failing_case(
                FailingCase(
                    reference=reference_in_file,
                    query=queries_in_file[query_number],
                    query_number=query_number,
                    dtwax_score=dtwax_output.scores[query_number],
                    python_score=python_scores[query_number],
                    dtwax_matrices=None if dtwax_matrices is None else dtwax_matrices[query_number],
                    python_matrices=None
                    if python_matrices is None
                    else python_matrices[query_number],
                ),
                shape,
                configuration,
                settings,
            )
            print(f"Saved failing query {query_number} to {case_directory}")
    return all(queries_pass)


@dataclasses.dataclass(frozen=True, kw_only=True)
class FailingCase:
    """One query that DTWax got wrong, with everything known about it."""

    reference: Float32Signal
    query: Float32Signal
    # The query's position among the queries of its run.
    query_number: int
    dtwax_score: float
    python_score: float
    # Both indexed as [query index, reference index, channel]; None unless the run was thorough.
    dtwax_matrices: npt.NDArray[np.float32] | None
    python_matrices: PythonCostMatrix | None


def save_failing_case(
    case: FailingCase, shape: DataShape, configuration: RunConfiguration, settings: HarnessSettings
) -> Path:
    """Save one failing query into a new directory under the output directory and return it.

    The directory gets:
    - case.txt: the reference and the query in the saved-case format. Copied
      into data_files/, it becomes a regression case that
      saved_regression_cases picks up.
    - summary.txt: both scores, the shape and how the run was configured.
    - matrices.npz and diffs.png, for a thorough run only: both sets of four
      cost matrices, and a plot of the cells where they disagree.
    """
    failing_cases_directory = output_directory(settings) / "failing_cases"
    failing_cases_directory.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # mkdtemp adds a random suffix, so two cases saved in the same second do not collide.
    case_directory = Path(
        tempfile.mkdtemp(
            prefix=f"{timestamp}_ref{shape.ref_len}_query{shape.query_len}_",
            dir=failing_cases_directory,
        )
    )
    write_saved_case(case.reference, case.query[np.newaxis, :], case_directory / "case.txt")
    (case_directory / "summary.txt").write_text(
        f"DTWax score: {case.dtwax_score!r}\n"
        f"dtw-python score: {case.python_score!r}\n"
        f"query number in its run: {case.query_number}\n"
        f"{shape}\n"
        f"{configuration}\n"
        f"toolchain: {settings.toolchain}\n"
    )
    if case.dtwax_matrices is not None and case.python_matrices is not None:
        np.savez_compressed(
            case_directory / "matrices.npz",
            dtwax_matrices=case.dtwax_matrices,
            python_matrices=case.python_matrices,
        )
        save_matrix_differences_plot(
            case.dtwax_matrices,
            case.python_matrices,
            configuration.comparison_mode,
            case_directory / "diffs.png",
            title=f"dtw-python: {case.python_score!r}, DTWax: {case.dtwax_score!r}",
        )
    return case_directory


def save_matrix_differences_plot(
    dtwax_matrices: npt.NDArray[np.float32],
    python_matrices: PythonCostMatrix,
    comparison_mode: ComparisonMode,
    plot_file: Path,
    title: str,
) -> None:
    """Plot, for each of the four cost matrices, which cells agree and which do not.

    Agreement is judged as the comparison itself judges it, so a cell is
    marked as a mismatch exactly when it made the test fail.
    """
    query_len, ref_len, _num_channels = python_matrices.shape
    path_cells = score_comparison.num_path_cells_to_each_cell(query_len, ref_len)
    colour_map = mcolors.ListedColormap([MISMATCHING_CELL_COLOUR, MATCHING_CELL_COLOUR])
    colour_norm = mcolors.BoundaryNorm([0, 0.5, 1], colour_map.N)
    figure, axes = plt.subplots(2, 2, figsize=(10, 10))
    for channel, (axis, channel_name) in enumerate(
        zip(axes.flat, DEBUG_CHANNEL_NAMES, strict=True)
    ):
        cells_agree = score_comparison.values_agree(
            dtwax_matrices[:, :, channel],
            python_matrices[:, :, channel],
            path_cells,
            comparison_mode,
        )
        axis.imshow(cells_agree, cmap=colour_map, norm=colour_norm, interpolation="nearest")
        axis.xaxis.tick_top()
        axis.xaxis.set_label_position("top")
        axis.set_xlabel("reference index")
        axis.set_ylabel("query index")
        axis.set_title(f"{channel_name}: {int((~cells_agree).sum())} cells differ")
    figure.suptitle(title, fontsize=14)
    figure.legend(
        handles=[
            mpatches.Patch(color=MATCHING_CELL_COLOUR, label="matches dtw-python"),
            mpatches.Patch(color=MISMATCHING_CELL_COLOUR, label="differs from dtw-python"),
        ],
        loc="lower center",
        ncol=2,
        fontsize=12,
    )
    figure.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def read_debug_matrix(
    debug_file: Path, ref_len: int, query_len: int, num_queries: int
) -> DebugCostMatrices:
    """Read the debug cost matrices that a debug build of DTWax wrote for every query.

    The file is one `float4` per cell with no header: query after query, and
    within a query one row per query index, each holding `ref_len` cells.
    Raises DTWaxError if the file does not have exactly the size of that layout.
    """
    data = debug_file.read_bytes()
    expected_num_bytes = num_queries * query_len * ref_len * BYTES_PER_DEBUG_CELL
    if len(data) != expected_num_bytes:
        message = (
            f"The debug file {debug_file} holds {len(data)} bytes, but {num_queries} cost "
            f"matrices of {query_len} x {ref_len} cells take {expected_num_bytes} bytes."
        )
        raise DTWaxError(message)
    return (
        np.frombuffer(data, dtype=DEBUG_FLOAT_DTYPE)
        .astype(np.float32)
        .reshape(num_queries, query_len, ref_len, FLOATS_PER_DEBUG_CELL)
    )


def read_and_delete_debug_matrices(
    dtwax_output: DTWaxOutput, shape: DataShape
) -> DebugCostMatrices:
    """Load the debug cost matrices from the file that DTWax's output names, then delete it."""
    if dtwax_output.debug_matrix_file is None:
        message = (
            'DTWax did not print a "Writing debug data to" line. '
            "Only the debug build, which a thorough run uses, writes the cost matrices."
        )
        raise DTWaxError(message)
    matrices = read_debug_matrix(
        dtwax_output.debug_matrix_file, shape.ref_len, shape.query_len, shape.num_queries
    )
    dtwax_output.debug_matrix_file.unlink()
    return matrices


def parse_dtwax_stdout(stdout: str, shape: DataShape) -> DTWaxOutput:
    """Extract the scores, timings and debug file name from what DTWax printed.

    DTWax prints a `Results:` line, a header line, and then one row per query:
    query number, QUERY_LEN, REF_LEN and score, separated by tabs. The rows
    are checked against the shape DTWax was built for. Raises DTWaxError
    unless there is exactly one row per query, numbered in order from 0, each
    repeating the expected lengths and ending in a number. A binary left over
    from a build for another shape, or a result table cut short, therefore
    cannot be mistaken for a result.
    """
    lines = stdout.splitlines()
    try:
        results_line_number = lines.index(RESULTS_HEADING)
    except ValueError:
        message = f'DTWax did not print a "{RESULTS_HEADING}" line.'
        raise DTWaxError(message) from None

    scores: list[float] = []
    for line in lines[results_line_number + 1 :]:
        fields = line.split("\t")
        # Special case: the header line and anything printed after the table
        # (timings, the debug file name) do not start with a query number.
        if len(fields) != NUM_RESULT_COLUMNS or not fields[0].isdecimal():
            continue
        expected_start = [str(len(scores)), str(shape.query_len), str(shape.ref_len)]
        if fields[:3] != expected_start:
            message = (
                f"DTWax printed the result row {line!r}, but the next row should start with "
                f"query number {len(scores)}, QUERY_LEN {shape.query_len} and REF_LEN "
                f"{shape.ref_len}. The binary may have been built for another shape."
            )
            raise DTWaxError(message)
        try:
            # Special case: "inf" and "nan" are numbers here. They are kept, so
            # that the comparison reports them as mismatches of that query.
            scores.append(float(fields[3]))
        except ValueError:
            message = f"DTWax printed the result row {line!r}, whose score is not a number."
            raise DTWaxError(message) from None
    if len(scores) != shape.num_queries:
        message = f"DTWax printed {len(scores)} result rows for {shape.num_queries} queries."
        raise DTWaxError(message)

    timings_in_ms: dict[str, float] = {}
    debug_matrix_file: Path | None = None
    for line in lines:
        timing_match = TIMING_LINE_PATTERN.fullmatch(line)
        if timing_match:
            timings_in_ms[timing_match.group("label")] = float(timing_match.group("milliseconds"))
        if line.startswith(DEBUG_FILE_LINE_START):
            debug_matrix_file = Path(line.removeprefix(DEBUG_FILE_LINE_START).strip())
    return DTWaxOutput(scores, timings_in_ms, debug_matrix_file)


def as_float32_signal(signal: Signal) -> Float32Signal:
    """Convert one signal to the 32-bit floats that DTWax computes with."""
    float32_signal = _as_float32(signal)
    if float32_signal.ndim != 1:
        message = f"A signal must be one-dimensional, but this one has shape {float32_signal.shape}"
        raise ValueError(message)
    _require_all_finite(float32_signal, "signal")
    return float32_signal


def as_float32_queries(queries: SignalBatch) -> Float32SignalBatch:
    """Convert equally long queries to the 32-bit floats that DTWax computes with."""
    float32_queries = _as_float32(queries)
    if float32_queries.ndim != 2:  # noqa: PLR2004 (two axes: query number and query index)
        message = (
            "The queries must form a table with one query per row, "
            f"but they have shape {float32_queries.shape}"
        )
        raise ValueError(message)
    _require_all_finite(float32_queries, "queries")
    return float32_queries


def _as_float32(values: Signal | SignalBatch) -> npt.NDArray[np.float32]:
    # A value too large for a 32-bit float becomes infinity here without a
    # warning, and `_require_all_finite` then rejects it.
    with np.errstate(over="ignore"):
        return np.asarray(values, dtype=np.float32)


def _require_all_finite(values: npt.NDArray[np.float32], description: str) -> None:
    # Special case: DTWax's text reader cannot read "inf" or "nan", and a value
    # too large for a 32-bit float would silently become infinity.
    if not np.all(np.isfinite(values)):
        message = f"The {description} must hold only finite values that fit in a 32-bit float."
        raise ValueError(message)


def _float32_values_as_text(values: Float32Signal) -> str:
    return " ".join(FLOAT32_ROUND_TRIP_FORMAT.format(value) for value in values)


def write_reference_data(reference: Signal, file_path: Path) -> Path:
    """Write the reference as one line of text that reads back as the same 32-bit floats."""
    file_path.write_text(_float32_values_as_text(as_float32_signal(reference)) + "\n")
    return file_path


def write_query_data(queries: SignalBatch, file_path: Path, query_format: QueryFormat) -> Path:
    """Write the queries in the given format, with no loss against their 32-bit float values."""
    float32_queries = as_float32_queries(queries)
    match query_format:
        case QueryFormat.TEXT:
            file_path.write_text(
                "".join(_float32_values_as_text(query) + "\n" for query in float32_queries)
            )
        case QueryFormat.BINARY:
            # Row-major: all of query 0, then all of query 1, and so on.
            file_path.write_bytes(float32_queries.astype(BINARY_QUERY_DTYPE).tobytes(order="C"))
    return file_path


def read_reference_data(file_path: Path) -> Float32Signal:
    """Read a reference file as the 32-bit floats that DTWax reads from it."""
    lines = file_path.read_text().splitlines()
    if len(lines) != 1:
        message = f"{file_path} must hold the reference on exactly one line, not {len(lines)}."
        raise DTWaxError(message)
    return np.array(lines[0].split(), dtype=np.float32)


def read_query_data(
    file_path: Path, query_format: QueryFormat, query_len: int
) -> Float32SignalBatch:
    """Read a query file as the 32-bit floats that DTWax reads from it, one query per row."""
    match query_format:
        case QueryFormat.TEXT:
            values = np.array(file_path.read_text().split(), dtype=np.float32)
        case QueryFormat.BINARY:
            data = file_path.read_bytes()
            if len(data) % BINARY_QUERY_DTYPE.itemsize != 0:
                message = f"{file_path} holds {len(data)} bytes, which is not whole 32-bit floats."
                raise DTWaxError(message)
            values = np.frombuffer(data, dtype=BINARY_QUERY_DTYPE).astype(np.float32)
    if len(values) % query_len != 0:
        message = (
            f"{file_path} holds {len(values)} values, "
            f"which is not a whole number of queries of length {query_len}."
        )
        raise DTWaxError(message)
    return values.reshape(-1, query_len)


def write_saved_case(reference: Signal, queries: SignalBatch, file_path: Path) -> Path:
    """Write a reference and queries as one text file in the saved-case format.

    The first line is the reference and every following line is one query,
    all written so that they read back as the same 32-bit floats.
    """
    lines = [as_float32_signal(reference), *as_float32_queries(queries)]
    file_path.write_text("".join(_float32_values_as_text(line) + "\n" for line in lines))
    return file_path


def read_saved_case(file_path: Path) -> tuple[Float32Signal, Float32SignalBatch]:
    """Read a saved case: the reference from the first line, one query from each further line.

    The shape of the data is whatever the file holds. Raises DTWaxError if the
    file has no reference, no query, or queries of unequal length.
    """
    lines = [line.split() for line in file_path.read_text().splitlines() if line.strip()]
    if len(lines) < 2:  # noqa: PLR2004 (one reference line and at least one query line)
        message = f"{file_path} must hold a reference line and at least one query line."
        raise DTWaxError(message)
    query_lengths = {len(line) for line in lines[1:]}
    if len(query_lengths) != 1:
        message = f"The queries in {file_path} have unequal lengths: {sorted(query_lengths)}."
        raise DTWaxError(message)
    return np.array(lines[0], dtype=np.float32), np.array(lines[1:], dtype=np.float32)


def valid_segment_sizes(ref_len: int, candidate_segment_sizes: Sequence[int]) -> list[int]:
    """Return the candidates for which `ref_len` is a whole number of 64 * segment_size tiles."""
    return [
        segment_size
        for segment_size in candidate_segment_sizes
        if ref_len % (WARP_SIZE * segment_size) == 0
    ]


def write_data(reference: Signal, queries: SignalBatch, query_format: QueryFormat) -> DataFiles:
    """Write the reference and the queries to temporary files and return where they are.

    Each call overwrites the files of the previous one.
    """
    data_files = DataFiles(
        reference_file=scratch_directory() / "reference.data",
        query_file=scratch_directory() / "queries.data",
        query_format=query_format,
    )
    write_reference_data(reference, data_files.reference_file)
    write_query_data(queries, data_files.query_file, query_format)
    return data_files


def read_data(data_files: DataFiles, query_len: int) -> tuple[Float32Signal, Float32SignalBatch]:
    """Read both input files back as the 32-bit floats that DTWax reads from them."""
    return (
        read_reference_data(data_files.reference_file),
        read_query_data(data_files.query_file, data_files.query_format, query_len),
    )


def load_protein_templates(bucket_file: Path) -> list[list[float]]:
    """Load the template signals of one bucket, or skip the test if the file is not there."""
    if not bucket_file.is_file():
        message = (
            f"the template data file {bucket_file} does not exist. "
            "The protein lookup data is not part of the repository"
        )
        raise PrerequisiteMissingError(message)
    with bucket_file.open("rb") as open_bucket_file:
        # The pickle is the lab's own data file, not untrusted input. Its
        # second item is a list of records, and the third item of each
        # record is a template signal. The rest of the layout is not used.
        pickled_records: list[Any] = pickle.load(open_bucket_file)[1]  # noqa: S301
    return [list(record[2]) for record in pickled_records]


def _run_command(command: Sequence[str], description: str, working_directory: Path) -> str:
    """Run one command of the toolchain and return what it printed to standard output.

    Raises DTWaxError, with the command's error output, if it cannot be
    started or ends with a non-zero exit code.
    """
    try:
        # The command comes from the toolchain: this repository's own build
        # script and binary, or what the person running the harness put in
        # the environment variables above.
        result = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, check=True, cwd=working_directory
        )
    except subprocess.CalledProcessError as error:
        message = (
            f"{description} failed with exit code {error.returncode}. "
            f"Command: {shlex.join(command)}\nstderr:\n{error.stderr.strip()}"
        )
        raise DTWaxError(message) from error
    except OSError as error:
        # Special case: the program does not exist or is not executable, for
        # example a binary that the build did not produce.
        message = f"{description} could not be started ({error}). Command: {shlex.join(command)}"
        raise DTWaxError(message) from error
    return result.stdout


# The name matches the DTWax binary's own spelling.
def launch_DTWax(  # noqa: N802
    data_files: DataFiles, shape: DataShape, toolchain: DTWaxToolchain, *, thorough: bool = False
) -> DTWaxOutput:
    """Build DTWax for the given data shape, run it, and return what it printed.

    A thorough run uses the debug build, which also writes every cost matrix to a file.
    Raises InvalidShapeError, before building, if DTWax cannot process the shape,
    and DTWaxError if the build or the run fails or the output is not as expected.
    """
    validate_data_shape(shape)
    build_command = [
        *toolchain.build_command,
        "-ref_len",
        str(shape.ref_len),
        "-query_len",
        str(shape.query_len),
        "-num_reads",
        str(shape.num_queries),
        "-segment_size",
        str(shape.segment_size),
        "-query_batch_size",
        str(shape.query_batch_size),
    ]
    if thorough:
        build_command.append("-debug")
    # The query file's format is always stated and never left to the binary's default.
    run_command = [
        *(toolchain.debug_run_command if thorough else toolchain.run_command),
        str(data_files.reference_file),
        str(data_files.query_file),
        "--query-format",
        data_files.query_format.value,
    ]
    # DTWax runs in the scratch directory, so that the debug file it writes
    # relative to its working directory stays out of the source tree.
    run_directory = scratch_directory()
    (run_directory / DEBUG_OUTPUT_DIRECTORY_NAME).mkdir(exist_ok=True)

    print("Building DTWax", end="\r")
    start_time = time.perf_counter()
    _run_command(build_command, "Building DTWax", run_directory)
    print(f"DTWax built in {(time.perf_counter() - start_time) * 1000:.2f} ms")

    print("Running DTWax  ")
    start_time = time.perf_counter()
    stdout = _run_command(run_command, "Running DTWax", run_directory)
    print(f"DTWax ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")

    dtwax_output = parse_dtwax_stdout(stdout, shape)
    if dtwax_output.debug_matrix_file is None:
        return dtwax_output
    # DTWax prints the debug file's name relative to the directory it ran in.
    return dataclasses.replace(
        dtwax_output, debug_matrix_file=run_directory / dtwax_output.debug_matrix_file
    )


def _map_over_queries[Result](
    score_one_query: Callable[[Float32Signal], Result],
    reference: Float32Signal,
    queries: Float32SignalBatch,
) -> list[Result]:
    """Apply a dtw-python function to every query, in parallel if the work is large enough."""
    num_cells = queries.size * len(reference)
    if num_cells < MIN_CELLS_WORTH_A_PROCESS_POOL:
        return [score_one_query(query) for query in queries]
    with mp.Pool(processes=min(len(queries), mp.cpu_count())) as pool:
        return pool.map(score_one_query, list(queries))


def launch_python_dtw(reference: Float32Signal, queries: Float32SignalBatch) -> list[float]:
    """Score every query against the reference with dtw-python."""
    print("Running dtw-python", end="\r")
    start_time = time.perf_counter()
    python_scores = _map_over_queries(
        functools.partial(python_dtw_score, reference), reference, queries
    )
    print(f"dtw-python ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")
    return python_scores


def launch_python_dtw_with_cost_matrices(
    reference: Float32Signal, queries: Float32SignalBatch
) -> list[tuple[float, PythonCostMatrix]]:
    """Like `launch_python_dtw`, but also return each query's cost matrix."""
    print("Running dtw-python", end="\r")
    start_time = time.perf_counter()
    python_scores_and_cost_matrices = _map_over_queries(
        functools.partial(python_dtw_score_matrix, reference), reference, queries
    )
    print(f"dtw-python ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")
    return python_scores_and_cost_matrices


def python_dtw_score(reference: Signal, query: Signal) -> float:
    """Return the dtw-python score of one query against the reference, in 64-bit precision."""
    return float(
        dtw(
            query,
            reference,
            step_pattern="symmetric1",
            dist_method="sqeuclidean",
            distance_only=True,
        ).distance
    )


def python_dtw_score_matrix(reference: Signal, query: Signal) -> tuple[float, PythonCostMatrix]:
    """Return the dtw-python score and cost matrix of one query against the reference."""
    alignment = dtw(
        query, reference, step_pattern="symmetric1", dist_method="sqeuclidean", keep_internals=True
    )
    return float(alignment.distance), alignment.costMatrix


def get_all_python_costs(python_costs: PythonCostMatrix) -> PythonCostMatrix:
    """Compute the costs_left, costs_top and costs_diag matrices from a dtw-python cost matrix.

    The result has the layout of DTWax's debug output for one query: indexed as
    [query index, reference index, channel], with the channels in the order
    cost, left, top, diagonal.
    """
    query_len, ref_len = python_costs.shape
    inf_col = np.full((query_len, 1), np.inf)
    inf_row = np.full((1, ref_len), np.inf)
    python_costs_left = np.hstack((inf_col, python_costs[:, :-1]))
    python_costs_top = np.vstack((inf_row, python_costs[:-1, :]))
    python_costs_diag = np.vstack((inf_row, python_costs[:-1, :]))
    python_costs_diag = np.hstack((inf_col, python_costs_diag[:, :-1]))
    python_costs_diag[0, 0] = 0
    return np.stack((python_costs, python_costs_left, python_costs_top, python_costs_diag), axis=-1)


def compare_scores_and_matrices(
    dtwax_results: list[tuple[float, npt.NDArray[np.float32]]],
    python_results: list[tuple[float, PythonCostMatrix]],
    comparison_mode: ComparisonMode,
) -> list[bool]:
    """Report, per query, whether DTWax's score and four cost matrices match dtw-python's.

    Each result is a score and that query's matrices, indexed as
    [query index, reference index, channel].
    """
    print(f"Analyzing results (scores and cost matrices, {comparison_mode.value})")
    comparisons = [
        compare_score_and_matrix(dtwax_result, python_result, comparison_mode)
        for dtwax_result, python_result in zip(dtwax_results, python_results, strict=True)
    ]

    print(f"{sum(comparisons)}/{len(comparisons)} queries were correctly processed")
    if all(comparisons):
        print("\033[92mTest passed.\033[0m")  # prints in green
    else:
        print("\033[91mTest failed.\033[0m")  # prints in red
    return comparisons


def scores_agree(
    dtwax_scores: Sequence[float],
    python_scores: Sequence[float],
    query_len: int,
    ref_len: int,
    comparison_mode: ComparisonMode,
) -> npt.NDArray[np.bool_]:
    """Report, per query, whether the score DTWax printed agrees with dtw-python's."""
    return score_comparison.values_agree(
        np.array(dtwax_scores, dtype=np.float64),
        np.array(python_scores, dtype=np.float64),
        score_comparison.num_path_cells_to_final_cell(query_len, ref_len),
        comparison_mode,
        absolute_tolerance=PRINTED_SCORE_ROUNDING,
    )


def compare_scores(
    dtwax_scores: list[float],
    python_scores: list[float],
    query_len: int,
    ref_len: int,
    comparison_mode: ComparisonMode,
) -> list[bool]:
    """Report, per query, whether DTWax's score matches the dtw-python score."""
    print(f"Analyzing results (just the scores, {comparison_mode.value})")
    if len(dtwax_scores) != len(python_scores):
        message = f"DTWax printed {len(dtwax_scores)} scores for {len(python_scores)} queries."
        raise DTWaxError(message)
    agreements = scores_agree(dtwax_scores, python_scores, query_len, ref_len, comparison_mode)
    mismatches = [
        (query_number, dtwax_scores[query_number], python_scores[query_number])
        for query_number in np.flatnonzero(~agreements).tolist()
    ]

    if len(mismatches) == 0:
        print("\033[92mTest passed.\033[0m")  # prints in green
    else:
        print("\033[91mTest failed.\033[0m")  # prints in red
        print(f"\tMismatched scores: {len(mismatches)}/{len(dtwax_scores)}")
        for query_number, dtwax_score, python_score in mismatches:
            print(f"Query {query_number}: DTWax {dtwax_score!r}, Python {python_score!r}")

    return [bool(agreement) for agreement in agreements]


def rankings_agree(
    dtwax_scores: Sequence[float], python_scores: Sequence[float], minimum_correlation: float
) -> bool:
    """Report whether DTWax ranks the queries as dtw-python does.

    The measure is the Spearman rank correlation, which is 1 for identical
    rankings. Special case: it is undefined (NaN) when either side gives every
    query the same score, and that counts as disagreement.
    """
    correlation = float(spearmanr(python_scores, dtwax_scores).statistic)
    agree = correlation >= minimum_correlation
    print(
        f"Spearman rank correlation: {correlation:.6f} "
        f"({'at least' if agree else 'NOT at least'} the required {minimum_correlation})"
    )
    return agree


def compare_matrix(
    dtwax_matrix: npt.NDArray[np.float32],
    python_matrix: npt.NDArray[np.float64],
    comparison_mode: ComparisonMode,
    channel_name: str,
) -> bool:
    """Report whether two matrices, indexed as [query index, reference index], agree cell by cell.

    A cell's tolerance comes from the longest warping path to that cell. The
    neighbour matrices (left, top, diagonal) hold costs of cells with shorter
    paths, so the same tolerance is valid for them, if slightly generous.
    """
    query_len, ref_len = python_matrix.shape
    agreements = score_comparison.values_agree(
        dtwax_matrix,
        python_matrix,
        score_comparison.num_path_cells_to_each_cell(query_len, ref_len),
        comparison_mode,
    )
    mismatched_cells = np.argwhere(~agreements)
    if len(mismatched_cells) > 0:
        print(
            f"{channel_name}: {len(mismatched_cells)}/{agreements.size} "
            f"({len(mismatched_cells) / agreements.size:.2%}) cells did not match. "
            "First mismatches as (query index, reference index): "
            f"{[tuple(cell) for cell in mismatched_cells[:10].tolist()]}"
        )
    return len(mismatched_cells) == 0


def compare_score_and_matrix(
    dtwax_result: tuple[float, npt.NDArray[np.float32]],
    python_result: tuple[float, PythonCostMatrix],
    comparison_mode: ComparisonMode,
) -> bool:
    """Report whether one query's DTWax score and four cost matrices match dtw-python's.

    Both sets of matrices are indexed as [query index, reference index, channel].
    """
    dtwax_score, dtwax_matrices = dtwax_result
    python_score, python_matrices = python_result
    query_len, ref_len, _num_channels = python_matrices.shape
    scores_match = bool(
        scores_agree([dtwax_score], [python_score], query_len, ref_len, comparison_mode)[0]
    )
    if not scores_match:
        print(f"DTWax score {dtwax_score!r} does not match Python score {python_score!r}")
    # Every channel is compared, without stopping at the first that differs,
    # so that the report names all of them.
    channels_match = [
        compare_matrix(
            dtwax_matrices[:, :, channel], python_matrices[:, :, channel], comparison_mode, name
        )
        for channel, name in enumerate(DEBUG_CHANNEL_NAMES)
    ]
    return scores_match and all(channels_match)
