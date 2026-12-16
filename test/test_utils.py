"""Helpers that build and run DTWax and compare its results with dtw-python."""

import atexit
import dataclasses
import enum
import functools
import multiprocessing as mp
import pickle
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
# The one place where the harness saves anything meant to be looked at later,
# such as plots. It is created on demand and ignored by git.
OUTPUT_DIR = SCRIPT_DIR / "test_output"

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


def output_directory() -> Path:
    """Return the directory for plots and other kept output, creating it if needed."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def run_test(reference: Signal, queries: SignalBatch, configuration: RunConfiguration) -> bool:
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
    query_format = configuration.query_format
    ref_data_file, queries_data_file = write_data(reference, queries, query_format)
    # dtw-python is given what the files hold, which is what DTWax will read.
    reference_in_file = read_reference_data(ref_data_file)
    queries_in_file = read_query_data(queries_data_file, query_format, shape.query_len)
    ref_len, query_len, _num_queries = shape.ref_len, shape.query_len, shape.num_queries
    if configuration.comparison_mode is ComparisonMode.EXACT:
        score_comparison.require_exact_arithmetic(reference_in_file, queries_in_file)

    dtwax_output = launch_DTWax(
        ref_data_file,
        queries_data_file,
        shape,
        thorough=configuration.thorough,
        query_format=query_format,
    )
    if configuration.thorough:
        python_scores_and_cost_matrices = launch_python_dtw_with_cost_matrices(
            reference_in_file, queries_in_file
        )
        dtwax_matrices = read_and_delete_debug_matrices(dtwax_output, shape)
        dtwax_scores_and_cost_matrices = list(zip(dtwax_output.scores, dtwax_matrices, strict=True))
        return compare_scores_and_matrices(
            dtwax_scores_and_cost_matrices,
            python_scores_and_cost_matrices,
            configuration.comparison_mode,
        )
    python_scores = launch_python_dtw(reference_in_file, queries_in_file)
    return compare_scores(
        dtwax_output.scores, python_scores, query_len, ref_len, configuration.comparison_mode
    )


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


def write_data(
    reference: Signal, queries: SignalBatch, query_format: QueryFormat
) -> tuple[Path, Path]:
    """Write the reference and the queries to temporary files and return both paths.

    Each call overwrites the files of the previous one.
    """
    ref_data_file = scratch_directory() / "reference.data"
    write_reference_data(reference, ref_data_file)
    query_data_file = scratch_directory() / "queries.data"
    write_query_data(queries, query_data_file, query_format)
    return ref_data_file, query_data_file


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


# The name matches the DTWax binary's own spelling.
def launch_DTWax(  # noqa: N802
    ref_data_file: Path,
    queries_data_file: Path,
    shape: DataShape,
    *,
    thorough: bool = False,
    query_format: QueryFormat,
) -> DTWaxOutput:
    """Build DTWax for the given data shape, run it, and return what it printed.

    A thorough run uses the debug build, which also writes every cost matrix to a file.
    Raises InvalidShapeError, before building, if DTWax cannot process the shape,
    and DTWaxError if the build or the run fails or the output is not as expected.
    """
    validate_data_shape(shape)
    build_script = SCRIPT_DIR.parent / "build" / "build_DTWax_v2.sh"
    build_command = [
        str(build_script),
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
        main_executable = SCRIPT_DIR.parent / "src" / "main_debug"
    else:
        main_executable = SCRIPT_DIR.parent / "src" / "main"

    print("Building DTWax", end="\r")
    start_time = time.perf_counter()
    try:
        # The command is this repository's own build script with numeric arguments.
        subprocess.run(  # noqa: S603
            build_command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True
        )
    except subprocess.CalledProcessError as error:
        message = f"Building DTWax failed. stderr:\n{error.stderr.strip()}"
        raise DTWaxError(message) from error
    print(f"DTWax built in {(time.perf_counter() - start_time) * 1000:.2f} ms")

    print("Running DTWax  ")
    start_time = time.perf_counter()
    try:
        # The command is the binary built above with two data file paths and
        # the query file's format, which is always stated and never left to
        # the binary's default.
        result = subprocess.run(  # noqa: S603
            [
                str(main_executable),
                str(ref_data_file),
                str(queries_data_file),
                "--query-format",
                query_format.value,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        message = f"Running DTWax failed. stderr:\n{error.stderr.strip()}"
        raise DTWaxError(message) from error

    print(f"DTWax ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")

    return parse_dtwax_stdout(result.stdout, shape)


def launch_python_dtw(reference: Float32Signal, queries: Float32SignalBatch) -> list[float]:
    """Score every query against the reference with dtw-python."""
    print("Running dtw-python", end="\r")
    start_time = time.perf_counter()
    with mp.Pool(processes=min(len(queries), mp.cpu_count())) as pool:
        python_scores = pool.map(functools.partial(python_dtw_score, reference), list(queries))
    print(f"dtw-python ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")
    return python_scores


def launch_python_dtw_with_cost_matrices(
    reference: Float32Signal, queries: Float32SignalBatch
) -> list[tuple[float, PythonCostMatrix]]:
    """Like `launch_python_dtw`, but also return each query's cost matrix."""
    print("Running dtw-python", end="\r")
    start_time = time.perf_counter()
    with mp.Pool(processes=min(len(queries), mp.cpu_count())) as pool:
        python_scores_and_cost_matrices = pool.map(
            functools.partial(python_dtw_score_matrix, reference), list(queries)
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
    dtwax_results: list[tuple[float, DebugCostMatrices]],
    python_results: list[tuple[float, PythonCostMatrix]],
    comparison_mode: ComparisonMode,
) -> bool:
    """Report whether every query's DTWax score and cost matrices match dtw-python's."""
    print(f"Analyzing results (scores and cost matrices, {comparison_mode.value})")
    comparisons = [
        compare_score_and_matrix(
            dtwax_result, (python_score, get_all_python_costs(python_matrix)), comparison_mode
        )
        for dtwax_result, (python_score, python_matrix) in zip(
            dtwax_results, python_results, strict=True
        )
    ]

    print(f"{sum(comparisons)}/{len(comparisons)} queries were correctly processed")
    if all(comparisons):
        print("\033[92mTest passed.\033[0m")  # prints in green
    else:
        print("\033[91mTest failed.\033[0m")  # prints in red
    return all(comparisons)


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
) -> bool:
    """Report whether every DTWax score matches the dtw-python score of the same query."""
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

    return len(mismatches) == 0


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
    dtwax_result: tuple[float, DebugCostMatrices],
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
