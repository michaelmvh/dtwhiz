"""Helpers that build and run DTWax and compare its results with dtw-python."""

import atexit
import enum
import functools
import math
import multiprocessing as mp
import re
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from dtw import dtw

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

# DTWax writes one `float4` per cost matrix cell: four 32-bit floats.
FLOATS_PER_DEBUG_CELL = 4
BYTES_PER_DEBUG_CELL = 16


class DTWaxError(RuntimeError):
    """Building or running DTWax failed, or its output was not what the harness expects."""


class QueryFormat(enum.StrEnum):
    """How a query file is encoded. The values are DTWax's `--query-format` arguments."""

    # One query per line, values separated by spaces.
    TEXT = "text"
    # Raw little-endian 32-bit floats, query after query, with no header.
    BINARY = "binary"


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


def run_test(
    reference: Signal,
    queries: SignalBatch,
    segment_size: int = 1,
    *,
    thorough: bool = False,
    query_format: QueryFormat = QueryFormat.BINARY,
) -> bool:
    """Run DTWax and dtw-python on the same signals and report whether they agree."""
    ref_data_file, queries_data_file = write_data(reference, queries, query_format)
    # dtw-python is given what the files hold, which is what DTWax will read.
    reference_in_file = read_reference_data(ref_data_file)
    queries_in_file = read_query_data(queries_data_file, query_format, query_len=len(queries[0]))
    dtwax_scores, dtwax_stdout = launch_DTWax(
        ref_data_file,
        queries_data_file,
        len(reference),
        len(queries[0]),
        len(queries),
        segment_size,
        thorough=thorough,
        query_format=query_format,
    )
    if thorough:
        python_scores_and_cost_matrices = launch_python_dtw_with_cost_matrices(
            reference_in_file, queries_in_file
        )
        dtwax_matrices = process_stdout(dtwax_stdout, len(reference), len(queries[0]), len(queries))
        dtwax_scores_and_cost_matrices = list(zip(dtwax_scores, dtwax_matrices, strict=True))
        return compare_scores_and_matrices(
            dtwax_scores_and_cost_matrices, python_scores_and_cost_matrices
        )
    python_scores = launch_python_dtw(reference_in_file, queries_in_file)
    return compare_scores(dtwax_scores, python_scores)


def read_debug_matrix(
    debug_file: Path, ref_len: int, query_len: int, num_queries: int
) -> DebugCostMatrices:
    """Read the debug cost matrices that a debug build of DTWax wrote for every query."""
    data = debug_file.read_bytes()

    num_cells = len(data) // BYTES_PER_DEBUG_CELL

    cells = [
        struct.unpack(
            f"{FLOATS_PER_DEBUG_CELL}f",
            data[cell_index * BYTES_PER_DEBUG_CELL : (cell_index + 1) * BYTES_PER_DEBUG_CELL],
        )
        for cell_index in range(num_cells)
    ]

    return np.array(cells, dtype=np.float32).reshape(
        num_queries, query_len, ref_len, FLOATS_PER_DEBUG_CELL
    )


def process_stdout(
    dtwax_stdout: list[str], ref_len: int, query_len: int, num_queries: int
) -> DebugCostMatrices:
    """Load the debug cost matrices from the file that DTWax's output names, then delete it."""
    for line in dtwax_stdout:
        if line.startswith("Writing debug data to"):
            debug_file = Path(line.split()[-1])
            matrices = read_debug_matrix(debug_file, ref_len, query_len, num_queries)
            debug_file.unlink()
            return matrices
    message = (
        'DTWax did not print a "Writing debug data to" line. '
        "Only the debug build, which a thorough run uses, writes the cost matrices."
    )
    raise DTWaxError(message)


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


# The name matches the DTWax binary's own spelling, and eight parameters are
# what the build script and the binary need between them.
def launch_DTWax(  # noqa: N802, PLR0913, PLR0917
    ref_data_file: Path,
    queries_data_file: Path,
    ref_len: int,
    query_len: int,
    num_queries: int,
    segment_size: int = 1,
    query_batch_size: int = 64,
    *,
    thorough: bool = False,
    query_format: QueryFormat,
) -> tuple[list[float], list[str]]:
    """Build DTWax for the given data shape, run it, and return its scores and output lines.

    A thorough run uses the debug build, which also writes every cost matrix to a file.
    Raises DTWaxError if the build or the run fails.
    """
    build_script = SCRIPT_DIR.parent / "build" / "build_DTWax_v2.sh"
    build_command = [
        str(build_script),
        "-ref_len",
        str(ref_len),
        "-query_len",
        str(query_len),
        "-num_reads",
        str(num_queries),
        "-segment_size",
        str(segment_size),
        "-query_batch_size",
        str(query_batch_size),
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

    # The scores are the last column of the table that follows the "Results:" line.
    dtwax_stdout = result.stdout.strip().split("\n")
    found_results = False
    scores: list[float] = []
    for line in dtwax_stdout:
        if "Results:" in line:
            found_results = True
            continue
        if found_results and re.match(r"^\d+\s+\d+\s+\d+\s+\d+", line.strip()):
            scores.append(float(line.strip().split()[-1]))
    return scores, dtwax_stdout


def launch_python_dtw(reference: Float32Signal, queries: Float32SignalBatch) -> list[np.float32]:
    """Score every query against the reference with dtw-python."""
    print("Running dtw-python", end="\r")
    start_time = time.perf_counter()
    with mp.Pool(processes=min(len(queries), mp.cpu_count())) as pool:
        python_scores = pool.map(functools.partial(python_dtw_score, reference), list(queries))
    print(f"dtw-python ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")
    return python_scores


def launch_python_dtw_with_cost_matrices(
    reference: Float32Signal, queries: Float32SignalBatch
) -> list[tuple[np.float32, PythonCostMatrix]]:
    """Like `launch_python_dtw`, but also return each query's cost matrix."""
    print("Running dtw-python", end="\r")
    start_time = time.perf_counter()
    with mp.Pool(processes=min(len(queries), mp.cpu_count())) as pool:
        python_scores_and_cost_matrices = pool.map(
            functools.partial(python_dtw_score_matrix, reference), list(queries)
        )
    print(f"dtw-python ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")
    return python_scores_and_cost_matrices


def python_dtw_score(reference: Signal, query: Signal) -> np.float32:
    """Return the dtw-python score of one query against the reference."""
    distance = dtw(
        reference, query, step_pattern="symmetric1", dist_method="sqeuclidean", distance_only=True
    ).distance
    return np.float32(distance)  # match the 32-bit float precision of DTWax


def python_dtw_score_matrix(
    reference: Signal, query: Signal
) -> tuple[np.float32, PythonCostMatrix]:
    """Return the dtw-python score and cost matrix of one query against the reference."""
    alignment = dtw(
        query, reference, step_pattern="symmetric1", dist_method="sqeuclidean", keep_internals=True
    )
    return np.float32(alignment.distance), alignment.costMatrix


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
    python_results: list[tuple[np.float32, PythonCostMatrix]],
) -> bool:
    """Report whether every query's DTWax score and cost matrices match dtw-python's."""
    print("Analyzing results (scores and cost matrices)")
    python_results_with_all_costs = [
        (score, get_all_python_costs(matrix)) for score, matrix in python_results
    ]
    comparisons = [
        compare_score_and_matrix(dtwax_result, python_result)
        for dtwax_result, python_result in zip(
            dtwax_results, python_results_with_all_costs, strict=True
        )
    ]

    print(f"{sum(comparisons)}/{len(comparisons)} queries were correctly processed")
    if all(comparisons):
        print("\033[92mTest passed.\033[0m")  # prints in green
    else:
        print("\033[91mTest failed.\033[0m")  # prints in red
    return all(comparisons)


def compare_scores(dtwax_scores: list[float], python_scores: list[np.float32]) -> bool:
    """Report whether every DTWax score matches the dtw-python score of the same query."""
    print("Analyzing results (just the scores)")
    mismatches = [
        (dtwax_score, python_score)
        for dtwax_score, python_score in zip(dtwax_scores, python_scores, strict=True)
        if not compare_score(dtwax_score, python_score)
    ]

    if len(mismatches) == 0:
        print("\033[92mTest passed.\033[0m")  # prints in green
    else:
        print("\033[91mTest failed.\033[0m")  # prints in red
        print(f"\tMismatched scores: {len(mismatches)}/{len(dtwax_scores)}")
        for dtwax_score, python_score in mismatches:
            print(f"DTWAX: {dtwax_score}, Python: {python_score}")

    return len(mismatches) == 0


# TODO(test-harness-repair): the tolerance is absolute, so it is far stricter
# for large scores than for small ones.
def compare_score(
    score_a: float | np.floating, score_b: float | np.floating, tolerance: float = 1e-3
) -> bool:
    """Report whether two scores are equal within an absolute tolerance."""
    return math.isclose(score_a, score_b, abs_tol=tolerance)


def compare_matrix(
    matrix_a: npt.NDArray[np.floating], matrix_b: npt.NDArray[np.floating], tolerance: float = 1e-3
) -> bool:
    """Report whether two matrices are equal cell by cell within an absolute tolerance."""
    mismatched_indices = [
        (i, j)
        for i, (row_a, row_b) in enumerate(zip(matrix_a, matrix_b, strict=True))
        for j, (a, b) in enumerate(zip(row_a, row_b, strict=True))
        if not compare_score(a, b, tolerance)
    ]

    if len(mismatched_indices) > 0:
        print("Mismatched indices:", mismatched_indices[:10])
    num_cells = len(matrix_a) * len(matrix_a[0])
    print(
        f"Found {len(mismatched_indices)}/{num_cells} "
        f"({len(mismatched_indices) / num_cells:.2%}) elements didn't match"
    )
    return len(mismatched_indices) == 0


def compare_score_and_matrix(
    dtwax_result: tuple[float, DebugCostMatrices],
    python_result: tuple[np.float32, PythonCostMatrix],
) -> bool:
    """Report whether one query's DTWax score and four cost matrices match dtw-python's."""
    dtwax_score, dtwax_matrices = dtwax_result
    python_score, python_matrices = python_result
    scores_match = compare_score(dtwax_score, python_score)
    print(f"score {dtwax_score} and score {python_score} match: {scores_match}")
    costs_match = compare_matrix(dtwax_matrices[:, :, 0], python_matrices[:, :, 0])
    costs_left_match = compare_matrix(dtwax_matrices[:, :, 1], python_matrices[:, :, 1])
    costs_top_match = compare_matrix(dtwax_matrices[:, :, 2], python_matrices[:, :, 2])
    costs_diag_match = compare_matrix(dtwax_matrices[:, :, 3], python_matrices[:, :, 3])
    matrices_match = costs_match and costs_left_match and costs_top_match and costs_diag_match
    print(f"matrices match: {matrices_match}")

    return scores_match and matrices_match
