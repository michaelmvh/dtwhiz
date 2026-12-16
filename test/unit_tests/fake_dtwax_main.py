"""A stand-in for the DTWax binary (src/main and src/main_debug), for the unit tests.

THIS IS A TEST DOUBLE, not DTWax. It runs on any machine, reads the same input
files, and prints output in the same format, but computes the scores with the
plain 32-bit DTW in float32_reference_dtw.py. A harness test that passes
against it shows that the harness works; it shows nothing about the GPU kernel.

    fake_dtwax_main.py --fake-build-directory DIR --fake-binary main|main_debug
        [--fake-defect DEFECT] <reference_file> <query_file> [--query-format text|binary]

As in the real binary, the option may stand anywhere and may be written
`--query-format=text`.

The part after the `--fake-...` options is DTWax's own interface: the
reference file is one line of text, the query format defaults to binary, exit
code 2 means a usage error and 1 an input error. Like the real binary it
refuses data that does not have the shape it was built for, here the shape
that fake_dtwax_build.py recorded.

`--fake-defect` makes it wrong on purpose, to prove that the harness notices:
    ignore-diagonal-step    costs computed without diagonal steps (wrong scores)
    drop-last-result-row    the last query's result row is not printed
"""

import argparse
import json
import os
import sys
from pathlib import Path

import fake_dtwax_build
import numpy as np
from float32_reference_dtw import Float32Array, float32_dtw

EXIT_CODE_INPUT_ERROR = 1
EXIT_CODE_USAGE_ERROR = 2

DEFECT_IGNORE_DIAGONAL_STEP = "ignore-diagonal-step"
DEFECT_DROP_LAST_RESULT_ROW = "drop-last-result-row"
KNOWN_DEFECTS = (DEFECT_IGNORE_DIAGONAL_STEP, DEFECT_DROP_LAST_RESULT_ROW)

QUERY_FORMATS = ("text", "binary")
BYTES_PER_FLOAT32 = 4


class InputError(Exception):
    """An input file is missing or does not hold data of the built shape."""


class UsageError(Exception):
    """The command line is not `<reference_file> <query_file> [--query-format text|binary]`."""


def parse_dtwax_arguments(arguments: list[str]) -> tuple[Path, Path, str]:
    """Parse DTWax's own arguments and return the two files and the query format."""
    usage = "Usage: main <reference_file> <query_file> [--query-format text|binary]"
    file_arguments: list[str] = []
    query_format = "binary"
    remaining_arguments = list(arguments)
    while remaining_arguments:
        argument = remaining_arguments.pop(0)
        if argument == "--query-format" or argument.startswith("--query-format="):
            # Both spellings are accepted: `--query-format text` and `--query-format=text`.
            if "=" in argument:
                query_format = argument.split("=", maxsplit=1)[1]
            elif remaining_arguments:
                query_format = remaining_arguments.pop(0)
            else:
                query_format = ""
            if query_format not in QUERY_FORMATS:
                message = f"Error: --query-format needs 'text' or 'binary'.\n{usage}"
                raise UsageError(message)
        elif argument.startswith("--"):
            message = f"Error: Unknown option '{argument}'.\n{usage}"
            raise UsageError(message)
        else:
            file_arguments.append(argument)
    if len(file_arguments) != 2:  # noqa: PLR2004 (the reference file and the query file)
        message = f"Error: Invalid number of arguments.\n{usage}"
        raise UsageError(message)
    return Path(file_arguments[0]), Path(file_arguments[1]), query_format


def read_reference(reference_file: Path, ref_len: int) -> Float32Array:
    """Read one line of exactly `ref_len` space-separated values."""
    if not reference_file.is_file():
        message = f"Error: File '{reference_file}' does not exist or cannot be opened."
        raise InputError(message)
    lines = reference_file.read_text().splitlines()
    values = np.array(lines[0].split() if lines else [], dtype=np.float32)
    if len(values) != ref_len:
        message = (
            f"Error: Reference line contains {len(values)} numbers, not the expected "
            f"REF_LEN={ref_len}"
        )
        raise InputError(message)
    return values


def read_queries(
    query_file: Path, query_format: str, num_reads: int, query_len: int
) -> Float32Array:
    """Read `num_reads` queries of `query_len` values each, in the given format."""
    if not query_file.is_file():
        message = f"Error: File '{query_file}' does not exist or cannot be opened."
        raise InputError(message)
    if query_format == "binary":
        data = query_file.read_bytes()
        expected_num_bytes = num_reads * query_len * BYTES_PER_FLOAT32
        if len(data) != expected_num_bytes:
            message = (
                f"Error: Query file holds {len(data)} bytes, not the {expected_num_bytes} of "
                f"NUM_READS={num_reads} queries of QUERY_LEN={query_len} float32 values"
            )
            raise InputError(message)
        return np.frombuffer(data, dtype="<f4").astype(np.float32).reshape(num_reads, query_len)

    try:
        lines = [line for line in query_file.read_text().splitlines() if line.strip()]
    except UnicodeDecodeError as error:
        message = "Error: Query file is not text"
        raise InputError(message) from error
    if len(lines) != num_reads:
        message = (
            f"Error: Number of query lines found in file ({len(lines)}) does not match the "
            f"expected NUM_READS={num_reads}"
        )
        raise InputError(message)
    queries = np.empty((num_reads, query_len), dtype=np.float32)
    for query_number, line in enumerate(lines):
        values = np.array(line.split(), dtype=np.float32)
        if len(values) != query_len:
            message = (
                f"Error: Query line has {len(values)} numbers, not the expected "
                f"QUERY_LEN={query_len}"
            )
            raise InputError(message)
        queries[query_number] = values
    return queries


def debug_cells(cost_matrices: Float32Array) -> Float32Array:
    """Return the debug build's four values per cell: cost, and its left, top and diagonal costs.

    Indexed as [query number, query index, reference index, channel]. A
    neighbour outside the matrix is infinity, except the diagonal neighbour of
    the first cell, which is the start of every path and costs 0. This is the
    convention that the harness expects of DTWax; the stand-in simply follows it.
    """
    num_queries, query_len, ref_len = cost_matrices.shape
    cells = np.full((num_queries, query_len, ref_len, 4), np.inf, dtype=np.float32)
    cells[:, :, :, 0] = cost_matrices
    cells[:, :, 1:, 1] = cost_matrices[:, :, :-1]
    cells[:, 1:, :, 2] = cost_matrices[:, :-1, :]
    cells[:, 1:, 1:, 3] = cost_matrices[:, :-1, :-1]
    cells[:, 0, 0, 3] = 0
    return cells


def run(arguments: list[str]) -> int:
    """Behave like one run of the DTWax binary and return its exit code."""
    fake_options_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    fake_options_parser.add_argument("--fake-build-directory", type=Path, required=True)
    fake_options_parser.add_argument(
        "--fake-binary",
        choices=(fake_dtwax_build.NORMAL_BINARY_NAME, fake_dtwax_build.DEBUG_BINARY_NAME),
        required=True,
    )
    fake_options_parser.add_argument("--fake-defect", choices=KNOWN_DEFECTS, default=None)
    fake_options, dtwax_arguments = fake_options_parser.parse_known_args(arguments)
    is_debug_build = fake_options.fake_binary == fake_dtwax_build.DEBUG_BINARY_NAME

    built_shape_file = fake_dtwax_build.built_shape_file(
        fake_options.fake_build_directory, fake_options.fake_binary
    )
    if not built_shape_file.is_file():
        # The real counterpart is a binary that does not exist because it was never built.
        print(f"{fake_options.fake_binary}: not built", file=sys.stderr)
        return 127
    sizes: dict[str, int] = json.loads(built_shape_file.read_text())
    ref_len, query_len, num_reads = sizes["ref_len"], sizes["query_len"], sizes["num_reads"]

    try:
        reference_file, query_file, query_format = parse_dtwax_arguments(dtwax_arguments)
    except UsageError as error:
        print(error, file=sys.stderr)
        return EXIT_CODE_USAGE_ERROR
    try:
        reference = read_reference(reference_file, ref_len)
        queries = read_queries(query_file, query_format, num_reads, query_len)
    except InputError as error:
        print(error, file=sys.stderr)
        return EXIT_CODE_INPUT_ERROR

    scores, cost_matrices = float32_dtw(
        reference,
        queries,
        keep_cost_matrices=is_debug_build,
        ignore_diagonal_step=fake_options.fake_defect == DEFECT_IGNORE_DIAGONAL_STEP,
    )

    print("TIMING: 0.1 ms (malloc)")
    print("TIMING: 0.2 ms (load_data)")
    print(f"Batch count: 1 num_reads:{num_reads}")
    print("TIMING: 0.3 ms (concurrent_DTW_kernel_launch)")
    print("Results:")
    print("read_index\tQUERY_LEN\tREF_LEN\tDTW-score")
    num_rows = (
        num_reads - 1 if fake_options.fake_defect == DEFECT_DROP_LAST_RESULT_ROW else num_reads
    )
    for query_number in range(num_rows):
        print(f"{query_number}\t{query_len}\t{ref_len}\t{float(scores[query_number]):.7f}")
    print("TIMING: 0.4 ms (print_results)")
    if cost_matrices is not None:
        # Like the real debug build: the path is relative to the working
        # directory, and the directory is not created here. (The real binary
        # would silently write nothing if it were missing; the stand-in says so.)
        debug_file = Path("./debug_output") / f"debug_matrices_{os.getpid()}.bin"
        print(f"Writing debug data to ./{debug_file}")
        if debug_file.parent.is_dir():
            debug_file.write_bytes(debug_cells(cost_matrices).astype("<f4").tobytes())
        else:
            print(f"stand-in: {debug_file.parent} does not exist", file=sys.stderr)
    print("TIMING: 0.5 ms (free)")
    print("Execution time: 1.5 ms")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
