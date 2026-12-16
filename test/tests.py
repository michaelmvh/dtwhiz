"""The DTWax tests. run_tests.py chooses which of them to run.

Each test is registered with `@harness_test`, which also says whether it
belongs to the default set: the tests that are quick, need nothing from
outside the repository, and together cover scores for a grid of shapes, both
query file formats and exact results on 0/1 signals.
"""

import functools
import multiprocessing as mp
import pickle
import re
import time
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr

import test_utils
from score_comparison import ComparisonMode
from test_registry import HarnessTestRegistry
from test_utils import RunConfiguration

SCRIPT_DIR = Path(__file__).resolve().parent

# Colours of the plots that show where DTWax's cost matrix differs from dtw-python's.
CORRECT_VALUE_COLOUR = "#5ab4ac"
INCORRECT_VALUE_COLOUR = "#d8b365"

# Every test below adds itself to this registry with `@harness_test`.
REGISTRY = HarnessTestRegistry()
harness_test = REGISTRY.register


def _run_random_floats(
    ref_len: int, query_len: int, num_queries: int, configuration: RunConfiguration
) -> bool:
    """Compare DTWax with dtw-python on uniformly random signals between 0 and 1."""
    # A fresh seed for every run, printed below so that a failure can be reproduced.
    seed = int(np.random.default_rng().integers(10**9))
    random_generator = np.random.default_rng(seed)
    reference = random_generator.random(ref_len).astype(np.float32)
    queries = random_generator.random((num_queries, query_len)).astype(np.float32)

    test_passes = test_utils.run_test(reference, queries, configuration)
    print("Passing params:" if test_passes else "Failing params:")
    print(f"seed, ref_len, query_len, num_queries = {seed}, {ref_len}, {query_len}, {num_queries}")
    print(configuration)
    return test_passes


def _run_random_zeros_and_ones(
    ref_len: int, query_len: int, num_queries: int, configuration: RunConfiguration
) -> bool:
    """Compare DTWax with dtw-python on signals of random 0s and 1s.

    Every cost of such signals is a small integer, which 32-bit arithmetic
    computes without rounding, so these runs can demand exact equality.
    """
    seed = int(np.random.default_rng().integers(10**9))
    random_generator = np.random.default_rng(seed)
    reference = random_generator.integers(0, 2, ref_len, dtype=np.int32)
    queries = random_generator.integers(0, 2, (num_queries, query_len), dtype=np.int32)

    test_passes = test_utils.run_test(reference, queries, configuration)
    print("Passing params:" if test_passes else "Failing params:")
    print(f"seed, ref_len, query_len, num_queries = {seed}, {ref_len}, {query_len}, {num_queries}")
    print(configuration)
    return test_passes


def _sweep(
    ref_batch_counts: list[int],
    query_batch_counts: list[int],
    segment_sizes: list[int],
    depth: int,
    *,
    thorough: bool = False,
) -> bool:
    all_pass = True
    for ref_batch_count in ref_batch_counts:
        for query_batch_count in query_batch_counts:
            for segment_size in segment_sizes:
                ref_len = 64 * segment_size * ref_batch_count
                query_len = 64 * query_batch_count
                configuration = RunConfiguration(
                    comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING,
                    segment_size=segment_size,
                    thorough=thorough,
                )
                test_passes = _run_random_floats(ref_len, query_len, depth, configuration)
                # Run the test before combining the booleans. Otherwise `and`
                # would skip it once all_pass is already false.
                all_pass = all_pass and test_passes
    return all_pass


@harness_test(in_default_set=False)
def rlarge_qlarge() -> bool:
    """Check one large shape, with lengths similar to a protein squiggle and its templates."""
    # numbers chosen to be similar to protein squiggle/template lens, rounded up to a multiple of 64
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING, segment_size=8, thorough=True
    )
    return _run_random_floats(2560, 320, num_queries=20, configuration=configuration)


@harness_test(in_default_set=True)
def fast_sweep() -> bool:
    """Compare scores only, over a grid of shapes with many queries each."""
    ref_batch_counts = [1, 2, 5]
    query_batch_counts = [1, 2, 5]
    segment_sizes = [1, 2, 3, 4, 8]
    depth = 100
    return _sweep(ref_batch_counts, query_batch_counts, segment_sizes, depth, thorough=False)


@harness_test(in_default_set=True)
def text_query_file() -> bool:
    """Compare scores for queries given as a text file instead of the usual binary file.

    Every other test writes binary queries, so this is the one that exercises
    DTWax's text reader (`--query-format text`).
    """
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING,
        segment_size=2,
        query_format=test_utils.QueryFormat.TEXT,
    )
    return _run_random_floats(128, 128, num_queries=3, configuration=configuration)


@harness_test(in_default_set=False)
def thorough_sweep() -> bool:
    """Compare scores and whole cost matrices over a grid of shapes."""
    ref_batch_counts = [1, 2, 5]
    query_batch_counts = [1, 2, 5]
    segment_sizes = [1, 2, 3, 4, 8]
    depth = 10
    return _sweep(ref_batch_counts, query_batch_counts, segment_sizes, depth, thorough=True)


@harness_test(in_default_set=False)
def protein_lookup_test() -> bool:
    """Rank protein templates against one simulated squiggle with DTWax and with dtw-python."""
    # TODO(test-harness-repair): aminoscribe is a lab package that is not on
    # PyPI, so it cannot be a declared dependency and is imported only here.
    from aminoscribe.aminoscribe import generate_squiggle  # noqa: PLC0415

    def generate_reference(protein_id: str) -> npt.NDArray[np.float64]:
        nterm = "SDDGDGGSSDSSGSGSSESGSESSGSGSSDSSGG"
        # the cterm sequence has been designed to aid with normalization
        cterm = (
            "YYYYYSTSSDGDEEDGDDSTS"
            "YYYYYSTSSDGEDDEGDDSTS"
            "YYYYYSTSSDGEDEDGDDSTS"
            "YYYYYSTSSDGDEDEGDDSTS"
            "YYYYYSTSSDGDEEDGDDSTS"
            "YYYYYSTSSDGDEEDGDDSTS"
        )
        # generate template once and then re-use
        squiggle = generate_squiggle(
            protein_id=protein_id,
            seed=42,
            cterm=cterm,
            nterm=nterm,
            filter_noise=True,
            normalize=True,
            norm_cutoff=4500,
            downsample=True,
            downsample_factor=10,
        )

        # Pad up to nearest multiple of pad_multiple
        pad_multiple = 64 * 8
        padded_length = ((len(squiggle) + pad_multiple - 1) // pad_multiple) * pad_multiple

        return np.pad(squiggle, (0, padded_length - len(squiggle)), constant_values=5)

    squiggle = generate_reference("E2RYF6")
    for bucket in range(1):
        # Load the templates
        # TODO(test-harness-repair): the protein_lookup_test_data folder is not in the repository.
        file_path = SCRIPT_DIR / "protein_lookup_test_data" / f"bucket_{bucket}.pickle"
        with file_path.open("rb") as bucket_file:
            # The pickle is the lab's own data file, not untrusted input. Its
            # second item is a list of records, and the third item of each
            # record is a template signal. The rest of the layout is not used.
            pickled_records: list[Any] = pickle.load(bucket_file)[1]  # noqa: S301
        templates: list[list[float]] = [list(record[2]) for record in pickled_records]
        print(f"Loaded {len(templates)} templates of length {len(templates[0])}")

        # Run a dtwax based lookup test
        ref_data_file = test_utils.scratch_directory() / "reference.data"
        squiggle_path = test_utils.write_reference_data(squiggle, ref_data_file)
        templates_path = SCRIPT_DIR / "protein_lookup_test_data" / f"queries_binary_{bucket}.txt"
        dtwax_scores, stdout = test_utils.launch_DTWax(
            squiggle_path,
            templates_path,
            test_utils.DataShape(
                ref_len=len(squiggle),
                query_len=len(templates[0]),
                num_queries=len(templates),
                segment_size=8,
                query_batch_size=len(templates[0]),
            ),
            query_format=test_utils.QueryFormat.BINARY,
        )

        print(stdout)
        # Run a python based protein lookup test
        partial_func = functools.partial(test_utils.python_dtw_score, squiggle)
        start_time = time.perf_counter()
        with mp.Pool(processes=min(len(templates), mp.cpu_count())) as pool:
            python_scores = pool.map(partial_func, templates)
        print(f"Parallel dtw-python ran in {(time.perf_counter() - start_time) * 1000:.2f} ms")

        # Test the rankings
        correlation, _ = spearmanr(python_scores, dtwax_scores)
        print(f"Spearman correlation: {correlation:.2f}")

    # TODO(test-harness-repair): nothing is asserted about the correlation yet,
    # so this only reports that the lookup ran to the end without an error.
    return True


@harness_test(in_default_set=False)
def debug_a_test() -> bool:
    """Compare scores and all four cost matrices exactly, for one hand-picked shape of 0/1 signals.

    This DOES NOT work if you have more queries than BLOCK_NUM: the cost
    matrices will not be reconstructed accurately.
    """
    # params to check (make changes here)
    ref_batches = 5
    query_batches = 5
    segment_size = 1
    num_queries = 100
    query_batch_size = 64

    # derived values
    ref_len = 64 * segment_size * ref_batches
    query_len = query_batches * query_batch_size
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.EXACT,
        segment_size=segment_size,
        query_batch_size=query_batch_size,
        thorough=True,
    )
    return _run_random_zeros_and_ones(ref_len, query_len, num_queries, configuration)


@harness_test(in_default_set=False)
def performance_test() -> bool:
    """Print how long the DTWax kernel takes on a large batch of queries."""
    print("This is the performance test")
    num_queries = 20000
    segment_size = 32
    query_batch_size = 64 * 9

    # The median full resolution protein squiggle length is 64 * 410.
    ref_len = 64 * 512
    query_len = 64 * 9  # median template length
    random_generator = np.random.default_rng()
    reference = random_generator.random(ref_len).astype(np.float32)
    queries = random_generator.random((num_queries, query_len)).astype(np.float32)
    ref_data_file, queries_data_file = test_utils.write_data(
        reference, queries, test_utils.QueryFormat.BINARY
    )
    _dtwax_scores, std_out = test_utils.launch_DTWax(
        ref_data_file,
        queries_data_file,
        test_utils.DataShape(
            ref_len=ref_len,
            query_len=query_len,
            num_queries=num_queries,
            segment_size=segment_size,
            query_batch_size=query_batch_size,
        ),
        query_format=test_utils.QueryFormat.BINARY,
    )
    for line in std_out:
        match = re.search(r"TIMING:\s([\d.]+)\sms\s\(concurrent_DTW_kernel_launch\)", line.strip())
        if match:
            kernel_runtime = float(match.group(1))
            print(f"DTWax kernel ran in {kernel_runtime} ms")
            return True
    message = "DTWax did not print a TIMING line for concurrent_DTW_kernel_launch."
    raise test_utils.DTWaxError(message)


@harness_test(in_default_set=False)
def by_data_file_single_query() -> bool:
    """Compare all four cost matrices for the first query of a saved data file, and plot them."""
    segment_size = 1
    file_path = SCRIPT_DIR / "passing_ints.txt"

    with file_path.open() as data_file:
        reference = [float(value) for value in data_file.readline().strip().split()]
        queries = [[float(value) for value in line.strip().split()] for line in data_file]
    query = queries[0]
    # The saved file holds the reference and the queries together, but DTWax
    # takes them as two separate files.
    ref_data_file, queries_data_file = test_utils.write_data(
        reference, queries, test_utils.QueryFormat.BINARY
    )
    _dtwax_scores, dtwax_stdout = test_utils.launch_DTWax(
        ref_data_file,
        queries_data_file,
        test_utils.DataShape(
            ref_len=len(reference),
            query_len=len(queries[0]),
            num_queries=len(queries),
            segment_size=segment_size,
        ),
        thorough=True,
        query_format=test_utils.QueryFormat.BINARY,
    )
    dtwax_matrices = test_utils.process_stdout(
        dtwax_stdout, len(reference), len(queries[0]), len(queries)
    )
    # The four cost matrices of the first query, one per channel of the last axis.
    dtwax_matrices_of_first_query = dtwax_matrices[0]
    _python_score, python_costs = test_utils.python_dtw_score_matrix(reference, query)
    num_rows, num_columns = python_costs.shape
    inf_col = np.full((num_rows, 1), np.inf)
    python_costs_left = np.hstack((inf_col, python_costs[:, :-1]))
    inf_row = np.full((1, num_columns), np.inf)
    python_costs_top = np.vstack((inf_row, python_costs[:-1, :]))
    python_costs_diag = np.vstack((inf_row, python_costs[:-1, :]))
    python_costs_diag = np.hstack((inf_col, python_costs_diag[:, :-1]))
    python_costs_diag[0, 0] = 0

    print("dtwax:")
    print(dtwax_matrices_of_first_query[:, :, 3])
    print("python:")
    print(python_costs_diag)

    diffs = [
        dtwax_matrices_of_first_query[:, :, channel] == python_matrix
        for channel, python_matrix in enumerate(
            [python_costs, python_costs_left, python_costs_top, python_costs_diag]
        )
    ]
    titles = ["Costs", "Costs left", "Costs top", "Costs diag"]
    cmap = mcolors.ListedColormap([INCORRECT_VALUE_COLOUR, CORRECT_VALUE_COLOUR])
    norm = mcolors.BoundaryNorm([0, 0.5, 1], cmap.N)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, diff, title in zip(axes.flat, diffs, titles, strict=True):
        ax.imshow(diff, cmap=cmap, norm=norm)
        ax.xaxis.tick_top()
        ax.set_title(title)
    legend_patches = [
        mpatches.Patch(color=CORRECT_VALUE_COLOUR, label="Correct Value"),
        mpatches.Patch(color=INCORRECT_VALUE_COLOUR, label="Incorrect Value"),
    ]

    # Add the legend to the figure (position it below the subplots)
    fig.legend(handles=legend_patches, loc="upper center", ncol=2, fontsize=12)
    plot_path = test_utils.output_directory() / "by_data_file_single_query_diff.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Saved matrix diff plot to {plot_path}")
    plt.close()
    return all(bool(np.all(diff)) for diff in diffs)


@harness_test(in_default_set=False)
def by_data_file() -> bool:
    """Compare scores for a saved data file and plot where each cost matrix differs."""
    # failing_ints.txt, next to this file, is a known failing case in the same format.
    file_path = SCRIPT_DIR / "passing_ints.txt"
    with file_path.open() as data_file:
        reference = [float(value) for value in data_file.readline().strip().split()]
        queries = [[float(value) for value in line.strip().split()] for line in data_file]
    # The saved file holds the reference and the queries together, but DTWax
    # takes them as two separate files.
    ref_data_file, queries_data_file = test_utils.write_data(
        reference, queries, test_utils.QueryFormat.BINARY
    )
    dtwax_scores, dtwax_stdout = test_utils.launch_DTWax(
        ref_data_file,
        queries_data_file,
        test_utils.DataShape(
            ref_len=len(reference),
            query_len=len(queries[0]),
            num_queries=len(queries),
            segment_size=2,
        ),
        thorough=True,
        query_format=test_utils.QueryFormat.BINARY,
    )
    dtwax_matrices = test_utils.process_stdout(
        dtwax_stdout, len(reference), len(queries[0]), len(queries)
    )
    python_scores: list[float] = []
    for i, query in enumerate(queries):
        python_score, python_matrix = test_utils.python_dtw_score_matrix(reference, query)
        python_scores.append(python_score)
        # Channel 0 is the cost matrix itself.
        diff = dtwax_matrices[i][:, :, 0] != python_matrix
        cmap = mcolors.ListedColormap([CORRECT_VALUE_COLOUR, INCORRECT_VALUE_COLOUR])
        norm = mcolors.BoundaryNorm([0, 0.5, 1], cmap.N)
        plt.imshow(diff, cmap=cmap, norm=norm)
        plt.gca().xaxis.set_label_position("top")
        plt.gca().xaxis.tick_top()
        plt.xlabel("reference")
        plt.ylabel("query")
        cbar = plt.colorbar(label="Difference", ticks=[0, 1])
        cbar.ax.set_yticklabels(["correct value", "incorrect value"])
        plt.title("Matrix Differences")
        plot_path = test_utils.output_directory() / f"by_data_file_diff_{i}.png"
        plt.savefig(plot_path)
        print(f"Saved matrix diff plot to {plot_path}")
        plt.close()

    return all(
        bool(python_score == dtwax_score)
        for python_score, dtwax_score in zip(python_scores, dtwax_scores, strict=True)
    )


@harness_test(in_default_set=True)
def random_ints_fast() -> bool:
    """Compare scores only, exactly, for random 0/1 signals at a realistic protein shape."""
    # The median full resolution protein squiggle length is 64 * 410.
    ref_len = 64 * 512
    query_len = 64 * 9  # median template length
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.EXACT, segment_size=32, query_batch_size=64 * 9
    )
    return _run_random_zeros_and_ones(
        ref_len, query_len, num_queries=32, configuration=configuration
    )


@harness_test(in_default_set=False)
def random_ints_thorough() -> bool:
    """Compare scores and all four cost matrices exactly, for random 0/1 signals."""
    configuration = RunConfiguration(comparison_mode=ComparisonMode.EXACT, thorough=True)
    return _run_random_zeros_and_ones(
        ref_len=64 * 10, query_len=64 * 10, num_queries=10, configuration=configuration
    )
