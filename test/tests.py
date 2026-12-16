"""The DTWax tests. run_tests.py chooses which of them to run.

Each test is registered with `@harness_test`, which also says whether it
belongs to the default set: the tests that are quick, need nothing from
outside the repository, and together cover scores for a grid of shapes, both
query file formats and exact results on 0/1 signals.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt

import score_comparison
import test_utils
from score_comparison import ComparisonMode
from test_registry import HarnessTestRegistry
from test_utils import HarnessSettings, RunConfiguration

SCRIPT_DIR = Path(__file__).resolve().parent

# Where protein_lookup_test looks for its template data, which is not in the repository.
PROTEIN_LOOKUP_DATA_DIR = SCRIPT_DIR / "protein_lookup_test_data"
# The lowest Spearman rank correlation between DTWax's and dtw-python's ranking
# of the templates that protein_lookup_test accepts. Scores that agree within
# the rounding bound can only reorder templates that are nearly tied, and one
# swap of two neighbours among 20 templates already gives 0.9985. 0.99 allows
# a few such swaps, and no more: a ranking that differs beyond that is wrong.
MINIMUM_PROTEIN_RANK_CORRELATION = 0.99

# The segment sizes that the sweeps and the saved cases are run at.
SWEPT_SEGMENT_SIZES: tuple[int, ...] = (1, 2, 3, 4, 8)

# Every test below adds itself to this registry with `@harness_test`.
REGISTRY = HarnessTestRegistry()
harness_test = REGISTRY.register


def _run_random_floats(
    settings: HarnessSettings,
    ref_len: int,
    query_len: int,
    num_queries: int,
    configuration: RunConfiguration,
) -> bool:
    """Compare DTWax with dtw-python on uniformly random signals between 0 and 1."""
    # A fresh seed for every run, printed below so that a failure can be reproduced.
    seed = int(np.random.default_rng().integers(10**9))
    random_generator = np.random.default_rng(seed)
    reference = random_generator.random(ref_len).astype(np.float32)
    queries = random_generator.random((num_queries, query_len)).astype(np.float32)

    test_passes = test_utils.run_test(reference, queries, configuration, settings)
    print("Passing params:" if test_passes else "Failing params:")
    print(f"seed, ref_len, query_len, num_queries = {seed}, {ref_len}, {query_len}, {num_queries}")
    print(configuration)
    return test_passes


def _run_random_zeros_and_ones(
    settings: HarnessSettings,
    ref_len: int,
    query_len: int,
    num_queries: int,
    configuration: RunConfiguration,
) -> bool:
    """Compare DTWax with dtw-python on signals of random 0s and 1s.

    Every cost of such signals is a small integer, which 32-bit arithmetic
    computes without rounding, so these runs can demand exact equality.
    """
    seed = int(np.random.default_rng().integers(10**9))
    random_generator = np.random.default_rng(seed)
    reference = random_generator.integers(0, 2, ref_len, dtype=np.int32)
    queries = random_generator.integers(0, 2, (num_queries, query_len), dtype=np.int32)

    test_passes = test_utils.run_test(reference, queries, configuration, settings)
    print("Passing params:" if test_passes else "Failing params:")
    print(f"seed, ref_len, query_len, num_queries = {seed}, {ref_len}, {query_len}, {num_queries}")
    print(configuration)
    return test_passes


def _sweep(  # noqa: PLR0913 (the three axes of the grid, its depth, and how to run it)
    settings: HarnessSettings,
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
                test_passes = _run_random_floats(settings, ref_len, query_len, depth, configuration)
                # Run the test before combining the booleans. Otherwise `and`
                # would skip it once all_pass is already false.
                all_pass = all_pass and test_passes
    return all_pass


@harness_test(in_default_set=False)
def rlarge_qlarge(settings: HarnessSettings) -> bool:
    """Check one large shape, with lengths similar to a protein squiggle and its templates."""
    # numbers chosen to be similar to protein squiggle/template lens, rounded up to a multiple of 64
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING, segment_size=8, thorough=True
    )
    return _run_random_floats(settings, 2560, 320, num_queries=20, configuration=configuration)


@harness_test(in_default_set=True)
def fast_sweep(settings: HarnessSettings) -> bool:
    """Compare scores only, over a grid of shapes with many queries each."""
    ref_batch_counts = [1, 2, 5]
    query_batch_counts = [1, 2, 5]
    segment_sizes = list(SWEPT_SEGMENT_SIZES)
    depth = 100
    return _sweep(
        settings, ref_batch_counts, query_batch_counts, segment_sizes, depth, thorough=False
    )


@harness_test(in_default_set=True)
def text_query_file(settings: HarnessSettings) -> bool:
    """Compare scores for queries given as a text file instead of the usual binary file.

    Every other test writes binary queries, so this is the one that exercises
    DTWax's text reader (`--query-format text`).
    """
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING,
        segment_size=2,
        query_format=test_utils.QueryFormat.TEXT,
    )
    return _run_random_floats(settings, 128, 128, num_queries=3, configuration=configuration)


@harness_test(in_default_set=False)
def thorough_sweep(settings: HarnessSettings) -> bool:
    """Compare scores and whole cost matrices over a grid of shapes."""
    ref_batch_counts = [1, 2, 5]
    query_batch_counts = [1, 2, 5]
    segment_sizes = list(SWEPT_SEGMENT_SIZES)
    depth = 10
    return _sweep(
        settings, ref_batch_counts, query_batch_counts, segment_sizes, depth, thorough=True
    )


def _simulate_padded_squiggle(protein_id: str, segment_size: int) -> npt.NDArray[np.float64]:
    """Simulate one protein's squiggle and pad it to a reference length DTWax accepts.

    Skips the test if the lab package aminoscribe is not installed, or is a
    version that does not accept the arguments passed here.
    """
    try:
        # aminoscribe is a lab package that is not on PyPI, so it cannot be a
        # declared dependency and is imported only when this test runs.
        from aminoscribe.aminoscribe import generate_squiggle  # noqa: PLC0415
    except ImportError as error:
        message = (
            "the lab package aminoscribe is not installed in this environment "
            f"({error}). It is not on PyPI; install it by hand to run this test"
        )
        raise test_utils.PrerequisiteMissingError(message) from error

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
    try:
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
    except TypeError as error:
        # Special case: the installed aminoscribe has a different signature
        # from the one this test was written against (see the note on
        # `norm_cutoff` in typings/aminoscribe/aminoscribe.pyi). The version
        # this test needs is then what is missing.
        message = (
            "the installed aminoscribe does not accept the arguments this test passes to "
            f"generate_squiggle ({error})"
        )
        raise test_utils.PrerequisiteMissingError(message) from error

    # Pad up to the nearest multiple of one warp of segments.
    pad_multiple = test_utils.WARP_SIZE * segment_size
    padded_length = ((len(squiggle) + pad_multiple - 1) // pad_multiple) * pad_multiple
    return np.pad(squiggle, (0, padded_length - len(squiggle)), constant_values=5)


@harness_test(in_default_set=False)
def protein_lookup_test(settings: HarnessSettings) -> bool:
    """Rank protein templates against one simulated squiggle with DTWax and with dtw-python.

    Skipped unless the lab package aminoscribe is installed and the template
    data is in test/protein_lookup_test_data. It passes if both of these hold:

    - Every DTWax score is within the float32 rounding bound of dtw-python's,
      the same demand as in every other test.
    - The two rankings of the templates have a Spearman correlation of at
      least MINIMUM_PROTEIN_RANK_CORRELATION. The ranking is what a lookup
      uses. Scores within the rounding bound can still swap two templates
      whose scores are nearly tied, which is why the demand is not 1.
    """
    segment_size = 8
    squiggle = _simulate_padded_squiggle("E2RYF6", segment_size)
    templates = test_utils.load_protein_templates(PROTEIN_LOOKUP_DATA_DIR / "bucket_0.pickle")
    print(f"Loaded {len(templates)} templates of length {len(templates[0])}")

    data_files = test_utils.write_data(squiggle, templates, test_utils.QueryFormat.BINARY)
    shape = test_utils.DataShape(
        ref_len=len(squiggle),
        query_len=len(templates[0]),
        num_queries=len(templates),
        segment_size=segment_size,
        # One pass over the reference per query.
        query_batch_size=len(templates[0]),
    )
    dtwax_scores = test_utils.launch_DTWax(data_files, shape, settings.toolchain).scores
    # dtw-python is given what the files hold, which is what DTWax read.
    python_scores = test_utils.launch_python_dtw(*test_utils.read_data(data_files, shape.query_len))

    scores_match = all(
        test_utils.compare_scores(
            dtwax_scores,
            python_scores,
            shape.query_len,
            shape.ref_len,
            ComparisonMode.WITHIN_FLOAT32_ROUNDING,
        )
    )
    rankings_match = test_utils.rankings_agree(
        dtwax_scores, python_scores, MINIMUM_PROTEIN_RANK_CORRELATION
    )
    return scores_match and rankings_match


@harness_test(in_default_set=False)
def debug_a_test(settings: HarnessSettings) -> bool:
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
    return _run_random_zeros_and_ones(settings, ref_len, query_len, num_queries, configuration)


@harness_test(in_default_set=False)
def performance_test(settings: HarnessSettings) -> bool:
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
    data_files = test_utils.write_data(reference, queries, test_utils.QueryFormat.BINARY)
    shape = test_utils.DataShape(
        ref_len=ref_len,
        query_len=query_len,
        num_queries=num_queries,
        segment_size=segment_size,
        query_batch_size=query_batch_size,
    )
    dtwax_output = test_utils.launch_DTWax(data_files, shape, settings.toolchain)
    kernel_stage = "concurrent_DTW_kernel_launch"
    if kernel_stage not in dtwax_output.timings_in_ms:
        message = f"DTWax did not print a TIMING line for {kernel_stage}."
        raise test_utils.DTWaxError(message)
    print(f"DTWax kernel ran in {dtwax_output.timings_in_ms[kernel_stage]} ms")
    return True


def _run_saved_cases(settings: HarnessSettings, *, thorough: bool) -> bool:
    """Run every saved case in data_files/ at every segment size its reference length allows.

    Each file is one case: its first line is the reference and each further
    line a query, so the data shape comes from the file. Integer-valued cases
    (all of them, so far) are compared exactly, others within the rounding bound.
    """
    case_files = sorted(test_utils.SAVED_CASES_DIR.glob("*.txt"))
    if not case_files:
        # Special case: nothing to run must not count as everything passing.
        print(f"No saved cases were found in {test_utils.SAVED_CASES_DIR}")
        return False

    all_pass = True
    for case_file in case_files:
        reference, queries = test_utils.read_saved_case(case_file)
        exact_arithmetic_problem = score_comparison.exact_arithmetic_problem(reference, queries)
        comparison_mode = (
            ComparisonMode.EXACT
            if exact_arithmetic_problem is None
            else ComparisonMode.WITHIN_FLOAT32_ROUNDING
        )
        # Special case: a reference that is not a multiple of 64 long has no
        # valid segment size. Size 1 is then run anyway, so that the case
        # fails with the shape error instead of being passed over.
        segment_sizes = test_utils.valid_segment_sizes(len(reference), SWEPT_SEGMENT_SIZES) or [1]
        for segment_size in segment_sizes:
            print(f"Saved case {case_file.name}, segment size {segment_size}")
            configuration = RunConfiguration(
                comparison_mode=comparison_mode, segment_size=segment_size, thorough=thorough
            )
            case_passes = test_utils.run_test(reference, queries, configuration, settings)
            # Run the case before combining the booleans. Otherwise `and`
            # would skip it once all_pass is already false.
            all_pass = all_pass and case_passes
    return all_pass


@harness_test(in_default_set=True)
def saved_regression_cases(settings: HarnessSettings) -> bool:
    """Compare scores for every saved case in data_files/, at every segment size that fits."""
    return _run_saved_cases(settings, thorough=False)


@harness_test(in_default_set=False)
def saved_regression_cases_thorough(settings: HarnessSettings) -> bool:
    """Compare scores and all four cost matrices for every saved case in data_files/."""
    return _run_saved_cases(settings, thorough=True)


@harness_test(in_default_set=True)
def random_ints_fast(settings: HarnessSettings) -> bool:
    """Compare scores only, exactly, for random 0/1 signals at a realistic protein shape."""
    # The median full resolution protein squiggle length is 64 * 410.
    ref_len = 64 * 512
    query_len = 64 * 9  # median template length
    configuration = RunConfiguration(
        comparison_mode=ComparisonMode.EXACT, segment_size=32, query_batch_size=64 * 9
    )
    return _run_random_zeros_and_ones(
        settings, ref_len, query_len, num_queries=32, configuration=configuration
    )


@harness_test(in_default_set=False)
def random_ints_thorough(settings: HarnessSettings) -> bool:
    """Compare scores and all four cost matrices exactly, for random 0/1 signals."""
    configuration = RunConfiguration(comparison_mode=ComparisonMode.EXACT, thorough=True)
    return _run_random_zeros_and_ones(
        settings, ref_len=64 * 10, query_len=64 * 10, num_queries=10, configuration=configuration
    )
