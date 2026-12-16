"""Unit tests for the tolerance between DTWax's 32-bit and dtw-python's 64-bit results."""

import numpy as np
import pytest
from float32_reference_dtw import float32_dtw

import score_comparison
import test_utils
from score_comparison import ComparisonMode

FLOAT32_UNIT_ROUNDOFF = 2.0**-24


def _path_cells(count: int) -> np.ndarray[tuple[()], np.dtype[np.int64]]:
    return np.array(count, dtype=np.int64)


def _agree(
    dtwax_value: float, reference_value: float, num_path_cells: int, mode: ComparisonMode
) -> bool:
    return bool(
        score_comparison.values_agree(
            np.array(dtwax_value), np.array(reference_value), _path_cells(num_path_cells), mode
        )
    )


def test_rounding_bound_counts_three_factors_per_cost_and_one_per_addition() -> None:
    """A path of k cells has k - 1 additions, so the bound is gamma(k + 2)."""
    one_cell = score_comparison.accumulated_rounding_bound(_path_cells(1), FLOAT32_UNIT_ROUNDOFF)
    thousand_cells = score_comparison.accumulated_rounding_bound(
        _path_cells(1000), FLOAT32_UNIT_ROUNDOFF
    )

    assert float(one_cell) == pytest.approx(3 * 2.0**-24, rel=1e-6)
    assert float(thousand_cells) == pytest.approx(1002 * 2.0**-24, rel=1e-4)
    # The bound is gamma(n) = nu / (1 - nu), slightly above nu itself.
    assert float(thousand_cells) > 1002 * 2.0**-24


def test_tolerance_is_relative_so_it_scales_with_the_score() -> None:
    """The same relative error passes or fails alike for small and large scores."""
    num_path_cells = 1000
    bound = float(
        score_comparison.allowed_differences(
            np.array(1.0), _path_cells(num_path_cells), ComparisonMode.WITHIN_FLOAT32_ROUNDING
        )
    )
    assert bound == pytest.approx(1002 * 2.0**-24, rel=1e-3)

    for score in (1e-3, 1.0, 1e3, 1e6):
        just_inside = score * (1 + 0.9 * bound)
        just_outside = score * (1 + 1.1 * bound)
        mode = ComparisonMode.WITHIN_FLOAT32_ROUNDING
        assert _agree(just_inside, score, num_path_cells, mode)
        assert not _agree(just_outside, score, num_path_cells, mode)
        assert not _agree(score * (1 - 1.1 * bound), score, num_path_cells, mode)


def test_exact_mode_accepts_no_difference_at_all() -> None:
    """In exact mode even the neighbouring 32-bit float is a mismatch."""
    next_float32_after_seven = float(np.nextafter(np.float32(7.0), np.float32(8.0)))

    assert _agree(7.0, 7.0, 1000, ComparisonMode.EXACT)
    assert not _agree(next_float32_after_seven, 7.0, 1000, ComparisonMode.EXACT)
    assert _agree(next_float32_after_seven, 7.0, 1000, ComparisonMode.WITHIN_FLOAT32_ROUNDING)


@pytest.mark.parametrize("mode", list(ComparisonMode))
def test_infinities_agree_and_nan_never_does(mode: ComparisonMode) -> None:
    """Cells outside the matrix are infinite on both sides; NaN is always a mismatch."""
    infinity = float("inf")
    not_a_number = float("nan")

    assert _agree(infinity, infinity, 10, mode)
    assert not _agree(-infinity, infinity, 10, mode)
    assert not _agree(1.0, infinity, 10, mode)
    assert not _agree(infinity, 1.0, 10, mode)
    assert not _agree(not_a_number, 1.0, 10, mode)
    assert not _agree(not_a_number, not_a_number, 10, mode)


def test_printed_scores_get_the_rounding_of_seven_decimals_but_not_in_exact_mode() -> None:
    """DTWax prints `%.7f`, so a tiny score can print as 0.0000000."""
    tiny_score = 4e-8

    assert test_utils.scores_agree(
        [0.0],
        [tiny_score],
        query_len=64,
        ref_len=64,
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING,
    ).all()
    assert not test_utils.scores_agree(
        [0.0], [tiny_score], query_len=64, ref_len=64, comparison_mode=ComparisonMode.EXACT
    ).any()
    # More than half a unit of the seventh decimal is not print rounding.
    assert not test_utils.scores_agree(
        [0.0],
        [2e-7],
        query_len=64,
        ref_len=64,
        comparison_mode=ComparisonMode.WITHIN_FLOAT32_ROUNDING,
    ).any()


def test_path_cells_to_each_cell_is_query_index_plus_reference_index_plus_one() -> None:
    """The longest path to a cell takes only horizontal and vertical steps."""
    path_cells = score_comparison.num_path_cells_to_each_cell(query_len=2, ref_len=3)

    assert path_cells.tolist() == [[1, 2, 3], [2, 3, 4]]
    assert int(score_comparison.num_path_cells_to_final_cell(query_len=2, ref_len=3)) == 4


def test_exact_mode_is_refused_for_signals_that_32_bit_floats_would_round() -> None:
    """Exact comparison is only a fair demand for small integer-valued signals."""
    zeros_and_ones = np.array([[0, 1, 1, 0]], dtype=np.float32)
    score_comparison.require_exact_arithmetic(zeros_and_ones[0], zeros_and_ones)

    with pytest.raises(ValueError, match="integer-valued"):
        score_comparison.require_exact_arithmetic(
            zeros_and_ones[0], np.array([[0.5, 1.0, 1.0, 0.0]], dtype=np.float32)
        )
    # A local cost of 3000^2 = 9e6 over a path of 7 cells can pass 2^24.
    with pytest.raises(ValueError, match="can exceed"):
        score_comparison.require_exact_arithmetic(
            np.array([0, 3000, 0, 3000], dtype=np.float32), zeros_and_ones
        )


def _random_signals(
    signal_kind: str, ref_len: int, query_len: int, num_queries: int
) -> tuple[test_utils.Float32Signal, test_utils.Float32SignalBatch]:
    random_generator = np.random.default_rng(20261216)
    match signal_kind:
        case "uniform between 0 and 1":
            reference = random_generator.random(ref_len)
            queries = random_generator.random((num_queries, query_len))
        case "normalised squiggle-like":
            reference = random_generator.standard_normal(ref_len)
            queries = random_generator.standard_normal((num_queries, query_len))
        case "large offset, raw current-like":
            reference = 400 + 60 * random_generator.standard_normal(ref_len)
            queries = 400 + 60 * random_generator.standard_normal((num_queries, query_len))
        case _:
            raise ValueError(signal_kind)
    return reference.astype(np.float32), queries.astype(np.float32)


@pytest.mark.parametrize(
    "signal_kind",
    ["uniform between 0 and 1", "normalised squiggle-like", "large offset, raw current-like"],
)
def test_a_float32_dtw_stays_within_the_bound_of_dtw_python_in_every_cell(
    signal_kind: str,
) -> None:
    """Measure real 32-bit rounding against the derived bound, cell by cell.

    The 32-bit DTW here is the test double's, not DTWax. It shows that
    correct 32-bit arithmetic is never flagged, in any cell, and how much room
    the worst-case bound leaves at the end of a long path: the measured error
    of the scores must stay under a tenth of the bound, so a change that made
    the bound much looser or tighter is noticed.
    """
    ref_len, query_len, num_queries = 384, 256, 4
    reference, queries = _random_signals(signal_kind, ref_len, query_len, num_queries)
    float32_scores, float32_matrices = float32_dtw(reference, queries, keep_cost_matrices=True)
    assert float32_matrices is not None
    path_cells = score_comparison.num_path_cells_to_each_cell(query_len, ref_len)
    mode = ComparisonMode.WITHIN_FLOAT32_ROUNDING

    largest_share_of_bound_used_by_a_score = 0.0
    for query_number in range(num_queries):
        python_score, python_matrix = test_utils.python_dtw_score_matrix(
            reference, queries[query_number]
        )
        assert score_comparison.values_agree(
            float32_matrices[query_number], python_matrix, path_cells, mode
        ).all()
        float32_score = float(float32_scores[query_number])
        assert test_utils.scores_agree(
            [float32_score], [python_score], query_len, ref_len, mode
        ).all()
        allowed_for_score = float(
            score_comparison.allowed_differences(
                np.array(python_score),
                score_comparison.num_path_cells_to_final_cell(query_len, ref_len),
                mode,
            )
        )
        largest_share_of_bound_used_by_a_score = max(
            largest_share_of_bound_used_by_a_score,
            abs(float32_score - python_score) / allowed_for_score,
        )

    print(f"{signal_kind}: {largest_share_of_bound_used_by_a_score:.2%} of the score bound used")
    assert largest_share_of_bound_used_by_a_score < 0.1


def test_the_bound_is_nearly_reached_by_a_single_cell() -> None:
    """For a path of one cell the bound is tight, so it cannot be made smaller.

    Over many random pairs, the worst 32-bit `(r - q)^2` comes close to the
    bound of three rounding factors and never passes it.
    """
    random_generator = np.random.default_rng(20261216)
    reference_values = random_generator.standard_normal(200_000).astype(np.float32)
    query_values = random_generator.standard_normal(200_000).astype(np.float32)
    float32_difference = reference_values - query_values
    float32_costs = float32_difference * float32_difference
    exact_costs = (reference_values.astype(np.float64) - query_values.astype(np.float64)) ** 2

    allowed = score_comparison.allowed_differences(
        exact_costs, _path_cells(1), ComparisonMode.WITHIN_FLOAT32_ROUNDING
    )
    share_of_bound_used = np.abs(float32_costs - exact_costs) / allowed

    assert 0.75 < float(share_of_bound_used.max()) <= 1.0


def test_a_wrong_dtw_is_outside_the_bound() -> None:
    """A DTW that cannot step diagonally gives scores that the tolerance rejects."""
    ref_len, query_len, num_queries = 384, 256, 4
    reference, queries = _random_signals("uniform between 0 and 1", ref_len, query_len, num_queries)
    wrong_scores, _ = float32_dtw(reference, queries, ignore_diagonal_step=True)
    python_scores = [test_utils.python_dtw_score(reference, query) for query in queries]

    agreements = test_utils.scores_agree(
        wrong_scores.tolist(),
        python_scores,
        query_len,
        ref_len,
        ComparisonMode.WITHIN_FLOAT32_ROUNDING,
    )

    assert not agreements.any()
