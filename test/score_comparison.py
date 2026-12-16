"""Decide whether DTWax's 32-bit results agree with dtw-python's 64-bit results.

DTWax computes every cost in 32-bit floats and dtw-python in 64-bit floats, so
for general signals the two cannot be equal. This module says how far apart
they may be, and offers an exact mode for signals where they must be equal.

Where the tolerance comes from
------------------------------
Each cell of the cost matrix is `(r - q)^2 + min(left, top, diagonal)`. A
floating point addition never reorders two sums, so the value that either
program computes for a cell is the smallest, over all warping paths to that
cell, of the path's local costs added up in path order. Take one path with
`k` cells, and write `u` for the unit roundoff (2^-24 for 32-bit floats). The
subtraction is off by a factor of at most `(1 + u)`, squaring it doubles that
and rounds once more, so a local cost is off by at most `(1 + u)^3`. It then
takes part in at most `k - 1` additions, each of which rounds the whole
partial sum once. Every term therefore picks up a factor of at most
`(1 + u)^(k + 2)`, and since all terms are non-negative the computed sum is
within a relative `gamma(k + 2) = (k + 2)u / (1 - (k + 2)u)` of the exact sum
(Higham, "Accuracy and Stability of Numerical Algorithms", lemma 3.1). The
signals themselves are 32-bit floats, which both programs read exactly, and
DTWax's fused multiply-adds round at the same places. The minimum over paths of
values that are each within that relative error is itself within that
relative error of the exact minimum. A path to the cell at query index `i` and
reference index `j` has at most `i + j + 1` cells, which gives `k`.
(The one thing the argument leaves out is underflow: a squared difference
below about 1e-38 is rounded absolutely, not relatively. Signals whose values
differ by less than 1e-19 without being equal are outside its scope.)

The same argument holds for dtw-python with the 64-bit unit roundoff, so the
two programs differ by at most the sum of the two bounds. Nothing here is
tuned: the bound is a worst case, so a correct DTWax cannot exceed it, and it
is relative, so it is equally strict for small and large scores.

The price of a worst-case bound is that, for a long path, it is far wider than
the rounding error that actually occurs: rounding errors mostly cancel, while
the bound assumes they all point the same way (test_score_comparison.py
measures both). An error in DTWax smaller than the bound would go unnoticed. The exact mode
has no such gap, which is why the tests on 0/1 signals use it.
"""

import enum

import numpy as np
import numpy.typing as npt

FLOAT32_UNIT_ROUNDOFF = float(np.finfo(np.float32).eps) / 2
FLOAT64_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2

# A local cost (r - q)^2 carries the rounding of the subtraction twice, because
# it is squared, and the rounding of the square once.
ROUNDING_FACTORS_IN_ONE_LOCAL_COST = 3

# Every integer up to here is a 32-bit float, so sums of integers that stay
# below it are computed without any rounding.
LARGEST_EXACT_FLOAT32_INTEGER = 2**24


class ComparisonMode(enum.Enum):
    """How closely DTWax must agree with dtw-python."""

    # Equal, with no tolerance. Only valid for signals whose costs 32-bit
    # arithmetic computes without rounding: see `require_exact_arithmetic`.
    EXACT = "exact"
    # Within the worst-case rounding error of 32-bit accumulation.
    WITHIN_FLOAT32_ROUNDING = "within float32 rounding"


def accumulated_rounding_bound(
    num_path_cells: npt.NDArray[np.int64], unit_roundoff: float
) -> npt.NDArray[np.float64]:
    """Bound the relative error of a DTW cost whose warping path has this many cells."""
    # The first cell is added to nothing, so a path of k cells has k - 1 additions.
    num_rounding_factors = (ROUNDING_FACTORS_IN_ONE_LOCAL_COST + num_path_cells - 1).astype(
        np.float64
    )
    accumulated_roundoff: npt.NDArray[np.float64] = num_rounding_factors * unit_roundoff
    return accumulated_roundoff / (1 - accumulated_roundoff)


def allowed_differences(
    reference_values: npt.NDArray[np.float64],
    num_path_cells: npt.NDArray[np.int64],
    mode: ComparisonMode,
) -> npt.NDArray[np.float64]:
    """Return how far DTWax's value may be from each of dtw-python's values.

    `num_path_cells` is the largest number of cells on any warping path to the
    cell that the value belongs to, broadcast against `reference_values`.
    """
    match mode:
        case ComparisonMode.EXACT:
            return np.zeros(np.broadcast(reference_values, num_path_cells).shape)
        case ComparisonMode.WITHIN_FLOAT32_ROUNDING:
            float32_bound = accumulated_rounding_bound(num_path_cells, FLOAT32_UNIT_ROUNDOFF)
            float64_bound = accumulated_rounding_bound(num_path_cells, FLOAT64_UNIT_ROUNDOFF)
            # Both bounds are relative to the exact cost, which is at most
            # dtw-python's value divided by (1 - float64_bound).
            relative_tolerance = (float32_bound + float64_bound) / (1 - float64_bound)
            return relative_tolerance * np.abs(reference_values)


def values_agree(
    dtwax_values: npt.NDArray[np.floating],
    reference_values: npt.NDArray[np.float64],
    num_path_cells: npt.NDArray[np.int64],
    mode: ComparisonMode,
    *,
    absolute_tolerance: float = 0.0,
) -> npt.NDArray[np.bool_]:
    """Report, value by value, whether DTWax agrees with dtw-python.

    `absolute_tolerance` is for error that does not come from the DTW
    arithmetic, such as the rounding of a score when DTWax prints it. It is
    not applied in exact mode.
    """
    allowed = allowed_differences(reference_values, num_path_cells, mode)
    if mode is not ComparisonMode.EXACT:
        allowed = allowed + absolute_tolerance
    dtwax_as_float64 = np.asarray(dtwax_values, dtype=np.float64)
    # Special case: two infinities of the same sign agree (cells outside the
    # matrix). They are equal, but an infinite value is never "close" to
    # anything: the tolerance around an infinite reference would be infinite.
    # Special case: NaN agrees with nothing, not even NaN.
    with np.errstate(invalid="ignore"):
        equal: npt.NDArray[np.bool_] = np.equal(dtwax_as_float64, reference_values)
        close: npt.NDArray[np.bool_] = np.abs(dtwax_as_float64 - reference_values) <= allowed
    both_finite: npt.NDArray[np.bool_] = np.isfinite(dtwax_as_float64) & np.isfinite(
        reference_values
    )
    return equal | (close & both_finite)


def num_path_cells_to_each_cell(query_len: int, ref_len: int) -> npt.NDArray[np.int64]:
    """Return, per cost matrix cell, the most cells a warping path to it can have.

    The result is indexed as [query index, reference index]. The longest path
    to a cell takes only horizontal and vertical steps.
    """
    query_indices = np.arange(query_len, dtype=np.int64)[:, np.newaxis]
    reference_indices = np.arange(ref_len, dtype=np.int64)[np.newaxis, :]
    return query_indices + reference_indices + 1


def num_path_cells_to_final_cell(query_len: int, ref_len: int) -> npt.NDArray[np.int64]:
    """Return the most cells a whole warping path can have: the bound for a score."""
    return np.array(query_len + ref_len - 1, dtype=np.int64)


def exact_arithmetic_problem(
    reference: npt.NDArray[np.float32], queries: npt.NDArray[np.float32]
) -> str | None:
    """Say why 32-bit arithmetic may round these signals' DTW costs; None if it cannot.

    It cannot when every value is an integer and no warping path can add up to
    more than the largest integer below which every integer is a 32-bit
    float. Then every difference, square and sum is an integer that is
    represented exactly, in 32 and in 64 bits alike, and ComparisonMode.EXACT
    is a fair demand.
    """
    all_values = np.concatenate((reference.ravel(), queries.ravel())).astype(np.float64)
    if not np.all(all_values == np.round(all_values)):
        return "some values are not integers"
    largest_local_cost = float(all_values.max() - all_values.min()) ** 2
    longest_path = reference.shape[-1] + queries.shape[-1] - 1
    if largest_local_cost * longest_path > LARGEST_EXACT_FLOAT32_INTEGER:
        return (
            f"a path of {longest_path} cells with a local cost of {largest_local_cost:.0f} "
            f"can exceed {LARGEST_EXACT_FLOAT32_INTEGER}"
        )
    return None


def require_exact_arithmetic(
    reference: npt.NDArray[np.float32], queries: npt.NDArray[np.float32]
) -> None:
    """Raise ValueError unless 32-bit arithmetic computes these signals' DTW costs exactly."""
    problem = exact_arithmetic_problem(reference, queries)
    if problem is not None:
        message = (
            f"ComparisonMode.EXACT needs integer costs that 32-bit floats hold exactly: {problem}."
        )
        raise ValueError(message)
