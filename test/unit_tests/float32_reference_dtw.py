"""A plain full-matrix DTW in 32-bit floats, for the unit tests of the harness.

THIS IS A TEST DOUBLE, not DTWax and not a port of its GPU kernel. It computes
what DTWax is meant to compute, `(r - q)^2 + min(left, top, diagonal)` with
global alignment, cell by cell in 32-bit floats, so that the harness can be
exercised on machines without a GPU. It can also be told to compute something
wrong, to prove that the harness notices.
"""

import numpy as np
import numpy.typing as npt

type Float32Array = npt.NDArray[np.float32]


def float32_dtw(
    reference: Float32Array,
    queries: Float32Array,
    *,
    keep_cost_matrices: bool = False,
    ignore_diagonal_step: bool = False,
) -> tuple[Float32Array, Float32Array | None]:
    """Return every query's DTW score against the reference, and optionally the cost matrices.

    `queries` is indexed as [query number, query index]. The cost matrices are
    indexed as [query number, query index, reference index].

    `ignore_diagonal_step=True` is a deliberate defect: the path may then only
    step left or up, which gives wrong (too large) costs.

    The matrix is filled one anti-diagonal at a time, for all queries at once.
    A cell's three neighbours lie on the two previous anti-diagonals, so each
    cell still gets exactly the value that a row-by-row loop would give it.
    """
    if reference.dtype != np.float32 or queries.dtype != np.float32:
        message = "float32_dtw computes in 32-bit floats and needs 32-bit float input."
        raise TypeError(message)
    num_queries, query_len = queries.shape
    ref_len = len(reference)
    cost_matrices = (
        np.full((num_queries, query_len, ref_len), np.inf, dtype=np.float32)
        if keep_cost_matrices
        else None
    )

    # An anti-diagonal is stored by query index, shifted by one so that slot 0
    # stands for "above the first query row" and always holds infinity.
    def empty_diagonal() -> Float32Array:
        return np.full((num_queries, query_len + 1), np.inf, dtype=np.float32)

    previous_diagonal = empty_diagonal()
    diagonal_before_previous = empty_diagonal()
    for diagonal_number in range(query_len + ref_len - 1):
        first_query_index = max(0, diagonal_number - (ref_len - 1))
        last_query_index = min(diagonal_number, query_len - 1)
        query_indices = np.arange(first_query_index, last_query_index + 1)
        reference_indices = diagonal_number - query_indices

        difference = reference[reference_indices][np.newaxis, :] - queries[:, query_indices]
        local_cost = difference * difference
        cost_above = previous_diagonal[:, first_query_index : last_query_index + 1]
        cost_left = previous_diagonal[:, first_query_index + 1 : last_query_index + 2]
        cost_diagonal = diagonal_before_previous[:, first_query_index : last_query_index + 1]
        best_previous_cost = np.minimum(cost_left, cost_above)
        if not ignore_diagonal_step:
            best_previous_cost = np.minimum(best_previous_cost, cost_diagonal)
        if diagonal_number == 0:
            # Special case: the first cell is where every path starts.
            best_previous_cost = np.zeros_like(best_previous_cost)

        current_diagonal = empty_diagonal()
        current_diagonal[:, first_query_index + 1 : last_query_index + 2] = (
            local_cost + best_previous_cost
        )
        if cost_matrices is not None:
            cost_matrices[:, query_indices, reference_indices] = current_diagonal[
                :, first_query_index + 1 : last_query_index + 2
            ]
        diagonal_before_previous = previous_diagonal
        previous_diagonal = current_diagonal

    # The last anti-diagonal holds only the final cell, at the last query index.
    scores = previous_diagonal[:, query_len].copy()
    return scores, cost_matrices
