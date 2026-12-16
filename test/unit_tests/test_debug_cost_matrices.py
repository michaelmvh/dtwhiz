"""Unit tests for reading DTWax's debug cost matrices and deriving the expected ones."""

from typing import TYPE_CHECKING

import numpy as np

import test_utils

if TYPE_CHECKING:
    from pathlib import Path


def test_read_debug_matrix_indexes_by_query_then_query_index_then_reference_index(
    tmp_path: Path,
) -> None:
    """The file is one float4 per cell, queries outermost and reference index innermost."""
    num_queries, query_len, ref_len = 2, 3, 5
    num_floats = num_queries * query_len * ref_len * test_utils.FLOATS_PER_DEBUG_CELL
    written_floats = np.arange(num_floats, dtype="<f4")
    debug_file = tmp_path / "debug_matrices.bin"
    debug_file.write_bytes(written_floats.tobytes())

    matrices = test_utils.read_debug_matrix(debug_file, ref_len, query_len, num_queries)

    assert matrices.shape == (num_queries, query_len, ref_len, test_utils.FLOATS_PER_DEBUG_CELL)
    assert matrices.dtype == np.float32
    # The cell of query 1, query index 2, reference index 4 is the last cell in the file.
    assert matrices[1, 2, 4].tolist() == written_floats[-4:].tolist()
    # The cell of query 0, query index 1, reference index 0 follows one whole row of 5 cells.
    assert matrices[0, 1, 0].tolist() == [20.0, 21.0, 22.0, 23.0]


def test_get_all_python_costs_shifts_the_cost_matrix_to_each_neighbour() -> None:
    """Left, top and diagonal are the cost matrix shifted, with infinity outside the matrix."""
    python_costs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    all_costs = test_utils.get_all_python_costs(python_costs)

    infinity = np.inf
    assert all_costs.shape == (2, 3, 4)
    assert all_costs[:, :, 0].tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert all_costs[:, :, 1].tolist() == [[infinity, 1.0, 2.0], [infinity, 4.0, 5.0]]
    assert all_costs[:, :, 2].tolist() == [[infinity, infinity, infinity], [1.0, 2.0, 3.0]]
    # Special case: the first cell's diagonal neighbour is the start of the path, cost 0.
    assert all_costs[:, :, 3].tolist() == [[0.0, infinity, infinity], [infinity, 1.0, 2.0]]
