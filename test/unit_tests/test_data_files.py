"""Unit tests for writing and reading the reference and query files."""

from typing import TYPE_CHECKING

import numpy as np
import pytest

import test_utils
from test_utils import QueryFormat

if TYPE_CHECKING:
    from pathlib import Path

# Values that five decimal places cannot hold, at very different magnitudes,
# next to ordinary ones.
AWKWARD_FLOAT32_VALUES = np.array(
    [0.1, 1 / 3, -2 / 3, 1.0000001, 16777216.0, 1.17549435e-38, 3.4028235e38, -0.0, 5.0],
    dtype=np.float32,
)


def _random_float32_queries(num_queries: int, query_len: int) -> test_utils.Float32SignalBatch:
    random_generator = np.random.default_rng(20261216)
    return random_generator.standard_normal((num_queries, query_len)).astype(np.float32)


def _same_bits(first: test_utils.Float32Signal, second: test_utils.Float32Signal) -> bool:
    return first.dtype == second.dtype == np.float32 and first.tobytes() == second.tobytes()


def test_reference_file_is_one_line_of_text_that_reads_back_bit_for_bit(tmp_path: Path) -> None:
    """The reference is always text, and no 32-bit float may change on the way through it."""
    reference = np.concatenate((AWKWARD_FLOAT32_VALUES, _random_float32_queries(1, 500)[0]))

    reference_file = test_utils.write_reference_data(reference, tmp_path / "reference.data")

    text = reference_file.read_text()
    assert text.endswith("\n")
    assert text.count("\n") == 1
    assert _same_bits(test_utils.read_reference_data(reference_file), reference)


@pytest.mark.parametrize("query_format", list(QueryFormat))
def test_query_file_reads_back_bit_for_bit(query_format: QueryFormat, tmp_path: Path) -> None:
    """Both query formats give back exactly the 32-bit floats that were written."""
    queries = _random_float32_queries(num_queries=4, query_len=len(AWKWARD_FLOAT32_VALUES))
    queries[2] = AWKWARD_FLOAT32_VALUES

    query_file = test_utils.write_query_data(queries, tmp_path / "queries.data", query_format)

    queries_read_back = test_utils.read_query_data(query_file, query_format, queries.shape[1])
    assert queries_read_back.shape == queries.shape
    assert _same_bits(queries_read_back, queries)


def test_binary_query_file_is_raw_little_endian_float32_query_after_query(tmp_path: Path) -> None:
    """The binary layout is fixed: no header, row-major, 4 little-endian bytes per value."""
    queries = [[1.0, 2.0, 3.0], [-4.0, 0.5, 6.0]]

    query_file = test_utils.write_query_data(queries, tmp_path / "queries.bin", QueryFormat.BINARY)

    expected_bytes = b"".join(
        np.float32(value).astype("<f4").tobytes() for query in queries for value in query
    )
    assert query_file.read_bytes() == expected_bytes
    # 1.0 as a little-endian 32-bit float, written out by hand.
    assert query_file.read_bytes()[:4] == bytes([0x00, 0x00, 0x80, 0x3F])


def test_text_query_file_has_one_query_per_line(tmp_path: Path) -> None:
    """The text layout is one line per query, values separated by single spaces."""
    query_file = test_utils.write_query_data(
        [[1, 0, 1], [0, 0, 5]], tmp_path / "queries.txt", QueryFormat.TEXT
    )

    assert query_file.read_text() == "1 0 1\n0 0 5\n"


def test_double_precision_input_is_written_as_its_nearest_float32(tmp_path: Path) -> None:
    """A test may pass 64-bit values; the files hold what DTWax will compute with."""
    double_precision_queries = np.array([[0.1, 0.2, 0.3]], dtype=np.float64)

    for query_format in QueryFormat:
        query_file = test_utils.write_query_data(
            double_precision_queries, tmp_path / f"queries.{query_format}", query_format
        )
        queries_read_back = test_utils.read_query_data(query_file, query_format, query_len=3)
        assert _same_bits(queries_read_back, double_precision_queries.astype(np.float32))


@pytest.mark.parametrize("unusable_value", [np.inf, -np.inf, np.nan, 1e39])
def test_values_that_dtwax_cannot_read_are_rejected(unusable_value: float, tmp_path: Path) -> None:
    """Infinity, NaN and values beyond the float32 range are an error, not written."""
    with pytest.raises(ValueError, match="finite"):
        test_utils.write_reference_data([1.0, unusable_value], tmp_path / "reference.data")
    with pytest.raises(ValueError, match="finite"):
        test_utils.write_query_data(
            [[1.0, unusable_value]], tmp_path / "queries.data", QueryFormat.BINARY
        )


def test_queries_of_unequal_length_are_rejected(tmp_path: Path) -> None:
    """Queries must form a table; DTWax is built for one query length."""
    with pytest.raises(ValueError, match=r"one query per row|inhomogeneous"):
        test_utils.write_query_data(
            [[1.0, 2.0], [3.0]], tmp_path / "queries.data", QueryFormat.BINARY
        )


def test_reading_a_query_file_of_the_wrong_size_is_an_error(tmp_path: Path) -> None:
    """A file that is not a whole number of queries is reported, not silently cut short."""
    query_file = test_utils.write_query_data(
        [[1.0, 2.0, 3.0]], tmp_path / "queries.bin", QueryFormat.BINARY
    )

    with pytest.raises(test_utils.DTWaxError, match="whole number of queries"):
        test_utils.read_query_data(query_file, QueryFormat.BINARY, query_len=2)
    query_file.write_bytes(query_file.read_bytes()[:-1])
    with pytest.raises(test_utils.DTWaxError, match="not whole 32-bit floats"):
        test_utils.read_query_data(query_file, QueryFormat.BINARY, query_len=3)
