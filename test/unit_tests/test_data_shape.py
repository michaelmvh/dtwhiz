"""Unit tests for the check that DTWax can be built for a data shape."""

import numpy as np
import pytest

import test_utils
from score_comparison import ComparisonMode
from test_utils import DataShape, QueryFormat, RunConfiguration


@pytest.mark.parametrize(
    "shape",
    [
        DataShape(ref_len=64, query_len=64, num_queries=1),
        DataShape(ref_len=192, query_len=128, num_queries=7, segment_size=3),
        DataShape(ref_len=2560, query_len=320, num_queries=20, segment_size=8),
        # The shape of random_ints_fast and performance_test: one query batch of 9 warps.
        DataShape(
            ref_len=64 * 512, query_len=576, num_queries=32, segment_size=32, query_batch_size=576
        ),
        DataShape(ref_len=128, query_len=384, num_queries=1, segment_size=2, query_batch_size=128),
    ],
)
def test_shapes_that_dtwax_can_process_are_accepted(shape: DataShape) -> None:
    """A valid shape has no problems and validates silently."""
    assert test_utils.data_shape_problems(shape) == []
    test_utils.validate_data_shape(shape)


@pytest.mark.parametrize(
    ("shape", "expected_problem"),
    [
        (
            DataShape(ref_len=192, query_len=128, num_queries=1, segment_size=2),
            "ref_len (192) must be a multiple of 64 * segment_size (64 * 2 = 128)",
        ),
        (
            DataShape(ref_len=100, query_len=64, num_queries=1),
            "ref_len (100) must be a multiple of 64 * segment_size (64 * 1 = 64)",
        ),
        (
            DataShape(ref_len=64, query_len=100, num_queries=1),
            "query_len (100) must be a multiple of query_batch_size (64)",
        ),
        (
            DataShape(ref_len=64, query_len=192, num_queries=1, query_batch_size=128),
            "query_len (192) must be a multiple of query_batch_size (128)",
        ),
        (
            DataShape(ref_len=64, query_len=200, num_queries=1, query_batch_size=100),
            "query_batch_size (100) must be a multiple of 64",
        ),
        (
            DataShape(ref_len=64, query_len=64, num_queries=0),
            "num_queries must be at least 1, but is 0",
        ),
        (
            DataShape(ref_len=64, query_len=64, num_queries=1, segment_size=0),
            "segment_size must be at least 1, but is 0",
        ),
    ],
)
def test_each_rule_is_reported_with_the_numbers_involved(
    shape: DataShape, expected_problem: str
) -> None:
    """Every rule has its own message, and the error names the whole shape."""
    assert test_utils.data_shape_problems(shape) == [expected_problem]
    with pytest.raises(test_utils.InvalidShapeError) as error:
        test_utils.validate_data_shape(shape)
    assert expected_problem in str(error.value)
    assert repr(shape) in str(error.value)


def test_all_problems_of_a_shape_are_reported_together() -> None:
    """A shape that breaks several rules is reported once, with all of them."""
    shape = DataShape(
        ref_len=100, query_len=150, num_queries=1, segment_size=2, query_batch_size=100
    )

    assert len(test_utils.data_shape_problems(shape)) == 3


def _fail_if_called(*_arguments: object, **_keyword_arguments: object) -> None:
    pytest.fail("An invalid shape must be rejected before anything is built or run.")


def test_an_invalid_shape_is_rejected_before_anything_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither run_test nor launch_DTWax starts a build for a shape that cannot work."""
    monkeypatch.setattr("subprocess.run", _fail_if_called)
    # 192 reference values cannot be split over 64 threads of 2 values each.
    reference = np.zeros(192, dtype=np.float32)
    queries = np.zeros((1, 128), dtype=np.float32)
    configuration = RunConfiguration(comparison_mode=ComparisonMode.EXACT, segment_size=2)

    with pytest.raises(test_utils.InvalidShapeError, match="ref_len"):
        test_utils.run_test(reference, queries, configuration)

    ref_data_file, queries_data_file = test_utils.write_data(reference, queries, QueryFormat.BINARY)
    with pytest.raises(test_utils.InvalidShapeError, match="ref_len"):
        test_utils.launch_DTWax(
            ref_data_file,
            queries_data_file,
            DataShape(ref_len=192, query_len=128, num_queries=1, segment_size=2),
            query_format=QueryFormat.BINARY,
        )
