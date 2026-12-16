"""Unit tests for when protein_lookup_test is skipped, and for the ranking check it makes."""

import pickle
import sys
import types
from typing import TYPE_CHECKING

import numpy as np
import pytest

import run_tests
import test_utils
import tests
from run_tests import OutcomeStatus

if TYPE_CHECKING:
    from pathlib import Path


def _install_stand_in_aminoscribe(
    monkeypatch: pytest.MonkeyPatch, generate_squiggle: object
) -> None:
    """Make `from aminoscribe.aminoscribe import generate_squiggle` find a stand-in."""
    package = types.ModuleType("aminoscribe")
    module = types.ModuleType("aminoscribe.aminoscribe")
    module.__dict__["generate_squiggle"] = generate_squiggle
    monkeypatch.setitem(sys.modules, "aminoscribe", package)
    monkeypatch.setitem(sys.modules, "aminoscribe.aminoscribe", module)


def stand_in_generate_squiggle(**_keyword_arguments: object) -> np.ndarray:
    """Stand in for aminoscribe: return a fixed made-up squiggle of 700 values."""
    return np.random.default_rng(42).standard_normal(700)


def stand_in_generate_squiggle_without_norm_cutoff(
    *, protein_id: str, seed: int, **_other_keyword_arguments: object
) -> np.ndarray:
    """Stand in for an aminoscribe version that has no `norm_cutoff` argument."""
    del protein_id, seed
    if "norm_cutoff" in _other_keyword_arguments:
        message = "generate_squiggle() got an unexpected keyword argument 'norm_cutoff'"
        raise TypeError(message)
    return np.zeros(700)


def test_protein_lookup_is_skipped_when_aminoscribe_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the lab package the test is skipped, with a reason that names the package."""
    # None in sys.modules makes the import fail even where aminoscribe is installed.
    monkeypatch.setitem(sys.modules, "aminoscribe", None)
    monkeypatch.setitem(sys.modules, "aminoscribe.aminoscribe", None)

    outcome = run_tests.run_one_test(tests.protein_lookup_test, test_utils.HarnessSettings())

    assert outcome.status is OutcomeStatus.SKIPPED
    assert "aminoscribe is not installed" in outcome.reason


def test_protein_lookup_is_skipped_when_aminoscribe_rejects_the_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A package version with another signature is a missing prerequisite, not a crash."""
    _install_stand_in_aminoscribe(monkeypatch, stand_in_generate_squiggle_without_norm_cutoff)

    outcome = run_tests.run_one_test(tests.protein_lookup_test, test_utils.HarnessSettings())

    assert outcome.status is OutcomeStatus.SKIPPED
    assert "does not accept the arguments" in outcome.reason
    assert "norm_cutoff" in outcome.reason


def test_protein_lookup_is_skipped_when_the_template_data_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the package but without the data folder, the reason names the missing file."""
    _install_stand_in_aminoscribe(monkeypatch, stand_in_generate_squiggle)
    monkeypatch.setattr(tests, "PROTEIN_LOOKUP_DATA_DIR", tmp_path / "protein_lookup_test_data")

    outcome = run_tests.run_one_test(tests.protein_lookup_test, test_utils.HarnessSettings())

    assert outcome.status is OutcomeStatus.SKIPPED
    assert "bucket_0.pickle does not exist" in outcome.reason


def test_the_data_folder_the_test_looks_in_is_not_in_the_repository() -> None:
    """If the lab data is ever committed, the skip tests above need rethinking."""
    assert test_utils.SCRIPT_DIR / "protein_lookup_test_data" == tests.PROTEIN_LOOKUP_DATA_DIR
    assert not tests.PROTEIN_LOOKUP_DATA_DIR.exists()


def test_templates_are_the_third_item_of_each_pickled_record(tmp_path: Path) -> None:
    """The loader reads the layout of the lab's pickle: (anything, records), signal third."""
    bucket_file = tmp_path / "bucket_0.pickle"
    records = [("P1", "ignored", [1.0, 2.0, 3.0]), ("P2", "ignored", [4.0, 5.0, 6.0])]
    with bucket_file.open("wb") as open_bucket_file:
        pickle.dump(("ignored header", records), open_bucket_file)

    templates = test_utils.load_protein_templates(bucket_file)

    assert templates == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_rankings_agree_measures_rank_order_not_score_values() -> None:
    """Identical order passes whatever the values; a reversed or scrambled order fails."""
    python_scores = [float(score) for score in range(1, 21)]
    same_order_other_values = [score * 3 + 7 for score in python_scores]
    two_neighbours_swapped = [*python_scores[:10], python_scores[11], python_scores[10]]
    two_neighbours_swapped += python_scores[12:]
    minimum = tests.MINIMUM_PROTEIN_RANK_CORRELATION

    assert test_utils.rankings_agree(same_order_other_values, python_scores, minimum)
    # One swap of neighbours among 20 gives 0.9985, which the threshold allows.
    assert test_utils.rankings_agree(two_neighbours_swapped, python_scores, minimum)
    assert not test_utils.rankings_agree(python_scores[::-1], python_scores, minimum)
    shuffled = np.random.default_rng(1).permutation(python_scores).tolist()
    assert not test_utils.rankings_agree(shuffled, python_scores, minimum)


def test_rankings_do_not_agree_when_every_score_is_the_same() -> None:
    """A DTWax that prints one constant has no ranking; the undefined correlation fails."""
    python_scores = [1.0, 2.0, 3.0, 4.0]

    with pytest.warns(match="constant"):
        assert not test_utils.rankings_agree([5.0, 5.0, 5.0, 5.0], python_scores, 0.99)
