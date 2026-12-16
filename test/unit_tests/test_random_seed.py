"""Unit tests that a failing random test can be repeated from the seed it printed."""

import re
from typing import TYPE_CHECKING

from fake_dtwax_toolchain import environment_for, fake_toolchain

import run_tests
import test_utils
from test_utils import HarnessSettings

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_a_given_seed_is_used_and_no_seed_draws_a_fresh_one() -> None:
    """The seed asked for is returned as is; without one, two draws differ."""
    assert test_utils.seed_for_random_signals(HarnessSettings(random_seed=12345)) == 12345
    fresh_seeds = {test_utils.seed_for_random_signals(HarnessSettings()) for _ in range(5)}
    assert len(fresh_seeds) > 1


def _seed_line_and_queries_of_a_run(
    arguments: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[str, bytes]:
    """Run text_query_file and return the seed line it printed and the query file it wrote."""
    environment = environment_for(fake_toolchain(tmp_path / "fake_build"))
    assert run_tests.main(["text_query_file", *arguments], environment=environment) == 0
    seed_line = re.search(r"seed, ref_len, query_len, num_queries = .*", capsys.readouterr().out)
    assert seed_line is not None
    return seed_line.group(0), (test_utils.scratch_directory() / "queries.data").read_bytes()


def test_the_seed_option_repeats_the_same_signals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two runs with `--seed 7` write identical queries; a run without it does not."""
    first_seed_line, first_queries = _seed_line_and_queries_of_a_run(
        ["--seed", "7"], tmp_path, capsys
    )
    second_seed_line, second_queries = _seed_line_and_queries_of_a_run(
        ["--seed", "7"], tmp_path, capsys
    )
    _, unseeded_queries = _seed_line_and_queries_of_a_run([], tmp_path, capsys)

    assert (
        first_seed_line
        == second_seed_line
        == "seed, ref_len, query_len, num_queries = 7, 128, 128, 3"
    )
    assert first_queries == second_queries
    assert unseeded_queries != first_queries
