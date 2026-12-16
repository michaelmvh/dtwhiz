# HIPified DTWax

## Testing
There is a python test harness and a suite of functionality tests in `DTWax/test`.

### Setting up the test environment
The harness targets Python 3.14. Its dependencies are declared in `pyproject.toml` at the top of the repository and pinned exactly in `uv.lock`. With [uv](https://docs.astral.sh/uv/) installed, this creates `.venv` with the right Python and packages:
```
uv sync
```

### Running tests
The test suite is run from `test/`:
```
uv run python run_tests.py                  # the default set
uv run python run_tests.py --list           # every test, and whether it is in the default set
uv run python run_tests.py fast_sweep text_query_file   # the named tests, in this order
uv run python run_tests.py --all            # every test
```
On a SLURM cluster, `sbatch run_tests.sh` passes its arguments on to `run_tests.py` in the same way.

The default set is the tests that are quick and need nothing from outside the repository. The others (whole cost matrix comparisons with the debug build, the performance test, the protein lookup test) run when named or with `--all`.

`data_files/` holds saved regression cases: small inputs, one per text file, with the reference on the first line and one query on each further line. The `saved_regression_cases` test runs every file there at every segment size its reference length allows, so a new case is added by dropping a file in.

With `--save-failing-cases`, every failing query (up to ten per run) is saved to its own directory under `test/test_output/failing_cases/` (or under `--output-directory`): `case.txt` in the same saved-case format, `summary.txt` with both scores and the shape, and, for tests that compare cost matrices, `matrices.npz` with both sets of matrices and `diffs.png` showing the cells where they differ.

This will perform a number of builds and runs of DTWax and will verify the results by comparing the DTWax scores with the [dtw-python](https://pypi.org/project/dtw-python/) scores.

Each test ends in one of three ways: it **passed**, it **failed** (the results did not match, or DTWax could not be built or run), or it was **skipped** because something it needs from outside the repository is missing (the reason is printed). The run ends with a summary such as `3 passed, 1 failed, 1 skipped (of 5 tests)`, and `run_tests.py` exits with code 1 if any test failed and 0 otherwise. Skipped tests do not change the exit code.

### Adding tests
Tests are functions in `test/tests.py`, registered with the `@harness_test(in_default_set=...)` decorator; helpers for building and running DTWax and for comparing its results live in `test/test_utils.py` and `test/score_comparison.py`. A test returns `True` if it passed and `False` if it failed, and raises `test_utils.PrerequisiteMissingError` with a reason to be reported as skipped.

### Testing the harness itself
The harness has its own unit tests in `test/unit_tests`, which need no GPU:
```
uv run pytest
```
They include end-to-end runs of `run_tests.py` against a stand-in for DTWax (`test/unit_tests/fake_dtwax_build.py` and `fake_dtwax_main.py`): a plain 32-bit DTW on the CPU that reads the same files and prints the same output, and that can be told to compute wrong results to prove the harness reports them. The stand-in is a test double. A run against it shows that the harness works and says nothing about the GPU kernel.

The harness finds DTWax through three environment variables, each a command line that replaces the default: `DTWAX_BUILD_COMMAND` (default `build/build_DTWax_v2.sh`), `DTWAX_RUN_COMMAND` (default `src/main`) and `DTWAX_DEBUG_RUN_COMMAND` (default `src/main_debug`). When any of them is set, `run_tests.py` prints a warning that it is not testing the repository's DTWax.

# Acknowledgements

DTWax developed by Hari Sadasivan
- Original Repo: https://github.com/harisankarsadasivan/DTWax/tree/FAST5
- Publication: https://fortuneonline.org/articles/accelerated-dynamic-time-warping.pdf


HIPification primarily done using `hipify-perl`