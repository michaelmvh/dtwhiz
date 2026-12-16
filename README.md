# HIPified DTWax

## Testing
There is a python test harness and a suite of functionality tests in `DTWax/test`.

### Setting up the test environment
The harness targets Python 3.14. Its dependencies are declared in `pyproject.toml` at the top of the repository and pinned exactly in `uv.lock`. With [uv](https://docs.astral.sh/uv/) installed, this creates `.venv` with the right Python and packages:
```
uv sync
```

To activate the environment:
```
source .venv/bin/activate
```

### Running tests
Then the test suite can be run from `test/` using:
```
python3 run_tests.py
```

This will perform a number of builds and runs of DTWax and will verify the results by comparing the DTWax scores with the [dtw-python](https://pypi.org/project/dtw-python/) scores.

Each test ends in one of three ways: it **passed**, it **failed** (the results did not match, or DTWax could not be built or run), or it was **skipped** because something it needs from outside the repository is missing (the reason is printed). The run ends with a summary such as `3 passed, 1 failed, 1 skipped (of 5 tests)`, and `run_tests.py` exits with code 1 if any test failed and 0 otherwise. Skipped tests do not change the exit code.

### Adding tests
Tests are functions in `test/tests.py`; helpers for building and running DTWax and for comparing its results live in `test/test_utils.py` and `test/score_comparison.py`. A test returns `True` if it passed and `False` if it failed, and raises `test_utils.PrerequisiteMissingError` with a reason to be reported as skipped.

### Testing the harness itself
The harness has its own unit tests in `test/unit_tests`, which need no GPU:
```
uv run pytest
```

# Acknowledgements

DTWax developed by Hari Sadasivan
- Original Repo: https://github.com/harisankarsadasivan/DTWax/tree/FAST5
- Publication: https://fortuneonline.org/articles/accelerated-dynamic-time-warping.pdf


HIPification primarily done using `hipify-perl`