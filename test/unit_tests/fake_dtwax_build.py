"""A stand-in for build/build_DTWax_v2.sh, for the unit tests of the harness.

THIS IS A TEST DOUBLE. It compiles nothing. It accepts the build script's
arguments and records the shape that DTWax would have been compiled for, so
that fake_dtwax_main.py can insist on exactly that shape, as the real binary
does with its compiled-in sizes.

    fake_dtwax_build.py --fake-build-directory DIR <the build script's arguments>
"""

import json
import sys
from pathlib import Path

EXIT_CODE_BUILD_FAILED = 1

# The build script's options that take a number, and the name each is recorded under.
SIZE_OPTIONS = {
    "-ref_len": "ref_len",
    "-query_len": "query_len",
    "-num_reads": "num_reads",
    "-segment_size": "segment_size",
    "-query_batch_size": "query_batch_size",
}
REQUIRED_SIZES = ("ref_len", "query_len", "num_reads")
DEFAULT_SIZES = {"segment_size": 1, "query_batch_size": 64}

NORMAL_BINARY_NAME = "main"
DEBUG_BINARY_NAME = "main_debug"


def built_shape_file(build_directory: Path, binary_name: str) -> Path:
    """Return where the shape that a binary was "built" for is recorded."""
    return build_directory / f"{binary_name}.built_shape.json"


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return EXIT_CODE_BUILD_FAILED


def main(arguments: list[str]) -> int:
    """Record the requested shape and return the exit code the build script would."""
    if len(arguments) < 2 or arguments[0] != "--fake-build-directory":  # noqa: PLR2004
        return _fail("Error: the stand-in build needs --fake-build-directory DIR first.")
    build_directory = Path(arguments[1])
    remaining_arguments = arguments[2:]

    sizes: dict[str, int] = dict(DEFAULT_SIZES)
    binary_name = NORMAL_BINARY_NAME
    while remaining_arguments:
        argument = remaining_arguments.pop(0)
        if argument == "-debug":
            binary_name = DEBUG_BINARY_NAME
        elif argument in SIZE_OPTIONS and remaining_arguments:
            sizes[SIZE_OPTIONS[argument]] = int(remaining_arguments.pop(0))
        else:
            return _fail(f"Error: Unknown argument '{argument}'")
    if any(required_size not in sizes for required_size in REQUIRED_SIZES):
        return _fail("Error: Missing required arguments (-ref_len, -query_len, -num_reads).")

    # Like `make clean`, which removes the normal binary before every build.
    built_shape_file(build_directory, NORMAL_BINARY_NAME).unlink(missing_ok=True)
    built_shape_file(build_directory, binary_name).write_text(json.dumps(sizes))
    print("Successfully built.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
