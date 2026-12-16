# Local type stub for dtw-python, which ships no type information.
#
# It declares only the part of the API that the test harness uses, checked
# against dtw-python 1.9.0.

import numpy as np
import numpy.typing as npt

class DTW:
    distance: np.float64
    # Only set when `dtw` was called with keep_internals=True. Indexed as
    # [index into x, index into y].
    costMatrix: npt.NDArray[np.float64]  # noqa: N815 (the library's own attribute name)

def dtw(
    x: npt.ArrayLike,
    y: npt.ArrayLike | None = None,
    dist_method: str = "euclidean",
    step_pattern: str = "symmetric2",
    *,
    keep_internals: bool = False,
    distance_only: bool = False,
) -> DTW: ...
