# Local type stub for aminoscribe.aminoscribe. It declares only the keyword
# arguments that the test harness passes.

import numpy as np
import numpy.typing as npt

# TODO(test-harness-repair): `norm_cutoff` is declared here only because
# protein_lookup_test passes it. The aminoscribe main branch no longer accepts
# that argument, so the call needs to be checked against the version the lab
# actually installs.
def generate_squiggle(
    *,
    protein_id: str,
    seed: int,
    cterm: str,
    nterm: str,
    filter_noise: bool,
    normalize: bool,
    norm_cutoff: int,
    downsample: bool,
    downsample_factor: float,
) -> npt.NDArray[np.float64]: ...
