# Local type stub for aminoscribe.aminoscribe. It declares only the keyword
# arguments that the test harness passes.

import numpy as np
import numpy.typing as npt

# Open question: `norm_cutoff` is declared here only because
# protein_lookup_test passes it. The aminoscribe main branch reportedly no
# longer accepts that argument, and this stub was not checked against any
# installed version. If the installed version rejects the call, the test is
# reported as skipped with the package's own error message.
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
