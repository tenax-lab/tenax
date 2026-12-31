"""CTM algorithm functions for iPEPS — public re-export shim.

Internal code should import directly from the concrete modules:
  - ``ipeps_ctm_convergence`` (ctm, ctm_2site, ...)
  - ``ipeps_ctm_init``        (_build_double_layer)

This module re-exports public names so that ``from tenax.algorithms.ipeps_ctm
import X`` keeps working for downstream / notebook code.
"""

from tenax.algorithms.ipeps_ctm_convergence import (
    CTMConvergenceInfo as CTMConvergenceInfo,
)
from tenax.algorithms.ipeps_ctm_convergence import (
    _ctm_sv_diff as _ctm_sv_diff,
)
from tenax.algorithms.ipeps_ctm_convergence import (
    ctm as ctm,
)
from tenax.algorithms.ipeps_ctm_convergence import (
    ctm_2site as ctm_2site,
)
from tenax.algorithms.ipeps_ctm_init import (  # noqa: F401
    _build_double_layer as _build_double_layer,
)
