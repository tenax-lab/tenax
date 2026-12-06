"""The in-CTM chi bump on the 1x1 C4v AD path (#1219).

At D=3 a fixed chi=16 parks the C4v optimizer at a CTM fold; the docs now
recommend ``chi_max`` with ``ctmrg_heuristic_increase_chi=True`` there.  Nothing
tested that combination: these are two steps at D=2, chi=4.
"""

import math

import jax
import numpy as np

from tenax import (
    CTMConfig,
    heisenberg_gate,
    iPEPSConfig,
    optimize_gs_ad,
    sublattice_rotate_gate,
)
from tenax.algorithms.ipeps import (
    build_c4v_basis,
    c4v_coeffs_from_tensor,
    c4v_tensor_from_coeffs,
)

jax.config.update("jax_enable_x64", True)

_CHI, _CHI_MAX = 4, 8


def _run_c4v_with_bump():
    config = iPEPSConfig(
        max_bond_dim=2,
        num_imaginary_steps=10,
        dt=0.3,
        ctm=CTMConfig(
            chi=_CHI,
            chi_max=_CHI_MAX,
            ctmrg_heuristic_increase_chi=True,
            max_iter=100,
        ),
        unit_cell="1x1",
        gs_optimizer="lbfgs",
        gs_line_search_method="hager_zhang",
        gs_c4v=True,
        su_init=True,
        gs_num_steps=2,
    )
    return optimize_gs_ad(sublattice_rotate_gate(heisenberg_gate()), None, config)


def test_the_bump_grows_chi_on_the_1x1_c4v_path():
    A, env, E = _run_c4v_with_bump()
    assert math.isfinite(E)
    chi = int(env.C1.indices[0].dim)
    assert _CHI < chi <= _CHI_MAX, f"env chi {chi}: the bump did not run"
    # The returned tensor is still C4v: projecting it onto the C4v subspace
    # changes nothing.
    data = np.asarray(A.todense())
    basis = build_c4v_basis(data.shape[0], data.shape[-1])
    projected = c4v_tensor_from_coeffs(
        c4v_coeffs_from_tensor(data, basis), basis, data.shape
    )
    np.testing.assert_allclose(np.asarray(projected), data, atol=1e-12)
