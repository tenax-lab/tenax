"""``ctm_tensor_c4v`` against ``ctm_tensor`` on six random D=3 states (#833).

The one guard for this class, ``test_ctm_tensor_c4v.py::
test_energy_matches_general_ctm_on_an_entangled_state``, pins one D=2 seed,
and every #833 failure is D=3 and seed-dependent.  On the issue's fixtures
(random tensor -> ``symmetrize_c4v``, all-zero charges, Heisenberg, chi=12,
both CTMs at ``max_iter=1000, conv_tol=1e-14``, ``eigh`` on the general side)
seeds 11, 13, 23 and 29 agree to ~1e-15 and seeds 7 and 17 converge to
different fixed points (relative gap 7.6e-4 and 1.7e-3).

The agreeing seeds must stay agreeing.  The other two pin the gap: there the
general fixed point breaks the C4 rotation (E_h != E_v), which a C4v
environment cannot represent, and ``ctm_tensor_c4v`` warns (#833).  A change
that closes the gap fails that pin, with a message to move the seed to the
agreeing list.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_tensor_c4v import ctm_tensor_c4v
from tenax.algorithms._ctm_tensor_convergence import ctm_tensor
from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor
from tenax.algorithms.ipeps import symmetrize_c4v
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import DenseTensor

jax.config.update("jax_enable_x64", True)

_CHI = 12
_KW = dict(max_iter=1000, conv_tol=1e-14)


def _state(D, seed, d=2):
    rng = np.random.RandomState(seed)
    data = symmetrize_c4v(jnp.array(rng.standard_normal((D, D, D, D, d))))
    data = data / (jnp.linalg.norm(data) + 1e-10)
    sym, zc, zp = U1Symmetry(), np.zeros(D, np.int32), np.zeros(d, np.int32)
    idx = (
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.OUT, label="u"),
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.IN, label="d"),
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.OUT, label="l"),
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.IN, label="r"),
        TensorIndex.from_charges(sym, zp.copy(), FlowDirection.IN, label="phys"),
    )
    return DenseTensor(data, idx)


def _heisenberg():
    Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    H = jnp.kron(Sz, Sz) + 0.5 * jnp.kron(Sp, Sm) + 0.5 * jnp.kron(Sm, Sp)
    return H.reshape(2, 2, 2, 2)


def _rel_gap(seed):
    A, H = _state(3, seed), _heisenberg()
    env, _eps, info = ctm_tensor(
        A, chi=_CHI, projector_method="eigh", return_meta=True, **_KW
    )
    # Regime: a converged-vs-converged comparison (see the issue's trap at
    # loose tolerance, where an unconverged general side hides the gap).
    assert info.converged, (seed, info)
    E_gen = float(compute_energy_ctm_tensor(A, env, H, d=2))
    E_c4v = float(
        compute_energy_ctm_tensor(A, ctm_tensor_c4v(A, chi=_CHI, **_KW), H, d=2)
    )
    return abs(E_c4v - E_gen) / abs(E_gen)


@pytest.mark.parametrize("seed", [11, 13, 23, 29])
def test_c4v_matches_general_ctm_at_d3(seed):
    assert _rel_gap(seed) < 1e-12


@pytest.mark.parametrize("seed", [7, 17])
def test_c4v_still_differs_on_the_833_seeds(seed):
    # A pin of the open defect, not an xfail: an xfail would also swallow the
    # regime assertion in ``_rel_gap``.  Measured 7.6e-4 (seed 7), 1.7e-3 (17).
    # On these seeds the general fixed point breaks C4, which a C4v env cannot
    # represent; ctm_tensor_c4v now says so (its C4 check,
    # tests/test_ctm_c4v_fixed_point_check_833.py).
    with pytest.warns(UserWarning, match="#833"):
        gap = _rel_gap(seed)
    assert gap > 1e-4, (
        f"seed {seed}: gap {gap:.3g} -- #833 may be fixed; move this seed to "
        "test_c4v_matches_general_ctm_at_d3"
    )
