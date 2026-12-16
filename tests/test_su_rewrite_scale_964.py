"""The #902 SU rewrite keeps the pair at unit scale (#964).

``gauge_fix`` returns the absorbed pair at whatever scale the gauge leaves:
on the symmetric D=3 seed-2 start, 0.25 in gives 3.3e-13 out, and the next
calls 4e-7 -> 1e-33.  ``_su_step`` did not rescale, so the scale random-walked
until theta's singular values (~1e-67) fell under
``absorb_sqrt_singular_values``'s absolute floor (``1e-14 * 1e-30``) and the
pair became exactly zero at step 2.  A densified copy of the same start fell
only to ~1e-42 and survived, which made it look like a symmetric-engine bug.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_ipeps_su import (
    _EXPECTED_CYCLE,
    _low_entanglement_state,
    _su_heisenberg_gate,
)

import tenax.algorithms.ipeps_su as su
from tenax.algorithms.ipeps_gauge import gauge_fix
from tenax.core.tensor import DenseTensor

jax.config.update("jax_enable_x64", True)


def _max_abs(t) -> float:
    return float(np.max(np.abs(np.asarray(t.todense()))))


@pytest.fixture(scope="module")
def seed2():
    return _low_entanglement_state(3, 2, kind="symmetric")


def test_regime_gauge_fix_alone_returns_a_tiny_pair(seed2):
    """Without this, the test below would pass with or without the fix."""
    A, B, _, info = gauge_fix(seed2.A, seed2.B)
    assert info.converged
    assert _max_abs(seed2.A) > 1e-2
    assert _max_abs(A) < 1e-10 and _max_abs(B) < 1e-10


def test_su_steps_keep_the_symmetric_pair_at_unit_scale(seed2):
    state = seed2
    gate = _su_heisenberg_gate(state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(4):
            state = su._su_step(state, gate, 3, _EXPECTED_CYCLE[i])
            for site in (state.A, state.B):
                m = _max_abs(site)
                assert 1e-3 < m < 1e3, f"step {i}: max|site| = {m:.3e}"


def test_unit_scale_leaves_a_zero_tensor_zero(seed2):
    A = seed2.A
    zero = DenseTensor(jnp.zeros(np.asarray(A.todense()).shape), A.indices)
    out = su._unit_scale(zero)
    assert np.all(np.asarray(out.todense()) == 0.0)
    np.testing.assert_allclose(_max_abs(su._unit_scale(A)), 1.0, rtol=1e-12)
