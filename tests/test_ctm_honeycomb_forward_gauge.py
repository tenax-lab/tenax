"""The honeycomb CTM refuses a ``forward_gauge`` it does not implement (#1297).

``move_direction_alpha`` took ``forward_gauge`` and discarded it
(``_ = chi_new, forward_gauge``), so ``honeycomb_ctm_run`` and
``honeycomb_ctm_energy_implicit`` accepted any value -- a typo, or the
``"sigma"`` / ``"none"`` that the docstrings called reserved -- and ran the
``"phase"`` path without a word.  Only ``"phase"`` is implemented, so any
other value now raises.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_honeycomb_ad import honeycomb_ctm_energy_implicit
from tenax.algorithms._ctm_honeycomb_forward import honeycomb_ctm_run
from tenax.algorithms._ctm_honeycomb_init import initialize_honeycomb_env
from tenax.algorithms._ctm_honeycomb_moves import honeycomb_ctm_step
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import DenseTensor

BAD = ["sigma", "none", "bond_phase", "Phase"]


def _site(key):
    sym = U1Symmetry()
    one, two = np.zeros(1, np.int32), np.zeros(2, np.int32)
    out, inn = FlowDirection.OUT, FlowDirection.IN
    indices = (
        TensorIndex.from_charges(sym, one.copy(), out, label="e0"),
        TensorIndex.from_charges(sym, one.copy(), out, label="e1"),
        TensorIndex.from_charges(sym, one.copy(), out, label="e2"),
        TensorIndex.from_charges(sym, two.copy(), inn, label="phys"),
    )
    re = jax.random.normal(key, (1, 1, 1, 2))
    im = jax.random.normal(jax.random.fold_in(key, 1), (1, 1, 1, 2))
    return DenseTensor((re + 1j * im).astype(jnp.complex128), indices)


def _sites():
    return {(0, 0): _site(jax.random.PRNGKey(0)), (1, 0): _site(jax.random.PRNGKey(1))}


def _H():
    sz = 0.5 * np.diag([1.0, -1.0]).astype(np.complex128)
    return jnp.asarray(np.kron(sz, sz))


@pytest.mark.parametrize("gauge", BAD)
def test_the_forward_run_refuses_an_unimplemented_gauge(gauge):
    with pytest.raises(ValueError, match="only 'phase' is implemented"):
        honeycomb_ctm_run(
            _sites(), chi=2, max_iter=2, conv_tol=0.0, forward_gauge=gauge
        )


def test_the_step_refuses_an_unimplemented_gauge():
    sites = _sites()
    envs = initialize_honeycomb_env(sites, 2, seed=2)
    with pytest.raises(ValueError, match="'sigma'"):
        honeycomb_ctm_step(envs, sites, chi=2, forward_gauge="sigma")


def test_the_implicit_energy_refuses_an_unimplemented_gauge():
    with pytest.raises(ValueError, match="only 'phase' is implemented"):
        honeycomb_ctm_energy_implicit(
            _sites(), _H(), chi=2, max_iter=2, conv_tol=0.0, forward_gauge="none"
        )


def test_phase_still_runs():
    envs, _ = honeycomb_ctm_run(
        _sites(), chi=2, max_iter=2, conv_tol=0.0, forward_gauge="phase"
    )
    assert set(envs) == {(0, 0), (1, 0)}
