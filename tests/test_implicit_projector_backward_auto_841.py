"""``ctm_energy_implicit``'s ``projector_backward`` default resolves like the optimizer's (#841).

A direct call used to default to ``"lorentzian"``, which freezes the 2x2
plaquette projectors and drops dP/dA: on a near-optimal D=3 state the gradient
had the wrong sign, with no warning.  ``optimize_gs_ad`` resolves ``"auto"`` to
``"flow"`` under the ``"bond_phase"`` gauge (#1028) and was right.  The default
is now ``"auto"``, resolved the same way; elsewhere it stays the frozen
``"lorentzian"``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_energy_ad import (
    ctm_energy_implicit,
    get_last_implicit_ad_diagnostics,
)
from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
from tenax.algorithms.ipeps import heisenberg_gate, sublattice_rotate_gate
from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor

jax.config.update("jax_enable_x64", True)

_GATE = sublattice_rotate_gate(heisenberg_gate())


def _site():
    a = jnp.asarray(np.random.default_rng(0).standard_normal((2, 2, 2, 2, 2)))
    return a / jnp.linalg.norm(a)


def _energy(**kw):
    def f(arr):
        A = _wrap_as_dense_tensor(arr / jnp.linalg.norm(arr))
        return ctm_energy_implicit(
            {(0, 0): A},
            SINGLE_SITE_NEIGHBORS,
            _GATE,
            chi=4,
            max_iter=200,
            conv_tol=1e-10,
            conv_method="elementwise",
            min_iter=10,
            gmres_tol=1e-10,
            gmres_maxiter=500,
            **kw,
        )

    return f


def _slope_ratio(**kw):
    """(FD slope along -g / AD slope, the backward the call used)."""
    f, arr = _energy(**kw), _site()
    g = jax.grad(f)(arr)
    used = get_last_implicit_ad_diagnostics().get("projector_backward_used")
    g = np.asarray(g.todense() if hasattr(g, "todense") else g)
    gn = np.linalg.norm(g)
    u, t = -g / gn, 1e-4
    fd = (float(f(arr + t * u)) - float(f(arr - t * u))) / (2 * t)
    return fd / -gn, used


def test_the_default_gradient_matches_finite_differences():
    ratio, used = _slope_ratio()
    assert used == "flow"
    assert abs(ratio - 1.0) < 1e-4, ratio


def test_frozen_projectors_are_wrong_on_this_fixture():
    # The regime the default test relies on: frozen is measurably off here.
    ratio, used = _slope_ratio(projector_backward="lorentzian")
    assert used == "lorentzian"
    assert abs(ratio - 1.0) > 1e-2, ratio


def test_an_explicit_auto_resolves_the_same_way():
    _ratio, used = _slope_ratio(projector_backward="auto")
    assert used == "flow"


@pytest.mark.parametrize("gauge", ["phase", "sigma"])
def test_other_gauges_keep_frozen_projectors(gauge):
    # "flow" needs the bond_phase fixed point; elsewhere the old default holds.
    _ratio, used = _slope_ratio(forward_gauge=gauge)
    assert used == "lorentzian"


def test_the_1x1_recipe_keeps_lorentzian():
    _ratio, used = _slope_ratio(recipe="1x1")
    assert used == "lorentzian"
