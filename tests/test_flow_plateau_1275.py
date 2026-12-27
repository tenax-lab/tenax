"""#1275: a flowing adjoint whose residual stops falling above ``gmres_tol``.

On a state with exactly degenerate corner values the flowing residual
plateaus (1.2e-8 at chi=8, 1.14e-4 at chi=16 on the #1136 D=3 state) while
the gradient is right, so such a solve is kept when its gradient passes the
#1111 slope check.  Here the plateau is made on a cheap stationary forward
with an unreachable ``gmres_tol``: the residual then stops at round-off.
"""

from __future__ import annotations

import warnings

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import tenax.algorithms._ctm_energy_ad as cea
from tenax.algorithms._ctm_energy_ad import (
    ctm_energy_implicit,
    get_last_implicit_ad_diagnostics,
)
from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor


def _heis():
    Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    H = jnp.kron(Sz, Sz) + 0.5 * jnp.kron(Sp, Sp.T) + 0.5 * jnp.kron(Sp.T, Sp)
    return H.reshape(2, 2, 2, 2)


_H1 = _heis()


def _params(seed=2026):
    A = jax.random.normal(jax.random.PRNGKey(seed), (2, 2, 2, 2, 2))
    return (A / jnp.linalg.norm(A),)


def _energy(p, *, pb="flow", gmres_tol=1e-16):
    return jnp.real(
        ctm_energy_implicit(
            {(0, 0): _wrap_as_dense_tensor(p[0])},
            SINGLE_SITE_NEIGHBORS,
            _H1,
            chi=8,
            max_iter=400,
            conv_tol=1e-11,
            forward_gauge="bond_phase",
            projector_backward=pb,
            gmres_tol=gmres_tol,
            gmres_maxiter=20,
        )
    )


def _grad(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = jax.grad(lambda p: _energy(p, **kw))(_params())
    return g, dict(get_last_implicit_ad_diagnostics())


def test_a_plateaued_flow_adjoint_is_kept_after_the_slope_check():
    g, d = _grad()
    assert d["forward_stationarity_residual"] <= d["forward_stationarity_threshold"], (
        "premise: a stationary forward, so the slope check runs only because "
        "of the plateau"
    )
    # Premise: the solve missed gmres_tol, at round-off.
    assert 1e-16 < d["flow_plateau_residual"] <= cea._FLOW_PLATEAU_RESIDUAL_MAX, d
    assert d["projector_backward_used"] == "flow", d
    assert 0.5 <= d["flow_slope_ratio"] <= 2.0, d
    # The same gradient as a flowing solve that met its tolerance.
    g_ref, d_ref = _grad(gmres_tol=1e-10)
    assert d_ref["projector_backward_used"] == "flow"
    assert "flow_plateau_residual" not in d_ref, d_ref
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(g_ref)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-8, atol=1e-12)


def test_a_plateau_that_fails_the_slope_check_falls_back(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("probe forward failed")

    monkeypatch.setattr(cea, "_slope_probe_energy", boom)
    _, d = _grad()
    assert d["projector_backward_used"] == "frozen_fallback", d
    reason = d["flow_fallback_reason"]
    assert "stopped at relative residual" in reason, reason
    assert "probe forward failed" in reason, reason
    assert "flow_plateau_residual" not in d, d


def test_above_the_cap_the_plateau_falls_back_without_a_check(monkeypatch):
    def must_not_run(*a, **k):
        raise AssertionError("the slope check ran above the plateau cap")

    monkeypatch.setattr(cea, "_FLOW_PLATEAU_RESIDUAL_MAX", 0.0)
    monkeypatch.setattr(cea, "_slope_probe_energy", must_not_run)
    _, d = _grad()
    assert d["projector_backward_used"] == "frozen_fallback", d
    assert "did not reach gmres_tol" in d["flow_fallback_reason"], d
    assert "flow_slope_ratio" not in d, d
