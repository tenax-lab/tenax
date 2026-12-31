"""#1136 end to end: a state with exactly degenerate corner values.

A D=3 simple-update Heisenberg state keeps its corner spectrum in exact
pairs.  Before #1136 the bond_phase loop could not certify it element-wise:
the projector SVD draws a new basis inside every pair on every sweep, and
the move's per-tensor phase rule then gives each tensor its own sign.  The
aligned sweep (``_ctm_projector_align``) must converge on it, and every loop
that runs the bond_phase gauge on the 2x2 recipe must run the aligned sweep.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import tenax.algorithms._ctm_energy_ad as ead  # noqa: E402
from tenax import CTMConfig, ipeps, iPEPSConfig  # noqa: E402
from tenax.algorithms._ctm_projector_align import has_exact_pair  # noqa: E402
from tenax.algorithms._ctm_python_loop import (  # noqa: E402
    _make_jit_ctm_step,
    python_loop_ctm_converge,
)
from tenax.algorithms._ctm_tensor_convergence import (  # noqa: E402
    CHECKERBOARD_NEIGHBORS,
)
from tenax.algorithms._ctm_tensor_init import initialize_ctm_tensor_env  # noqa: E402
from tenax.algorithms.ad_utils import (  # noqa: E402
    _BOND_CHI_LEGS,
    _bond_gauge_families,
    _bond_phase_fix_envs_jit,
    _bond_ref_blocks,
)
from tenax.algorithms.ipeps import heisenberg_gate  # noqa: E402

CHI = 8
NB = CHECKERBOARD_NEIGHBORS


@pytest.fixture(scope="module")
def degenerate_state():
    # The legacy engine (deprecated, #869): its D=3 state is the one with
    # exactly paired corner values.  The rewrite's state has no exact pair,
    # so the regime test below fails on it and the file tests nothing
    # (#1314 CI); same pin as test_ctm_aligned_sweep_jacobian_1275.py.
    su = iPEPSConfig(
        max_bond_dim=3,
        num_imaginary_steps=100,
        dt=0.05,
        ctm=CTMConfig(chi=CHI),
        su_engine="legacy",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(heisenberg_gate(), None, su, compute_energy=False)
    return {(0, 0): A * (1.0 / A.norm()), (1, 0): B * (1.0 / B.norm())}


def _residual(x, r):
    return max(
        float(
            jnp.max(
                jnp.abs(
                    getattr(x[c], f).todense()
                    - _bond_ref_blocks(getattr(x[c], f), getattr(r[c], f))[None]
                )
            )
        )
        for c in x
        for f in _BOND_CHI_LEGS
    )


def _bond_phase_history(sites, n, align):
    """Element-wise residual per sweep of the bond_phase loop, cold start."""
    fams = _bond_gauge_families(tuple(sites), NB)
    step = _make_jit_ctm_step(NB, "2x2")
    e = {c: initialize_ctm_tensor_env(A, CHI) for c, A in sites.items()}
    hist = []
    for _ in range(n):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new, _eps, _s = step(
                sites,
                e,
                chi=CHI,
                projector_method="svd",
                renormalize=False,
                projector_backward="auto",
                align_projectors=align,
            )
        if jax.tree.structure(new) != jax.tree.structure(e):
            e = new
            continue
        new = _bond_phase_fix_envs_jit(new, e, fams)
        hist.append(_residual(new, e))
        e = new
    return hist, e


@pytest.fixture(scope="module")
def aligned_run(degenerate_state):
    return _bond_phase_history(degenerate_state, 250, align=True)


def test_the_corner_spectrum_is_exactly_paired(aligned_run):
    """Regime: without exact pairs this file tests nothing (#1136)."""
    _hist, e = aligned_run
    # The sweep's gate sees the pairs (else the aligned sweep is the plain one).
    assert bool(has_exact_pair(e))
    for c in e:
        s = np.linalg.svd(np.asarray(e[c].C1.todense()), compute_uv=False)
        s = s / s[0]
        assert np.max(np.abs(s[0::2] - s[1::2])) < 1e-10
        assert np.min(s[0::2][:-1] - s[2::2]) > 1e-3  # pairs, not a plateau


def test_the_aligned_sweep_converges_where_the_plain_one_cannot(
    degenerate_state, aligned_run
):
    plain, _ = _bond_phase_history(degenerate_state, 250, align=False)
    aligned, _ = aligned_run
    # Measured: plain ends at 0.63 (best 7e-9); aligned at 1e-14.
    assert max(plain[-50:]) > 1e-6
    assert max(aligned[-20:]) < 1e-12


def test_the_bond_phase_loop_certifies_it_elementwise(degenerate_state):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _envs, info = python_loop_ctm_converge(
            degenerate_state,
            NB,
            chi=CHI,
            max_iter=300,
            conv_tol=1e-12,
            conv_method="elementwise",
            forward_gauge="bond_phase",
            plateau_patience=None,
        )
    assert info.converged


def test_the_implicit_ad_forward_is_stationary(degenerate_state):
    """The forward and the #841 stationarity check run the aligned sweep."""
    ead.reset_forward_diagnostics()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ead.ctm_energy_implicit(
            dict(degenerate_state),
            NB,
            heisenberg_gate(),
            chi=CHI,
            max_iter=300,
            conv_tol=1e-12,
            conv_method="elementwise",
            forward_gauge="bond_phase",
        )
    diag = ead.get_last_implicit_ad_diagnostics()
    assert diag["forward_stationarity_residual"] < 1e-10


def test_every_implicit_ad_step_is_aligned_under_bond_phase(monkeypatch):
    """Forward, stationarity check and backward must share one fixed point,
    so each step the implicit energy builds runs the aligned sweep."""
    seen = []
    real = ead._make_jit_ctm_step

    def spy(*args, **kwargs):
        step = real(*args, **kwargs)

        def wrapped(*a, **kw):
            seen.append(kw.get("align_projectors", False))
            return step(*a, **kw)

        return wrapped

    monkeypatch.setattr(ead, "_make_jit_ctm_step", spy)
    keys = jax.random.split(jax.random.PRNGKey(1136), 2)
    from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor

    sites = {}
    for c, k in zip(((0, 0), (1, 0)), keys):
        A = jax.random.normal(k, (2, 2, 2, 2, 2))
        sites[c] = _wrap_as_dense_tensor(A / jnp.linalg.norm(A))
    coords = tuple(sites)

    def loss(p):
        return ead.ctm_energy_implicit(
            dict(zip(coords, p)),
            NB,
            heisenberg_gate(),
            chi=6,
            max_iter=80,
            conv_tol=1e-10,
            conv_method="elementwise",
            forward_gauge="bond_phase",
            gmres_tol=1e-10,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jax.grad(loss)(tuple(sites[c] for c in coords))
    assert seen and all(seen)
