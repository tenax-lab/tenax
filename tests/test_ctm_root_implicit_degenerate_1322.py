"""#1322: the 2-site root-implicit forward on a cut of exact singular-value pairs.

The D=3 Heisenberg simple-update state on the 2-site cell has, at chi=6 (and
at chi=16, the case in the issue), every retained singular value of every cut
in an *exactly* degenerate pair.  An SVD returns an arbitrary rotation of the
singular vectors inside such a pair, and the per-column phase pin cannot see
it, so the forward's corner spectra and energy converged while the
element-wise change stayed O(1): measured 0.76 after 150 sweeps at chi=6,
0.5-1.2 after 200 at chi=16.  The fix rotates each sweep's new bond gauges
onto the input environment (``_align_bond_gauges``).

The ``paired_state`` fixture asserts that regime first: if a change upstream
(simple update, initial environment, truncation) moved the spectrum off exact
pairs, every test below would pass for the wrong reason.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

CHI = 6


@pytest.fixture(scope="module")
def paired_state():
    import jax.numpy as jnp

    import tenax.algorithms._ctm_root_implicit_multisite as M
    from tenax import CTMConfig, iPEPSConfig
    from tenax.algorithms.ipeps import heisenberg_gate, ipeps

    gate = heisenberg_gate(dtype=jnp.float64)
    # The legacy SU engine (deprecated, #869): its D=3 state has the exact
    # pairs this file is about.  Since #1314, ``ipeps()`` runs the rewrite,
    # whose state at these settings has no exact pair at the cut (a split of
    # 0.97 at chi=6), so the regime check below would fail on it.
    su = iPEPSConfig(
        max_bond_dim=3,
        num_imaginary_steps=200,
        dt=0.05,
        ctm=CTMConfig(chi=4),
        su_engine="legacy",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _E, (A, B), _envs = ipeps(gate, None, su, compute_energy=False)
    A = A * (1.0 / (A.norm() + 1e-10))
    B = B * (1.0 / (B.norm() + 1e-10))
    cells = {(0, 0): A, (1, 1): A, (0, 1): B, (1, 0): B}
    corners, edges, meta, projs, a_by_cell = M.converge_multisite(
        cells, CHI, 2, 2, max_iter=200, conv_tol=1e-10, return_projectors=True
    )

    # Regime: every cut is a set of pairs, well separated from each other --
    # the degenerate subspaces are 2-dimensional and unambiguous.  "Exact"
    # here means far inside the sqrt(eps) cluster width: the splits sit at
    # the forward's own convergence level (1.2e-11 at conv_tol=1e-10), not
    # at roundoff, since the environment is only converged that far.
    # Eigenvalues, not the diagonal: the alignment may have rotated S.
    for co, proj in projs.items():
        s = np.sort(np.linalg.eigvalsh(np.real(np.asarray(proj[3]))))[::-1]
        s = s / s[0]
        within = np.abs(s[0::2] - s[1::2])
        across = np.abs(s[1:-1:2] - s[2::2])
        assert within.max() < 1e-10, f"{co}: pair split {within.max():.1e}"
        assert across.min() > 1e-3, f"{co}: pairs not separated {across.min():.1e}"
    return {
        "cells": cells,
        "gate": gate,
        "corners": corners,
        "edges": edges,
        "meta": meta,
        "projs": projs,
        "a_by_cell": a_by_cell,
    }


def test_forward_converges_element_wise_on_exact_pairs(paired_state):
    """Before the fix: ``converged=False``, residual 0.76 after 150 sweeps."""
    meta = paired_state["meta"]
    assert meta["converged"], meta
    assert meta["residual"] < 1e-10, meta


def test_root_satisfies_the_characteristic_equations(paired_state):
    """The isometries the root freezes must drive a sweep back to ``x`` itself,
    not to ``x`` in another gauge, or ``F(y*)`` is O(1)."""
    import tenax.algorithms._ctm_root_implicit_multisite as M

    s = paired_state
    _root, residual = M.root_parametrize_multisite(
        s["corners"],
        s["edges"],
        s["a_by_cell"],
        CHI,
        2,
        2,
        prev_projs=s["projs"],
        polish_steps=3,
    )
    assert residual < 1e-9, f"||F(y*)|| = {residual:.3e}"


def _planted(corners, edges, sigma):
    """``corner[co] -> σ[prev]† C σ[co]``, ``edge[co] -> σ[lp]† E σ[co]``."""
    import jax.numpy as jnp

    import tenax.algorithms._ctm_root_implicit_multisite as M

    nc, ne = {}, {}
    for co in corners:
        p = M.prev_coordinate(co, 2, 2)
        lp = M.left_projector(co, 2, 2)
        nc[co] = sigma[p].T @ np.asarray(corners[co]) @ sigma[co]
        ne[co] = np.einsum(
            "ia,ixj,jb->axb", sigma[lp], np.asarray(edges[co]), sigma[co]
        )
    return (
        {k: jnp.asarray(v) for k, v in nc.items()},
        {k: jnp.asarray(v) for k, v in ne.items()},
    )


def _pair_rotations(rng, max_angle, reflect):
    """One random 2x2 orthogonal block per exact pair, block diagonal on a bond.

    With ``reflect`` half the blocks (on average) have determinant -1: the
    SVD is as free to return a reflection inside a pair as a rotation, and a
    reflection is not reachable from ``σ = 1`` by the ascent alone.
    """
    sig = np.zeros((CHI, CHI))
    for i in range(CHI // 2):
        th = rng.uniform(-max_angle, max_angle)
        q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        if reflect and rng.uniform() < 0.5:
            q = q @ np.diag([1.0, -1.0])
        sig[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = q
    return sig


@pytest.mark.parametrize(
    "case",
    [
        # What a sweep sees: an O(1) rotation or reflection that the SVD
        # chose, with the previous sweep's isometries as the starting guess.
        "large_rotation_warm",
        # The ascent on its own, from sigma = 1, for a rotation it can reach.
        "small_rotation_cold",
    ],
)
def test_alignment_undoes_a_planted_rotation_inside_each_pair(paired_state, case):
    """The mechanism: a gauge rotation inside every exact pair of every bond --
    invisible to the corner spectra -- is found and undone element for
    element, while the returned rotations stay inside the pairs (so they
    commute with ``S`` and keep ``(U σ, S, σ† Vh)`` an SVD)."""
    import jax.numpy as jnp

    import tenax.algorithms._ctm_root_implicit_multisite as M

    s = paired_state
    rng = np.random.default_rng(1322)
    warm = case == "large_rotation_warm"
    max_angle = np.pi if warm else 0.2
    sigma_true = {co: _pair_rotations(rng, max_angle, warm) for co in s["projs"]}
    if warm:
        dets = [
            np.linalg.det(v[2 * i : 2 * i + 2, 2 * i : 2 * i + 2])
            for v in sigma_true.values()
            for i in range(CHI // 2)
        ]
        assert min(dets) < 0, "regime: plant at least one reflection"
    new_c, new_e = _planted(s["corners"], s["edges"], sigma_true)
    if warm:
        projs = M._rotate_projectors(
            s["projs"], {co: jnp.asarray(v) for co, v in sigma_true.items()}, CHI
        )
        prev = s["projs"]
    else:
        projs, prev = s["projs"], None

    # The planted gauge moves the tensors ...
    moved = max(
        float(np.max(np.abs(np.asarray(new_c[co]) - np.asarray(s["corners"][co]))))
        for co in new_c
    )
    assert moved > 1e-2, f"planted gauge did not move the corners ({moved:.1e})"

    sigma = M._align_bond_gauges(
        new_c, new_e, s["corners"], s["edges"], projs, 2, 2, prev=prev
    )
    for co, sg in sigma.items():
        off = sg.copy()
        for i in range(CHI // 2):
            off[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = 0.0
        assert np.max(np.abs(off)) < 1e-12, f"{co}: rotation mixes two pairs"
    back_c, back_e = _planted(new_c, new_e, sigma)
    err = max(
        max(
            float(np.max(np.abs(np.asarray(back_c[co]) - np.asarray(s["corners"][co]))))
            for co in back_c
        ),
        max(
            float(np.max(np.abs(np.asarray(back_e[co]) - np.asarray(s["edges"][co]))))
            for co in back_e
        ),
    )
    # ... and the alignment brings them back.
    assert err < 1e-10, f"alignment left {err:.3e}"


def test_cell_gradient_passes_its_gates_on_exact_pairs(paired_state):
    """End to end: the forward converges, the root-residual gate (default
    ``on_root_residual="raise"``) passes, and the adjoint solve converges."""
    import tenax.algorithms._ctm_root_implicit_multisite as M

    s = paired_state
    energy, grad, diag = M.cell_root_implicit_energy_and_grad(
        s["cells"],
        gate=s["gate"],
        chi=CHI,
        nrows=2,
        ncols=2,
        max_iter=200,
        conv_tol=1e-10,
        return_diagnostics=True,
    )
    assert diag["converged"], diag
    assert diag["root_residual"] < 1e-9, diag
    assert diag["adjoint_residual"] < 1e-6, diag
    assert all(np.all(np.isfinite(np.asarray(g))) for g in grad.values())
    assert np.isfinite(float(energy))


def test_final_env_kwargs_resolve_auto_as_the_default_forward():
    """``"auto"`` becomes ``"bond_phase"`` for the cell's final forward, and an
    explicit gauge is passed through."""
    from tenax import CTMConfig
    from tenax.algorithms.ipeps_optimize_root_implicit import _final_env_ctm_kwargs

    auto = CTMConfig(chi=CHI, ctm_ad_mode="root_implicit")
    assert _final_env_ctm_kwargs(auto)["forward_gauge"] == "bond_phase"
    explicit = CTMConfig(chi=CHI, ctm_ad_mode="root_implicit", forward_gauge="phase")
    assert _final_env_ctm_kwargs(explicit)["forward_gauge"] is None


def test_final_env_forward_converges_on_exact_pairs(paired_state):
    """The 2-site cell's reported environment comes from the ordinary forward
    CTM, which also tests convergence element by element.  Under the engines'
    ``"phase"`` gauge it stopped on the plateau bail on this state (change
    0.97 at sweep 41); under ``"bond_phase"`` it converges."""
    import tenax.algorithms._ctm_root_implicit_multisite as M
    from tenax import CTMConfig
    from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
    from tenax.algorithms.ipeps_optimize_root_implicit import _final_env_ctm_kwargs

    cfg = CTMConfig(chi=CHI, max_iter=200, conv_tol=1e-10, ctm_ad_mode="root_implicit")
    _envs, info = python_loop_ctm_converge(
        paired_state["cells"], M.cell_neighbors(2, 2), **_final_env_ctm_kwargs(cfg)
    )
    assert info.converged, info


# ------------------------------------------------------------------ #
# Near-degenerate pairs: the simple-update rewrite's state (#1314)
# ------------------------------------------------------------------ #
#
# The rewrite's D=3 state (the default since #1314, and the start the cell
# root-implicit path takes, unperturbed) has no exact pair but several
# *near*-degenerate ones: split by 6e-12 to 6.6e-10 relative to s_max.  Inside
# a pair split by 6.4e-12 the SVD fixes the rotation only to about
# eps / 6.4e-12 ~ 3e-5, so with a cluster width of 1e-12 the forward stalled
# at chi=8 (1.9e-8 after 150 sweeps) and at chi=16 (near 6e-8 for 300).

CHI_NEAR = 8


@pytest.fixture(scope="module")
def near_paired_state():
    import jax.numpy as jnp

    import tenax.algorithms._ctm_root_implicit_multisite as M
    from tenax import CTMConfig, iPEPSConfig
    from tenax.algorithms.ipeps import heisenberg_gate, ipeps

    gate = heisenberg_gate(dtype=jnp.float64)
    su = iPEPSConfig(
        max_bond_dim=3, num_imaginary_steps=200, dt=0.05, ctm=CTMConfig(chi=4)
    )
    assert su.su_engine == "rewrite", su.su_engine
    _E, (A, B), _envs = ipeps(gate, None, su, compute_energy=False)
    A = A * (1.0 / (A.norm() + 1e-10))
    B = B * (1.0 / (B.norm() + 1e-10))
    cells = {(0, 0): A, (1, 1): A, (0, 1): B, (1, 0): B}
    corners, edges, meta, projs, a_by_cell = M.converge_multisite(
        cells, CHI_NEAR, 2, 2, max_iter=150, conv_tol=1e-10, return_projectors=True
    )

    # Regime: some retained pair is split by more than an "exact" 1e-12 but
    # less than the sqrt(eps) the SVD can resolve.  Eigenvalues, not the
    # diagonal: the alignment may have rotated S inside that pair.
    # Spelled out, not read from _degenerate_cluster_rtol, so that the regime
    # does not move with the width under test.
    eps_width = float(np.finfo(np.float64).eps ** 0.5)
    near = 0
    for proj in projs.values():
        s = np.sort(np.linalg.eigvalsh(np.real(np.asarray(proj[3]))))[::-1]
        gaps = np.abs(np.diff(s / s[0]))
        near += int(np.sum((gaps > 1e-12) & (gaps < eps_width)))
    assert near > 0, "regime: no near-degenerate retained pair"
    return {
        "cells": cells,
        "meta": meta,
        "corners": corners,
        "edges": edges,
        "projs": projs,
        "a_by_cell": a_by_cell,
    }


def test_forward_converges_on_near_degenerate_pairs(near_paired_state):
    """With a 1e-12 cluster width: 1.9e-8 after 150 sweeps, not converged."""
    meta = near_paired_state["meta"]
    assert meta["converged"], meta
    assert meta["residual"] < 1e-10, meta


def test_root_on_near_degenerate_pairs(near_paired_state):
    """Rotating a *split* pair rotates S with it (``σ† S σ``), so the frozen
    triple still factorises the cut exactly and ``F(y*)`` vanishes."""
    import tenax.algorithms._ctm_root_implicit_multisite as M

    s = near_paired_state
    _root, residual = M.root_parametrize_multisite(
        s["corners"],
        s["edges"],
        s["a_by_cell"],
        CHI_NEAR,
        2,
        2,
        prev_projs=s["projs"],
        polish_steps=3,
    )
    assert residual < 1e-9, f"||F(y*)|| = {residual:.3e}"


def test_rotating_the_projectors_keeps_the_factorisation_exact(near_paired_state):
    """``_rotate_projectors`` rotates ``S`` with the isometries, so the triple
    still factorises the same matrix for *any* ``σ`` -- even one mixing two
    distinct singular values, where keeping ``S`` would be wrong at O(1)."""
    import jax.numpy as jnp

    import tenax.algorithms._ctm_root_implicit_multisite as M

    projs = near_paired_state["projs"]
    th = 0.7
    sigma = {}
    for co in projs:
        sg = np.eye(CHI_NEAR)
        sg[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
        sigma[co] = jnp.asarray(sg)
    rotated = M._rotate_projectors(projs, sigma, CHI_NEAR)
    for co, (_pl, _pr, U, S, Vh) in projs.items():
        _pl2, _pr2, U2, S2, Vh2 = rotated[co]
        before = np.asarray(U[:, :CHI_NEAR] @ S @ Vh[:CHI_NEAR])
        after = np.asarray(U2[:, :CHI_NEAR] @ S2 @ Vh2[:CHI_NEAR])
        err = np.max(np.abs(after - before)) / np.max(np.abs(before))
        assert err < 1e-13, f"{co}: U S Vh moved by {err:.1e}"
