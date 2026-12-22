"""Anderson acceleration of the forward CTM iteration (#1264).

Mechanism tests on synthetic fixed-point maps: the update formula, the
history resets, the safeguard and the refusals.  They do not depend on a CTM
converging; the CTM numbers live in the PR and the CTMConfig docstring.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_loop_core import (
    _ANDERSON_SAFEGUARD,
    _Anderson,
    _run_ctm_loop_with_bump,
)

COORDS = [(0, 0), (1, 0)]
X_STAR = {
    (0, 0): {
        "C": jnp.array([1.0, -0.5, 0.25]),
        "T": jnp.array([[0.3, 0.7], [-1.0, 2.0]]),
    },
    (1, 0): {
        "C": jnp.array([2.0, 0.1, -0.4]),
        "T": jnp.array([[0.5, -0.5], [1.5, 0.0]]),
    },
}
# One multiplier per element: an expanding two-state mode (-1.6), a damped
# oscillation (-0.5) and a slow contraction (0.9).  Plain iteration diverges
# and no single mixing value tames all three.
LAM = {
    (0, 0): {
        "C": jnp.array([-1.6, -0.5, 0.9]),
        "T": jnp.array([[0.9, -1.6], [-0.5, 0.9]]),
    },
    (1, 0): {
        "C": jnp.array([-0.5, 0.9, -1.6]),
        "T": jnp.array([[-1.6, -0.5], [0.9, -0.5]]),
    },
}


def _diag_step(site_tensors, envs, **_):
    new = {
        c: jax.tree.map(lambda x, s, lam: s + lam * (x - s), envs[c], X_STAR[c], LAM[c])
        for c in envs
    }
    return new, jnp.asarray(0.0), jnp.asarray(0.0)


def _start(eps=0.01):
    return {
        c: jax.tree.map(lambda s: s + eps * jnp.ones_like(s), X_STAR[c]) for c in COORDS
    }


def _identity_gauge(envs_new, _envs_old):
    return envs_new


def _run(
    *,
    anderson_depth=0,
    mixing=0.0,
    max_iter=60,
    step=_diag_step,
    start=None,
    gauge=_identity_gauge,
    conv_method="elementwise",
):
    return _run_ctm_loop_with_bump(
        step,
        {},
        start if start is not None else _start(),
        chi_current=4,
        chi_max=None,
        bump_enabled=False,
        bump_threshold=1e-6,
        bump_step_size=2,
        projector_method="svd",
        renormalize=False,
        projector_backward="auto",
        gauge_fix_fn=gauge,
        max_iter=max_iter,
        min_iter=0,
        conv_tol=1e-10,
        conv_method=conv_method,
        plateau_patience=None,
        mixing=mixing,
        anderson_depth=anderson_depth,
    )


def _flat(envs):
    return np.concatenate([np.ravel(np.asarray(a)) for a in jax.tree.leaves(envs)])


def _err(envs):
    return float(np.max(np.abs(_flat(envs) - _flat(X_STAR))))


def test_plain_iteration_and_mixing_fail_on_the_fixture():
    """The fixture's regime: neither plain iteration nor mixing converges."""
    assert not _run().converged
    for beta in (0.3, 0.5, 0.8):
        assert not _run(mixing=beta).converged


def test_anderson_converges_the_three_mode_map():
    out = _run(anderson_depth=3)
    assert out.converged
    assert out.iterations < 15
    assert _err(out.envs) < 1e-9
    assert out.anderson_restarts == 0
    # Successive residuals do not come from one linear map under Anderson.
    assert np.isnan(out.step_multiplier)


def _linear_g(x):
    lam = _flat(LAM)
    xs = _flat(X_STAR)
    return xs + lam * (x - xs)


def _as_env(vec):
    leaves, tdef = jax.tree.flatten(X_STAR)
    out, k = [], 0
    for leaf in leaves:
        n = leaf.size
        out.append(jnp.asarray(vec[k : k + n].reshape(leaf.shape)))
        k += n
    return jax.tree.unflatten(tdef, out)


@pytest.mark.parametrize("beta", [0.0, 0.4])
def test_update_matches_the_type_ii_formula(beta):
    """Three updates of depth 2 reproduce x_{k+1} by hand, mixing as damping."""
    acc = _Anderson(2, beta)
    x = [_flat(_start())]
    g, f = [], []
    for k in range(3):
        g.append(_linear_g(x[k]))
        f.append(g[k] - x[k])
        out = _flat(acc.next_iterate(_as_env(x[k]), _as_env(g[k])))
        cols = range(max(0, k - 2), k)
        dF = np.stack([f[i + 1] - f[i] for i in cols], axis=1) if k else None
        dG = np.stack([g[i + 1] - g[i] for i in cols], axis=1) if k else None
        if k == 0:
            expect = (1 - beta) * g[0] + beta * x[0]
        else:
            gram = dF.T @ dF
            gram = gram + 1e-10 * np.trace(gram) / gram.shape[0] * np.eye(gram.shape[0])
            gamma = np.linalg.solve(gram, dF.T @ f[k])
            dX = dG - dF
            expect = (1 - beta) * (g[k] - dG @ gamma) + beta * (x[k] - dX @ gamma)
        np.testing.assert_allclose(out, expect, rtol=1e-12, atol=1e-14)
        x.append(out)


def test_depth_bounds_the_history():
    acc = _Anderson(2, 0.0)
    x = _flat(_start())
    for _ in range(5):
        g = _linear_g(x)
        x = _flat(acc.next_iterate(_as_env(x), _as_env(g)))
        assert len(acc._dF) <= 2
    assert len(acc._dF) == 2


def test_a_shape_change_resets_the_history():
    """A chi change (new leaf shapes) starts a fresh history: a plain step."""
    acc = _Anderson(3, 0.0)
    x = _flat(_start())
    for _ in range(3):
        x = _flat(acc.next_iterate(_as_env(x), _as_env(_linear_g(x))))
    assert len(acc._dF) == 2
    big = {c: {"C": jnp.ones(5), "T": jnp.ones((3, 3))} for c in COORDS}
    big_g = jax.tree.map(lambda a: 2.0 * a, big)
    out = acc.next_iterate(big, big_g)
    assert acc._dF == []
    np.testing.assert_allclose(_flat(out), _flat(big_g))


def test_a_layout_change_between_start_and_output_is_a_plain_step():
    """A cold start: the output shares no layout with the start (#1239)."""
    acc = _Anderson(3, 0.5)
    x = _flat(_start())
    for _ in range(3):
        x = _flat(acc.next_iterate(_as_env(x), _as_env(_linear_g(x))))
    start = {c: tuple(jax.tree.leaves(e)) for c, e in _as_env(x).items()}
    g = _as_env(_linear_g(x))
    out = acc.next_iterate(start, g)
    assert acc._dF == []
    np.testing.assert_allclose(_flat(out), _flat(g))


def _relayout_step(site_tensors, envs, **_):
    new = {}
    for c in envs:
        C, T = jax.tree.leaves(envs[c])
        lam = LAM[c]
        new[c] = {
            "C": X_STAR[c]["C"] + lam["C"] * (C - X_STAR[c]["C"]),
            "T": X_STAR[c]["T"] + lam["T"] * (T - X_STAR[c]["T"]),
        }
    return new, jnp.asarray(0.0), jnp.asarray(0.0)


def test_the_loop_survives_a_cold_start_layout():
    cold = {c: tuple(jax.tree.leaves(e)) for c, e in _start().items()}
    out = _run(anderson_depth=3, step=_relayout_step, start=cold)
    assert out.converged
    assert _err(out.envs) < 1e-9


def test_the_safeguard_restarts_after_a_residual_jump():
    """After an accelerated step, a residual more than the safeguard factor
    larger than the one before restarts the history with a plain step."""
    acc = _Anderson(3, 0.0)
    x = _flat(_start())
    for _ in range(2):
        x = _flat(acc.next_iterate(_as_env(x), _as_env(_linear_g(x))))
    assert acc._accelerated
    prev = acc._res
    jump = 2.0 * _ANDERSON_SAFEGUARD * prev
    g = x + jump / np.sqrt(x.size) * np.ones_like(x)
    out = acc.next_iterate(_as_env(x), _as_env(g))
    assert acc.restarts == 1
    assert acc._dF == []
    assert not acc._accelerated
    np.testing.assert_allclose(_flat(out), g)


def test_a_residual_jump_after_a_plain_step_is_no_restart():
    acc = _Anderson(3, 0.0)
    x = _flat(_start())
    acc.next_iterate(_as_env(x), _as_env(_linear_g(x)))
    assert not acc._accelerated
    g = x + 1e3 * np.ones_like(x)
    acc.next_iterate(_as_env(x), _as_env(g))
    assert acc.restarts == 0


def test_an_ill_conditioned_history_drops_old_columns():
    """Two parallel residual differences: the oldest column goes."""
    acc = _Anderson(3, 0.0)
    x0 = _flat(_start())
    d = np.ones_like(x0)
    # f_k = c_k d for every k: all residual differences are parallel.
    for k, c in enumerate([1.0, 0.5, 0.25]):
        x = x0 + k * d
        acc.next_iterate(_as_env(x), _as_env(x + c * d))
    assert len(acc._dF) == 1


def test_a_non_finite_residual_restarts():
    acc = _Anderson(3, 0.0)
    x = _flat(_start())
    acc.next_iterate(_as_env(x), _as_env(_linear_g(x)))
    g = _linear_g(x)
    g[0] = np.nan
    acc.next_iterate(_as_env(x), _as_env(g))
    assert acc.restarts == 1
    assert acc._dF == []


@pytest.mark.parametrize(
    "kwargs, err, match",
    [
        ({"anderson_depth": 3, "gauge": None}, ValueError, "gauge fix"),
        ({"anderson_depth": 3, "conv_method": "sv"}, ValueError, "elementwise"),
        ({"anderson_depth": -1}, ValueError, ">= 0"),
        ({"anderson_depth": 2.0}, TypeError, "int"),
        ({"anderson_depth": True}, TypeError, "int"),
    ],
)
def test_refusals(kwargs, err, match):
    with pytest.raises(err, match=match):
        _run(**kwargs)


# ---------------------------------------------------------------------------
# Config and wiring: ctm_anderson_depth reaches every forward that mixing does.
# ---------------------------------------------------------------------------


def _dense_site():
    from tenax.core import DenseTensor, FlowDirection, TensorIndex, U1Symmetry

    sym = U1Symmetry()
    z2 = np.zeros(2, dtype=np.int32)
    indices = tuple(
        TensorIndex.from_charges(sym, z2.copy(), f, label=lbl)
        for f, lbl in (
            (FlowDirection.OUT, "u"),
            (FlowDirection.IN, "d"),
            (FlowDirection.OUT, "l"),
            (FlowDirection.IN, "r"),
            (FlowDirection.IN, "p"),
        )
    )
    data = np.random.default_rng(0).standard_normal((2, 2, 2, 2, 2))
    return DenseTensor(data, indices)


class _Stop(Exception):
    pass


def test_config_validates_the_depth():
    from tenax.algorithms.ipeps_config import CTMConfig

    assert CTMConfig().ctm_anderson_depth == 0
    assert (
        CTMConfig(forward_gauge="bond_phase", ctm_anderson_depth=4).ctm_anderson_depth
        == 4
    )
    # "auto" may still resolve to bond_phase; the optimizer entry re-checks.
    CTMConfig(ctm_anderson_depth=4)
    with pytest.raises(ValueError, match="ctm_anderson_depth > 0 requires"):
        CTMConfig(forward_gauge="phase", ctm_anderson_depth=3)
    with pytest.raises(ValueError, match="ctm_anderson_depth > 0 requires"):
        CTMConfig(
            forward_gauge="bond_phase", ctm_conv_method="sv", ctm_anderson_depth=3
        )
    with pytest.raises(ValueError, match=">= 0"):
        CTMConfig(ctm_anderson_depth=-1)
    with pytest.raises(TypeError, match="int"):
        CTMConfig(ctm_anderson_depth=2.5)


def test_the_optimizer_entry_refuses_a_resolved_phase_gauge():
    """chi_ramp resolves "auto" to phase: Anderson must refuse there."""
    from tenax.algorithms.ipeps_ad_policy import build_ad_ctm_config
    from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

    cfg = iPEPSConfig(ctm=CTMConfig(chi=4, ctm_anderson_depth=3))
    build_ad_ctm_config(cfg)
    explicit = iPEPSConfig(
        ctm=CTMConfig(chi=4, ctm_anderson_depth=3), gs_implicit_ad=False
    )
    with pytest.raises(ValueError, match="ctm_anderson_depth > 0 requires"):
        build_ad_ctm_config(explicit)


def test_depth_reaches_the_python_loop(monkeypatch):
    import tenax.algorithms._ctm_python_loop as pl
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps_ad_policy import ctm_converge_kwargs
    from tenax.algorithms.ipeps_config import CTMConfig

    kw = ctm_converge_kwargs(
        CTMConfig(chi=4, forward_gauge="bond_phase", ctm_anderson_depth=4)
    )
    assert kw["anderson_depth"] == 4
    seen = []

    def _spy(*args, **kwargs):
        seen.append(kwargs["anderson_depth"])
        raise _Stop

    monkeypatch.setattr(pl, "_run_ctm_loop_with_bump", _spy)
    site = _dense_site()
    with pytest.raises(_Stop):
        pl.python_loop_ctm_converge(
            {(0, 0): site, (1, 0): site}, CHECKERBOARD_NEIGHBORS, **kw
        )
    assert seen == [4]


def test_depth_reaches_the_implicit_ad_forward_per_value(monkeypatch):
    """Each depth reaches the loss forward: it is part of the VJP cache key."""
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS

    seen = []

    def _spy(*args, **kwargs):
        seen.append(kwargs["anderson_depth"])
        raise _Stop

    monkeypatch.setattr(ead, "_sigma_gauged_ctm_converge", _spy)
    site = _dense_site()
    for m in (2, 5):
        with pytest.raises(_Stop):
            ead.ctm_energy_implicit(
                {(0, 0): site, (1, 0): site},
                CHECKERBOARD_NEIGHBORS,
                jnp.zeros((2, 2, 2, 2)),
                chi=4,
                forward_gauge="bond_phase",
                conv_method="elementwise",
                anderson_depth=m,
            )
    assert seen == [2, 5]


def test_the_implicit_ad_energy_refuses_a_phase_gauge():
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS

    site = _dense_site()
    with pytest.raises(ValueError, match="anderson_depth > 0"):
        ead.ctm_energy_implicit(
            {(0, 0): site, (1, 0): site},
            CHECKERBOARD_NEIGHBORS,
            jnp.zeros((2, 2, 2, 2)),
            chi=4,
            forward_gauge="phase",
            conv_method="elementwise",
            anderson_depth=3,
        )


def test_sigma_gauged_forward_hands_the_depth_to_the_loop(monkeypatch):
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS

    seen = []

    def _spy(*args, **kwargs):
        seen.append(kwargs["anderson_depth"])
        raise _Stop

    monkeypatch.setattr(ead, "_run_ctm_loop_with_bump", _spy)
    site = _dense_site()
    with pytest.raises(_Stop):
        ead._sigma_gauged_ctm_converge(
            {(0, 0): site, (1, 0): site},
            CHECKERBOARD_NEIGHBORS,
            chi=4,
            max_iter=5,
            conv_tol=1e-10,
            projector_method="svd",
            renormalize=True,
            projector_backward="auto",
            qr_warmup_steps=0,
            env_init=None,
            forward_gauge="bond_phase",
            conv_method="elementwise",
            anderson_depth=3,
        )
    assert seen == [3]


def test_depth_reaches_the_ad_loss(monkeypatch):
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps_ad_policy import make_ctm_energy_fn
    from tenax.algorithms.ipeps_config import CTMConfig

    seen = []
    monkeypatch.setattr(
        ead,
        "ctm_energy_implicit",
        lambda *a, **k: seen.append(k["anderson_depth"]) or 0.0,
    )
    cfg = CTMConfig(chi=4, forward_gauge="bond_phase", ctm_anderson_depth=3)
    fn = make_ctm_energy_fn(
        neighbors=CHECKERBOARD_NEIGHBORS,
        gate=None,
        get_ctm_cfg=lambda: cfg,
        env_cache={},
        use_explicit=False,
        explicit_warmup=0,
        explicit_steps=0,
    )
    fn({})
    assert seen == [3]


@pytest.mark.parametrize("which", ["supersite", "exact", "3site"])
def test_pess_losses_pass_the_depth(monkeypatch, which):
    from tenax.algorithms import pess_optimize
    from tenax.algorithms._pess_multisite_energy import kagome_3site_bond_gates
    from tenax.algorithms.ipeps_config import CTMConfig
    from tenax.algorithms.pess import (
        IPESSState,
        kagome_xxz_pess_cg_gates,
        kagome_xxz_pess_cg_gates_exact,
    )

    build, gates_fn = {
        "supersite": (pess_optimize.build_pess_loss, kagome_xxz_pess_cg_gates),
        "exact": (pess_optimize.build_pess_loss_exact, kagome_xxz_pess_cg_gates_exact),
        "3site": (
            pess_optimize.build_pess_loss_3site_multisite,
            kagome_3site_bond_gates,
        ),
    }[which]
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return jnp.zeros(())

    monkeypatch.setattr(pess_optimize, "ctm_energy_implicit", spy)
    loss_fn = build(gates_fn(delta=1.0, d=3), CTMConfig(chi=4, ctm_anderson_depth=3))
    loss_fn(IPESSState.random(D=2, d=3, key=jax.random.PRNGKey(0)))
    assert seen and seen[-1].get("anderson_depth", 0) == 3


def test_the_legacy_ad_utils_paths_refuse():
    from tenax.algorithms.ad_utils import _legacy_forward_gauge
    from tenax.algorithms.ipeps_config import CTMConfig

    with pytest.raises(ValueError, match="ctm_anderson_depth=3"):
        _legacy_forward_gauge(CTMConfig(ctm_anderson_depth=3))


def _near_product_site(seed, eps=0.1):
    from tenax.core import DenseTensor, FlowDirection, TensorIndex, U1Symmetry

    sym = U1Symmetry()
    z = np.zeros(2, dtype=np.int32)
    idx = tuple(
        TensorIndex.from_charges(sym, z.copy(), f, label=lbl)
        for f, lbl in (
            (FlowDirection.OUT, "u"),
            (FlowDirection.IN, "d"),
            (FlowDirection.OUT, "l"),
            (FlowDirection.IN, "r"),
            (FlowDirection.IN, "phys"),
        )
    )
    a = np.zeros((2, 2, 2, 2, 2))
    a[0, 0, 0, 0, seed % 2] = 1.0
    a[1, 1, 1, 1, 1 - seed % 2] = 0.6
    a = a + eps * np.random.default_rng(seed).standard_normal(a.shape)
    return DenseTensor(jnp.asarray(a / np.linalg.norm(a)), idx)


def test_the_gradient_is_the_plain_iterations(monkeypatch):
    """Anderson changes the forward path only: the implicit adjoint at the
    converged env gives the same energy and gradient (#1264 acceptance).

    The state is generic enough (eps=0.3) that both forwards certify
    conv_tol=1e-11; at eps=0.1 Anderson stalls near 1e-10 element-wise and
    does not (see ``_ANDERSON_STALL_SWEEPS``).
    """
    jax.config.update("jax_enable_x64", True)
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS

    runs = []
    real = ead._run_ctm_loop_with_bump

    def _spy(*args, **kwargs):
        out = real(*args, **kwargs)
        runs.append(
            (
                kwargs["anderson_depth"],
                out.converged,
                out.anderson_restarts,
                out.anderson_stalled,
            )
        )
        return out

    monkeypatch.setattr(ead, "_run_ctm_loop_with_bump", _spy)
    sites = {(0, 0): _near_product_site(1, 0.3), (1, 0): _near_product_site(2, 0.3)}
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    sy = jnp.array([[0.0, -1j], [1j, 0.0]])
    sz = jnp.diag(jnp.array([1.0, -1.0]))
    gate = (
        0.25 * (jnp.kron(sx, sx) + jnp.real(jnp.kron(sy, sy)) + jnp.kron(sz, sz))
    ).reshape(2, 2, 2, 2)
    out = {}
    for m in (0, 3):

        def loss(s, m=m):
            return ead.ctm_energy_implicit(
                s,
                CHECKERBOARD_NEIGHBORS,
                gate,
                chi=8,
                max_iter=400,
                conv_tol=1e-11,
                forward_gauge="bond_phase",
                conv_method="elementwise",
                anderson_depth=m,
            )

        e, g = jax.value_and_grad(loss)(sites)
        out[m] = (
            float(e),
            np.concatenate([np.ravel(np.asarray(g[c]._data)) for c in sorted(g)]),
        )
    by_depth = {m: rest for m, *rest in runs}
    assert by_depth[0][0] and by_depth[3][0], runs
    assert out[3][0] == pytest.approx(out[0][0], abs=1e-10)
    g0, g3 = out[0][1], out[3][1]
    assert np.linalg.norm(g3 - g0) <= 1e-8 * np.linalg.norm(g0)


def _feed_flat_residual(acc, n, x0=None):
    """Feed ``n`` sweeps whose residual never shrinks: f alternates between
    two orthogonal directions of equal norm.  The first sweep is plain and the
    second is the first accelerated one, so the stall counter first moves on
    the third: a stall takes ``_ANDERSON_STALL_SWEEPS + 2`` sweeps."""
    x = _flat(_start()) if x0 is None else x0
    d1 = np.zeros_like(x)
    d2 = np.zeros_like(x)
    d1[0], d2[1] = 1e-3, 1e-3
    out = []
    for k in range(n):
        g = x + (d1 if k % 2 == 0 else d2)
        out.append((x, g, _flat(acc.next_iterate(_as_env(x), _as_env(g)))))
    return out


def test_a_stalled_residual_ends_acceleration():
    from tenax.algorithms._ctm_loop_core import _ANDERSON_STALL_SWEEPS

    acc = _Anderson(3, 0.0)
    steps = _feed_flat_residual(acc, _ANDERSON_STALL_SWEEPS + 2)
    assert acc.stalled
    # Before the stall the update extrapolates; once stalled it is the plain step.
    x, g, out = steps[-2]
    assert not np.allclose(out, g)
    x, g, out = steps[-1]
    np.testing.assert_allclose(out, g)
    # And it stays plain.
    x = _flat(_start())
    out = _flat(acc.next_iterate(_as_env(x), _as_env(_linear_g(x))))
    np.testing.assert_allclose(out, _linear_g(x))


def test_one_sweep_short_of_the_window_is_no_stall():
    from tenax.algorithms._ctm_loop_core import _ANDERSON_STALL_SWEEPS

    acc = _Anderson(3, 0.0)
    _feed_flat_residual(acc, _ANDERSON_STALL_SWEEPS + 1)
    assert not acc.stalled


def test_a_chi_change_clears_the_stall():
    from tenax.algorithms._ctm_loop_core import _ANDERSON_STALL_SWEEPS

    acc = _Anderson(3, 0.0)
    _feed_flat_residual(acc, _ANDERSON_STALL_SWEEPS + 2)
    assert acc.stalled
    big = {c: {"C": jnp.ones(5), "T": jnp.ones((3, 3))} for c in COORDS}
    acc.next_iterate(big, jax.tree.map(lambda a: 2.0 * a, big))
    assert not acc.stalled


def test_the_loop_reports_the_stall():
    """A contracting map with round-off-like noise of 1e-7 per sweep: the
    residual floors far above conv_tol, and the result says Anderson stalled."""
    from tenax.algorithms._ctm_loop_core import _ANDERSON_STALL_SWEEPS

    rng = np.random.default_rng(0)

    def step(site_tensors, envs, **_):
        new, a, b = _diag_step(site_tensors, envs)
        new = jax.tree.map(lambda v: v + 1e-7 * rng.standard_normal(v.shape), new)
        return new, a, b

    out = _run(anderson_depth=3, step=step, max_iter=6 * _ANDERSON_STALL_SWEEPS)
    assert not out.converged
    assert out.anderson_stalled
    assert not _run(anderson_depth=3).anderson_stalled
