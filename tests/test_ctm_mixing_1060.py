"""#1060: linear mixing in the CTM forward loop, and the signed step multiplier.

A production spinless t-V D=3 state at chi=20 sat in an exact two-state cycle
(``|e_n - e_{n-2}| = 5e-13`` while ``|e_n - e_{n-1}| = 3.9e-2`` for 600 sweeps)
around a fixed point the plain iteration cannot reach; mixing 0.3 converged it
to 6e-9.  The loop is exercised here on toy linear maps
``F(x) = x* + lam (x - x*)``, whose multiplier is known exactly, so the tests
pin the mechanism without a CTM: mixing turns ``lam`` into
``(1 - beta) lam + beta``, convergence is certified on the *undamped*
residual, and ``step_multiplier`` recovers ``lam`` with its sign.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_loop_core import _run_ctm_loop_with_bump, _step_multiplier

jax.config.update("jax_enable_x64", True)

COORDS = [(0, 0), (1, 0)]
X_STAR = {
    (0, 0): {
        "C": jnp.array([0.3, -1.2, 0.7]),
        "T": jnp.array([[1.0, 2.0], [3.0, 4.0]]),
    },
    (1, 0): {
        "C": jnp.array([2.0, 0.1, -0.4]),
        "T": jnp.array([[0.5, -0.5], [1.5, 0.0]]),
    },
}


def _linear_step(lam):
    def step(site_tensors, envs, **_):
        new = {
            c: jax.tree.map(lambda x, s: s + lam * (x - s), envs[c], X_STAR[c])
            for c in envs
        }
        return new, jnp.asarray(0.0), jnp.asarray(0.0)

    return step


def _start():
    return {
        c: jax.tree.map(lambda s: s + 0.01 * jnp.ones_like(s), X_STAR[c])
        for c in COORDS
    }


def _identity_gauge(envs_new, _envs_old):
    return envs_new


def _run(
    lam,
    *,
    mixing=0.0,
    max_iter=200,
    conv_tol=1e-10,
    gauge=_identity_gauge,
    conv_method="elementwise",
    plateau_patience=None,
    step=None,
    start=None,
):
    return _run_ctm_loop_with_bump(
        (step or _linear_step)(lam),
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
        conv_tol=conv_tol,
        conv_method=conv_method,
        plateau_patience=plateau_patience,
        mixing=mixing,
    )


def _relayout_step(lam):
    """``_linear_step`` that accepts any container of the (C, T) leaves and
    always returns the dict layout, as the CTM step does after a cold start."""

    def step(site_tensors, envs, **_):
        new = {}
        for c in envs:
            C, T = jax.tree.leaves(envs[c])
            new[c] = {
                "C": X_STAR[c]["C"] + lam * (C - X_STAR[c]["C"]),
                "T": X_STAR[c]["T"] + lam * (T - X_STAR[c]["T"]),
            }
        return new, jnp.asarray(0.0), jnp.asarray(0.0)

    return step


def _cold_start():
    """``_start()``'s leaves in another layout: a cold CTM's initial env shares
    the step output's data shapes but not its leg metadata (#1239)."""
    return {c: tuple(jax.tree.leaves(e)) for c, e in _start().items()}


def _undamped_residual(lam, envs):
    out, _, _ = _linear_step(lam)({}, envs)
    return max(
        float(jnp.max(jnp.abs(a - b)))
        for c in envs
        for a, b in zip(jax.tree.leaves(out[c]), jax.tree.leaves(envs[c]), strict=True)
    )


def test_mixing_converges_a_flip_unstable_fixed_point():
    """lam = -1.5 diverges plainly; beta = 0.5 gives -0.25 and converges to x*."""
    plain = _run(-1.5, mixing=0.0, max_iter=60)
    assert not plain.converged

    mixed = _run(-1.5, mixing=0.5)
    assert mixed.converged
    for c in COORDS:
        for a, b in zip(
            jax.tree.leaves(mixed.envs[c]), jax.tree.leaves(X_STAR[c]), strict=True
        ):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-9)


@pytest.mark.parametrize(
    "lam, mixing", [(0.5, 0.0), (0.5, 0.5), (0.5, 0.9), (-9.0, 0.85)]
)
def test_convergence_is_certified_on_the_undamped_residual(lam, mixing):
    """A converged result is a fixed point of the plain map, at any mixing.

    With mixing 0.9 consecutive *mixed* iterates differ by only a tenth of
    the undamped residual, so a loop that tested the mixed difference would
    certify an environment ten times further from stationary than conv_tol.

    lam = -9 under mixing 0.85 (mixed multiplier -0.5) is the expanding case
    mixing exists for: the certified iterate e has |F(e) - e| < tol, but F(e)
    itself has 9x that, so returning the plain step's output instead of the
    certified iterate fails here (Codex P2 on #1061).
    """
    tol = 1e-8
    res = _run(lam, mixing=mixing, conv_tol=tol, max_iter=2000)
    assert res.converged
    assert _undamped_residual(lam, res.envs) < tol


@pytest.mark.parametrize("lam", [-1.5, -0.9, 0.9, 0.5])
def test_step_multiplier_recovers_the_signed_multiplier(lam):
    """The multiplier's sign separates a cycle (lam < 0) from slow decay."""
    res = _run(lam, mixing=0.0, max_iter=6, conv_tol=0.0)
    assert res.step_multiplier == pytest.approx(lam, rel=1e-9)


def test_step_multiplier_reports_the_plain_map_under_mixing():
    """Under mixing the residual ratio is (1 - beta) lam + beta; lam is reported.

    The diagnostic answers "does the plain step need mixing?", so it must not
    change meaning when mixing is already on.
    """
    lam, beta = -1.5, 0.5
    res = _run(lam, mixing=beta, max_iter=6, conv_tol=0.0)
    assert res.step_multiplier == pytest.approx(lam, rel=1e-9)


def test_exhausted_budget_returns_a_plain_step_output():
    """Out of budget under mixing, the env returned is gauge(step(e)), not a blend.

    One sweep from ``s`` gives ``F(s)``; the mixed iterate
    ``(1 - beta) F(s) + beta s`` is a point no CTM step produced.
    """
    res = _run(-1.5, mixing=0.5, max_iter=1, conv_tol=0.0)
    expected, _, _ = _linear_step(-1.5)({}, _start())
    for c in COORDS:
        for a, b in zip(
            jax.tree.leaves(res.envs[c]), jax.tree.leaves(expected[c]), strict=True
        ):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-14)


def test_step_multiplier_is_nan_without_two_measured_sweeps():
    res = _run(0.5, mixing=0.0, max_iter=1, conv_tol=0.0)
    assert np.isnan(res.step_multiplier)


def test_without_mixing_the_loop_returns_its_last_step_output():
    """Default off means unchanged: with mixing 0 a converged loop still
    returns F applied ``iterations`` times to the start, bit for bit."""
    lam = 0.5
    res = _run(lam, mixing=0.0, conv_tol=1e-8)
    assert res.converged
    x = _start()
    for _ in range(res.iterations):
        x, _, _ = _linear_step(lam)({}, x)
    for c in COORDS:
        for a, b in zip(
            jax.tree.leaves(res.envs[c]), jax.tree.leaves(x[c]), strict=True
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_plateau_bail_under_mixing_returns_the_certified_best():
    """A plateau bail must return the iterate its best residual was measured
    on.  lam = -9 expands 9x, so the plain step output of that sweep would
    carry ~9x the reported residual (at the float64 floor: 2.0e-14 against
    2.2e-15)."""
    lam = -9.0
    res = _run(lam, mixing=0.85, conv_tol=0.0, max_iter=2000, plateau_patience=5)
    assert not res.converged and res.sv_diff > 0.0
    assert _undamped_residual(lam, res.envs) <= 2.0 * res.sv_diff


def test_step_multiplier_is_nan_across_a_layout_change():
    """Residuals measured at different chi share no layout: NaN, not a raise
    or a broadcast product (the reduction runs on device, unguarded by
    numpy's object-array fallbacks)."""
    small = _start()
    big = {c: {"C": jnp.zeros(4), "T": jnp.zeros((2, 2))} for c in COORDS}
    assert np.isnan(_step_multiplier(small, small, big, big))
    row = {c: {"C": jnp.zeros((1, 3)), "T": jnp.zeros((2, 2))} for c in COORDS}
    assert np.isnan(_step_multiplier(small, small, row, row))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mixing": 1.0}, r"\[0, 1\)"),
        ({"mixing": -0.1}, r"\[0, 1\)"),
        ({"mixing": 0.3, "conv_method": "sv"}, "elementwise"),
        ({"mixing": 0.3, "gauge": None}, "gauge"),
    ],
)
def test_loop_refuses_meaningless_mixing(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _run(0.5, **kwargs)


def test_ctmconfig_validates_ctm_mixing():
    from tenax.algorithms.ipeps_config import CTMConfig

    assert CTMConfig().ctm_mixing == 0.0
    CTMConfig(forward_gauge="bond_phase", ctm_mixing=0.3)
    with pytest.raises(ValueError, match="bond_phase"):
        CTMConfig(forward_gauge="phase", ctm_mixing=0.3)
    with pytest.raises(ValueError, match="bond_phase"):
        CTMConfig(forward_gauge="bond_phase", ctm_conv_method="sv", ctm_mixing=0.3)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        CTMConfig(forward_gauge="bond_phase", ctm_mixing=1.0)


def test_mixing_reaches_every_forward(monkeypatch):
    """ctm_converge_kwargs and python_loop_ctm_converge hand mixing to the loop."""
    import tenax.algorithms._ctm_python_loop as pl
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps_ad_policy import ctm_converge_kwargs
    from tenax.algorithms.ipeps_config import CTMConfig

    cfg = CTMConfig(chi=4, forward_gauge="bond_phase", ctm_mixing=0.3)
    kw = ctm_converge_kwargs(cfg)
    assert kw["mixing"] == 0.3

    seen = []

    class _Stop(Exception):
        pass

    def _spy(*args, **kwargs):
        seen.append(kwargs["mixing"])
        raise _Stop

    monkeypatch.setattr(pl, "_run_ctm_loop_with_bump", _spy)
    site = _dense_site()
    with pytest.raises(_Stop):
        pl.python_loop_ctm_converge(
            {(0, 0): site, (1, 0): site}, CHECKERBOARD_NEIGHBORS, **kw
        )
    assert seen == [0.3]


def test_mixing_reaches_the_implicit_ad_forward_per_value(monkeypatch):
    """Each mixing value reaches the loss forward: it is part of the VJP cache key.

    Were it missing from the key, the second call would reuse the closure
    built for the first and run the old mixing.
    """
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS

    seen = []

    class _Stop(Exception):
        pass

    def _spy(*args, **kwargs):
        seen.append(kwargs["mixing"])
        raise _Stop

    monkeypatch.setattr(ead, "_sigma_gauged_ctm_converge", _spy)
    site = _dense_site()
    gate = jnp.zeros((2, 2, 2, 2))
    for beta in (0.25, 0.5):
        with pytest.raises(_Stop):
            ead.ctm_energy_implicit(
                {(0, 0): site, (1, 0): site},
                CHECKERBOARD_NEIGHBORS,
                gate,
                chi=4,
                forward_gauge="bond_phase",
                conv_method="elementwise",
                mixing=beta,
            )
    assert seen == [0.25, 0.5]


def test_sigma_gauged_forward_hands_mixing_to_the_loop(monkeypatch):
    """The implicit-AD forward passes mixing on to the shared loop."""
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS

    seen = []

    class _Stop(Exception):
        pass

    def _spy(*args, **kwargs):
        seen.append(kwargs["mixing"])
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
            mixing=0.35,
        )
    assert seen == [0.35]


def test_mixing_reaches_the_ad_loss(monkeypatch):
    """make_ctm_energy_fn forwards CTMConfig.ctm_mixing to the implicit loss."""
    import tenax.algorithms._ctm_energy_ad as ead
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps_ad_policy import make_ctm_energy_fn
    from tenax.algorithms.ipeps_config import CTMConfig

    seen = []
    monkeypatch.setattr(
        ead, "ctm_energy_implicit", lambda *a, **k: seen.append(k["mixing"]) or 0.0
    )
    cfg = CTMConfig(chi=4, forward_gauge="bond_phase", ctm_mixing=0.4)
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
    assert seen == [0.4]


def _dense_site():
    from tenax.core import DenseTensor, FlowDirection, TensorIndex, U1Symmetry

    sym = U1Symmetry()
    z2, z3 = np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32)
    indices = tuple(
        TensorIndex.from_charges(sym, q.copy(), f, label=lbl)
        for q, f, lbl in (
            (z2, FlowDirection.OUT, "u"),
            (z2, FlowDirection.IN, "d"),
            (z2, FlowDirection.OUT, "l"),
            (z2, FlowDirection.IN, "r"),
            (z3, FlowDirection.IN, "p"),
        )
    )
    data = np.random.default_rng(0).standard_normal((2, 2, 2, 2, 2))
    return DenseTensor(data, indices)


# ---------------------------------------------------------------------------
# #1239: a cold start's initial env does not share the step output's layout.
# ---------------------------------------------------------------------------


def test_mixing_skips_the_sweep_whose_start_has_another_layout(monkeypatch):
    """Mixing blends two envs leaf by leaf, so it needs one layout.  The sweep
    out of a cold start takes a plain step; every later sweep mixes."""
    import tenax.algorithms._ctm_loop_core as core

    same = []
    real_mix = core._mix_envs

    def _spy(fixed, start, mixing):
        same.append(jax.tree.structure(fixed) == jax.tree.structure(start))
        return real_mix(fixed, start, mixing)

    monkeypatch.setattr(core, "_mix_envs", _spy)
    res = _run(-1.5, mixing=0.5, step=_relayout_step, start=_cold_start())
    assert res.converged
    assert same and all(same)
    for c in COORDS:
        for a, b in zip(
            jax.tree.leaves(res.envs[c]), jax.tree.leaves(X_STAR[c]), strict=True
        ):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-9)


@pytest.mark.parametrize("mixing", [0.0, 0.5])
def test_a_residual_across_a_layout_change_cannot_certify(mixing):
    """The element-wise residual compares raw buffers; across a layout change
    it is not a residual (a transposed C1 has the same shape).  With every
    tolerance met, the loop still needs one sweep in a single layout, and it
    returns the step's layout, never the cold initial env."""
    res = _run(
        0.5, mixing=mixing, conv_tol=1e3, step=_relayout_step, start=_cold_start()
    )
    assert res.converged and res.iterations == 2
    assert all(isinstance(res.envs[c], dict) for c in COORDS)


def test_step_multiplier_is_nan_when_a_residual_straddles_a_layout_change():
    """Two sweeps from a cold start: the first residual spans the layout
    change, so the multiplier is not measured.  One more sweep measures it."""
    two = _run(0.5, max_iter=2, conv_tol=0.0, step=_relayout_step, start=_cold_start())
    assert np.isnan(two.step_multiplier)
    three = _run(
        0.5, max_iter=3, conv_tol=0.0, step=_relayout_step, start=_cold_start()
    )
    assert three.step_multiplier == pytest.approx(0.5, rel=1e-9)


def _su_pair_d2():
    """A D=2 Heisenberg simple-update pair: its cold CTM certifies at chi=4 in
    10 sweeps (measured 2026-12-09)."""
    import warnings

    from tenax import CTMConfig, heisenberg_gate, ipeps, iPEPSConfig
    from tenax.algorithms.ipeps import _perturb_su_start

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(
            heisenberg_gate(),
            None,
            iPEPSConfig(
                max_bond_dim=2,
                num_imaginary_steps=50,
                dt=0.1,
                ctm=CTMConfig(chi=8),
            ),
            compute_energy=False,
        )
    # Off the near-symmetric SU state (#1314).
    A, B = _perturb_su_start((A, B))
    return {(0, 0): A * (1 / A.norm()), (1, 0): B * (1 / B.norm())}


def test_mixing_runs_a_real_cold_ctm_to_the_unmixed_fixed_point():
    """#1239: every cold CTM with ctm_mixing > 0 raised a pytree-metadata
    ValueError on its first sweep.  Mixing must not move the fixed point."""
    import warnings

    from tenax import compute_energy_ctm_tensor_2site, heisenberg_gate
    from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps_ad_policy import ctm_converge_kwargs
    from tenax.algorithms.ipeps_config import CTMConfig

    sites = _su_pair_d2()
    energies = {}
    for mixing in (0.0, 0.5):
        cfg = CTMConfig(chi=4, max_iter=200, ctm_mixing=mixing)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            envs, info = python_loop_ctm_converge(
                sites, CHECKERBOARD_NEIGHBORS, **ctm_converge_kwargs(cfg)
            )
        assert info.converged, mixing
        energies[mixing] = float(
            compute_energy_ctm_tensor_2site(
                sites[(0, 0)],
                sites[(1, 0)],
                envs[(0, 0)],
                envs[(1, 0)],
                heisenberg_gate(),
                d=2,
            )
        )
    assert energies[0.5] == pytest.approx(energies[0.0], abs=1e-8)


@pytest.mark.parametrize("unit_cell", ["1x1", "2site"])
def test_optimize_gs_ad_takes_a_step_with_mixing(unit_cell):
    """#1239's reproduction: the optimizer's first forward is a cold CTM, so
    ctm_mixing > 0 raised at step 1 on every unit cell."""
    import math
    import warnings

    from tenax import (
        CTMConfig,
        heisenberg_gate,
        iPEPSConfig,
        optimize_gs_ad,
        sublattice_rotate_gate,
    )

    gate = heisenberg_gate()
    if unit_cell == "1x1":
        gate = sublattice_rotate_gate(gate)
    cfg = iPEPSConfig(
        unit_cell=unit_cell,
        max_bond_dim=2,
        ctm=CTMConfig(chi=8, ctm_mixing=0.5),
        gs_num_steps=1,
        su_init=True,
        num_imaginary_steps=200,
        dt=0.05,
        gs_optimizer="lbfgs",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = optimize_gs_ad(gate, None, cfg)
    assert math.isfinite(float(out[2]))
