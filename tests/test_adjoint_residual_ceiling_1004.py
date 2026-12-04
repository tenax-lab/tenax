"""A gradient whose adjoint solve failed is refused, not stepped on (#1004).

The implicit-AD backward solves (I - Jᵀ)λ = dE/denv and records the relative
residual of the λ it used as ``adjoint_residual`` in
``get_last_implicit_ad_diagnostics()``.  Before #1004 a failed solve only
warned and the optimizer stepped anyway; on an A100 the residuals reached
1e+44 (2026-09-16, older code).  Above ``CTMConfig.adjoint_residual_ceiling``:

* a step gradient raises ``AdjointResidualError``, a ``CTMRGGradientError``,
  so the loop's gradient-error recovery takes it: rollback to the best point
  (or a noise kick), and ``stop_reason="ctm_error_budget"`` once
  ``gs_stall_recovery_retries`` is spent;
* a Hager-Zhang dφ probe is rejected like an unconverged forward, so the line
  search stops with the best converged φ point.

The default, 1.0, refuses a NaN residual and a λ worse than λ = 0.  The solve
keeps the best of its iterates, with λ = 0 as the incumbent, so λ = 0 records
exactly 1.0: that gradient (the frozen-environment one) is still used.

Mechanism tests: the recorded residual is mocked on top of the real
diagnostics, and every run is one or two D=2, chi=4 steps.
"""

from __future__ import annotations

import logging
import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms._ad_primitives as _adp
import tenax.algorithms._ctm_energy_ad as _cea
import tenax.algorithms._line_search as _ls_mod
import tenax.algorithms.ipeps_optimize as _opt
from tenax.algorithms._ctm_convergence_policy import (
    CTMNotConvergedError,
    CTMNotConvergedWarning,
)
from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor
from tenax.algorithms._line_search import LineSearchAborted
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

UNIT_CELLS = ["1x1", "2site", "multisite"]

# A failed solve: the residual of the A100 run in this issue's title.
_BLOWN_UP = 1e44
# The smallest residual worse than λ = 0.
_JUST_ABOVE_ONE = math.nextafter(1.0, 2.0)


def _heisenberg_gate():
    Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    H = jnp.kron(Sz, Sz) + 0.5 * jnp.kron(Sp, Sm) + 0.5 * jnp.kron(Sm, Sp)
    return H.reshape(2, 2, 2, 2)


def _unit_cell(name):
    if name == "multisite":
        from tenax.core.lattice import checkerboard

        return checkerboard()
    return name


def _config(unit_cell, ctm=None, **overrides):
    kw = dict(
        unit_cell=_unit_cell(unit_cell),
        max_bond_dim=2,
        ctm=CTMConfig(chi=4) if ctm is None else ctm,
        su_init=False,
        gs_num_steps=2,
        gs_line_search_method="hager_zhang",
        gs_stall_recovery="reset",
        gs_stall_recovery_retries=0,
        # Never converge on |g|: the ceiling decides how each run ends.
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-30,
        return_history=True,
    )
    kw.update(overrides)
    return iPEPSConfig(**kw)


def _run(cfg, A_init=None):
    """``(history, recorded warnings)``: every warning is recorded, none raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _opt.optimize_gs_ad(_heisenberg_gate(), A_init, cfg)
    history = out[-1]
    assert isinstance(history, dict)
    return history, caught


def _real_site(seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((2, 2, 2, 2, 2))
    return jnp.asarray(a / np.linalg.norm(a))


def _report_residual(monkeypatch, residual, *, when=None, **extra):
    """Each read of the implicit-AD diagnostics reports ``residual`` (and the
    ``extra`` keys) on top of the real ones; with ``when``, only while
    ``when["on"]`` is true."""
    real = _cea.get_last_implicit_ad_diagnostics

    def fake():
        d = real()
        if when is None or when["on"]:
            d.update(adjoint_residual=residual, **extra)
        return d

    monkeypatch.setattr(_cea, "get_last_implicit_ad_diagnostics", fake)


def _dphi_outcomes(monkeypatch, in_search=None, *, probe=True):
    """Replace the Hager-Zhang search by one dφ probe at ``alpha_init``.

    Returns one outcome per line search: the probe's value, or ``"aborted"``
    when the probe stopped the search; empty when no line search ran.  The
    search then fails at alpha 0.  ``in_search["on"]`` is true while the
    probe runs.  With ``probe=False`` the outcome is ``"searched"`` and no
    probe runs.  The real search may make no dφ probe at all
    (``bracket_only_phi``), so it cannot show that a probe was kept.
    """
    outcomes = []

    def _hz(_phi, dphi, phi0, _slope, **kwargs):
        if not probe:
            outcomes.append("searched")
            return 0.0, phi0, False
        if in_search is not None:
            in_search["on"] = True
        try:
            outcomes.append(dphi(kwargs["alpha_init"]))
        except LineSearchAborted:
            outcomes.append("aborted")
        finally:
            if in_search is not None:
                in_search["on"] = False
        return 0.0, phi0, False

    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    return outcomes


def _one_kept_probe(outcomes):
    """The step gradient was used (a line search ran) and so was its probe."""
    return len(outcomes) == 1 and outcomes[0] != "aborted"


# --- the setting ---------------------------------------------------------


@pytest.mark.parametrize("ceiling", [0.0, -1.0, float("nan"), 1e-7])
def test_a_ceiling_below_gmres_tol_is_refused(ceiling):
    """Below the solver's own tolerance the ceiling would refuse solves that
    did all they were asked to do."""
    with pytest.raises(ValueError, match="adjoint_residual_ceiling"):
        CTMConfig(gmres_tol=1e-6, adjoint_residual_ceiling=ceiling)


def test_a_ceiling_at_gmres_tol_is_accepted():
    CTMConfig(gmres_tol=1e-6, adjoint_residual_ceiling=1e-6)


@pytest.mark.parametrize(
    "diag, expected",
    [
        ({"adjoint_residual": _BLOWN_UP}, _BLOWN_UP),
        ({"adjoint_residual": _JUST_ABOVE_ONE}, _JUST_ABOVE_ONE),
        ({"adjoint_residual": 1.0}, None),  # λ = 0, at the ceiling: kept
        ({"adjoint_residual": 0.29}, None),
        ({}, None),  # empty diagnostics
        ({"forward_converged": True}, None),  # a forward ran, no adjoint solve
        (None, None),  # no diagnostics at all
    ],
)
def test_the_residual_against_the_default_ceiling(diag, expected):
    assert _opt._adjoint_over_ceiling(diag, CTMConfig()) == expected


@pytest.mark.parametrize(
    "diag, expected",
    [
        ({"adjoint_residual": 0.0101}, 0.0101),
        ({"adjoint_residual": 0.01}, None),  # at the ceiling: kept
        ({"adjoint_residual": 1e-9}, None),
        ({"forward_converged": True}, None),  # no adjoint solve recorded
    ],
)
def test_an_opt_in_ceiling_refuses_above_it(diag, expected):
    cfg = CTMConfig(adjoint_residual_ceiling=1e-2)
    assert _opt._adjoint_over_ceiling(diag, cfg) == expected


def test_a_nan_residual_is_over_the_ceiling():
    """A blown-up solve fails closed, like ``_adjoint_converged``."""
    r = _opt._adjoint_over_ceiling({"adjoint_residual": float("nan")}, CTMConfig())
    assert r is not None and math.isnan(r)


def test_no_ceiling_refuses_nothing():
    off = CTMConfig(adjoint_residual_ceiling=None)
    assert _opt._adjoint_over_ceiling({"adjoint_residual": 1e44}, off) is None


def test_the_refusal_is_a_gradient_error_that_names_its_residual():
    exc = _adp.AdjointResidualError(_BLOWN_UP, 1.0)
    assert isinstance(exc, _adp.CTMRGGradientError)
    assert (exc.residual, exc.ceiling) == (_BLOWN_UP, 1.0)
    assert "1.000e+44" in str(exc)


# --- site 1: the step gradient -------------------------------------------


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_step_gradient_above_the_ceiling_ends_on_the_budget(
    monkeypatch, caplog, unit_cell
):
    """Every gradient reports residual 1e+44: the first step gradient is
    refused before any line search, and with no retry left the run ends."""
    _report_residual(monkeypatch, _BLOWN_UP)
    outcomes = _dphi_outcomes(monkeypatch)
    with caplog.at_level(logging.WARNING):
        history, _ = _run(_config(unit_cell))
    assert outcomes == [], f"{unit_cell}: the refused gradient was stepped on"
    assert history["stop_reason"] == "ctm_error_budget"
    assert history["energies"] == []
    assert "1.000e+44" in caplog.text, "the log does not name the residual"


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
@pytest.mark.parametrize(
    "residual, ceiling",
    [(1.0, "default"), (_BLOWN_UP, None)],
    ids=["lambda0", "off"],
)
def test_a_gradient_within_the_ceiling_is_stepped_on(
    monkeypatch, unit_cell, residual, ceiling
):
    """``lambda0``: the default keeps the gradient of a solve that did no
    better than λ = 0."""
    if ceiling == "default":
        ctm = CTMConfig(chi=4)
    else:
        ctm = CTMConfig(chi=4, adjoint_residual_ceiling=ceiling)
    _report_residual(monkeypatch, residual)
    outcomes = _dphi_outcomes(monkeypatch)
    history, _ = _run(_config(unit_cell, ctm=ctm, gs_num_steps=1))
    assert _one_kept_probe(outcomes), f"{unit_cell}: {outcomes}"
    assert history["stop_reason"] != "ctm_error_budget"


@pytest.mark.parametrize("unit_cell", ["1x1", "2site"])
def test_an_unconverged_forward_is_the_policys_first(monkeypatch, unit_cell):
    """Under on_unconverged="raise" the forward verdict comes first, as for the
    spectral precheck (``_site1_value_and_grad``): the policy's
    CTMNotConvergedError, not a gradient-error recovery.  Passes before #1004
    too; it pins the order of the two checks."""
    _report_residual(monkeypatch, _BLOWN_UP, forward_converged=False)
    with pytest.raises(CTMNotConvergedError) as ei:
        _run(_config(unit_cell))
    assert ei.value.site == "gradient"


@pytest.mark.parametrize("unit_cell", ["1x1", "2site"])
def test_under_warn_the_policy_warns_and_the_gradient_is_refused(
    monkeypatch, unit_cell
):
    _report_residual(monkeypatch, _BLOWN_UP, forward_converged=False)
    ctm = CTMConfig(chi=4, on_unconverged="warn")
    history, caught = _run(_config(unit_cell, ctm=ctm))
    assert any(issubclass(w.category, CTMNotConvergedWarning) for w in caught)
    assert history["stop_reason"] == "ctm_error_budget"
    # The refused step is not recorded: no CTM entry without its energy (#1082).
    assert history["ctm_converged"] == [] and history["energies"] == []


# --- site 3: the Hager-Zhang dφ probe ------------------------------------


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_dphi_probe_above_the_ceiling_aborts_the_line_search(monkeypatch, unit_cell):
    """The step gradient is clean; the dφ probe's solve reports 1e+44."""
    in_search = {"on": False}
    _report_residual(monkeypatch, _BLOWN_UP, when=in_search)
    outcomes = _dphi_outcomes(monkeypatch, in_search)
    _run(_config(unit_cell, gs_num_steps=1))
    assert outcomes == ["aborted"], f"{unit_cell}: {outcomes}"


def test_a_rejected_probe_is_not_carried_to_the_next_step(monkeypatch):
    monkeypatch.setattr(
        _cea,
        "get_last_implicit_ad_diagnostics",
        lambda: {"adjoint_residual": _BLOWN_UP},
    )
    ev = _opt._AcceptedProbeEval(enabled=True, check_adjoint=True)
    cfg = CTMConfig(chi=4)
    params, direction = jnp.ones(2), jnp.ones(2)
    assert ev.probe(lambda x: jnp.sum(x**2), 0.5, params + 0.5, cfg) is None
    new_params = ev.accept(0.5, params, direction)
    assert ev.take(new_params, cfg) is None


# --- engines that record no residual -------------------------------------
#
# A residual that a fused backward left in the diagnostics stays there: these
# engines neither write nor pop it.  Neither the step gradient nor the dφ
# probe of their runs may be refused on it.


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_an_explicit_ad_run_ignores_a_stale_residual(monkeypatch, unit_cell):
    _report_residual(monkeypatch, _BLOWN_UP)
    outcomes = _dphi_outcomes(monkeypatch)
    _run(_config(unit_cell, gs_implicit_ad=False, gs_num_steps=1))
    assert _one_kept_probe(outcomes), f"{unit_cell}: {outcomes}"


def _real_start(unit_cell):
    """A real start: the split backward cannot take a complex one (its lambda
    norm calls ``float`` on a complex sum)."""
    if unit_cell == "1x1":
        return _real_site(0)
    if unit_cell == "2site":
        return (_real_site(0), _real_site(1))
    return {
        "a": _wrap_as_dense_tensor(_real_site(0)),
        "b": _wrap_as_dense_tensor(_real_site(1)),
    }


# ``slow``: the split CTM compiles its own forward and backward, 17-72 s per
# case on 12 CPU cores (2026-12-04), and it guards an experimental path.
@pytest.mark.slow
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_split_ctm_run_ignores_a_stale_residual(monkeypatch, unit_cell):
    """On the multisite cell only the step gradient is checked.  A split
    multisite dφ probe fails before any residual check: the fused env that
    seeds it reaches the split sweep (``AttributeError: 'CTMTensorEnv' object
    has no attribute 'T1_ket'``, 2026-12-04).  The split CTM is frozen."""
    _report_residual(monkeypatch, _BLOWN_UP)
    multisite = unit_cell == "multisite"
    outcomes = _dphi_outcomes(monkeypatch, probe=not multisite)
    ctm = CTMConfig(chi=4, fuse_virtual_legs=False)
    _run(_config(unit_cell, ctm=ctm, gs_num_steps=1), _real_start(unit_cell))
    if multisite:
        assert outcomes == ["searched"], outcomes
    else:
        assert _one_kept_probe(outcomes), f"{unit_cell}: {outcomes}"
