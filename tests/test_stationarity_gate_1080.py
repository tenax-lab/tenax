"""Opt-in gate on the #841 stationarity residual (#1080).

The CTM loop can report ``converged=True`` with a large stationarity
residual, and the implicit-AD gradient is then not valid.
``CTMConfig(stationarity_tol=t)`` makes such a forward count as unconverged,
so ``on_unconverged`` acts on it.
"""

from __future__ import annotations

import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms.ipeps_optimize as _opt
from tenax.algorithms._ctm_convergence_policy import (
    CTMNotConvergedError,
    CTMNotConvergedWarning,
    check_ctm_converged,
)
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig


def _diag(converged=True, residual=0.7, measured=True):
    d = {
        "forward_converged": converged,
        "forward_iterations": 40,
        "forward_sv_diff": 3e-11,
        "forward_best_iteration": 40,
        "forward_step_multiplier": 0.2,
    }
    if measured:
        d["forward_stationarity_residual"] = residual
        d["forward_stationarity_threshold"] = 1e-8
    return d


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [0, 0.0, -1e-3, float("nan"), float("inf"), True, "1e-3"]
)
def test_config_refuses_a_bad_tolerance(bad):
    with pytest.raises(ValueError, match="stationarity_tol"):
        CTMConfig(stationarity_tol=bad)


def test_config_default_is_off_and_accepts_a_positive_number():
    assert CTMConfig().stationarity_tol is None
    assert CTMConfig(stationarity_tol=1e-3).stationarity_tol == 1e-3
    assert CTMConfig(stationarity_tol=1).stationarity_tol == 1


# ---------------------------------------------------------------------------
# The gate on a forward verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("diag", "tol", "gated"),
    [
        (_diag(residual=0.7), 1e-3, True),  # converged, residual above: gated
        (_diag(residual=1e-9), 1e-3, False),  # residual below
        (_diag(residual=1e-3), 1e-3, False),  # equal passes (<=)
        (_diag(residual=float("nan")), 1e-3, True),  # NaN fails closed
        (_diag(residual=0.7), None, False),  # gate off
        (_diag(measured=False), 1e-3, False),  # not measured: not gated
    ],
)
def test_gate_on_a_converged_forward(diag, tol, gated):
    info = _opt._gradient_forward_info(diag, tol)
    assert info.converged is (not gated)
    assert info.stationarity_gated is gated


def test_gate_leaves_an_unconverged_forward_as_it_was():
    info = _opt._gradient_forward_info(_diag(converged=False), 1e-3)
    assert not info.converged and not info.stationarity_gated


def test_raise_names_the_residual_and_the_tolerance():
    info = _opt._gradient_forward_info(_diag(residual=0.7), 1e-3)
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(info, site="gradient", policy="raise", step=3)
    msg = str(ei.value)
    assert "stationarity gate" in msg
    assert "0.7" in msg and "stationarity_tol 0.001" in msg
    assert "reported converged after 40 sweeps" in msg


def test_warn_returns_false_and_warns():
    info = _opt._gradient_forward_info(_diag(residual=0.7), 1e-3)
    with pytest.warns(CTMNotConvergedWarning, match="stationarity gate"):
        assert check_ctm_converged(info, site="gradient", policy="warn") is False


# ---------------------------------------------------------------------------
# The three callers read the config's tolerance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_site1_check_applies_the_gate(policy):
    cfg = CTMConfig(chi=4, stationarity_tol=1e-3, on_unconverged=policy)
    history = ([], [], [], [])
    if policy == "raise":
        with pytest.raises(CTMNotConvergedError, match="stationarity gate"):
            _opt._site1_forward_info(1, cfg, history, diagnostics=_diag())
        return
    with pytest.warns(CTMNotConvergedWarning, match="stationarity gate"):
        ok = _opt._site1_forward_info(1, cfg, history, diagnostics=_diag())
    assert ok is False
    assert history[0] == [False] and history[3] == [0.7]


def test_site1_check_without_the_gate_passes():
    cfg = CTMConfig(chi=4, on_unconverged="raise")
    assert _opt._site1_forward_info(1, cfg, None, diagnostics=_diag()) is True


def test_dphi_probe_is_rejected_by_the_gate():
    cfg = CTMConfig(chi=4, stationarity_tol=1e-3)
    assert _opt._probe_forward_rejected(_diag(), cfg) is True
    assert _opt._probe_forward_rejected(_diag(), CTMConfig(chi=4)) is False


def test_pess_forward_check_applies_the_gate():
    from tenax.algorithms.pess_optimize import _check_forward

    _check_forward(_diag(), CTMConfig(chi=4), site="gradient")  # gate off: passes
    with pytest.raises(CTMNotConvergedError, match="stationarity gate"):
        _check_forward(
            _diag(), CTMConfig(chi=4, stationarity_tol=1e-3), site="gradient"
        )


# ---------------------------------------------------------------------------
# optimize_gs_ad end to end, on real measured residuals
# ---------------------------------------------------------------------------


def _heisenberg_gate():
    sx = 0.5 * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    sy = 0.5 * jnp.array([[0.0, -1j], [1j, 0.0]])
    sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    return (
        jnp.einsum("ij,kl->ikjl", sx, sx)
        + jnp.einsum("ij,kl->ikjl", sy, sy)
        + jnp.einsum("ij,kl->ikjl", sz, sz)
    ).real


def _rand(seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((2, 2, 2, 2, 2)) + 1j * rng.standard_normal((2, 2, 2, 2, 2))
    return jnp.asarray(a / np.linalg.norm(a))


def _run(unit_cell, policy, tol, steps=2):
    init = {"2site": (_rand(0), _rand(1)), "1x1": _rand(0), "multisite": None}[
        unit_cell
    ]
    if unit_cell == "multisite":
        from tenax.core.lattice import checkerboard

        unit_cell = checkerboard()
    cfg = iPEPSConfig(
        unit_cell=unit_cell,
        max_bond_dim=2,
        ctm=CTMConfig(
            chi=4,
            max_iter=200,
            conv_tol=1e-9,
            on_unconverged=policy,
            stationarity_tol=tol,
        ),
        gs_num_steps=steps,
        su_init=False,
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-12,
        return_history=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the #841 warning
        return _opt.optimize_gs_ad(_heisenberg_gate(), init, cfg)


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_a_tolerance_below_the_residual_raises(unit_cell):
    """Premise first: without the gate the forwards converge and carry a
    positive residual.  Then a tolerance below it raises at the gradient."""
    hist = _run(unit_cell, "raise", None)[-1]
    assert hist["ctm_converged"] and all(hist["ctm_converged"]), "regime drifted"
    residuals = hist["ctm_stationarity"]
    assert all(math.isfinite(r) and r > 0 for r in residuals), residuals

    tol = min(residuals) / 10
    with pytest.raises(CTMNotConvergedError, match="stationarity gate") as ei:
        _run(unit_cell, "raise", tol)
    assert ei.value.site == "gradient"


def test_a_tolerance_above_the_residual_changes_nothing():
    hist = _run("2site", "raise", None)[-1]
    gated = _run("2site", "raise", max(hist["ctm_stationarity"]) * 10)[-1]
    assert gated["energies"] == hist["energies"]
    assert all(gated["ctm_converged"])


def test_warn_records_the_gated_steps_as_unconverged():
    hist = _run("2site", "raise", None)[-1]
    tol = min(hist["ctm_stationarity"]) / 10
    with pytest.warns(CTMNotConvergedWarning, match="stationarity gate"):
        out = _run("2site", "warn", tol)
    gated = out[-1]
    assert gated["ctm_converged"] and not any(gated["ctm_converged"])


def _run_strict(monkeypatch, unit_cell, tol, residual=0.7):
    """``_run`` with RuntimeWarning as an error and an injected residual.

    The residual is above the #841 warning threshold
    ``max(100 * conv_tol, 1e-8)``.  Only the residual's measurement is
    patched; the CTM loop uses its own binding of the helper.
    """
    import tenax.algorithms._ctm_energy_ad as _cea

    monkeypatch.setattr(_cea, "_max_env_leaf_diff", lambda a, b: residual)
    init = {"2site": (_rand(0), _rand(1)), "1x1": _rand(0), "multisite": None}[
        unit_cell
    ]
    if unit_cell == "multisite":
        from tenax.core.lattice import checkerboard

        unit_cell = checkerboard()
    cfg = iPEPSConfig(
        unit_cell=unit_cell,
        max_bond_dim=2,
        ctm=CTMConfig(chi=4, max_iter=200, conv_tol=1e-9, stationarity_tol=tol),
        gs_num_steps=2,
        su_init=False,
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-12,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return _opt.optimize_gs_ad(_heisenberg_gate(), init, cfg)


def test_without_the_gate_the_841_warning_fires_first(monkeypatch):
    """Premise: the injected residual trips the legacy #841 warning."""
    with pytest.raises(RuntimeWarning, match="element-wise fixed point"):
        _run_strict(monkeypatch, "1x1", None)


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_the_gate_owns_the_verdict_under_warnings_as_errors(monkeypatch, unit_cell):
    """With the gate on, the policy reports the forward, not the warning.

    Before the fix the #841 RuntimeWarning, raised as an error, ended the
    run ahead of the policy: deferral looked at the loop's ``converged``
    flag only (Codex P2 on #1268).
    """
    with pytest.raises(CTMNotConvergedError, match="stationarity gate") as ei:
        _run_strict(monkeypatch, unit_cell, 1e-3)
    assert ei.value.site == "gradient"


@pytest.mark.parametrize(
    ("converged", "residual", "expected"),
    [
        (False, 0.0, True),  # unconverged: the policy owns it, as before
        (True, 0.7, True),  # above the gate
        (True, 1e-6, False),  # below the gate
        (True, float("nan"), True),  # fails closed
        (True, None, False),  # not measured: not gated
    ],
)
def test_policy_rejects_forward_inside_the_scope(converged, residual, expected):
    import tenax.algorithms._ctm_energy_ad as _cea

    with _cea.policy_owns_unconverged_forward(1e-3):
        assert _cea._policy_rejects_forward(converged, residual) is expected
    # Outside the scope no caller owns the verdict.
    assert _cea._policy_rejects_forward(converged, residual) is False


def test_the_scope_restores_the_outer_tolerance():
    import tenax.algorithms._ctm_energy_ad as _cea

    with _cea.policy_owns_unconverged_forward(1e-3):
        with _cea.policy_owns_unconverged_forward(None):
            assert not _cea._policy_rejects_forward(True, 0.7)
        assert _cea._policy_rejects_forward(True, 0.7)
    assert _cea._F3_POLICY_STATIONARITY_TOL is None


def test_backward_warnings_are_deferred_for_a_gated_forward(monkeypatch):
    import tenax.algorithms._ctm_energy_ad as _cea

    monkeypatch.setitem(_cea._F3_LAST_DIAGNOSTICS, "forward_converged", True)
    monkeypatch.setitem(_cea._F3_LAST_DIAGNOSTICS, "forward_stationarity_residual", 0.7)
    with _cea.policy_owns_unconverged_forward(None):
        assert not _cea._policy_defers_backward_warnings()
    with _cea.policy_owns_unconverged_forward(1e-3):
        assert _cea._policy_defers_backward_warnings()


def _spy_scope(monkeypatch, module):
    """Record (caller, enabled, stationarity_tol) for each policy scope."""
    import sys

    real = _opt._policy_scope
    calls = []

    def spy(enabled, stationarity_tol=None):
        calls.append((sys._getframe(1).f_code.co_name, enabled, stationarity_tol))
        return real(enabled, stationarity_tol)

    monkeypatch.setattr(module, "_policy_scope", spy)
    return calls


def test_optimizer_scopes_carry_the_tolerance(monkeypatch):
    """The site-1 gradient and the dphi probe pass ``stationarity_tol``.

    The probe is called directly: with phi-only bracketing (#504) a short
    run can accept every step without a dphi call.
    """
    calls = _spy_scope(monkeypatch, _opt)
    tol = 1e3  # above any residual: the run is not gated
    _run("2site", "raise", tol)
    ev = _opt._AcceptedProbeEval(True, check_policy=True)
    grads = ev.probe(
        lambda p: jnp.sum(p**2),
        0.1,
        jnp.ones(3),
        CTMConfig(chi=4, stationarity_tol=tol),
    )
    assert grads is not None
    callers = {c for c, enabled, _ in calls if enabled}
    assert {"_site1_value_and_grad", "probe"} <= callers, calls
    assert all(t == tol for _, enabled, t in calls if enabled), calls


def test_pess_forward_scope_carries_the_tolerance(monkeypatch):
    import tenax.algorithms.pess_optimize as _pess

    calls = _spy_scope(monkeypatch, _pess)
    out, _ = _pess._forward_checked(lambda: 1.0, stationarity_tol=1e-3)
    assert out == 1.0
    assert calls == [("_forward_checked", True, 1e-3)]
