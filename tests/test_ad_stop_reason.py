"""``history["stop_reason"]`` names the exit that ended the AD loop (#1220).

Before it, only the verbose log said why a run stopped: a run that spent a
recovery budget and a run that used all ``gs_num_steps`` both return
``converged=False`` and a flat energy.  Each test forces one exit with a
mocked signal (convergence test, failed or uphill line search, raised
``CTMRGGradientError``, chi pinned at ``chi_max``) and reads the reason.
They test the mechanism, not convergence: every run is a few D=2, chi=4
steps.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import pytest

import tenax.algorithms._line_search as _ls_mod
import tenax.algorithms.ipeps_optimize as _opt
from tenax.algorithms._ad_primitives import CTMRGGradientError
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

UNIT_CELLS = ["1x1", "2site", "multisite"]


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


def _config(unit_cell, **overrides):
    kw = dict(
        unit_cell=_unit_cell(unit_cell),
        max_bond_dim=2,
        ctm=CTMConfig(chi=4),
        su_init=False,
        gs_num_steps=8,
        gs_line_search_method="hager_zhang",
        gs_stall_recovery="reset",
        gs_stall_recovery_retries=0,
        # Never converge on |g|: each test picks its own exit.
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-30,
        return_history=True,
    )
    kw.update(overrides)
    return iPEPSConfig(**kw)


def _run(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), None, cfg)
    history = out[-1]
    assert isinstance(history, dict)
    return history


def _patch_failed_search(monkeypatch, calls):
    """Every line search fails: alpha=0, f(alpha)=phi0, a stall."""

    def _hz(_phi, _dphi, phi0, _slope, **_kwargs):
        calls["n"] += 1
        return 0.0, phi0, False

    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)


def _patch_uphill_accept(monkeypatch, calls):
    """Every line search 'accepts' an uphill step with a fake decrease."""

    def _hz(_phi, _dphi, phi0, _slope, **kwargs):
        calls["n"] += 1
        return -0.5 * kwargs["alpha_init"], phi0 - 1.0, True

    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_convergence_test(monkeypatch, unit_cell):
    monkeypatch.setattr(_opt, "_converged_outer", lambda _c, _dE, _g: True)
    history = _run(_config(unit_cell))
    assert history["stop_reason"] == "converged"
    assert history["converged"] is True
    assert len(history["energies"]) == 1


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_step_budget(monkeypatch, unit_cell):
    """Both steps stall and roll back, inside a budget of 5: no budget exit."""
    calls = {"n": 0}
    _patch_failed_search(monkeypatch, calls)
    history = _run(_config(unit_cell, gs_num_steps=2, gs_stall_recovery_retries=5))
    assert calls["n"] == 2, f"{unit_cell}: vacuous, {calls['n']} line searches"
    assert history["stop_reason"] == "max_steps"
    assert history["converged"] is False


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_stall_budget(monkeypatch, unit_cell):
    calls = {"n": 0}
    _patch_failed_search(monkeypatch, calls)
    history = _run(_config(unit_cell))
    assert calls["n"] == 1, f"{unit_cell}: {calls['n']} line searches, not 1"
    assert history["stop_reason"] == "stall_budget"


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_ctm_error_budget(monkeypatch, unit_cell):
    raised = {"n": 0}

    def _take(self, params, cfg):
        raised["n"] += 1
        raise CTMRGGradientError(spectral_radius=1.5)

    monkeypatch.setattr(_opt._AcceptedProbeEval, "take", _take)
    history = _run(_config(unit_cell))
    assert raised["n"] == 1, f"{unit_cell}: {raised['n']} CTM errors, not 1"
    assert history["stop_reason"] == "ctm_error_budget"


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_energy_rise_budget(monkeypatch, unit_cell):
    """With no retry, the first reject ends the run on the budget."""
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, calls)
    history = _run(_config(unit_cell))
    assert calls["n"] == 1, f"{unit_cell}: {calls['n']} line searches, not 1"
    assert history["stop_reason"] == "energy_rise_budget"


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_energy_rise_retries_run_to_the_budget(monkeypatch, unit_cell):
    """Each retry's accept rises too: the run retries, with a smaller cap
    each time, until a budget of 3 rejects is spent (#1223)."""
    calls = {"n": 0}
    seen = []

    def _hz(_phi, _dphi, phi0, _slope, **kwargs):
        calls["n"] += 1
        alpha = -0.5 * kwargs["alpha_init"]  # uphill: every accept rises
        seen.append((kwargs["max_step"], alpha))
        return alpha, phi0 - 1.0, True

    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    history = _run(_config(unit_cell, gs_stall_recovery_retries=3))
    assert calls["n"] == 4, f"{unit_cell}: {calls['n']} line searches, not 4"
    assert history["stop_reason"] == "energy_rise_budget"
    for (_, rejected), (max_step, _) in zip(seen, seen[1:]):
        assert max_step <= 0.5 * abs(rejected) * (1 + 1e-12), seen


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_capped_retry_that_holds_goes_on(monkeypatch, unit_cell):
    """The rejected α rises; the capped retry takes a smaller downhill α,
    which holds.  The run goes on, and the next search is uncapped (#1223).
    """
    seen, caps = [], []
    real_cap = _opt._capped_max_step

    def _spy_cap(alpha0, cap):
        caps.append(cap)
        return real_cap(alpha0, cap)

    def _hz(_phi, _dphi, phi0, _slope, **kwargs):
        n = len(seen)
        if n == 0:
            alpha = -0.5 * kwargs["alpha_init"]  # uphill: the next step rejects
        elif n == 1:
            alpha = 0.1 * kwargs["alpha_init"]  # a short downhill step: holds
        else:
            seen.append(0.0)
            return 0.0, phi0, False  # then stall out
        seen.append(alpha)
        return alpha, phi0 - 1.0, True

    monkeypatch.setattr(_opt, "_capped_max_step", _spy_cap)
    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    history = _run(_config(unit_cell, gs_stall_recovery_retries=3))
    assert len(seen) >= 3, seen
    assert history["stop_reason"] == "stall_budget", history["stop_reason"]
    # Two _capped_max_step calls per search (alpha_init and max_step).
    per_search = caps[::2]
    assert per_search[0] is None, caps  # the first search is uncapped
    assert per_search[1] == 0.5 * abs(seen[0]), caps  # the retry is capped
    assert all(c is None for c in per_search[2:]), caps  # the hold cleared it


@pytest.mark.core
def test_the_chi_ceiling_bailout():
    """chi is pinned at chi_max and every step's truncation error is above
    the threshold, so the first step bails out (2-site only)."""
    ctm = CTMConfig(chi=4, chi_max=4, chi_auto_bump_eps=1e-300)
    history = _run(
        _config("2site", ctm=ctm, gs_chi_ceiling_bailout=1, gs_stall_recovery_retries=5)
    )
    assert len(history["energies"]) == 1, "vacuous: the bail-out did not end step 1"
    assert history["stop_reason"] == "chi_ceiling_bailout"


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_stage_advance_is_not_an_exit(monkeypatch, unit_cell):
    """The first chi stage converges and the schedule moves on: the run then
    ends on its step budget, and the reason must not stay "converged"."""
    conv = {"on": True}
    bumps = []
    real_advance = _opt._advance_chi_stage_if_due

    def _spy_advance(*args, **kwargs):
        out = real_advance(*args, **kwargs)
        bumps.append(out[3])
        if out[3]:
            conv["on"] = False  # converge once, on the first stage only
        return out

    monkeypatch.setattr(_opt, "_converged_outer", lambda _c, _dE, _g: conv["on"])
    monkeypatch.setattr(_opt, "_advance_chi_stage_if_due", _spy_advance)
    _patch_failed_search(monkeypatch, {"n": 0})
    history = _run(
        _config(
            unit_cell,
            gs_num_steps=3,
            gs_chi_schedule_steps=[(4, 50), (6, 50)],
            gs_stall_recovery_retries=5,
        )
    )
    assert bumps.count(True) == 1, f"{unit_cell}: no stage advance ({bumps})"
    assert history["stop_reason"] == "max_steps"
