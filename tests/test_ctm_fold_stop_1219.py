"""A run parked at a CTM fold ends with ``stop_reason="ctm_fold"`` (#1219).

At D=3, chi=16 the C4v optimizer stalled for 20 steps: every Hager-Zhang line
search ended unconverged with probes whose CTM did not converge (the chi=16
fixed point ends a short way along the descent direction), accepted a tiny
step, and lowered the energy by about 1e-9.  The energy still fell, so stall
recovery never fired.  ``gs_fold_patience`` such line searches in a row now end
the run with a warning that names chi.

Mechanism tests: a scripted line search calls the loop's own phi or dphi while
a flag forces the CTM rejection, then accepts a small decrease.  Every run is a
few D=2, chi=4 steps.
"""

from __future__ import annotations

import math
import warnings

import jax.numpy as jnp
import pytest

import tenax.algorithms._line_search as _ls_mod
import tenax.algorithms.ipeps_optimize as _opt
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

UNIT_CELLS = ["1x1", "2site", "multisite"]
# The multisite phi probe never rejects an unconverged CTM (only 1x1 and
# 2-site call _site3_reject, #1228), so only its dphi rejection can be
# scripted.  On multisite that rejection comes from the adjoint ceiling.
PHI_UNIT_CELLS = ["1x1", "2site"]
_PATIENCE = 3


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
        gs_num_steps=6,
        gs_line_search_method="hager_zhang",
        gs_fold_patience=_PATIENCE,
        # Never converge on |g|: each test picks its own exit.
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-30,
        return_history=True,
    )
    kw.update(overrides)
    return iPEPSConfig(**kw)


def _run(cfg):
    """(history, fold warnings) of one run."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _opt.optimize_gs_ad(_heisenberg_gate(), None, cfg)
    history = out[-1]
    assert isinstance(history, dict)
    folds = [w for w in caught if "fold" in str(w.message)]
    return history, folds


def _script(monkeypatch, plan):
    """Script each line search from ``plan``: (probe to reject, converged).

    The probe is ``"phi"``, ``"dphi"`` or None (no probe is rejected).  The
    search then accepts a step with a real decrease, as at the #1219 fold.
    Returns the call counter.
    """
    reject = {"on": False}
    calls = {"n": 0}

    orig_site3 = _opt._site3_reject

    def _site3(info, ctm_cfg):
        return True if reject["on"] else orig_site3(info, ctm_cfg)

    orig_probe = _opt._AcceptedProbeEval.probe

    def _probe(self, *args, **kwargs):
        return None if reject["on"] else orig_probe(self, *args, **kwargs)

    def _hz(phi, dphi, phi0, _slope, **kwargs):
        kind, converged = plan[min(calls["n"], len(plan) - 1)]
        calls["n"] += 1
        alpha = 1e-3 * kwargs["alpha_init"]
        reject["on"] = kind is not None
        try:
            if kind == "phi":
                assert phi(alpha) == math.inf, "the forced rejection did not reach phi"
            elif kind == "dphi":
                with pytest.raises(_ls_mod.LineSearchAborted):
                    dphi(alpha)
        finally:
            reject["on"] = False
        return alpha, phi0 - 1e-6, converged

    monkeypatch.setattr(_opt, "_site3_reject", _site3)
    monkeypatch.setattr(_opt._AcceptedProbeEval, "probe", _probe)
    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    return calls


@pytest.mark.parametrize("unit_cell", PHI_UNIT_CELLS)
def test_rejected_phi_probes_end_the_run(monkeypatch, unit_cell):
    calls = _script(monkeypatch, [("phi", False)])
    history, folds = _run(_config(unit_cell))
    assert calls["n"] == _PATIENCE, f"{unit_cell}: {calls['n']} line searches"
    assert history["stop_reason"] == "ctm_fold"
    assert history["converged"] is False
    assert len(folds) == 1
    message = str(folds[0].message)
    assert "chi=4" in message
    assert "chi_max" in message and "ctmrg_heuristic_increase_chi" in message


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_rejected_dphi_probes_end_the_run(monkeypatch, unit_cell):
    calls = _script(monkeypatch, [("dphi", False)])
    history, folds = _run(_config(unit_cell))
    assert calls["n"] == _PATIENCE, f"{unit_cell}: {calls['n']} line searches"
    assert history["stop_reason"] == "ctm_fold"
    assert len(folds) == 1


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_converged_line_search_restarts_the_count(monkeypatch, unit_cell):
    # Two, then a converged one with a rejected probe, then two: never three
    # in a row.
    plan = [("dphi", False)] * 2 + [("dphi", True)] + [("dphi", False)] * 2
    calls = _script(monkeypatch, plan)
    history, folds = _run(_config(unit_cell, gs_num_steps=5))
    assert calls["n"] == 5, f"{unit_cell}: {calls['n']} line searches"
    assert history["stop_reason"] == "max_steps"
    assert folds == []


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_line_search_without_a_rejected_probe_restarts_the_count(
    monkeypatch, unit_cell
):
    # An unconverged search with no rejected probe is common (the max_step
    # cap): it is not a fold.
    plan = [("dphi", False)] * 2 + [(None, False)] + [("dphi", False)] * 2
    calls = _script(monkeypatch, plan)
    history, folds = _run(_config(unit_cell, gs_num_steps=5))
    assert calls["n"] == 5, f"{unit_cell}: {calls['n']} line searches"
    assert history["stop_reason"] == "max_steps"
    assert folds == []


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_patience_zero_turns_the_stop_off(monkeypatch, unit_cell):
    calls = _script(monkeypatch, [("dphi", False)])
    history, folds = _run(_config(unit_cell, gs_num_steps=4, gs_fold_patience=0))
    assert calls["n"] == 4, f"{unit_cell}: {calls['n']} line searches"
    assert history["stop_reason"] == "max_steps"
    assert folds == []


def test_the_default_patience_is_five():
    assert iPEPSConfig().gs_fold_patience == 5


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_a_patience_that_is_not_a_count_is_refused(bad):
    with pytest.raises(ValueError, match="gs_fold_patience"):
        iPEPSConfig(gs_fold_patience=bad)


@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_chi_change_restarts_the_count(monkeypatch, unit_cell):
    # A fold is a property of one chi's fixed point: two fold searches at
    # chi=4 and one at chi=6 are not three in a row (Codex P2 on #1229).
    calls = _script(monkeypatch, [("dphi", False)])
    cfg = _config(
        unit_cell,
        ctm=CTMConfig(chi=4, chi_max=6),
        gs_chi_schedule_steps=[(4, 2), (6, 10)],
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        history, folds = _run(cfg)
    assert calls["n"] == 2 + _PATIENCE, f"{unit_cell}: {calls['n']} line searches"
    assert history["stop_reason"] == "ctm_fold"
    assert len(folds) == 1
    assert "chi=6" in str(folds[0].message)
