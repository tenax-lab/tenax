"""CTM unconverged-forward policy (#1059 hotspot 8, #1060).

Spec: docs/superpowers/specs/2026-10-01-ctm-unconverged-policy-design.md
"""

from __future__ import annotations

import dataclasses
import math
import re
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms._ctm_energy_ad as _cea
import tenax.algorithms._line_search as _ls
import tenax.algorithms.ipeps_optimize as _opt
from tenax.algorithms._ctm_convergence_policy import (
    CTMNotConvergedError,
    CTMNotConvergedWarning,
    check_ctm_converged,
    format_step_multiplier,
)
from tenax.algorithms._ctm_python_loop import CTMConvergeInfo
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig


def _info(converged, iterations=500, sv_diff=3.9e-7, **extra):
    info = CTMConvergeInfo(converged=converged, iterations=iterations, sv_diff=sv_diff)
    if not extra:
        return info

    class _WithExtra:
        pass

    obj = _WithExtra()
    for f in info._fields:
        setattr(obj, f, getattr(info, f))
    for k, v in extra.items():
        setattr(obj, k, v)
    return obj


def test_check_passes_when_converged():
    assert check_ctm_converged(_info(True), site="gradient", policy="raise") is True


def test_check_raises_with_diagnostics():
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(
            _info(False),
            site="gradient",
            policy="raise",
            step=7,
            conv_tol=1e-10,
            chi=12,
        )
    msg = str(ei.value)
    for needle in ("gradient", "step 7", "500", "3.9e-07", "1e-10", "chi=12"):
        assert needle in msg, (needle, msg)
    assert ei.value.site == "gradient" and ei.value.step == 7


def test_check_warns_under_warn():
    with pytest.warns(CTMNotConvergedWarning, match="gradient"):
        out = check_ctm_converged(_info(False), site="gradient", policy="warn", step=3)
    assert out is False


def test_message_shows_numeric_step_multiplier():
    with pytest.raises(CTMNotConvergedError, match=r"step multiplier -0\.99"):
        check_ctm_converged(
            _info(False, step_multiplier=-0.99), site="g", policy="raise"
        )


@pytest.mark.parametrize("value", [None, float("nan")])
def test_message_shows_na_when_multiplier_missing_or_nan(value):
    info = _info(False) if value is None else _info(False, step_multiplier=value)
    assert format_step_multiplier(info) == "n/a"
    with pytest.raises(CTMNotConvergedError, match=r"step multiplier n/a"):
        check_ctm_converged(info, site="g", policy="raise")


@pytest.mark.parametrize("mult", [-0.9, -1.0, -1.857])
def test_message_suggests_mixing_for_a_two_state_cycle(mult):
    """A step multiplier near or below -1 is a two-state cycle, which
    ``ctm_mixing`` (#1060) can damp.  The message says so, under both
    policies."""
    info = _info(False, step_multiplier=mult)
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(info, site="gradient", policy="raise")
    msg = str(ei.value)
    assert "two-state cycle" in msg and "CTMConfig(ctm_mixing=beta)" in msg, msg
    with pytest.warns(CTMNotConvergedWarning, match=r"CTMConfig\(ctm_mixing=beta\)"):
        check_ctm_converged(info, site="gradient", policy="warn")


@pytest.mark.parametrize("mult", [None, float("nan"), -0.89, 0.0, 0.95])
def test_message_does_not_suggest_mixing_otherwise(mult):
    """A slow contraction (+), a damped oscillation (> -0.9) or no measurement
    gets no mixing hint."""
    info = _info(False) if mult is None else _info(False, step_multiplier=mult)
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(info, site="gradient", policy="raise")
    assert "ctm_mixing" not in str(ei.value)


def test_message_reports_stationarity_separately():
    """Final-review I3: the #841 stationarity residual is printed under its own
    label and its own threshold, never as the loop's sv_diff."""
    info = _info(False, stationarity_residual=7e-8, stationarity_threshold=1e-7)
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(info, site="gradient", policy="raise", conv_tol=1e-9)
    msg = str(ei.value)
    assert "sweeps 500, sv_diff 3.9e-07 vs conv_tol 1e-09" in msg, msg
    assert "stationarity residual 7e-08 (#841 threshold 1e-07)" in msg, msg
    # absent -> not printed at all
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(_info(False), site="gradient", policy="raise")
    assert "stationarity" not in str(ei.value)


def test_message_names_the_plateau_bail():
    """Final-review I3: a plateau bail (the returned env trails the last sweep)
    says so, and that raising max_iter alone will not help."""
    bailed = _info(False, iterations=45, best_iteration=25)
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(bailed, site="gradient", policy="raise")
    msg = str(ei.value)
    assert "plateau" in msg and "max_iter alone will not help" in msg, msg
    for hint in ("plateau_patience", "on_unconverged='warn'", "chi"):
        assert hint in msg, (hint, msg)
    # budget exhausted (best_iteration == iterations) -> no plateau claim
    spent = _info(False, iterations=500, best_iteration=500)
    with pytest.raises(CTMNotConvergedError) as ei:
        check_ctm_converged(spent, site="gradient", policy="raise")
    assert "plateau" not in str(ei.value)


def test_ctmconfig_default_and_validation():
    assert CTMConfig().on_unconverged == "raise"
    assert CTMConfig(on_unconverged="warn").on_unconverged == "warn"
    with pytest.raises(ValueError, match="on_unconverged"):
        CTMConfig(on_unconverged="bogus")


def test_public_exports():
    import tenax

    assert tenax.CTMNotConvergedError is CTMNotConvergedError
    assert tenax.CTMNotConvergedWarning is CTMNotConvergedWarning
    assert "CTMNotConvergedError" in tenax.__all__
    assert "CTMNotConvergedWarning" in tenax.__all__


# ---------------------------------------------------------------------------
# Task 2: site 1 (gradient forward) and optimizer recovery, 2-site and 1-site.
# unit_cell="1x1" routes optimize_gs_ad to _optimize_gs_ad_tensor (1-site).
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


def _rand(D, d, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((D, D, D, D, d)) + 1j * rng.standard_normal((D, D, D, D, d))
    return jnp.asarray(a / np.linalg.norm(a))


def _cfg(
    unit_cell, policy, *, max_iter=3, steps=3, ckpt=None, retries=2, conv_tol=1e-14
):
    if unit_cell == "multisite":
        from tenax.core.lattice import checkerboard

        unit_cell = checkerboard()
    return iPEPSConfig(
        unit_cell=unit_cell,
        max_bond_dim=2,
        ctm=CTMConfig(
            chi=4,
            max_iter=max_iter,
            min_iter=1,
            conv_tol=conv_tol,
            on_unconverged=policy,
        ),
        gs_num_steps=steps,
        gs_stall_recovery="reset",
        gs_stall_recovery_retries=retries,
        su_init=False,
        gs_conv_criterion="grad_norm",
        return_history=True,
        gs_checkpoint_path=ckpt,
    )


def _init(unit_cell):
    if unit_cell == "multisite":
        return None  # random sites from the config seed
    return (_rand(2, 2, 0), _rand(2, 2, 1)) if unit_cell == "2site" else _rand(2, 2, 0)


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_site1_raises_and_checkpoints(unit_cell, tmp_path):
    # Multisite refuses gs_checkpoint_path (NotImplementedError); the raise
    # is what #1228 adds there.
    ckpt = None if unit_cell == "multisite" else str(tmp_path / "ck")
    cfg = _cfg(unit_cell, "raise", ckpt=ckpt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(CTMNotConvergedError) as ei:
            _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert ei.value.site == "gradient"
    if ckpt is not None:
        assert (tmp_path / "ck" / "ckpt.last.pkl").exists()
    # Final-review I3: the loop's own sweep count and sv_diff, not "n/a" and
    # not the #841 residual; the residual comes separately with its threshold.
    msg = str(ei.value)
    assert "sweeps n/a" not in msg and "sweeps 3," in msg, msg
    assert ei.value.info.iterations == 3
    assert "stationarity residual" in msg and "#841 threshold 1e-08" in msg, msg


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_site1_warn_completes_and_records(unit_cell):
    cfg = _cfg(unit_cell, "warn")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    history = out[-1]
    assert history["ctm_converged"], "no per-step convergence recorded"
    assert all(c is False for c in history["ctm_converged"])
    assert len(history["ctm_sv_diff"]) == len(history["ctm_converged"])
    assert len(history["ctm_step_multiplier"]) == len(history["ctm_converged"])
    assert len(history["ctm_stationarity"]) == len(history["ctm_converged"])


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_site1_history_sv_diff_is_the_loops(unit_cell, monkeypatch):
    """Final-review I3: history ctm_sv_diff holds the CTM loop's own metric
    (what the loop compared with conv_tol), and ctm_stationarity the #841
    residual, not the other way round."""
    real = _cea._run_ctm_loop_with_bump
    loop_sv = []

    def spy(*a, **k):
        res = real(*a, **k)
        loop_sv.append(float(res.sv_diff))
        return res

    monkeypatch.setattr(_cea, "_run_ctm_loop_with_bump", spy)
    residuals = []
    real_s1 = _opt._site1_forward_info

    # Spy on what the site-1 check itself sees (the module read, or the
    # accepted probe's snapshot when the step reuses it, #1062).
    def s1_spy(step_index, ctm_cfg, history, *, diagnostics=None):
        d = (
            diagnostics
            if diagnostics is not None
            else _cea.get_last_implicit_ad_diagnostics()
        )
        if "forward_converged" in d:
            residuals.append(d["forward_stationarity_residual"])
        return real_s1(step_index, ctm_cfg, history, diagnostics=diagnostics)

    monkeypatch.setattr(_opt, "_site1_forward_info", s1_spy)
    cfg = _cfg(unit_cell, "warn")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    history = out[-1]
    assert history["ctm_sv_diff"] and loop_sv
    for v in history["ctm_sv_diff"]:
        assert v in loop_sv, (v, loop_sv)
    assert history["ctm_stationarity"] == residuals


def test_site1_missing_diagnostic_skips_check(monkeypatch):
    """Review Focus 2: no forward_converged key -> no check, no stale reuse."""
    monkeypatch.setattr(_cea, "get_last_implicit_ad_diagnostics", lambda: {})
    # conv_tol=1e-10, not the helper's 1e-14: this test is about site 1, and at
    # 1e-14 the site-4 final-energy forward sat on the tolerance (sv_diff
    # 1.27e-14 on macOS CI) and raised there instead.
    cfg = _cfg("2site", "raise", max_iter=200, steps=2, conv_tol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
    assert out[-1]["ctm_converged"] == []


def test_reset_forward_diagnostics_pops_keys():
    _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = False
    _cea._F3_LAST_DIAGNOSTICS["forward_stationarity_residual"] = 1.0
    _cea.reset_forward_diagnostics()
    d = _cea.get_last_implicit_ad_diagnostics()
    assert "forward_converged" not in d and "forward_stationarity_residual" not in d


def test_unconverged_at_best_raises_immediately(monkeypatch, tmp_path):
    """Review Focus 3: failure at best_params must not burn the stall budget."""
    calls = {"n": 0}
    real_s1 = _opt._site1_forward_info

    def fake(step_index, ctm_cfg, history, *, diagnostics=None):
        d = dict(
            diagnostics
            if diagnostics is not None
            else _cea.get_last_implicit_ad_diagnostics()
        )
        if "forward_converged" in d:
            calls["n"] += 1
            d["forward_converged"] = False  # every gradient forward "fails"
        return real_s1(step_index, ctm_cfg, history, diagnostics=d)

    monkeypatch.setattr(_opt, "_site1_forward_info", fake)
    cfg = _cfg(
        "2site", "raise", max_iter=200, steps=10, retries=5, ckpt=str(tmp_path / "ck")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(CTMNotConvergedError):
            _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
    # step 1 fails at the initial params, which are best_params -> raise at once
    assert calls["n"] == 1


def test_should_restore_best_env():
    """Review Focus 4: a best env at a stale chi must not be restored."""
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor
    from tenax.algorithms.ipeps_optimize import _should_restore_best_env

    # ctm_tensor_2site rejects a bare jax.Array; wrap it as a DenseTensor.
    A = _wrap_as_dense_tensor(_rand(2, 2, 0))
    B = _wrap_as_dense_tensor(_rand(2, 2, 1))
    eA, eB = ctm_tensor_2site(A, B, chi=4, max_iter=5)
    envs = {(0, 0): eA, (1, 0): eB}
    assert _should_restore_best_env(envs, 4) is True
    assert _should_restore_best_env(envs, 6) is False
    assert _should_restore_best_env(None, 4) is False
    # Final-review I4: with in-CTM chi growth the env may carry any chi the
    # forward accepts as a seed, ctm_cfg.chi <= chi(env) <= chi_max, while
    # ctm_cfg.chi itself is never synced.
    grow = {"chi_max": 8, "in_ctm_growth": True}
    assert _should_restore_best_env(envs, 2, **grow) is True  # grew 2 -> 4
    assert _should_restore_best_env(envs, 4, **grow) is True
    assert _should_restore_best_env(envs, 6, **grow) is False  # stale (#518)
    assert _should_restore_best_env(envs, 2, chi_max=3, in_ctm_growth=True) is False
    assert _should_restore_best_env(envs, 2, chi_max=8) is False  # growth off


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_unconverged_after_best_resets_and_recovers(unit_cell, monkeypatch, caplog):
    """Section 3: a failure away from best_params resets to best (logged with
    the spec's line) and the run continues instead of raising."""
    import logging

    calls = {"n": 0}
    real_s1 = _opt._site1_forward_info

    # Intercept at the site-1 check (not the module read, which the #1062
    # probe snapshot also performs) so "call 2" is the step-2 gradient check.
    def fake(step_index, ctm_cfg, history, *, diagnostics=None):
        d = dict(
            diagnostics
            if diagnostics is not None
            else _cea.get_last_implicit_ad_diagnostics()
        )
        if "forward_converged" in d:
            calls["n"] += 1
            if calls["n"] == 2:  # only the step-2 gradient forward "fails"
                d["forward_converged"] = False
        return real_s1(step_index, ctm_cfg, history, diagnostics=d)

    monkeypatch.setattr(_opt, "_site1_forward_info", fake)
    cfg = _cfg(unit_cell, "raise", max_iter=200, steps=3, retries=2)
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert calls["n"] == 3
    assert any(
        re.search(r"CTM forward not converged at step 2 \(sweeps \d+,", r.getMessage())
        and "reset to best (#1/2)" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]
    # the failing step is not recorded; the two good steps are
    assert out[-1]["ctm_converged"] == [True, True]


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_reset_does_not_false_converge_under_de(unit_cell, monkeypatch):
    """Final-review I1: a reset puts params back on best_params, which the
    step before evaluated from a converged env.  The re-evaluation therefore
    reproduces the previous energy to ~1e-16, and with the default "dE"
    criterion the run used to stop right there reporting converged=True.
    The reset must flag the rollback (#1073) so the run carries on."""
    import dataclasses

    calls = _fail_forwards(monkeypatch, {2})
    # Three steps: forward 1 = step 1, forward 2 = the failing step, forward 3
    # = the re-evaluation of best_params straight after the reset, which is
    # where the false convergence used to stop the run.  No longer: past step
    # 3 the 1x1 run now descends (#1073 keeps dE finite for the metric
    # preconditioner) into params whose CTM forward oscillates, and raises.
    cfg = dataclasses.replace(
        _cfg(unit_cell, "raise", max_iter=200, steps=3, retries=2),
        gs_conv_criterion="dE",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    history = out[-1]
    assert calls["n"] == 3, calls["n"]
    assert history["converged"] is False, history["energies"]


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_reset_keeps_metric_delta_finite(unit_cell, monkeypatch):
    """The I1 fix used to set prev_energy = inf at the reset, so the next
    step's dE -- the metric preconditioner's delta -- was inf.  Solving
    (N + inf*I) g' = g returns g' = 0, the line search failed at alpha = 0,
    and the reset cost a second stall retry.  The #1073 flag keeps dE as
    measured, so every delta the preconditioner sees is finite."""
    import tenax.algorithms._metric_precond as _mp

    deltas = []
    for name in ("precondition_gradient", "precondition_gradient_multisite"):
        real = getattr(_mp, name)

        def spy(*a, _real=real, **kw):
            deltas.append(float(a[3]))
            return _real(*a, **kw)

        monkeypatch.setattr(_mp, name, spy)
    calls = _fail_forwards(monkeypatch, {2})
    cfg = _cfg(unit_cell, "raise", max_iter=200, steps=3, retries=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert calls["n"] == 3, calls["n"]
    assert deltas, f"{unit_cell}: metric preconditioner never ran"
    assert all(math.isfinite(d) for d in deltas), deltas


def test_1site_reset_reinits_optax_lbfgs_state(monkeypatch):
    """Final-review I2: the 1-site CTMNotConvergedError reset re-initialises
    the optax L-BFGS state, as the 2-site reset does."""
    import dataclasses

    import optax

    init_calls = {"n": 0}
    real_build = _opt._build_optimizer

    def counting_build(cfg):
        optimizer = real_build(cfg)
        if optimizer is None:
            return None
        real_init = optimizer.init

        def counting_init(params):
            init_calls["n"] += 1
            return real_init(params)

        return optax.GradientTransformation(init=counting_init, update=optimizer.update)

    monkeypatch.setattr(_opt, "_build_optimizer", counting_build)
    calls = _fail_forwards(monkeypatch, {2})
    cfg = dataclasses.replace(
        _cfg("1x1", "raise", max_iter=200, steps=3, retries=2),
        gs_optimizer="lbfgs",
        gs_metric_precond=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _opt.optimize_gs_ad(_heisenberg_gate(), _init("1x1"), cfg)
    assert calls["n"] >= 2, "the failing forward never ran"
    # once at set-up, once from the reset
    assert init_calls["n"] >= 2, init_calls


# ---------------------------------------------------------------------------
# Task 2 fix round 1: the raise-and-checkpoint branches and the restore
# closure's chi-mismatch fallback, pinned on the 2-site loop.
# ---------------------------------------------------------------------------


def _fail_forwards(monkeypatch, failing):
    """Make the gradient forwards whose 1-based call index is in ``failing``
    report forward_converged=False.  Intercepts the site-1 check itself, not
    the module read (the #1062 probe snapshot also reads it)."""
    calls = {"n": 0}
    real_s1 = _opt._site1_forward_info

    def fake(step_index, ctm_cfg, history, *, diagnostics=None):
        d = dict(
            diagnostics
            if diagnostics is not None
            else _cea.get_last_implicit_ad_diagnostics()
        )
        if "forward_converged" in d:
            calls["n"] += 1
            if calls["n"] in failing:
                d["forward_converged"] = False
        return real_s1(step_index, ctm_cfg, history, diagnostics=d)

    monkeypatch.setattr(_opt, "_site1_forward_info", fake)
    return calls


def test_reset_restores_best_env_after_in_ctm_chi_growth(monkeypatch):
    """Final-review I4: after the in-CTM heuristic grew the env above
    ctm_cfg.chi, a CTMNotConvergedError reset (and the site-4 warm check)
    still accepts the converged best env instead of cold-starting."""
    import dataclasses

    from tenax.algorithms.ad_utils import _env_chi

    real = _opt._should_restore_best_env
    decisions = []

    def spy(envs, chi, **kw):
        out = real(envs, chi, **kw)
        decisions.append((_env_chi(envs) if envs else None, chi, out))
        return out

    monkeypatch.setattr(_opt, "_should_restore_best_env", spy)
    _fail_forwards(monkeypatch, {2})
    base = _cfg("2site", "raise", max_iter=200, steps=3, retries=2)
    cfg = dataclasses.replace(
        base,
        ctm=dataclasses.replace(
            base.ctm,
            conv_tol=1e-10,
            ctmrg_heuristic_increase_chi=True,
            ctmrg_heuristic_increase_chi_threshold=1e-12,  # bump every sweep
            ctmrg_heuristic_increase_chi_step_size=2,
            chi_max=8,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
    assert decisions, "no reset consulted the restore check"
    env_chi, cfg_chi, restored = decisions[0]
    assert env_chi > cfg_chi == 4, decisions  # the env really grew
    assert restored, decisions


def test_2site_stall_budget_exhausted_raises_and_checkpoints(
    monkeypatch, tmp_path, caplog
):
    """With no reset budget (retries=0) a failure away from best exceeds it
    and must raise (no reset) with the checkpoint written."""
    import logging

    _fail_forwards(monkeypatch, {2})
    cfg = _cfg(
        "2site", "raise", max_iter=200, steps=4, retries=0, ckpt=str(tmp_path / "ck")
    )
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(CTMNotConvergedError):
            _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
    assert not any("reset to best" in r.getMessage() for r in caplog.records)
    assert (tmp_path / "ck" / "ckpt.last.pkl").exists()


def test_2site_non_reset_recovery_raises_without_reset(monkeypatch, tmp_path, caplog):
    """gs_stall_recovery != "reset": the first failure away from best raises
    at once (no reset) and the checkpoint is written."""
    import logging
    from dataclasses import replace

    _fail_forwards(monkeypatch, {2})
    cfg = replace(
        _cfg("2site", "raise", max_iter=200, steps=4, ckpt=str(tmp_path / "ck")),
        gs_stall_recovery="noise",
    )
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(CTMNotConvergedError):
            _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
    assert not any("reset to best" in r.getMessage() for r in caplog.records)
    assert (tmp_path / "ck" / "ckpt.last.pkl").exists()


def test_2site_restore_closure_chi_mismatch_clears_env_cache(monkeypatch):
    """Through the 2-site closure: a best env at a stale chi is not restored;
    the reset clears the cache so the next forward cold-starts (env_init None),
    whereas a matching chi restores it (env_init not None)."""
    import tenax.algorithms.ad_utils as _adu
    import tenax.algorithms.ipeps_ad_policy as _pol

    def run(mismatch):
        seen = []
        real_kwargs = _pol.ctm_converge_kwargs

        def spy(cfg, env_init=None, **kw):
            seen.append(env_init is None)
            return real_kwargs(cfg, env_init=env_init, **kw)

        with monkeypatch.context() as m:
            m.setattr(_pol, "ctm_converge_kwargs", spy)
            _fail_forwards(m, {2})
            if mismatch:
                real_chi = _adu._env_chi
                m.setattr(_adu, "_env_chi", lambda envs: real_chi(envs) + 1)
            cfg = _cfg("2site", "raise", max_iter=200, steps=3, retries=2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
        return seen

    restored = run(mismatch=False)
    cleared = run(mismatch=True)
    assert len(restored) == len(cleared)
    assert cleared.count(True) > restored.count(True), (restored, cleared)


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_reset_does_not_restore_an_unconverged_best_env(monkeypatch, unit_cell):
    """Codex P1 on #1070: the cold-start refresh caches an unconverged env
    (readers need *an* env) and the best snapshot copies it.  A later
    CTMNotConvergedError reset must not restore it as the warm start; it
    clears the cache so the next forward cold-starts, as for a chi mismatch.
    """
    import tenax.algorithms.ipeps_ad_policy as _pol

    def run(first_refresh_unconverged):
        # env_init of the first CTM forward after each reset: None = cold.
        # (Comparing whole-run call lists is fragile: from the reset on, the
        # two runs warm-start from different envs, so the line search may
        # spend a different number of probes.)
        after_reset, pending, refreshes = [], {"on": False}, {"n": 0}
        real_kwargs = _pol.ctm_converge_kwargs
        real_refresh = _opt._refresh_env_cache
        real_log = _opt._log_ctm_not_converged_reset

        def spy(cfg, env_init=None, **kw):
            if pending["on"]:
                after_reset.append(env_init is None)
                pending["on"] = False
            return real_kwargs(cfg, env_init=env_init, **kw)

        def log(*a, **kw):
            pending["on"] = True
            return real_log(*a, **kw)

        def refresh(cache, envs, info, ctm_cfg, params=None):
            refreshes["n"] += 1
            if first_refresh_unconverged and refreshes["n"] == 1:
                assert "envs" not in cache  # the cold-start case
                info = CTMConvergeInfo(
                    converged=False, iterations=info.iterations, sv_diff=1.0
                )
            return real_refresh(cache, envs, info, ctm_cfg, params)

        def multisite_refresh(*a, **kw):
            # The multisite loop's _update_env_cache calls the CTM loop
            # directly and records the verdict itself.
            import inspect

            envs, info = real_loop(*a, **kw)
            if (
                first_refresh_unconverged
                and inspect.stack()[1].function == "_update_env_cache"
            ):
                refreshes["n"] += 1
                if refreshes["n"] == 1:
                    assert kw.get("env_init") is None  # the cold-start case
                    info = CTMConvergeInfo(
                        converged=False, iterations=info.iterations, sv_diff=1.0
                    )
            return envs, info

        import tenax.algorithms._ctm_python_loop as _loop

        real_loop = _loop.python_loop_ctm_converge
        with monkeypatch.context() as m:
            m.setattr(_pol, "ctm_converge_kwargs", spy)
            m.setattr(_opt, "_refresh_env_cache", refresh)
            if unit_cell == "multisite":
                m.setattr(_loop, "python_loop_ctm_converge", multisite_refresh)
            m.setattr(_opt, "_log_ctm_not_converged_reset", log)
            _fail_forwards(m, {2})
            cfg = _cfg(unit_cell, "raise", max_iter=200, steps=3, retries=2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
        return after_reset

    # Converged best env: the reset restores it, so the next forward is warm.
    assert run(first_refresh_unconverged=False) == [False]
    # Unconverged best env: the reset clears the cache instead -> cold start.
    assert run(first_refresh_unconverged=True) == [True]


# ---------------------------------------------------------------------------
# Task 3: site 2 -- the warm-start env cache never keeps an unconverged env.
# ---------------------------------------------------------------------------

import tenax.algorithms._ctm_python_loop as _cpl  # noqa: E402


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_site2_refuses_to_cache_unconverged(monkeypatch, policy, unit_cell):
    """Spy on the env each python_loop call is SEEDED with. An unconverged
    warm-start refresh must not become the next call's env_init, and under
    "warn" it warns from the env-cache site (multisite since #1244)."""
    import inspect

    real = _cpl.python_loop_ctm_converge
    refresh = "_update_env_cache_2s" if unit_cell == "2site" else "_update_env_cache"
    seen = []
    poisoned = {"env": None, "armed": True}

    def spy(*a, **k):
        seen.append(k.get("env_init"))
        envs, info = real(*a, **k)
        in_refresh = any(f.function == refresh for f in inspect.stack(0))
        if poisoned["armed"] and in_refresh and k.get("env_init") is not None:
            poisoned["armed"] = False
            poisoned["env"] = envs
            return envs, info._replace(converged=False)
        return envs, info

    monkeypatch.setattr(_cpl, "python_loop_ctm_converge", spy)
    cfg = _cfg(unit_cell, policy, max_iter=300, steps=3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
        except CTMNotConvergedError as exc:
            # With the bond_phase default (#1069) this 1x1 init's later
            # forwards do not converge at any tolerance tried (300 sweeps:
            # sv_diff 1.3e-12 / 5e-9 / 2.3e-8 at conv_tol 1e-14 / 1e-10 /
            # 1e-8, step multiplier ~0.95), so under "raise" site 1 or 4 may
            # end the run.  Site 2 is what is checked, through the spy.
            assert policy == "raise", exc
            assert exc.site in ("gradient", "final_energy"), exc
    assert poisoned["env"] is not None, "spy never saw a warm refresh"
    assert all(e is not poisoned["env"] for e in seen), (
        "unconverged env was used as a seed"
    )
    if policy == "warn":
        assert any(
            issubclass(x.category, CTMNotConvergedWarning)
            and "env_cache" in str(x.message)
            for x in w
        ), [str(x.message)[:80] for x in w]


def _fake_info(converged):
    return CTMConvergeInfo(converged=converged, iterations=3, sv_diff=1.4)


@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_refresh_env_cache_cases(policy, caplog):
    """Cold start caches; a later unconverged refresh keeps the previous env;
    the log names which case; warn mode emits CTMNotConvergedWarning."""
    cfg = CTMConfig(chi=4, conv_tol=1e-9, on_unconverged=policy)
    cache: dict = {}
    first, second, third, good = object(), object(), object(), object()

    def refresh(envs, converged):
        caplog.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with caplog.at_level("WARNING"):
                _opt._refresh_env_cache(cache, envs, _fake_info(converged), cfg)
        n_warn = sum(issubclass(x.category, CTMNotConvergedWarning) for x in w)
        assert n_warn == (1 if policy == "warn" and not converged else 0)
        return caplog.text

    assert "caching it anyway" in refresh(first, False)  # cold start
    assert cache["envs"] is first
    assert "also unconverged" in refresh(second, False)
    assert cache["envs"] is first
    assert refresh(good, True) == ""
    assert cache["envs"] is good
    assert "previous (converged) env" in refresh(third, False)
    assert cache["envs"] is good
    # a probe-style write leaves the verdict stale -> reported as unknown
    cache["envs"] = second
    assert "unknown" in refresh(third, False)
    assert cache["envs"] is second


def test_refresh_warn_call_is_pinned_in_optimizer(monkeypatch):
    """Under warn, a real optimizer run surfaces CTMNotConvergedWarning from
    the env-cache site (guards deleting the check_ctm_converged call)."""
    cfg = _cfg("2site", "warn")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _opt.optimize_gs_ad(_heisenberg_gate(), _init("2site"), cfg)
    assert any(
        issubclass(x.category, CTMNotConvergedWarning) and "env_cache" in str(x.message)
        for x in w
    )


# ---------------------------------------------------------------------------
# Task 4: site 3 (line-search phi) rejects unconverged trial points.
# ---------------------------------------------------------------------------

# Multisite since #1228.
SITE3_UNIT_CELLS = ["2site", "1x1", "multisite"]


def _probe_loss(monkeypatch, unit_cell, policy, *, probe_max_iter=None):
    """Run a tiny optimization whose line-search forwards report unconverged
    and return what the line search's phi returned (plus the caught warnings)."""
    import tenax.algorithms._line_search as _ls

    real_cpl = _cpl.python_loop_ctm_converge
    in_phi = {"on": False}

    phi_calls = []  # (env_init seen, envs returned) per forward inside phi

    def unconverged_in_phi(*a, **k):
        envs, info = real_cpl(*a, **k)
        if in_phi["on"]:
            phi_calls.append((k.get("env_init"), envs))
            return envs, info._replace(converged=False)
        return envs, info

    phis = []
    # The env cache a dφ probe at the same α reads (#502): the forward it
    # seeds.  Multisite restores the cache before every φ probe, so only
    # this seed shows a rejected probe's env left behind (#1228).
    dphi_seeds = []
    real_log_kw = _opt._probe_log_kw

    def seed_spy(plog, env_cache):
        dphi_seeds.append(env_cache.get("envs"))
        return real_log_kw(plog, env_cache)

    def spy_hz(phi, dphi, phi0, slope, **kw):
        in_phi["on"] = True
        try:
            # Two probes: the second one's env_init reveals whether the first
            # wrote its (unconverged) env to the cache.
            phis.append(phi(1e-3))
            phis.append(phi(1e-3))
        finally:
            in_phi["on"] = False
        try:
            dphi(1e-3)
        except Exception:  # its own verdict is not under test here
            pass
        return 0.0, phi0, False

    monkeypatch.setattr(_cpl, "python_loop_ctm_converge", unconverged_in_phi)
    monkeypatch.setattr(_ls, "hager_zhang_line_search", spy_hz)
    monkeypatch.setattr(_opt, "_probe_log_kw", seed_spy)
    lattice = unit_cell
    if unit_cell == "multisite":
        from tenax.core.lattice import checkerboard

        lattice = checkerboard()
    ctm = CTMConfig(
        chi=4,
        max_iter=300,
        min_iter=1,
        conv_tol=1e-8,
        on_unconverged=policy,
        probe_max_iter=probe_max_iter,
    )
    cfg = iPEPSConfig(
        unit_cell=lattice,
        max_bond_dim=2,
        ctm=ctm,
        gs_num_steps=1,
        su_init=False,
        gs_conv_criterion="grad_norm",
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
        except CTMNotConvergedError:
            pass  # the real gradient forward may not reach conv_tol
    return phis, w, phi_calls, dphi_seeds


@pytest.mark.parametrize("unit_cell", SITE3_UNIT_CELLS)
def test_site3_unconverged_probe_is_inf(monkeypatch, unit_cell):
    phis, _, calls, dphi_seeds = _probe_loss(monkeypatch, unit_cell, "raise")
    assert phis and all(math.isinf(p) for p in phis)
    # An unconverged probe must not poison the env cache: no later forward is
    # seeded with an env a rejected probe returned -- neither the next φ
    # probe nor the dφ probe at the same α.
    assert len(calls) >= 2
    rejected = [envs for _, envs in calls]
    assert all(seed is not r for seed, _ in calls[1:] for r in rejected)
    assert dphi_seeds, "the dφ probe never ran"
    assert all(seed is not r for seed in dphi_seeds for r in rejected)


@pytest.mark.parametrize("unit_cell", SITE3_UNIT_CELLS)
def test_site3_warn_returns_energy(monkeypatch, unit_cell):
    phis, w, _, _ = _probe_loss(monkeypatch, unit_cell, "warn")
    assert phis and all(math.isfinite(p) for p in phis)
    assert any(
        issubclass(x.category, CTMNotConvergedWarning)
        and "line_search" in str(x.message)
        for x in w
    )


@pytest.mark.parametrize("unit_cell", SITE3_UNIT_CELLS)
def test_site3_probe_override_keeps_legacy(monkeypatch, unit_cell):
    """Review Focus 1: probe_max_iter set -> truncated probes are expected."""
    phis, w, _, _ = _probe_loss(monkeypatch, unit_cell, "raise", probe_max_iter=7)
    assert phis and all(math.isfinite(p) for p in phis)
    assert not any(
        issubclass(x.category, CTMNotConvergedWarning)
        and "line_search" in str(x.message)
        for x in w
    )


# ---------------------------------------------------------------------------
# Task 5: site 4 (fresh final evaluation) falls back to the converged warm env.
# ---------------------------------------------------------------------------

# Multisite since #1228.
SITE4_UNIT_CELLS = ["2site", "1x1", "multisite"]


def _final_eval_unconverged(monkeypatch):
    """Make every COLD (env_init=None) forward that comes AFTER at least one
    warm forward report unconverged: the loop's warm calls precede the cold
    final evaluations (#899 removed env_init from the final evaluation only)."""
    real = _cpl.python_loop_ctm_converge
    state = {"warm_seen": False, "armed_seen": False}

    def spy(*a, **k):
        envs, info = real(*a, **k)
        if k.get("env_init") is not None:
            state["warm_seen"] = True
        elif state["warm_seen"]:
            state["armed_seen"] = True
            return envs, info._replace(converged=False)
        return envs, info

    monkeypatch.setattr(_cpl, "python_loop_ctm_converge", spy)
    return state


@pytest.mark.parametrize("unit_cell", SITE4_UNIT_CELLS)
def test_site4_falls_back_to_warm(monkeypatch, unit_cell):
    state = _final_eval_unconverged(monkeypatch)
    warm = {}
    real_use = _opt._final_eval_use_warm

    def spy_use(info, cache, cfg, **kw):
        out = real_use(info, cache, cfg, **kw)
        if out == "warm":
            warm["envs"] = cache["envs"]
        return out

    monkeypatch.setattr(_opt, "_final_eval_use_warm", spy_use)
    cfg = _cfg(unit_cell, "raise", max_iter=300, steps=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert state["armed_seen"], "final cold evaluation was never reached"
    assert out[-1]["final_env_source"] == "warm_fallback"
    assert math.isfinite(out[2])
    # the returned env IS the warm env (a tag-only mutant must fail this)
    assert "envs" in warm
    if unit_cell == "multisite":
        # site name -> env; the warm envs are keyed by coordinate
        assert {id(e) for e in out[1].values()} == {
            id(e) for e in warm["envs"].values()
        }
        return
    ret = out[1] if unit_cell == "2site" else (out[1],)
    assert all(ret[i] is warm["envs"][(i, 0)] for i in range(len(ret)))


@pytest.mark.parametrize("unit_cell", SITE4_UNIT_CELLS)
def test_site4_falls_back_to_the_best_env_after_a_final_rollback(
    monkeypatch, unit_cell
):
    """Codex P2 on #1230: a gradient error on the last step rolls back to the
    best point (``params is best_params``) and drops ``_env_cache``, while
    ``best_env_cache`` still holds the env certified at those params.  The
    unconverged cold final evaluation must fall back to it, not raise."""
    import jax

    from tenax.algorithms._ad_primitives import CTMRGGradientError

    state = _final_eval_unconverged(monkeypatch)
    real_vg = jax.value_and_grad
    calls = {"n": 0, "fail": 2}

    def vg(fun, *a, **kw):
        inner = real_vg(fun, *a, **kw)

        def run(*args, **kwargs):
            calls["n"] += 1
            out = inner(*args, **kwargs)
            if calls["n"] == calls["fail"]:
                # converged forward: the legacy reset recovery, not the policy
                raise CTMRGGradientError(spectral_radius=1.5)
            return out

        return run

    monkeypatch.setattr(jax, "value_and_grad", vg)
    cfg = _cfg(unit_cell, "raise", max_iter=300, steps=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert calls["n"] >= calls["fail"], "the last step's gradient never failed"
    assert state["armed_seen"], "final cold evaluation was never reached"
    assert out[-1]["final_env_source"] == "warm_fallback"
    assert math.isfinite(out[2])


@pytest.mark.parametrize("unit_cell", SITE4_UNIT_CELLS)
def test_site4_raises_without_converged_warm(monkeypatch, unit_cell):
    state = _final_eval_unconverged(monkeypatch)
    monkeypatch.setattr(_opt, "_should_restore_best_env", lambda *a, **k: False)
    cfg = _cfg(unit_cell, "raise", max_iter=300, steps=1)
    with pytest.raises(CTMNotConvergedError) as ei:
        _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert state["armed_seen"]
    assert ei.value.site == "final_energy"


@pytest.mark.parametrize("unit_cell", SITE4_UNIT_CELLS)
def test_site4_unconverged_best_point_yields_to_converged_last_iterate(
    monkeypatch, unit_cell
):
    """#1081: only the FIRST cold final evaluation (the best point) is
    unconverged; the last iterate converges.  The run must report the last
    iterate instead of raising on the best point.

    Both verdicts are forced: the real last-iterate forward is borderline on
    this fixture (CI Linux 3.11 measured sv_diff 4.51e-14 against conv_tol
    1e-14, unconverged, so both evaluations failed and the run correctly
    raised).  The test is about which point the policy reports, not about
    whether this forward converges."""
    real = _cpl.python_loop_ctm_converge
    state = {"warm_seen": False, "armed": 0}

    def spy(*a, **k):
        envs, info = real(*a, **k)
        if k.get("env_init") is not None:
            state["warm_seen"] = True
        elif state["warm_seen"]:
            state["armed"] += 1
            if state["armed"] == 1:
                return envs, info._replace(converged=False)
            if state["armed"] == 2:
                return envs, info._replace(converged=True)
        return envs, info

    monkeypatch.setattr(_cpl, "python_loop_ctm_converge", spy)
    monkeypatch.setattr(_opt, "_should_restore_best_env", lambda *a, **k: False)
    cfg = _cfg(unit_cell, "raise", max_iter=300, steps=1)
    out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert state["armed"] >= 2, "best point and last iterate were not both evaluated"
    assert math.isfinite(out[2])
    assert out[-1]["final_env_source"] == "fresh"


@pytest.mark.parametrize("unit_cell", SITE4_UNIT_CELLS)
def test_site4_warn_legacy(monkeypatch, unit_cell):
    state = _final_eval_unconverged(monkeypatch)
    monkeypatch.setattr(_opt, "_should_restore_best_env", lambda *a, **k: False)
    cfg = _cfg(unit_cell, "warn", max_iter=300, steps=1)
    with pytest.warns(CTMNotConvergedWarning, match="final_energy"):
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert state["armed_seen"]
    assert out[-1]["final_env_source"] == "fresh"
    assert math.isfinite(out[2])


@pytest.mark.parametrize("unit_cell", ["2site", "multisite"])
def test_site4_converged_fresh_is_tagged_fresh(unit_cell):
    cfg = _cfg(unit_cell, "raise", max_iter=300, steps=1)
    out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert out[-1]["final_env_source"] == "fresh"


def test_site4_warm_requires_certified_converged_verdict(monkeypatch):
    """R9: only a cache whose verdict is identity-matched AND converged may
    supply the fallback; unconverged / missing / stale verdicts must raise."""
    monkeypatch.setattr(_opt, "_should_restore_best_env", lambda *a, **k: True)
    cfg = CTMConfig(chi=4, conv_tol=1e-9, on_unconverged="raise")
    bad = _fake_info(False)
    env, other = {"e": 1}, {"e": 2}

    def use(cache):
        return _opt._final_eval_use_warm(bad, cache, cfg)

    assert use({"envs": env, _opt._VERDICT_KEY: (env, True, None)}) == "warm"
    assert _opt._final_eval_use_warm(_fake_info(True), None, cfg) == "fresh"
    assert _opt._final_eval_use_warm(bad, None, cfg, skippable=True) == "skip"
    for cache in (
        {"envs": env, _opt._VERDICT_KEY: (env, False, None)},  # unconverged
        {"envs": env},  # missing verdict
        {"envs": env, _opt._VERDICT_KEY: (other, True, None)},  # stale verdict
        {"envs": env, _opt._VERDICT_KEY: (env, True)},  # legacy 2-tuple
        {},
        None,
    ):
        assert not _opt._cache_env_known_converged(cache)
        with pytest.raises(CTMNotConvergedError) as ei:
            use(cache)
        assert ei.value.site == "final_energy"


def test_last_iterate_warm_cache_prefers_a_certified_env_cache():
    """The helper behind the Codex P2 fix on #1230: ``env_cache`` when it is
    certified at the params (a refresh after the best snapshot can certify
    it while the snapshot is not), else the best snapshot."""
    p = object()
    e0, e1 = {"e": 0}, {"e": 1}
    certified = {"envs": e1, _opt._VERDICT_KEY: (e1, True, p)}
    snapshot = {"envs": e0, _opt._VERDICT_KEY: (e0, False, p)}
    pick = _opt._last_iterate_warm_cache
    assert pick(certified, snapshot, p) is certified
    assert pick({}, snapshot, p) is snapshot  # dropped by a rollback
    stale = {"envs": e1, _opt._VERDICT_KEY: (e1, True, object())}
    assert pick(stale, snapshot, p) is snapshot


def test_site4_verdict_binds_the_params(monkeypatch):
    """R11 / I1: a refused refresh keeps the previous env AND its verdict, so a
    best snapshot taken right after must not qualify for the NEW params."""
    monkeypatch.setattr(_opt, "_should_restore_best_env", lambda *a, **k: True)
    cfg = CTMConfig(chi=4, conv_tol=1e-9, on_unconverged="raise")
    p0, p1 = object(), object()
    e0, e1 = {"e": 0}, {"e": 1}
    cache: dict = {}
    _opt._refresh_env_cache(cache, e0, _fake_info(True), cfg, p0)
    _opt._refresh_env_cache(cache, e1, _fake_info(False), cfg, p1)  # refused
    best_snapshot = dict(cache)
    assert best_snapshot["envs"] is e0
    assert _opt._cache_env_known_converged(best_snapshot, p0)
    assert not _opt._cache_env_known_converged(best_snapshot, p1)
    assert (
        _opt._final_eval_use_warm(_fake_info(False), best_snapshot, cfg, params=p0)
        == "warm"
    )
    with pytest.raises(CTMNotConvergedError):
        _opt._final_eval_use_warm(_fake_info(False), best_snapshot, cfg, params=p1)


@pytest.mark.parametrize("unit_cell", SITE4_UNIT_CELLS)
def test_site4_warn_keeps_legacy_even_with_certified_warm(monkeypatch, unit_cell):
    """R12: under warn the warm fallback is NOT used; legacy cold result,
    tagged fresh, plus CTMNotConvergedWarning(site=final_energy)."""
    state = _final_eval_unconverged(monkeypatch)
    seen, verdicts = [], []
    real_use = _opt._final_eval_use_warm

    def spy_use(info, cache, cfg, **kw):
        if not info.converged:
            seen.append(_opt._cache_env_known_converged(cache, kw.get("params")))
        out = real_use(info, cache, cfg, **kw)
        verdicts.append(out)
        return out

    monkeypatch.setattr(_opt, "_final_eval_use_warm", spy_use)
    cfg = _cfg(unit_cell, "warn", max_iter=300, steps=1)
    with pytest.warns(CTMNotConvergedWarning, match="final_energy"):
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert state["armed_seen"]
    assert out[-1]["final_env_source"] == "fresh"
    assert any(seen), "no certified warm env was present; test is vacuous"
    # whichever evaluation was picked, no evaluation may have used the warm env
    assert "warm" not in verdicts, verdicts


# ---------------------------------------------------------------------------
# Task 6: site 5 -- ctm_tensor_2site(strict=) is opt-in; the default keeps the
# legacy warn-and-return behaviour for direct callers.
# ---------------------------------------------------------------------------


def test_site5_ctm_tensor_2site_strict():
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor

    # ctm_tensor_2site takes Tensors, not raw arrays (the plan's snippet passed
    # raw arrays, which fail in the double-layer build before CTM runs).
    A = _wrap_as_dense_tensor(_rand(2, 2, 0))
    B = _wrap_as_dense_tensor(_rand(2, 2, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eA, eB = ctm_tensor_2site(
            A, B, chi=4, max_iter=2, conv_tol=1e-14
        )  # default: no raise
        with pytest.raises(CTMNotConvergedError) as ei:
            ctm_tensor_2site(A, B, chi=4, max_iter=2, conv_tol=1e-14, strict=True)
    assert ei.value.site == "ctm_tensor_2site"
    assert ei.value.info.converged is False
    assert math.isfinite(ei.value.info.sv_diff)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ctm_tensor_2site(
            A, B, chi=4, max_iter=400, conv_tol=1e-6, strict=True
        )  # converges: no raise


def test_site5_strict_raises_under_warnings_as_errors():
    """Codex P2 on #1070: strict=True must raise CTMNotConvergedError *instead
    of* warning -- under ``-W error`` a legacy warning emitted first would abort
    the call as a UserWarning and the typed exception would never surface.  The
    suppressed diagnostic is carried in the exception's message instead."""
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor

    A = _wrap_as_dense_tensor(_rand(2, 2, 0))
    B = _wrap_as_dense_tensor(_rand(2, 2, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(CTMNotConvergedError) as ei:
            ctm_tensor_2site(A, B, chi=4, max_iter=2, conv_tol=1e-14, strict=True)
    assert "ctm_tensor_multisite()" in str(ei.value)
    assert ei.value.info.iterations == 2


def test_site5_iterations_count_sweeps_run_on_early_hold_exit():
    """Codex P2 on #1070: the hold's budget exit stops before max_iter, so the
    reported iteration count must be the sweeps that ran, not the budget."""
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor

    A = _wrap_as_dense_tensor(_rand(2, 2, 0))
    B = _wrap_as_dense_tensor(_rand(2, 2, 1))
    max_iter = 150
    with pytest.raises(CTMNotConvergedError) as ei:
        # The criterion is met well inside max_iter, but a 100-sweep hold needs
        # more CTM steps than remain, so the loop stops early, unverified.
        ctm_tensor_2site(
            A,
            B,
            chi=4,
            max_iter=max_iter,
            conv_tol=1e-6,
            hold_sweeps=100,
            strict=True,
        )
    msg = str(ei.value)
    assert "hold test" in msg and "did not run" in msg, msg
    n = ei.value.info.iterations
    assert 0 < n < max_iter
    assert f"stopped after {n} of max_iter={max_iter}" in msg


def test_reused_probe_carries_its_own_forward_diagnostics():
    """#1062 reuse: a step that takes the accepted dφ probe's value_and_grad
    must be site-1 checked against *that* probe's forward, not whatever forward
    wrote the module diagnostics last (later φ probes, env refreshes)."""
    ev = _opt._AcceptedProbeEval(enabled=True)
    p0, d = jnp.ones(3), jnp.ones(3)
    cfg = CTMConfig(chi=4)
    trial = _opt._normalize_params(_opt._tree_add(p0, _opt._tree_scale(d, 0.5)))

    def unconverged_loss(x):
        _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = False
        _cea._F3_LAST_DIAGNOSTICS["forward_sv_diff"] = 0.25
        return jnp.sum(x**2)

    ev.start()
    ev.probe(unconverged_loss, 0.5, trial, cfg)
    # A later forward (another φ probe, the env refresh) overwrites the module.
    _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = True
    new = ev.accept(0.5, p0, d)
    assert ev.take(new, cfg) is not None
    assert ev.reused_diagnostics["forward_converged"] is False
    assert ev.reused_diagnostics["forward_sv_diff"] == 0.25
    assert ev.take(new, cfg) is None and ev.reused_diagnostics is None
    _cea.reset_forward_diagnostics()


def _probe_unconverged_loss(x):
    _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = False
    _cea._F3_LAST_DIAGNOSTICS["forward_iterations"] = 9
    _cea._F3_LAST_DIAGNOSTICS["forward_sv_diff"] = 0.25
    return jnp.sum(x**2)


def test_dphi_probe_rejects_unconverged_forward_under_raise():
    """Codex P1 on #1070: an unconverged dφ forward must not steer HZ.

    The probe's gradient is refused at once (None; the HZ closure then aborts
    the search), and nothing is carried to the next step, so a rejected
    probe cannot be reused either.
    """
    ev = _opt._AcceptedProbeEval(enabled=True, check_policy=True)
    p0, d = jnp.ones(3), jnp.ones(3)
    cfg = CTMConfig(chi=4, on_unconverged="raise")
    trial = _opt._normalize_params(_opt._tree_add(p0, _opt._tree_scale(d, 0.5)))
    ev.start()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # rejection is silent, not a warning
        assert ev.probe(_probe_unconverged_loss, 0.5, trial, cfg) is None
    new = ev.accept(0.5, p0, d)
    assert new is not trial  # recomputed, not the rejected probe's trial
    assert ev.take(new, cfg) is None
    _cea.reset_forward_diagnostics()


def test_dphi_probe_warns_and_keeps_gradient_under_warn():
    ev = _opt._AcceptedProbeEval(enabled=True, check_policy=True)
    cfg = CTMConfig(chi=4, on_unconverged="warn")
    trial = jnp.ones(3)
    ev.start()
    with pytest.warns(CTMNotConvergedWarning, match="line_search"):
        g = ev.probe(_probe_unconverged_loss, 0.5, trial, cfg)
    np.testing.assert_allclose(np.asarray(g), 2 * np.ones(3))
    _cea.reset_forward_diagnostics()


def test_dphi_probe_without_policy_keeps_legacy_gradient():
    """Without ``check_policy`` (the constructor default) the probe keeps
    the legacy gradient; every optimizer now passes it (#1059, #1228)."""
    ev = _opt._AcceptedProbeEval(enabled=True)
    cfg = CTMConfig(chi=4, on_unconverged="raise")
    ev.start()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ev.probe(_probe_unconverged_loss, 0.5, jnp.ones(3), cfg) is not None
    _cea.reset_forward_diagnostics()


def test_hz_dphi_rejection_reaches_the_line_search(monkeypatch):
    """End to end: under "raise" a dφ probe on an unconverged forward never
    hands HZ a gradient, and it ends that line search at once: one rejected
    probe per line search, not a bisection to max_iter (which cost a
    fermionic CI test 600 s+)."""
    seen = []
    real = _opt._probe_forward_rejected

    def spy(diag, ctm_cfg):
        d = dict(diag)
        if "forward_converged" in d:
            d["forward_converged"] = False  # every dφ forward "fails"
        out = real(d, ctm_cfg)
        seen.append(out)
        return out

    monkeypatch.setattr(_opt, "_probe_forward_rejected", spy)
    cfg = dataclasses.replace(
        _cfg("1x1", "raise", max_iter=200, steps=2, conv_tol=1e-10),
        gs_line_search=True,
        gs_line_search_method="hager_zhang",
    )
    searches = {"n": 0}
    real_hz = _ls.hager_zhang_line_search

    def counting_hz(*a, **k):
        searches["n"] += 1
        return real_hz(*a, **k)

    monkeypatch.setattr(_ls, "hager_zhang_line_search", counting_hz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _opt.optimize_gs_ad(_heisenberg_gate(), _init("1x1"), cfg)
    assert seen and all(seen), seen
    assert len(seen) <= searches["n"], (len(seen), searches["n"])


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_each_loop_applies_the_policy_to_its_dphi_probe(monkeypatch, unit_cell, policy):
    """#1228: every loop's Hager-Zhang ``dφ`` closure applies ``on_unconverged``.

    The spy HZ calls the loop's own ``dφ`` at one α, so the check is reached
    whatever the line search would have done: on the multisite fixture of
    ``test_hz_dphi_rejection_reaches_the_line_search`` every search ends at
    ``max_step`` on φ alone and never calls ``dφ``.  The probe forward is
    forced unconverged.  Under "raise" the closure aborts the line search;
    under "warn" it warns and returns a finite slope.
    """
    from tenax.algorithms._line_search import LineSearchAborted

    real = _opt._probe_forward_rejected
    seen = []

    def unconverged(diag, ctm_cfg):
        d = dict(diag)
        if "forward_converged" in d:
            d["forward_converged"] = False
        seen.append("forward_converged" in d)
        return real(d, ctm_cfg)

    outcome = []

    def spy_hz(phi, dphi, phi0, slope, **kw):
        try:
            outcome.append(float(dphi(1e-3)))
        except LineSearchAborted:
            outcome.append("aborted")
        return 0.0, phi0, False

    monkeypatch.setattr(_opt, "_probe_forward_rejected", unconverged)
    monkeypatch.setattr(_ls, "hager_zhang_line_search", spy_hz)
    cfg = dataclasses.replace(
        _cfg(unit_cell, policy, max_iter=200, steps=1, conv_tol=1e-8),
        gs_line_search=True,
        gs_line_search_method="hager_zhang",
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    # The policy saw a real forward verdict (not a vacuous missing key).
    assert seen and all(seen), seen
    assert outcome, "the loop never ran a line search"
    if policy == "raise":
        assert outcome == ["aborted"] * len(outcome), outcome
    else:
        assert all(isinstance(o, float) and math.isfinite(o) for o in outcome)
        assert any(
            issubclass(x.category, CTMNotConvergedWarning)
            and "line_search" in str(x.message)
            for x in w
        )


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_site1_checks_the_reused_probe_not_the_last_forward(monkeypatch, unit_cell):
    """#1062/#1228: a step that reuses the accepted dφ probe's value_and_grad
    checks that probe's own forward verdict, not whatever forward wrote the
    module diagnostics last.

    The spy HZ evaluates dφ at α, accepts α (so the next step reuses that
    probe) and then leaves "unconverged" in the module diagnostics.  The
    probe's own forward converged, so the run must go on; a site-1 check
    that read the module would raise at step 2.
    """
    real_take = _opt._AcceptedProbeEval.take
    reused = []

    def take(self, params, ctm_cfg):
        out = real_take(self, params, ctm_cfg)
        reused.append(out is not None)
        return out

    def spy_hz(phi, dphi, phi0, slope, **kw):
        alpha = 1e-3
        dphi(alpha)
        e = float(phi(alpha))
        _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = False
        return alpha, e, True

    monkeypatch.setattr(_opt._AcceptedProbeEval, "take", take)
    monkeypatch.setattr(_ls, "hager_zhang_line_search", spy_hz)
    cfg = dataclasses.replace(
        _cfg(unit_cell, "raise", max_iter=200, steps=2, conv_tol=1e-8),
        gs_line_search=True,
        gs_line_search_method="hager_zhang",
        gs_reject_energy_rise=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert reused == [False, True], reused  # step 2 reused the probe
    assert out[-1]["ctm_converged"] == [True, True]


def test_policy_scope_defers_stationarity_warning_for_unconverged_forward():
    """Codex P2 on #1070: inside the policy scope an unconverged forward does
    not emit the #841 RuntimeWarning (the caller's typed policy reports it),
    and the once-per-build latch stays unspent so the guard still fires for a
    caller outside the scope."""
    from tenax.algorithms._ctm_energy_ad import ctm_energy_implicit
    from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
    from tenax.algorithms.ipeps import heisenberg_gate
    from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor

    site = _rand(2, 2, 3)
    data = site.todense() if hasattr(site, "todense") else site
    site = _wrap_as_dense_tensor(data / jnp.linalg.norm(data))
    kw = dict(chi=4, max_iter=5, min_iter=2, conv_tol=3e-9, conv_method="elementwise")
    args = ({(0, 0): site}, SINGLE_SITE_NEIGHBORS, heisenberg_gate())
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with _cea.policy_owns_unconverged_forward():
            ctm_energy_implicit(*args, **kw)
    d = _cea.get_last_implicit_ad_diagnostics()
    assert d["forward_converged"] is False
    assert not d["forward_stationarity_residual"] <= d["forward_stationarity_threshold"]
    with pytest.warns(RuntimeWarning, match="stationarity residual"):
        ctm_energy_implicit(*args, **kw)


def test_policy_scope_defers_flow_fallback_warning_for_unconverged_forward():
    """Codex P2 on #1070 (after #1077): an unconverged forward whose flowing
    adjoint falls back to frozen projectors must not emit the fallback
    RuntimeWarning inside the policy scope, so warnings-as-errors still sees
    the typed policy outcome.  The latch stays unspent: outside the scope
    the same call still warns.  Fixture of #1077's fallback test: the 2-site
    U(1)-Sz start at max_iter=20 (stationarity residual 0.25).

    The fixture starves the adjoint solve (gmres_tol=1e-12, gmres_maxiter=1,
    gmres_restart=2): the single-matvec GMRES solves this flow adjoint
    (relative residual 1.32e-6), which JAX's GMRES stalled on (2.75e-5), so
    the flow attempt must be made to fail on purpose."""
    import jax

    from tenax.algorithms._ctm_energy_ad import _VJP_CACHE, ctm_energy_implicit
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps import heisenberg_gate, heisenberg_u1sz_init_pair
    from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor

    A_sym, B_sym = heisenberg_u1sz_init_pair(D=2, key=jax.random.PRNGKey(0))
    A0, B0 = jnp.asarray(A_sym.todense()), jnp.asarray(B_sym.todense())
    gate = heisenberg_gate().todense()

    def energy(A, B):
        return ctm_energy_implicit(
            {(0, 0): _wrap_as_dense_tensor(A), (1, 0): _wrap_as_dense_tensor(B)},
            CHECKERBOARD_NEIGHBORS,
            gate,
            chi=8,
            max_iter=20,
            projector_method="svd",
            forward_gauge="bond_phase",
            conv_method="elementwise",
            projector_backward="flow",
            gmres_tol=1e-12,
            gmres_maxiter=1,
            gmres_restart=2,
        )

    _VJP_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with _cea.policy_owns_unconverged_forward():
            jax.grad(energy, argnums=(0, 1))(A0, B0)
    d = _cea.get_last_implicit_ad_diagnostics()
    assert d["forward_converged"] is False
    assert d["projector_backward_used"] == "frozen_fallback", d
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jax.grad(energy, argnums=(0, 1))(A0, B0)
    assert any("flowing-projector backward" in str(w.message) for w in caught)


@pytest.mark.parametrize("projector_backward", ["auto", "flow"])
def test_policy_scope_defers_unsolved_adjoint_warning(projector_backward):
    """Codex P2 on #1070: an unconverged forward whose frozen adjoint misses
    gmres_tol -- directly ("auto") or after the flowing solve fell back
    ("flow") -- must not warn inside the policy scope.  gmres_tol=1e-12 with
    gmres_maxiter=1, gmres_restart=2 starves the solve.  The residual is still recorded, and the same
    call outside the scope still warns."""
    import jax

    from tenax.algorithms._ctm_energy_ad import _VJP_CACHE, ctm_energy_implicit
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ipeps import heisenberg_gate, heisenberg_u1sz_init_pair
    from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor

    A_sym, B_sym = heisenberg_u1sz_init_pair(D=2, key=jax.random.PRNGKey(0))
    A0, B0 = jnp.asarray(A_sym.todense()), jnp.asarray(B_sym.todense())
    gate = heisenberg_gate().todense()
    tol = 1e-12

    def energy(A, B):
        return ctm_energy_implicit(
            {(0, 0): _wrap_as_dense_tensor(A), (1, 0): _wrap_as_dense_tensor(B)},
            CHECKERBOARD_NEIGHBORS,
            gate,
            chi=8,
            max_iter=20,
            projector_method="svd",
            forward_gauge="bond_phase",
            conv_method="elementwise",
            projector_backward=projector_backward,
            gmres_tol=tol,
            gmres_maxiter=1,
            gmres_restart=2,
        )

    _VJP_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with _cea.policy_owns_unconverged_forward():
            jax.grad(energy, argnums=(0, 1))(A0, B0)
    d = _cea.get_last_implicit_ad_diagnostics()
    assert d["forward_converged"] is False
    assert d["adjoint_residual"] > tol, d
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jax.grad(energy, argnums=(0, 1))(A0, B0)
    assert any("adjoint solve did not converge" in str(w.message) for w in caught)


def _gradient_error_after_unconverged_forward(monkeypatch, fail_call):
    """Make the ``fail_call``-th ``value_and_grad`` look like Codex's case on
    #1070: the forward ran but did not converge, and the backward's Arnoldi
    precheck then raised ``CTMRGGradientError`` inside ``value_and_grad``."""
    import jax

    from tenax.algorithms._ad_primitives import CTMRGGradientError

    real_vg = jax.value_and_grad
    calls = {"n": 0}

    def vg(fun, *a, **kw):
        inner = real_vg(fun, *a, **kw)

        def run(*args, **kwargs):
            calls["n"] += 1
            out = inner(*args, **kwargs)
            if calls["n"] == fail_call:
                _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = False
                raise CTMRGGradientError(spectral_radius=1.5)
            return out

        return run

    monkeypatch.setattr(jax, "value_and_grad", vg)
    return calls


@pytest.mark.parametrize("unit_cell", ["2site", "1x1"])
def test_gradient_error_on_unconverged_forward_goes_to_policy(monkeypatch, unit_cell):
    """Codex P2 on #1070: under "raise", a CTMRGGradientError from the
    backward of an unconverged forward is the policy's CTMNotConvergedError,
    not the legacy gradient-error recovery.  "noise" recovery would carry on
    past it; the policy's re-raise rule (not "reset") must stop the run."""
    calls = _gradient_error_after_unconverged_forward(monkeypatch, 2)
    cfg = dataclasses.replace(
        _cfg(unit_cell, "raise", max_iter=200, steps=3),
        gs_optimizer="adam",
        gs_learning_rate=1e-2,
        gs_stall_recovery="noise",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(CTMNotConvergedError) as ei:
            _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert calls["n"] == 2
    assert ei.value.site == "gradient" and ei.value.step == 2


@pytest.mark.parametrize("unit_cell", ["2site", "1x1"])
def test_gradient_error_on_unconverged_forward_warns_under_warn(monkeypatch, unit_cell):
    """Under "warn" the policy warns, and the gradient error then takes its
    legacy recovery: the run continues."""
    _gradient_error_after_unconverged_forward(monkeypatch, 2)
    cfg = dataclasses.replace(
        _cfg(unit_cell, "warn", max_iter=200, steps=3),
        gs_optimizer="adam",
        gs_learning_rate=1e-2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.warns(CTMNotConvergedWarning, match="gradient"):
            _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)


@pytest.mark.parametrize("converged", [False, True])
def test_probe_gradient_error_on_unconverged_forward_is_a_rejection(
    monkeypatch, converged
):
    """Codex P2 on #1070: a dφ probe whose backward raises CTMRGGradientError
    after an unconverged forward is rejected (None -> LineSearchAborted)
    under "raise"; after a converged forward the error propagates as before."""
    from tenax.algorithms._ad_primitives import CTMRGGradientError

    monkeypatch.setattr(
        _cea,
        "get_last_implicit_ad_diagnostics",
        lambda: {"forward_converged": converged, "forward_iterations": 7},
    )

    def loss(x):
        raise CTMRGGradientError(spectral_radius=1.5)

    ev = _opt._AcceptedProbeEval(True, check_policy=True)
    cfg = CTMConfig(chi=4, conv_tol=1e-10, on_unconverged="raise")
    if converged:
        with pytest.raises(CTMRGGradientError):
            ev.probe(loss, 0.1, jnp.ones(3), cfg)
    else:
        assert ev.probe(loss, 0.1, jnp.ones(3), cfg) is None


def test_site1_checks_supplied_diagnostics_over_module(monkeypatch):
    """The reuse path hands the probe's snapshot to the site-1 check."""
    monkeypatch.setattr(
        _cea, "get_last_implicit_ad_diagnostics", lambda: {"forward_converged": True}
    )
    cfg = CTMConfig(chi=4, conv_tol=1e-10)
    snap = {"forward_converged": False, "forward_iterations": 7, "forward_sv_diff": 0.5}
    with pytest.raises(CTMNotConvergedError) as ei:
        _opt._site1_forward_info(3, cfg, None, diagnostics=snap)
    assert ei.value.site == "gradient" and ei.value.step == 3
    # Without a snapshot the (converged) module diagnostics are read: no raise.
    _opt._site1_forward_info(3, cfg, None)


# ── #1095: a re-measure of best_params may raise best_energy, if certified ──


def test_should_accept_best_remeasured_accepts_higher():
    """The ``remeasured`` exception to the strict-decrease rule (#1095)."""
    from tenax.algorithms._ipeps_optimize_shared import _should_accept_best

    assert not _should_accept_best(current_best=-1.0, candidate=-0.9, floor=None)
    assert _should_accept_best(
        current_best=-1.0, candidate=-0.9, floor=None, remeasured=True
    )
    # A re-measure still refuses non-finite values and floor violations.
    for bad in (float("nan"), float("inf")):
        assert not _should_accept_best(
            current_best=-1.0, candidate=bad, floor=None, remeasured=True
        )
    assert not _should_accept_best(
        current_best=-0.5, candidate=-0.8, floor=-0.7, remeasured=True
    )


def test_remeasure_certified_site1_verdict_then_refresh_verdict():
    """#1095: the site-1 verdict wins; else anything not positively unconverged."""
    env, other = object(), object()
    ok = _opt._remeasure_certified
    # Site-1 verdict present: it decides, whatever the cache says.
    assert ok(True, {"envs": env, _opt._VERDICT_KEY: (env, False, None)})
    assert not ok(False, {"envs": env, _opt._VERDICT_KEY: (env, True, None)})
    # No site-1 verdict: refuse only a positively unconverged refresh.
    assert not ok(None, {"envs": env, _opt._VERDICT_KEY: (env, False, None)})
    assert ok(None, {"envs": env, _opt._VERDICT_KEY: (env, True, None)})
    assert ok(None, {"envs": env, _opt._VERDICT_KEY: (other, False, None)})  # stale
    assert ok(None, {"envs": env})  # unknown (split path: no verdict written)
    assert ok(None, {})  # none


def test_site1_forward_info_returns_verdict(monkeypatch):
    """#1095 gates on the value ``_site1_forward_info`` returns."""
    monkeypatch.setattr(_cea, "get_last_implicit_ad_diagnostics", lambda: {})
    warn = CTMConfig(chi=4, conv_tol=1e-10, on_unconverged="warn")
    assert _opt._site1_forward_info(1, warn, None) is None  # no forward wrote one
    snap = {"forward_converged": False, "forward_iterations": 7, "forward_sv_diff": 0.5}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _opt._site1_forward_info(1, warn, None, diagnostics=snap) is False
    snap["forward_converged"] = True
    assert _opt._site1_forward_info(1, warn, None, diagnostics=snap) is True


# ---------------------------------------------------------------------------
# #1084: the explicit-AD gradient forward converges its warmup and records a
# verdict; the optimizer applies ``on_unconverged`` to it (site 1).
# ---------------------------------------------------------------------------


def _dense_site(seed, D=2, d=2):
    from tenax.core import DenseTensor, FlowDirection, TensorIndex, U1Symmetry

    sym = U1Symmetry()
    bond, phys = np.zeros(D, np.int32), np.zeros(d, np.int32)
    indices = tuple(
        TensorIndex.from_charges(sym, q.copy(), flow, label=label)
        for q, flow, label in (
            (bond, FlowDirection.OUT, "u"),
            (bond, FlowDirection.IN, "d"),
            (bond, FlowDirection.OUT, "l"),
            (bond, FlowDirection.IN, "r"),
            (phys, FlowDirection.IN, "phys"),
        )
    )
    rng = np.random.default_rng(seed)
    return DenseTensor(rng.standard_normal((D, D, D, D, d)), indices)


def _explicit_energy(**kw):
    """One explicit-AD value_and_grad: 1 warmup + 1 differentiated sweep.

    Seed 3 needs 25 cold sweeps to reach 1e-10 at chi=4 (measured), so the
    fixed 2-sweep forward is far from converged.
    """
    import jax

    from tenax.algorithms._ctm_energy_ad import ctm_energy_explicit
    from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
    from tenax.algorithms.ipeps import heisenberg_gate

    def energy(sites):
        return jnp.real(
            ctm_energy_explicit(
                sites,
                SINGLE_SITE_NEIGHBORS,
                heisenberg_gate(),
                chi=4,
                warmup_steps=1,
                backprop_steps=1,
                **kw,
            )
        )

    _cea.reset_forward_diagnostics()
    e, g = jax.value_and_grad(energy)({(0, 0): _dense_site(3)})
    leaves = jax.tree.leaves(g)
    return e, leaves, dict(_cea.get_last_implicit_ad_diagnostics())


def test_explicit_forward_converges_its_warmup():
    _, grads, d = _explicit_energy(conv_tol=1e-10, max_iter=200)
    assert d["forward_converged"] is True
    assert d["forward_sv_diff"] < 1e-10
    # The warmup ran past its 1-sweep minimum: 2 sweeps are not converged
    # (next test), so the verdict above is not vacuous.
    assert d["forward_iterations"] > 2
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in grads)


def test_explicit_forward_unconverged_when_the_warmup_is_capped():
    _, _, d = _explicit_energy(conv_tol=1e-10, max_iter=1)
    assert d["forward_converged"] is False
    assert d["forward_iterations"] == 2
    assert d["forward_sv_diff"] > 1e-10


def test_explicit_forward_nan_residual_is_unconverged(monkeypatch):
    # ``max(0.0, nan)`` is 0.0: a plain max would certify a NaN residual
    # (#974).  Patched at the verdict only; the warmup loop has its own.
    monkeypatch.setattr(_cea, "_ctm_sv_diff", lambda *a, **k: jnp.nan)
    _, _, d = _explicit_energy(conv_tol=1e-10, max_iter=200)
    assert d["forward_converged"] is False


def test_explicit_forward_without_conv_tol_writes_no_verdict():
    _, _, d = _explicit_energy()
    assert "forward_converged" not in d


def _explicit_cfg(unit_cell, policy):
    # max_iter=3 caps the warmup at 3 sweeps; conv_tol=1e-14 is out of reach.
    return dataclasses.replace(
        _cfg(unit_cell, policy),
        gs_implicit_ad=False,
        gs_explicit_ad_warmup=1,
        gs_explicit_ad_steps=1,
    )


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_site1_explicit_raises(unit_cell):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(CTMNotConvergedError) as ei:
            _opt.optimize_gs_ad(
                _heisenberg_gate(), _init(unit_cell), _explicit_cfg(unit_cell, "raise")
            )
    assert ei.value.site == "gradient"
    assert ei.value.info.iterations == 4  # 3 warmup sweeps + 1 differentiated


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_site1_explicit_warn_records(unit_cell, monkeypatch):
    # Explicit AD runs no adjoint solve, so a residual left by an earlier
    # implicit run must not refuse its gradients (#1004 stays implicit-only).
    monkeypatch.setitem(_cea._F3_LAST_DIAGNOSTICS, "adjoint_residual", 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = _opt.optimize_gs_ad(
            _heisenberg_gate(), _init(unit_cell), _explicit_cfg(unit_cell, "warn")
        )
    history = out[-1]
    assert history["ctm_converged"], "no per-step convergence recorded"
    assert all(c is False for c in history["ctm_converged"])


def test_probe_checks_an_explicit_verdict_without_reuse():
    cfg = CTMConfig(chi=4, on_unconverged="raise")
    x = jnp.ones(3)

    def loss(converged):
        def f(p):
            _cea._F3_LAST_DIAGNOSTICS["forward_converged"] = converged
            return jnp.sum(p**2)

        return f

    explicit = _opt._AcceptedProbeEval(
        enabled=False, check_policy=True, explicit_verdict=True
    )
    assert explicit.probe(loss(False), 0.5, x, cfg) is None
    assert explicit.probe(loss(True), 0.5, x, cfg) is not None
    assert explicit._probe is None  # nothing carried to the next step
    # The split paths record no verdict: a stale one is not read.
    split = _opt._AcceptedProbeEval(enabled=False, check_policy=True)
    assert split.probe(loss(False), 0.5, x, cfg) is not None


@pytest.mark.parametrize("unit_cell", ["2site", "1x1", "multisite"])
def test_explicit_line_search_probe_checks_the_verdict(unit_cell, monkeypatch):
    # Wiring, not a run: the dphi probe is not reached on every fixture (a
    # Hager-Zhang search can end on phi alone; multisite does here).
    built = []
    real_init = _opt._AcceptedProbeEval.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        built.append(self)

    monkeypatch.setattr(_opt._AcceptedProbeEval, "__init__", init)
    cfg = dataclasses.replace(
        _cfg(unit_cell, "warn", steps=1), gs_implicit_ad=False, gs_explicit_ad_steps=1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _opt.optimize_gs_ad(_heisenberg_gate(), _init(unit_cell), cfg)
    assert len(built) == 1
    assert built[0]._check_policy is True
    assert built[0]._enabled is False  # explicit probes are never reused
