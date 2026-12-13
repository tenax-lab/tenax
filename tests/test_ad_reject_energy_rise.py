"""A line-search accept whose converged energy rose above φ0 is rolled back.

The line search accepts α on its φ probe: a forward-only CTM warm-started
from the step's env.  A probe that stops on a CTM plateau can report a
decrease that the converged fixed point does not have (S5, 2026-10-29: the
probe saw E below φ0 = -0.5729735284; the next step's converged gradient
forward gave -0.5728248944).  With ``gs_reject_energy_rise`` (default on)
the next step compares its converged energy with the φ0 of the line search
that produced the point, and rolls back to ``best_params`` on a rise.

A reject rolls back to ``best_params`` with a cold env and no curvature
history, and the next line search is the retry.  If the retry's accept rises
too, the run stops: a further rollback restores the same start, so the next
retry would repeat this one (#1220).

A rise counts only above ``_energy_rise_threshold``: ``conv_tol`` (the larger
of the tolerances in force at the accept and at the check), never below the
1e-12 stall noise floor.  Two converged CTMs at one point give energies up to
0.071 × ``conv_tol`` apart (#1224), so a smaller rise is CTM noise.

The tests mock the line search to "accept" a step taken UPHILL (negative α
along a descent direction) with a fake decrease, so every accepted point is
a false accept.  They test the mechanism, not convergence: D=2, χ=4.
"""

from __future__ import annotations

import math
import warnings

import jax.numpy as jnp
import pytest

import tenax.algorithms._line_search as _ls_mod
import tenax.algorithms.ipeps_optimize as _opt
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

RETRIES = 3
NUM_STEPS = 12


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


def _config(unit_cell, method, **overrides):
    kw = dict(
        unit_cell=_unit_cell(unit_cell),
        max_bond_dim=2,
        # The fake uphill accepts drive the state where the CTM can cycle
        # (multisite-armijo, flag off: step multiplier -0.99 at step 11).  The
        # gradient-forward policy (#1059 site 1, multisite since #1228) would
        # reset there and cost a step; it is not under test here, so it warns.
        ctm=CTMConfig(chi=4, on_unconverged="warn"),
        su_init=False,
        gs_num_steps=NUM_STEPS,
        gs_line_search_method=method,
        gs_stall_recovery="reset",
        gs_stall_recovery_retries=RETRIES,
        # Never converge on dE/|g|: the run length is the observable.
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


def _patch_uphill_accept(monkeypatch, method, calls):
    """Every line search 'accepts' an uphill step with a fake decrease."""
    if method == "hager_zhang":

        def _hz(_phi, _dphi, phi0, _slope, **kwargs):
            calls["n"] += 1
            return -0.5 * kwargs["alpha_init"], phi0 - 1.0, True

        monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    else:

        def _bt(params, direction, grad, energy, loss_fn_fwd, **_kw):
            calls["n"] += 1
            ratio = _opt._tree_dot(params, params) / _opt._tree_dot(
                direction, direction
            )
            step = -0.1 * math.sqrt(ratio)
            new = _opt._normalize_params(
                _opt._tree_add(params, _opt._tree_scale(direction, step))
            )
            return new, energy - 1.0, step

        monkeypatch.setattr(_opt, "_backtracking_line_search", _bt)


_LOG_REJECT = _opt._log_energy_rise_reject


def _spy_rejects(monkeypatch):
    """Record ``(step, rise)`` of every reject; ``step`` is 0-based."""
    rejects = []

    def _spy(tag, step, num_steps, phi0, energy, *args, **kwargs):
        rejects.append((step, energy - phi0))
        return _LOG_REJECT(tag, step, num_steps, phi0, energy, *args, **kwargs)

    monkeypatch.setattr(_opt, "_log_energy_rise_reject", _spy)
    return rejects


UNIT_CELLS = ["1x1", "2site", "multisite"]
METHODS = ["hager_zhang", "armijo"]


@pytest.mark.core
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_false_accept_is_rolled_back(monkeypatch, unit_cell, method):
    """Each false accept is rejected; a rise on the retry ends the run (#1220).

    Accept, reject, then the retry from ``best_params`` accepts and rises
    too: 2 line searches and 4 steps, not the RETRIES + 1 the budget allows.
    """
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, method, calls)
    history = _run(_config(unit_cell, method))
    energies = history["energies"]

    # Regime: both mocked accepts really moved uphill (else the test is vacuous).
    assert energies[1] > energies[0] + 1e-9, energies
    assert energies[3] > energies[2] + 1e-9, energies
    assert calls["n"] == 2, (unit_cell, method, calls["n"], energies)
    assert len(energies) == 4, (unit_cell, method, energies)
    # The step after the reject re-measures the best (first) point.
    assert energies[2] == pytest.approx(energies[0], abs=1e-7)
    assert history["converged"] is False


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_zero_budget_stops_at_the_first_reject(monkeypatch, unit_cell):
    """``gs_stall_recovery_retries=0`` allows no retry: the budget still caps."""
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, "hager_zhang", calls)
    history = _run(_config(unit_cell, "hager_zhang", gs_stall_recovery_retries=0))
    assert calls["n"] == 1, (unit_cell, calls["n"])
    assert len(history["energies"]) == 2, (unit_cell, history["energies"])


@pytest.mark.core
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_flag_off_keeps_the_false_accept(monkeypatch, unit_cell, method):
    """``gs_reject_energy_rise=False`` keeps the old behaviour."""
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, method, calls)
    history = _run(_config(unit_cell, method, gs_reject_energy_rise=False))
    energies = history["energies"]

    assert calls["n"] == NUM_STEPS, (unit_cell, method, calls["n"])
    assert len(energies) == NUM_STEPS
    assert energies[-1] > energies[0] + 1e-9


def test_helper_flags_a_rise():
    assert _opt._accepted_step_rose(-0.5, (-0.6, 4), chi=4, rolled_back=False)


def test_helper_ignores_noise_and_decrease():
    """A rise within the threshold is CTM noise (#1224); a decrease is none."""
    tol = 1e-8
    pending = (-0.6, 4, tol)
    assert not _opt._accepted_step_rose(
        -0.6 + 0.5 * tol, pending, chi=4, rolled_back=False, threshold=tol
    )
    assert _opt._accepted_step_rose(
        -0.6 + 2 * tol, pending, chi=4, rolled_back=False, threshold=tol
    )
    assert not _opt._accepted_step_rose(
        -0.7, pending, chi=4, rolled_back=False, threshold=tol
    )


def test_threshold_is_the_larger_conv_tol():
    """The two energies were converged at the tolerances in force at the
    accept and at the check, so the larger one sets the threshold (#1224)."""
    threshold = _opt._energy_rise_threshold
    floor = _opt._STALL_NOISE_FLOOR
    assert threshold((-0.6, 4, 1e-8), 1e-8) == 1e-8
    assert threshold((-0.6, 4, 1e-6), 1e-8) == 1e-6
    assert threshold((-0.6, 4, 1e-8), 1e-6) == 1e-6
    # A φ0 checkpointed before #1224 is ``(φ0, χ)``: the check's tolerance.
    assert threshold((-0.6, 4), 1e-8) == 1e-8
    # Never below the stall noise floor, and the floor when nothing is known.
    assert threshold((-0.6, 4, 1e-14), 1e-15) == floor
    assert threshold((-0.6, 4), None) == floor
    assert threshold(None, None) == floor


def test_the_reject_log_names_the_threshold(capsys):
    _opt._log_energy_rise_reject(
        "1site-tensor", 1, 12, -0.6, -0.5, 1, 3, True, threshold=1e-8
    )
    assert capsys.readouterr().out.splitlines() == [
        "[iPEPS-AD:1site-tensor] step 2/12 energy rose after an accepted line "
        "search: phi0=-0.6000000000 -> E=-0.5000000000 (+1.000e-01 > threshold "
        "1.0e-08); rollback to best, clear history (reject 1/4)",
    ]


def test_helper_skips_without_a_comparable_phi0():
    # No accepted line search pending.
    assert not _opt._accepted_step_rose(-0.5, None, chi=4, rolled_back=False)
    # A rollback since the accept: the point is best_params, not the trial.
    assert not _opt._accepted_step_rose(-0.5, (-0.6, 4), chi=4, rolled_back=True)
    # chi changed since the accept: the energies are not comparable.
    assert not _opt._accepted_step_rose(-0.5, (-0.6, 4), chi=6, rolled_back=False)
    # Non-finite energies are never a rise.
    assert not _opt._accepted_step_rose(
        float("inf"), (-0.6, 4), chi=4, rolled_back=False
    )


def test_stop_helper_names_the_budget_then_the_retry():
    stop = _opt._energy_rise_stop
    # Within the budget and not on the retry: roll back and retry.
    assert stop(1, 3, on_retry=False) is None
    assert stop(4, 3, on_retry=False) == "energy_rise_budget"
    # A reject of the retry ends the run within the budget (#1220).
    assert stop(2, 3, on_retry=True) == "energy_rise_retry"
    # Both apply: the budget is named, as before #1220.
    assert stop(2, 1, on_retry=True) == "energy_rise_budget"


def test_the_stop_log_keeps_its_text(capsys):
    """The history holds the code; the verbose log keeps the #1220 text."""
    _opt._log_energy_rise_stop("energy_rise_budget", 4, -0.5, True)
    _opt._log_energy_rise_stop("energy_rise_retry", 2, -0.5, True)
    _opt._log_energy_rise_stop("energy_rise_retry", 2, -0.5, False)
    assert capsys.readouterr().out.splitlines() == [
        "[iPEPS-AD] energy-rise budget exhausted after 4 rejections, "
        "returning best E=-0.5000000000",
        "[iPEPS-AD] energy rose again on the retry from best_params; a further "
        "retry repeats it, returning best E=-0.5000000000",
    ]


@pytest.mark.core
@pytest.mark.parametrize("retries", [1, RETRIES])
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_held_decrease_resets_the_reject_count(monkeypatch, unit_cell, retries):
    """Uphill, downhill, then uphill: the real decrease restarts the count.

    1 reject, its retry holds a real decrease, then 1 reject and a rise on
    its retry: 4 line searches for both budgets.  The budget counts
    CONSECUTIVE rejections: with ``retries=1``, a count kept across the held
    decrease ends the run at the next reject (3 line searches).  The retry
    status (#1220) belongs to the one line search after a reject: kept past
    the held decrease, it ends the run at the next reject (3 line searches).
    """
    calls = {"n": 0}

    def _hz(_phi, _dphi, phi0, _slope, **kwargs):
        calls["n"] += 1
        sign = 0.2 if calls["n"] == 2 else -0.5  # call 2 steps downhill
        return sign * kwargs["alpha_init"], phi0 - 1.0, True

    monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    history = _run(
        _config(
            unit_cell,
            "hager_zhang",
            gs_num_steps=20,
            gs_stall_recovery_retries=retries,
        )
    )
    energies = history["energies"]

    # Regime: step 1 rose (rejected), step 3 held a real decrease.
    assert energies[1] > energies[0] + 1e-9, energies[:4]
    assert energies[3] < energies[2] - 1e-9, energies[:4]
    assert calls["n"] == 4, (unit_cell, retries, calls["n"], energies)


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_stage_advance_ends_the_retry_status(monkeypatch, unit_cell):
    """The retry step converges and the χ schedule moves on: no retry left.

    The retry status belongs to the step right after a reject's rollback.
    Here that step converges, so the in-loop χ schedule (#455) advances
    before its line search runs, and the next stage's first accept is a new
    attempt.  Its reject must roll back and retry (3 line searches, 3
    rejects), not end the run and the rest of the schedule (2 and 2).
    """
    calls, rejects, bumps = {"n": 0}, {"n": 0}, []
    _patch_uphill_accept(monkeypatch, "hager_zhang", calls)
    log_reject = _opt._log_energy_rise_reject
    advance = _opt._advance_chi_stage_if_due

    def _count_reject(*args, **kwargs):
        rejects["n"] += 1
        return log_reject(*args, **kwargs)

    def _converged(_config, delta_energy, _grad_norm):
        # Only at the re-measure after the first rollback (dE is inf there).
        return rejects["n"] == 1 and math.isinf(delta_energy)

    def _spy_advance(*args, **kwargs):
        out = advance(*args, **kwargs)
        bumps.append(out[3])  # bump_fired
        return out

    monkeypatch.setattr(_opt, "_log_energy_rise_reject", _count_reject)
    monkeypatch.setattr(_opt, "_converged_outer", _converged)
    monkeypatch.setattr(_opt, "_advance_chi_stage_if_due", _spy_advance)
    _run(_config(unit_cell, "hager_zhang", gs_chi_schedule_steps=[(4, 50), (6, 50)]))

    # Regime: one χ bump, at the converged retry step.
    assert bumps.count(True) == 1, (unit_cell, bumps)
    assert calls["n"] == 3, (unit_cell, calls["n"], rejects["n"])
    assert rejects["n"] == 3, (unit_cell, calls["n"], rejects["n"])


@pytest.mark.core
@pytest.mark.parametrize(
    ("retries", "steps_a", "calls_a", "calls_b"),
    [
        pytest.param(1, 3, 2, 0, id="count"),
        pytest.param(RETRIES, 3, 2, 0, id="pending-retry"),
        pytest.param(RETRIES, 2, 1, 1, id="next-retry"),
    ],
)
@pytest.mark.parametrize("unit_cell", ["1x1", "2site"])
def test_guard_state_survives_checkpoint_resume(
    monkeypatch, tmp_path, unit_cell, retries, steps_a, calls_a, calls_b
):
    """A checkpoint written after a false accept carries the guard state.

    Phase A accepts (uphill) and rejects.  With 3 steps its retry then
    accepts (uphill), so a φ0 is pending; with 2 steps the run ends on the
    reject's rollback.  Phase B resumes and must end on its first reject:

    - ``count`` (one retry allowed): the reject of the pending accept (needs
      the saved φ0) exhausts the budget (needs the saved count), so phase B
      runs no line search;
    - ``pending-retry``: that reject is a reject of the retry (needs the
      saved retry status of the pending accept, #1220): no line search;
    - ``next-retry``: phase B's first line search is the retry (needs the
      saved retry status of the next line search, #1220), so its reject
      ends the run after 1 line search, not 2.

    (Multisite has no checkpointing.)
    """
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, "hager_zhang", calls)
    common = dict(
        gs_stall_recovery_retries=retries,
        gs_checkpoint_path=str(tmp_path / f"ckpt_{unit_cell}"),
        gs_checkpoint_every=1,
    )

    _run(
        _config(
            unit_cell, "hager_zhang", gs_num_steps=steps_a, gs_resume=False, **common
        )
    )
    assert calls["n"] == calls_a, f"phase A ran {calls['n']} line searches"

    calls["n"] = 0
    _run(_config(unit_cell, "hager_zhang", gs_num_steps=8, gs_resume=True, **common))
    assert calls["n"] == calls_b, (
        f"{unit_cell}: the resumed run ran {calls['n']} line searches, not "
        f"{calls_b} -- the guard state was not checkpointed/restored"
    )


def test_rise_chi_reads_the_env_under_in_ctm_growth():
    """With in-CTM growth the env's chi, not the nominal ``ctm_cfg.chi``."""
    from types import SimpleNamespace

    def env(chi):  # ``_env_chi`` reads the first corner's leading dimension
        corner = SimpleNamespace(todense=lambda: jnp.zeros((chi, chi)))
        return {(0, 0): SimpleNamespace(C1=corner)}

    grow = SimpleNamespace(chi=4, ctmrg_heuristic_increase_chi=True)
    fixed = SimpleNamespace(chi=4, ctmrg_heuristic_increase_chi=False)
    assert _opt._rise_chi(grow, env(6)) == 6
    assert _opt._rise_chi(fixed, env(6)) == 4
    # No env, or one whose chi cannot be read: unknown, which disarms the check.
    assert _opt._rise_chi(grow, None) is None
    assert _opt._rise_chi(grow, {(0, 0): object()}) is None
    assert not _opt._accepted_step_rose(-0.5, (-0.6, None), chi=None, rolled_back=False)


@pytest.mark.core
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_in_ctm_chi_growth_disarms_the_check(monkeypatch, unit_cell, method):
    """The env chi grows between the accept and the check: no reject.

    The values start far above the nominal chi=4, so a site that still keys
    on ``ctm_cfg.chi`` never matches one that reads ``_rise_chi``.
    """
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, method, calls)
    grown = iter(range(1000, 10_000))
    monkeypatch.setattr(_opt, "_rise_chi", lambda _cfg, _envs: next(grown))
    _run(_config(unit_cell, method))
    assert calls["n"] == NUM_STEPS, (unit_cell, method, calls["n"])


@pytest.mark.core
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_steady_env_chi_off_nominal_still_rejects(monkeypatch, unit_cell, method):
    """The env chi (1000) is not ``ctm_cfg.chi`` (4) but does not change.

    Both the accept and the check must key on ``_rise_chi``; a site that
    keys on the nominal chi would disarm every check (NUM_STEPS line
    searches, not the 2 of a reject and a reject of its retry).
    """
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, method, calls)
    monkeypatch.setattr(_opt, "_rise_chi", lambda _cfg, _envs: 1000)
    _run(_config(unit_cell, method))
    assert calls["n"] == 2, (unit_cell, method, calls["n"])


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_each_loop_rejects_above_the_threshold_only(monkeypatch, unit_cell):
    """Each loop compares the rise with ``_RISE_NOISE_PER_CONV_TOL × conv_tol``.

    The mock's first rise (0.04 to 0.2) is far above the default threshold,
    1e-8.  Scaling the factor puts the threshold at twice that rise, where the
    step is kept, and at half of it, where it is rejected.  A loop that
    compares with the 1e-12 floor (the rule before #1224) fails the first; a
    threshold off by a factor of 2 fails one of the two.
    """
    conv_tol = _config(unit_cell, "hager_zhang").ctm.conv_tol
    _patch_uphill_accept(monkeypatch, "hager_zhang", {"n": 0})
    first = _run(_config(unit_cell, "hager_zhang"))["energies"]
    rise = first[1] - first[0]
    assert rise > 1e3 * conv_tol, rise  # regime: the default threshold rejects it

    for scale, kept in ((2.0, True), (0.5, False)):
        rejects = _spy_rejects(monkeypatch)
        monkeypatch.setattr(_opt, "_RISE_NOISE_PER_CONV_TOL", scale * rise / conv_tol)
        energies = _run(_config(unit_cell, "hager_zhang"))["energies"]
        # The factor acts only at the check: the first rise does not change.
        assert energies[1] - energies[0] == pytest.approx(rise, rel=1e-9)
        # The first check is at step 1 (0-based).
        assert (1 in dict(rejects)) is not kept, (unit_cell, scale, rejects)


@pytest.mark.core
@pytest.mark.parametrize(
    ("tol_accept", "tol_check"),
    [(1e-6, 1e-9), (1e-9, 1e-6)],
    ids=["tightens", "loosens"],
)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_larger_tolerance_sets_the_threshold(
    monkeypatch, unit_cell, method, tol_accept, tol_check
):
    """``gs_ctm_conv_tol_schedule`` changes ``conv_tol`` between an accept
    (step 0) and its check (step 1): the larger tolerance applies.

    With the factor at 1e6 the threshold is 1.0 at 1e-6 and 1e-3 at 1e-9, and
    the mock's first rise lies in between, so the step is kept.  An accept
    that does not record its tolerance fails ``tightens``; a check that does
    not pass its own fails ``loosens``.
    """
    rejects = _spy_rejects(monkeypatch)
    _patch_uphill_accept(monkeypatch, method, {"n": 0})
    monkeypatch.setattr(_opt, "_RISE_NOISE_PER_CONV_TOL", 1e6)
    # Of NUM_STEPS=12 steps, step 0 is at fraction 0 and step 1 at 0.083.
    schedule = [(0.0, tol_accept), (0.05, tol_check)]
    history = _run(_config(unit_cell, method, gs_ctm_conv_tol_schedule=schedule))
    energies = history["energies"]
    rise = energies[1] - energies[0]
    assert 1e-3 < rise < 1.0, rise  # regime: between the two thresholds
    assert 1 not in dict(rejects), (unit_cell, method, rejects)


@pytest.mark.core
@pytest.mark.parametrize("unit_cell", ["1x1", "2site"])
def test_the_recorded_tolerance_survives_checkpoint_resume(
    monkeypatch, tmp_path, unit_cell
):
    """A φ0 checkpointed with its tolerance keeps it on resume (#1224).

    Phase A accepts once at ``conv_tol=1e-6`` and stops.  Phase B resumes at
    ``conv_tol=1e-9``, twice from copies of that checkpoint.  With the factor
    at 1e6 the recorded 1e-6 sets a threshold of 1.0, and the mock's rise is
    kept; a checkpoint that lost it would leave 1e-3, and a reject.  The
    control, with the factor at 1, rejects at that check: the φ0 was restored
    and the rise lies between 1e-3 and 1.0.

    (Multisite has no checkpointing.)
    """
    import shutil

    _patch_uphill_accept(monkeypatch, "hager_zhang", {"n": 0})

    def phase(steps, tol, path, *, resume):
        _run(
            _config(
                unit_cell,
                "hager_zhang",
                gs_num_steps=steps,
                gs_resume=resume,
                gs_ctm_conv_tol_schedule=[(0.0, tol)],
                gs_checkpoint_path=str(path),
                gs_checkpoint_every=1,
            )
        )

    phase(1, 1e-6, tmp_path / "a", resume=False)
    shutil.copytree(tmp_path / "a", tmp_path / "control")

    rejects = _spy_rejects(monkeypatch)
    monkeypatch.setattr(_opt, "_RISE_NOISE_PER_CONV_TOL", 1.0)
    phase(3, 1e-9, tmp_path / "control", resume=True)
    assert 1e-3 < dict(rejects).get(1, 0.0) < 1.0, (unit_cell, rejects)

    rejects = _spy_rejects(monkeypatch)
    monkeypatch.setattr(_opt, "_RISE_NOISE_PER_CONV_TOL", 1e6)
    phase(3, 1e-9, tmp_path / "a", resume=True)
    assert 1 not in dict(rejects), (unit_cell, rejects)
