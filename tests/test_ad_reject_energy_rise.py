"""A line-search accept whose converged energy rose above φ0 is rolled back.

The line search accepts α on its φ probe: a forward-only CTM warm-started
from the step's env.  A probe that stops on a CTM plateau can report a
decrease that the converged fixed point does not have (S5, 2026-10-29: the
probe saw E below φ0 = -0.5729735284; the next step's converged gradient
forward gave -0.5728248944).  With ``gs_reject_energy_rise`` (default on)
the next step compares its converged energy with the φ0 of the line search
that produced the point, and rolls back to ``best_params`` on a rise.

A reject rolls back to ``best_params`` with a cold env and no curvature
history, and the next line search is the retry.  The retry's α is capped at
half the rejected α, so it tests a nearer point instead of repeating the
rejected step; each further reject halves the cap again, until
``gs_stall_recovery_retries`` is spent (#1223).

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
    """Every line search 'accepts' an uphill step with a fake decrease.

    ``calls["caps"]`` records each search's ``(cap, accepted α)``: the HZ
    ``max_step``, or the Armijo ``alpha_max`` (None when uncapped).
    """
    calls.setdefault("caps", [])
    if method == "hager_zhang":

        def _hz(_phi, _dphi, phi0, _slope, **kwargs):
            calls["n"] += 1
            alpha = -0.5 * kwargs["alpha_init"]
            calls["caps"].append((kwargs["max_step"], alpha))
            return alpha, phi0 - 1.0, True

        monkeypatch.setattr(_ls_mod, "hager_zhang_line_search", _hz)
    else:

        def _bt(params, direction, grad, energy, loss_fn_fwd, **kw):
            calls["n"] += 1
            ratio = _opt._tree_dot(params, params) / _opt._tree_dot(
                direction, direction
            )
            step = -0.1 * math.sqrt(ratio)
            if kw.get("alpha_max") is not None:
                step = -0.5 * kw["alpha_max"]  # uphill, inside the cap
            calls["caps"].append((kw.get("alpha_max"), step))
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
    """Each false accept is rejected, and each retry is capped (#1223).

    Accept, reject, then the retry from ``best_params``, with its α capped
    at half the rejected α, accepts and rises too: RETRIES + 1 line searches
    and twice as many steps, then the budget ends the run.
    """
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, method, calls)
    history = _run(_config(unit_cell, method))
    energies = history["energies"]

    # Regime: every mocked accept really moved uphill (else the test is vacuous).
    for k in range(1, len(energies), 2):
        assert energies[k] > energies[k - 1] + 1e-9, (k, energies)
    assert calls["n"] == RETRIES + 1, (unit_cell, method, calls["n"], energies)
    assert len(energies) == 2 * (RETRIES + 1), (unit_cell, method, energies)
    assert history["stop_reason"] == "energy_rise_budget"
    # The step after each reject re-measures the best (first) point.
    for k in range(2, len(energies), 2):
        assert energies[k] == pytest.approx(energies[0], abs=1e-7)
    assert history["converged"] is False
    # The first search is uncapped (HZ: 2 alpha0; Armijo: None); each retry
    # is capped at half the α of the accept it retries.
    caps = calls["caps"]
    if method == "armijo":
        assert caps[0][0] is None, caps
    for (_, rejected), (cap, _) in zip(caps, caps[1:]):
        assert cap is not None and cap <= 0.5 * abs(rejected) * (1 + 1e-12), caps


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


def test_stop_helper_names_the_budget():
    stop = _opt._energy_rise_stop
    # Within the budget: roll back and retry (capped, #1223).
    assert stop(1, 3) is None
    assert stop(3, 3) is None
    assert stop(4, 3) == "energy_rise_budget"


def test_retry_alpha_cap_is_half_the_rejected_alpha():
    cap = _opt._retry_alpha_cap
    assert cap(0.4) == 0.2
    assert cap(-0.4) == 0.2  # the mocks below accept uphill (negative) α
    for bad in (None, 0.0, float("nan"), float("inf")):
        assert cap(bad) is None


def test_capped_max_step():
    m = _opt._capped_max_step
    assert m(0.3, None) == 0.6  # no cap: the uncapped search, unchanged
    assert m(0.3, 0.1) == 0.1
    assert m(0.3, 5.0) == 0.6
    # The search starts at half of it: exactly alpha0 without a cap.
    assert 0.5 * m(0.3, None) == 0.3


def test_the_stop_log_keeps_its_text(capsys):
    """The history holds the code; the verbose log keeps its text."""
    _opt._log_energy_rise_stop("energy_rise_budget", 4, -0.5, True)
    _opt._log_energy_rise_stop("energy_rise_budget", 4, -0.5, False)
    assert capsys.readouterr().out.splitlines() == [
        "[iPEPS-AD] energy-rise budget exhausted after 4 rejections, "
        "returning best E=-0.5000000000",
    ]


@pytest.mark.core
@pytest.mark.parametrize("retries", [1, RETRIES])
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_a_held_decrease_resets_the_reject_count(monkeypatch, unit_cell, retries):
    """Uphill, downhill, then uphill: the real decrease restarts the count.

    1 reject, its retry holds a real decrease, then rejects until the budget
    is spent: 4 line searches with ``retries=1`` and 6 with 3.  The budget
    counts CONSECUTIVE rejections: with ``retries=1``, a count kept across
    the held decrease ends the run at the next reject (3 line searches).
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
    expected = 2 + (retries + 1)
    assert calls["n"] == expected, (unit_cell, retries, calls["n"], energies)


@pytest.mark.core
@pytest.mark.parametrize(
    ("retries", "steps_a", "calls_a", "calls_b"),
    [pytest.param(1, 3, 2, 0, id="count")],
)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_guard_state_survives_checkpoint_resume(
    monkeypatch, tmp_path, unit_cell, retries, steps_a, calls_a, calls_b
):
    """A checkpoint written after a false accept carries the guard state.

    Phase A accepts (uphill) and rejects.  With 3 steps its retry then
    accepts (uphill), so a φ0 is pending; with 2 steps the run ends on the
    reject's rollback.  Phase B resumes and must end on its first reject:
    with one retry allowed, the reject of the pending accept (needs the
    saved φ0) exhausts the budget (needs the saved count), so phase B runs
    no line search.  The retry cap has its own test below.  (Multisite
    checkpoints since #1245.)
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


@pytest.mark.core
@pytest.mark.parametrize(
    "steps_a",
    [
        pytest.param(2, id="saved-cap"),  # phase A ends on the reject's rollback
        pytest.param(1, id="saved-alpha"),  # phase A ends on the pending accept
    ],
)
@pytest.mark.parametrize("unit_cell", UNIT_CELLS)
def test_the_retry_cap_survives_checkpoint_resume(
    monkeypatch, tmp_path, unit_cell, steps_a
):
    """Phase A accepts (uphill), and with 2 steps also rejects.  Phase B's
    first line search is the retry: it must carry the cap, half the rejected
    α (#1223).  ``saved-cap`` needs the saved cap; ``saved-alpha`` rejects
    in phase B and needs the saved α of the pending accept."""
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, "hager_zhang", calls)
    # The cap itself, not ``max_step``: after a resume ``2 alpha0`` can
    # already be below the cap (multisite), and then ``max_step`` does not
    # show it.
    caps = []
    real_cap = _opt._capped_max_step

    def _spy_cap(alpha0, cap):
        caps.append(cap)
        return real_cap(alpha0, cap)

    monkeypatch.setattr(_opt, "_capped_max_step", _spy_cap)
    common = dict(
        gs_checkpoint_path=str(tmp_path / f"ckpt_{unit_cell}"),
        gs_checkpoint_every=1,
    )
    _run(
        _config(
            unit_cell, "hager_zhang", gs_num_steps=steps_a, gs_resume=False, **common
        )
    )
    assert calls["n"] == 1, calls
    assert caps[0] is None, caps  # the first search is uncapped
    rejected = calls["caps"][0][1]

    caps.clear()
    _run(_config(unit_cell, "hager_zhang", gs_num_steps=3, gs_resume=True, **common))
    assert calls["n"] == 2, calls
    assert caps and caps[0] == 0.5 * abs(rejected), (caps, rejected)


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
    searches, not the RETRIES + 1 of a reject and its retries).
    """
    calls = {"n": 0}
    _patch_uphill_accept(monkeypatch, method, calls)
    monkeypatch.setattr(_opt, "_rise_chi", lambda _cfg, _envs: 1000)
    _run(_config(unit_cell, method))
    assert calls["n"] == RETRIES + 1, (unit_cell, method, calls["n"])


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


def test_armijo_first_step_respects_alpha_max():
    """The shared Armijo search starts at ``min(alpha0, alpha_max)`` (#1223)."""
    from tenax.algorithms._ipeps_optimize_shared import _backtracking_line_search

    params = jnp.ones(4)
    grad = jnp.ones(4)
    direction = -grad
    tried = []

    def loss(p):
        # Any trial is a sufficient decrease, so the first α is accepted.
        tried.append(p)
        return -100.0

    _, _, free = _backtracking_line_search(params, direction, grad, 0.0, loss)
    _, _, capped = _backtracking_line_search(
        params, direction, grad, 0.0, loss, alpha_max=1e-3
    )
    assert free > 1e-3, free  # premise: the uncapped first step is larger
    assert capped == 1e-3, capped
