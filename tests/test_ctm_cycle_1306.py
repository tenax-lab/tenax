"""The forward CTM loop stops and warns on a period-2 orbit (#1306, defect 2).

Mechanism tests on synthetic maps, as in ``test_ctm_anderson_1264``.  The
measured case is the #1306 fermionic t-V state at chi=8: the jitted sweep
has an exact period-2 orbit (output n and n+2 agree to 1e-12, n and n+1
differ by 0.42), and before this fix the loop spent its whole budget on it
without a warning.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import pytest

from tenax.algorithms._ctm_loop_core import _CYCLE_CONFIRM, _run_ctm_loop_with_bump

COORDS = [(0, 0), (1, 0)]
X_STAR = {
    c: {
        "C": jnp.array([1.0, -0.5, 0.25]) + k,
        "T": jnp.array([[0.3, 0.7], [-1.0, 2.0]]),
    }
    for k, c in enumerate(COORDS)
}


def _linear_step(lam):
    def step(site_tensors, envs, **_):
        new = {
            c: jax.tree.map(lambda x, s: s + lam * (x - s), envs[c], X_STAR[c])
            for c in envs
        }
        return new, jnp.asarray(0.0), jnp.asarray(0.0)

    return step


def _start(eps=0.1):
    return {
        c: jax.tree.map(lambda s: s + eps * jnp.ones_like(s), X_STAR[c]) for c in COORDS
    }


def _run(step, *, margin_fn=None, plateau_patience=None, max_iter=100):
    return _run_ctm_loop_with_bump(
        step,
        {},
        _start(),
        chi_current=4,
        chi_max=None,
        bump_enabled=False,
        bump_threshold=1e-6,
        bump_step_size=2,
        projector_method="svd",
        renormalize=False,
        projector_backward="auto",
        gauge_fix_fn=lambda new, _old: new,
        max_iter=max_iter,
        min_iter=0,
        conv_tol=1e-10,
        conv_method="elementwise",
        plateau_patience=plateau_patience,
        cycle_margin_fn=margin_fn,
    )


def _cycle_warnings(w):
    return [x for x in w if "period-2" in str(x.message)]


def test_an_exact_two_cycle_stops_the_loop_and_warns_with_the_margin():
    seen = []

    def margin(envs, chi):
        seen.append(chi)
        return 6.2e-6

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(-1.0), margin_fn=margin)
    assert not out.converged
    assert out.stop_reason == "cycle"
    # Two sweeps fill the history, then ``_CYCLE_CONFIRM`` sweeps confirm.
    assert out.iterations <= _CYCLE_CONFIRM + 3
    (msg,) = [str(x.message) for x in _cycle_warnings(w)]
    assert "6.2e-06" in msg
    assert "stop_reason='cycle'" in msg
    assert seen == [4]


def test_the_warning_says_when_no_margin_is_measured():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(-1.0))
    assert out.stop_reason == "cycle"
    (msg,) = [str(x.message) for x in _cycle_warnings(w)]
    assert "not measured" in msg


def test_the_cycle_check_runs_before_the_plateau_bail():
    # A constant residual is also a plateau; the cycle is named first.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(-1.0), plateau_patience=_CYCLE_CONFIRM + 1)
    assert out.stop_reason == "cycle"
    assert _cycle_warnings(w)


@pytest.mark.parametrize("lam", [-0.5, -0.9, 0.9])
def test_a_contraction_converges_without_a_cycle(lam):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(lam), max_iter=400)
    assert out.converged
    assert out.stop_reason == "converged"
    assert not _cycle_warnings(w)


def test_an_expanding_two_state_mode_is_not_a_cycle():
    # Output n and n+2 move apart: no period-2 orbit, the budget decides.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(-1.2), max_iter=30)
    assert not out.converged
    assert out.stop_reason == "max_iter"
    assert not _cycle_warnings(w)


def test_the_plateau_bail_names_itself():
    # An exact fixed point of a different map: residual 0.1 forever, no cycle.
    def stuck(site_tensors, envs, **_):
        new = {c: jax.tree.map(lambda x: x + 0.1, envs[c]) for c in envs}
        return new, jnp.asarray(0.0), jnp.asarray(0.0)

    out = _run(stuck, plateau_patience=3)
    assert out.stop_reason == "plateau"


def test_a_slow_alternating_contraction_is_not_a_cycle():
    # lam = -0.995: outputs two sweeps apart differ by 1% of consecutive ones,
    # far above conv_tol.  Not an orbit that repeats to the tolerance.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(-0.995), max_iter=40)
    assert out.stop_reason == "max_iter"
    assert not _cycle_warnings(w)


def test_isolated_cycle_like_sweeps_do_not_add_up():
    # Scripted outputs: a two-state flip plus a drift that steps every third
    # sweep, so n and n-2 agree on one sweep in three, never twice in a row.
    calls = []

    def scripted(site_tensors, envs, **_):
        k = len(calls)
        calls.append(k)
        shift = 0.1 * (-1) ** k + 1e-3 * (k // 3)
        new = {c: jax.tree.map(lambda s: s + shift, X_STAR[c]) for c in envs}
        return new, jnp.asarray(0.0), jnp.asarray(0.0)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(scripted, max_iter=30)
    assert out.stop_reason == "max_iter"
    assert not _cycle_warnings(w)


def test_a_dense_copy_does_not_poison_the_probe_capability_cache():
    # The cycle check asks ``_probe_can_certify`` on every python-loop call,
    # dense ones too.  A dense copy shares the symmetric state's indices, so
    # the cache key must hold the tensor type, or the dense ``False`` sticks
    # to the symmetric state (it broke the #1098 end-of-call tests).
    from tenax import DenseTensor
    from tenax.algorithms._ctm_python_loop import (
        _PROBE_CAPABLE_CACHE,
        _probe_can_certify,
    )
    from tenax.algorithms.ipeps import heisenberg_u1sz_init_pair

    A, B = heisenberg_u1sz_init_pair(D=2, key=jax.random.PRNGKey(0))
    sym = {(0, 0): A, (1, 0): B}
    dense = {c: DenseTensor(t.todense(), t.indices) for c, t in sym.items()}
    assert all(dense[c].indices == sym[c].indices for c in sym)
    _PROBE_CAPABLE_CACHE.clear()
    assert not _probe_can_certify(dense, "2x2")
    assert _probe_can_certify(sym, "2x2")


def test_a_slow_alternating_contraction_that_fits_the_budget_converges():
    # Codex on #1309: lam = -0.995 met the cycle conditions at sweep 3220
    # (residual 2e-8) and converges at sweep 4274.  It fits the budget, so the
    # loop runs on.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run(_linear_step(-0.995), max_iter=5000)
    assert out.converged
    assert out.stop_reason == "converged"
    assert not _cycle_warnings(w)


def test_a_cycle_with_a_drift_below_eps_still_stops():
    # Codex on #1309: (x, y) -> (-x, y / 2) from (0.1, 1e-20).  The two-sweep
    # drift is far below eps relative to the residual; 1 - d2/d1 rounded to
    # 1.0 and the contraction estimate divided by log(1.0) = 0.
    def step(site_tensors, envs, **_):
        new = {c: {"x": -e["x"], "y": e["y"] / 2} for c, e in envs.items()}
        return new, jnp.asarray(0.0), jnp.asarray(0.0)

    start = {c: {"x": jnp.array([0.1]), "y": jnp.array([1e-20])} for c in COORDS}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = _run_ctm_loop_with_bump(
            step,
            {},
            start,
            chi_current=4,
            chi_max=None,
            bump_enabled=False,
            bump_threshold=1e-6,
            bump_step_size=2,
            projector_method="svd",
            renormalize=False,
            projector_backward="auto",
            gauge_fix_fn=lambda new, _old: new,
            max_iter=100,
            min_iter=0,
            conv_tol=1e-10,
            conv_method="elementwise",
            plateau_patience=None,
        )
    assert out.stop_reason == "cycle"
    assert _cycle_warnings(w)
