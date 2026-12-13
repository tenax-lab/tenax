"""#1084: the PESS optimizers apply ``on_unconverged`` to their CTM forwards.

``optimize_pess_ad`` and ``optimize_pess_3site_multisite_ad`` use a CTM
forward at four places: the initial energy, each step's gradient, the
line-search probes (φ and dφ) and, on multisite, the warm-start env refresh.
Until #1084 none of them was checked.  The stub losses below write a scripted
forward verdict into the implicit-AD diagnostics, as ``ctm_energy_implicit``
does, so each place can be driven converged or unconverged without a CTM.

An unconverged stub call returns a *bait* energy: lower than the true one,
with the gradient reversed and amplified (so a dφ taken there fails the Wolfe
curvature test).  A result that used an unconverged forward then shows up as
an energy that does not belong to the returned state.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms._ctm_energy_ad as _cea
import tenax.algorithms.pess_optimize as po
from tenax.algorithms._ctm_convergence_policy import (
    CTMConvergeInfo,
    CTMNotConvergedError,
    CTMNotConvergedWarning,
)
from tenax.algorithms._line_search import LineSearchAborted
from tenax.algorithms._pess_multisite_energy import kagome_3site_bond_gates
from tenax.algorithms.ipeps_config import CTMConfig
from tenax.algorithms.pess import IPESSState, kagome_xxz_pess_cg_gates

_BAIT = -0.5
_OPTIMIZERS = ("single", "multisite")


def _leaves(state):
    return [state.R_a, state.R_b, state.R_c, state.T_u, state.T_d, *state.lambdas]


def _energy(state):
    """A smooth stand-in for the PESS energy, minimal at zero tensors.

    The offset and measuring ``lambdas`` from 1 put the minimum along the
    first L-BFGS direction (unit length) near alpha = 1, inside the line
    search's reach, so its probes overshoot and step 1 calls dφ.
    """
    tensors = _leaves(state)[:5]
    return (
        100.0
        + sum(jnp.real(jnp.vdot(x, x)) for x in tensors)
        + sum(jnp.sum((lam - 1.0) ** 2) for lam in state.lambdas)
    )


class _Script:
    """Stub PESS loss whose CTM verdict is scripted per call.

    A call is ``"grad"`` when its leaves are JAX tracers (``value_and_grad``)
    and ``"plain"`` otherwise.  ``plain`` and ``grad`` hold the 1-based call
    numbers, counted per kind, whose forward did not converge.
    """

    def __init__(self, plain=(), grad=(), refresh=()):
        self.bad = {"plain": set(plain), "grad": set(grad), "refresh": set(refresh)}
        self.n = {"plain": 0, "grad": 0, "refresh": 0}
        self.log = []
        self.env_cache = None
        self.envs = []

    def loss(self, state):
        tracer = any(isinstance(x, jax.core.Tracer) for x in _leaves(state))
        kind = "grad" if tracer else "plain"
        self.n[kind] += 1
        ok = self.n[kind] not in self.bad[kind]
        self.log.append((kind, ok))
        _cea._F3_LAST_DIAGNOSTICS.update(
            forward_converged=ok,
            forward_iterations=7,
            forward_sv_diff=1e-12 if ok else 3e-4,
        )
        e = _energy(state)
        if ok:
            return e
        return _BAIT - e - 20.0 * (e - jax.lax.stop_gradient(e))

    def refresh(self, site_tensors, neighbors, **kwargs):
        self.n["refresh"] += 1
        k = self.n["refresh"]
        env = f"env{k}"
        self.envs.append(env)
        ok = k not in self.bad["refresh"]
        return env, CTMConvergeInfo(
            converged=ok, iterations=7, sv_diff=1e-12 if ok else 3e-4
        )


def _config(policy="raise"):
    return CTMConfig(chi=4, conv_tol=1e-10, on_unconverged=policy)


def _run(opt, script, monkeypatch, *, policy="raise", max_iter=1, ls="hager_zhang"):
    state = IPESSState.random(D=2, d=3, key=jax.random.PRNGKey(5))
    if opt == "single":
        monkeypatch.setattr(po, "build_pess_loss", lambda gates, config: script.loss)
        gates = kagome_xxz_pess_cg_gates(delta=1.0, d=3)
        return po.optimize_pess_ad(
            state,
            gates,
            _config(policy),
            max_iter=max_iter,
            line_search_method=ls,
        )

    def _build(bond_gates, config, *, env_cache=None):
        script.env_cache = env_cache
        return script.loss

    monkeypatch.setattr(po, "build_pess_loss_3site_multisite", _build)
    monkeypatch.setattr(po, "python_loop_ctm_converge", script.refresh)
    gates = kagome_3site_bond_gates(delta=1.0, d=3)
    return po.optimize_pess_3site_multisite_ad(
        state,
        gates,
        _config(policy),
        max_iter=max_iter,
        line_search_method=ls,
    )


# --- all converged ----------------------------------------------------------


@pytest.mark.parametrize("opt", _OPTIMIZERS)
@pytest.mark.parametrize("ls", ["hager_zhang", "armijo"])
def test_converged_run_is_silent_and_descends(opt, ls, monkeypatch):
    script = _Script()
    with warnings.catch_warnings():
        warnings.simplefilter("error", CTMNotConvergedWarning)
        state, energy = _run(opt, script, monkeypatch, max_iter=3, ls=ls)
    assert energy == pytest.approx(float(_energy(state)), rel=1e-12)
    assert all(ok for _, ok in script.log)


# --- gradient forward (site 1) ----------------------------------------------


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_unconverged_gradient_forward_raises(opt, monkeypatch):
    script = _Script(grad={1})
    with pytest.raises(CTMNotConvergedError) as exc:
        _run(opt, script, monkeypatch)
    assert exc.value.site == "gradient"
    assert exc.value.step == 1
    # Raised at the gradient: no line-search probe ran after it.
    assert script.log[-1] == ("grad", False)


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_unconverged_gradient_forward_warns(opt, monkeypatch):
    script = _Script(grad={1})
    with pytest.warns(CTMNotConvergedWarning, match=r"site=gradient, step 1\b"):
        _run(opt, script, monkeypatch, policy="warn")


# --- initial energy ---------------------------------------------------------


@pytest.mark.parametrize("opt", _OPTIMIZERS)
@pytest.mark.parametrize("max_iter", [0, 1])
def test_unconverged_initial_energy_raises(opt, max_iter, monkeypatch):
    script = _Script(plain={1})
    with pytest.raises(CTMNotConvergedError) as exc:
        _run(opt, script, monkeypatch, max_iter=max_iter)
    assert exc.value.site == "initial_energy"
    assert script.log == [("plain", False)]


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_unconverged_initial_energy_warns(opt, monkeypatch):
    script = _Script(plain={1})
    with pytest.warns(CTMNotConvergedWarning, match="site=initial_energy"):
        _run(opt, script, monkeypatch, policy="warn", max_iter=0)


# --- line-search φ probe (site 3) -------------------------------------------


@pytest.mark.parametrize("opt", _OPTIMIZERS)
@pytest.mark.parametrize("ls", ["hager_zhang", "armijo"])
def test_unconverged_phi_probe_is_rejected(opt, ls, monkeypatch):
    # The φ call whose point the all-converged search accepts: plain call 2
    # (the first probe) for Armijo, 5 for Hager-Zhang on both optimizers.  A
    # search that took the bait there returns the bait energy.
    n = 2 if ls == "armijo" else 5
    script = _Script(plain={n})
    with warnings.catch_warnings():
        warnings.simplefilter("error", CTMNotConvergedWarning)
        state, energy = _run(opt, script, monkeypatch, ls=ls)
    assert ("plain", False) in script.log
    assert energy == pytest.approx(float(_energy(state)), rel=1e-12)
    assert energy < float(_energy(IPESSState.random(2, 3, jax.random.PRNGKey(5))))


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_unconverged_phi_probe_warns(opt, monkeypatch):
    script = _Script(plain={2})
    with pytest.warns(CTMNotConvergedWarning, match="site=line_search"):
        _run(opt, script, monkeypatch, policy="warn")


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_warn_emits_one_line_search_warning_per_step(opt, monkeypatch):
    # Every φ probe after the initial energy is unconverged: one warning per
    # step, the rest counted by the run's warning scope.
    script = _Script(plain=set(range(2, 200)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(opt, script, monkeypatch, policy="warn", max_iter=2)
    sites = [
        str(w.message).split("(")[1].split(")")[0]
        for w in caught
        if issubclass(w.category, CTMNotConvergedWarning)
    ]
    # The probe message names no step; the scope dedupes per step anyway.
    assert sites.count("site=line_search") == 2
    assert sum(kind == "plain" and not ok for kind, ok in script.log) > 2


# --- line-search dφ probe (site 3) ------------------------------------------


def _first_dphi(opt, monkeypatch):
    """Grad call number of step 1's first dφ probe (all forwards converged)."""
    script = _Script()
    _run(opt, script, monkeypatch)
    grads = [i for i, (kind, _) in enumerate(script.log) if kind == "grad"]
    assert len(grads) >= 2, "regime: step 1's line search must call dφ"
    return 2


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_unconverged_dphi_probe_ends_the_line_search(opt, monkeypatch):
    n = _first_dphi(opt, monkeypatch)
    script = _Script(grad={n})
    with warnings.catch_warnings():
        warnings.simplefilter("error", CTMNotConvergedWarning)
        state, energy = _run(opt, script, monkeypatch)
    # The search ends at the rejected dφ: no probe follows it, and the result
    # is a converged φ point (or the start).
    assert script.log[-1] == ("grad", False)
    assert energy == pytest.approx(float(_energy(state)), rel=1e-12)


@pytest.mark.parametrize("opt", _OPTIMIZERS)
def test_unconverged_dphi_probe_warns(opt, monkeypatch):
    n = _first_dphi(opt, monkeypatch)
    script = _Script(grad={n})
    with pytest.warns(CTMNotConvergedWarning, match="site=line_search"):
        _run(opt, script, monkeypatch, policy="warn")


# --- the probe wrappers directly --------------------------------------------


def _verdict_loss(ok, value=1.25):
    def loss(p):
        _cea._F3_LAST_DIAGNOSTICS.update(
            forward_converged=ok, forward_iterations=7, forward_sv_diff=3e-4
        )
        return value

    return loss


def test_probes_raise_policy_rejects_unconverged():
    phi, dphi = po._line_search_probes(
        _verdict_loss(False), _verdict_loss(False, (1.25, "g")), _config("raise")
    )
    assert phi({}) == float("inf")
    with pytest.raises(LineSearchAborted):
        dphi({})


def test_probes_pass_converged_and_unverdicted_forwards():
    cfg = _config("raise")
    phi, dphi = po._line_search_probes(
        _verdict_loss(True), _verdict_loss(True, (1.25, "g")), cfg
    )
    assert phi({}) == 1.25
    assert dphi({}) == (1.25, "g")
    # No forward verdict written (no CTM ran): not rejected, as on iPEPS.
    phi, dphi = po._line_search_probes(lambda p: 2.5, lambda p: (2.5, "g"), cfg)
    assert phi({}) == 2.5
    assert dphi({}) == (2.5, "g")


def test_probes_do_not_read_a_stale_verdict():
    # An earlier forward left "unconverged"; a probe that runs no CTM must not
    # be judged by it.
    cfg = _config("raise")
    _verdict_loss(False)({})
    phi, dphi = po._line_search_probes(lambda p: 2.5, lambda p: (2.5, "g"), cfg)
    assert phi({}) == 2.5
    _verdict_loss(False)({})
    assert dphi({}) == (2.5, "g")


def test_probes_warn_policy_keeps_the_value():
    phi, dphi = po._line_search_probes(
        _verdict_loss(False), _verdict_loss(False, (1.25, "g")), _config("warn")
    )
    with pytest.warns(CTMNotConvergedWarning, match="site=line_search"):
        assert phi({}) == 1.25
    with pytest.warns(CTMNotConvergedWarning, match="site=line_search"):
        assert dphi({}) == (1.25, "g")


# --- multisite warm-start cache (site 2) ------------------------------------


def test_multisite_cache_keeps_converged_env_over_unconverged_refresh(monkeypatch):
    # Refresh 1 (initial, converged) caches env1; refresh 2 (after step 1)
    # does not converge, so env1 stays for step 2.
    script = _Script(refresh={2})
    with warnings.catch_warnings():
        warnings.simplefilter("error", CTMNotConvergedWarning)
        _run("multisite", script, monkeypatch, max_iter=1)
    assert script.envs[:2] == ["env1", "env2"]
    assert script.env_cache["envs"] == "env1"


def test_multisite_cache_takes_unconverged_env_on_a_cold_start(monkeypatch):
    script = _Script(refresh={1})
    _run("multisite", script, monkeypatch, max_iter=0)
    assert script.env_cache["envs"] == "env1"


def test_multisite_cache_refresh_warns_under_warn(monkeypatch):
    script = _Script(refresh={2})
    with pytest.warns(CTMNotConvergedWarning, match="site=env_cache"):
        _run("multisite", script, monkeypatch, policy="warn", max_iter=1)
    assert script.env_cache["envs"] == "env1"


# --- the real losses record a verdict ----------------------------------------


def _starved_config():
    return CTMConfig(
        chi=4,
        max_iter=2,
        min_iter=1,
        conv_tol=1e-14,
        projector_method="svd",
        forward_gauge="phase",
        ctm_conv_method="elementwise",
        chi_ramp=None,
    )


def test_real_single_site_loss_starved_ctm_raises():
    state = IPESSState.random(D=2, d=3, key=jax.random.PRNGKey(0))
    gates = kagome_xxz_pess_cg_gates(delta=1.0, d=3)
    # The policy owns the unconverged forward: no legacy #841 RuntimeWarning
    # from the forward ahead of the error.
    with warnings.catch_warnings(), pytest.raises(CTMNotConvergedError) as exc:
        warnings.simplefilter("error", RuntimeWarning)
        po.optimize_pess_ad(state, gates, _starved_config(), max_iter=1)
    assert exc.value.site == "initial_energy"
    assert exc.value.info.iterations == 2


def test_real_multisite_loss_starved_ctm_raises():
    state = IPESSState.random(D=2, d=3, key=jax.random.PRNGKey(0))
    gates = kagome_3site_bond_gates(delta=1.0, d=3)
    with warnings.catch_warnings(), pytest.raises(CTMNotConvergedError) as exc:
        warnings.simplefilter("error", RuntimeWarning)
        po.optimize_pess_3site_multisite_ad(state, gates, _starved_config(), max_iter=1)
    assert exc.value.site == "initial_energy"
    assert np.isfinite(exc.value.info.sv_diff)
