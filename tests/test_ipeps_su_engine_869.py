"""Which simple-update engine ``ipeps()`` runs (#869).

The rewrite (``ipeps_su``) is the default; the legacy engine
(``ipeps_simple_update``) runs for ``su_engine="legacy"`` (deprecated) and for
fermionic states, which the rewrite cannot grade yet.  These tests spy on the
engine entry points: they test the routing, not the energies, which
``tests/test_ipeps_su.py`` and the benchmarks own.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

import tenax.algorithms.ipeps as ip
from tenax import CTMConfig, FPEPSConfig, ipeps, iPEPSConfig, spinless_fermion_gate
from tenax.algorithms._ctm_graded import is_fermionic
from tenax.algorithms.fermionic_ipeps import _build_initial_fpeps_tensor
from tenax.algorithms.ipeps import heisenberg_gate, heisenberg_u1sz_init_pair
from tenax.algorithms.ipeps_config import _su_warm_start_config

jax.config.update("jax_enable_x64", True)

_CTM = CTMConfig(chi=4, max_iter=5)


def _cfg(**kw) -> iPEPSConfig:
    kw.setdefault("max_bond_dim", 2)
    kw.setdefault("num_imaginary_steps", 4)
    kw.setdefault("dt", 0.05)
    return iPEPSConfig(ctm=_CTM, **kw)


class _Spy:
    """Record calls to the engine entry points of ``ipeps``'s namespace."""

    def __init__(self, monkeypatch):
        self.calls: list[str] = []
        for name in (
            "_su_evolve",
            "_simple_update_checkerboard_sweep",
        ):
            real = getattr(ip, name)

            def wrapped(*a, _real=real, _name=name, **k):
                self.calls.append(_name)
                return _real(*a, **k)

            monkeypatch.setattr(ip, name, wrapped)


def _no_deprecation(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return fn()


def test_the_default_runs_the_rewrite(monkeypatch):
    spy = _Spy(monkeypatch)
    _no_deprecation(
        lambda: ipeps(heisenberg_gate(), None, _cfg(), compute_energy=False)
    )
    assert spy.calls == ["_su_evolve"]


def test_a_supplied_pair_is_evolved_as_given(monkeypatch):
    """A warm start keeps its entanglement: the pair reaches the engine
    unchanged, not replaced by the Neel start."""
    seen = {}
    real = ip._su_evolve

    def capture(state, *a, **k):
        seen["state"] = state
        return real(state, *a, **k)

    monkeypatch.setattr(ip, "_su_evolve", capture)
    A, B = heisenberg_u1sz_init_pair(D=2, key=jax.random.PRNGKey(0))
    from tenax.algorithms.ipeps import heisenberg_gate_u1sz

    ipeps(heisenberg_gate_u1sz(), (A, B), _cfg(), compute_energy=False)
    for given, got in ((A, seen["state"].A), (B, seen["state"].B)):
        got = got.transpose(tuple(got.labels().index(x) for x in given.labels()))
        scale = float(given.norm())
        np.testing.assert_allclose(
            np.asarray(got.todense()) * scale, np.asarray(given.todense()), atol=1e-12
        )


@pytest.mark.parametrize("D", [2, 3])
def test_the_default_start_is_the_neel_product_state(D, monkeypatch):
    """What reaches ``_su_evolve`` from ``initial_peps=None`` is A = up and
    B = down, index 0 on every virtual leg."""
    seen = {}
    real = ip._su_evolve

    def capture(state, *a, **k):
        seen["state"] = state
        return real(state, *a, **k)

    monkeypatch.setattr(ip, "_su_evolve", capture)
    ipeps(heisenberg_gate(), None, _cfg(max_bond_dim=D), compute_energy=False)
    for t, phys in ((seen["state"].A, 0), (seen["state"].B, 1)):  # up, down
        assert t.labels() == ("u", "d", "l", "r", "phys")
        a = np.asarray(t.todense())
        want = np.zeros((D, D, D, D, 2))
        want[0, 0, 0, 0, phys] = 1.0
        np.testing.assert_allclose(a / np.linalg.norm(a), want, atol=1e-14)


def test_legacy_engine_is_deprecated_and_still_runs(monkeypatch):
    with pytest.warns(DeprecationWarning, match="su_engine='legacy'"):
        cfg = _cfg(su_engine="legacy")
    spy = _Spy(monkeypatch)
    ipeps(heisenberg_gate(), None, cfg, compute_energy=False)
    assert spy.calls == ["_simple_update_checkerboard_sweep"]


def test_independent_bond_lambdas_is_deprecated():
    with pytest.warns(DeprecationWarning, match="su_independent_bond_lambdas"):
        _cfg(su_independent_bond_lambdas=True)


def test_an_unknown_engine_is_refused():
    with pytest.raises(ValueError, match="su_engine"):
        _cfg(su_engine="shipped")


def test_a_fermionic_state_runs_the_legacy_engine_without_a_warning(monkeypatch):
    """The rewrite has no fermionic grading: the graded legacy update runs,
    and the user is not told to move off an engine they did not choose."""
    fc = FPEPSConfig(D=2, t=1.0, V=1.0, mu=2.0, dt=0.05, num_imaginary_steps=2)
    A = _build_initial_fpeps_tensor(fc, jax.random.PRNGKey(1))
    B = _build_initial_fpeps_tensor(fc, jax.random.PRNGKey(2))
    assert is_fermionic(A) and is_fermionic(B)  # the regime
    spy = _Spy(monkeypatch)
    _, (A2, B2), _ = _no_deprecation(
        lambda: ipeps(spinless_fermion_gate(fc), (A, B), _cfg(), compute_energy=False)
    )
    assert spy.calls == ["_simple_update_checkerboard_sweep"]
    assert is_fermionic(A2) and is_fermionic(B2)


@pytest.mark.parametrize("steps, ok", [(4, True), (8, True), (6, False), (0, False)])
def test_a_supplied_pair_is_resized_only_over_whole_cycles(steps, ok):
    """The rewrite re-dimensions a pair over whole four-bond cycles (#897);
    otherwise the #890 check refuses it up front."""
    A, B = heisenberg_u1sz_init_pair(D=3, key=jax.random.PRNGKey(0))
    from tenax.algorithms.ipeps import heisenberg_gate_u1sz

    cfg = _cfg(max_bond_dim=2, num_imaginary_steps=steps)
    if ok:
        _, (A2, B2), _ = ipeps(
            heisenberg_gate_u1sz(), (A, B), cfg, compute_energy=False
        )
        for t in (A2, B2):
            labels = t.labels()
            assert {t.indices[labels.index(x)].dim for x in "udlr"} == {2}
    else:
        with pytest.raises(ValueError, match="#890"):
            ipeps(heisenberg_gate_u1sz(), (A, B), cfg, compute_energy=False)


def test_the_warm_start_config_forwards_the_engine_quietly():
    """The optimizers' SU warm start forwards ``su_engine``; the caller's own
    config already warned, so the copy must not warn again."""
    cfg = _no_deprecation(
        lambda: _su_warm_start_config(
            max_bond_dim=2, su_engine="legacy", su_independent_bond_lambdas=True
        )
    )
    assert cfg.su_engine == "legacy" and cfg.su_independent_bond_lambdas


def test_a_rotated_gate_starts_from_its_own_neel_state(monkeypatch):
    """The 1-site optimizers pass a sublattice-rotated gate.  There the
    lab-frame Neel pair is the ferromagnet, an eigenstate the evolution never
    leaves (E = +0.5): the start reads the frame from the gate."""
    from tenax import sublattice_rotate_gate

    seen = {}
    real = ip._su_evolve

    def capture(state, *a, **k):
        seen["state"] = state
        return real(state, *a, **k)

    monkeypatch.setattr(ip, "_su_evolve", capture)
    H = sublattice_rotate_gate(heisenberg_gate())
    ipeps(H, None, _cfg(), compute_energy=False)
    for t in (seen["state"].A, seen["state"].B):
        a = np.asarray(t.todense())
        assert abs(a[0, 0, 0, 0, 0]) > 0 and np.count_nonzero(a) == 1
