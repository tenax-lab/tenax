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


def _captured_start(monkeypatch, gate, **cfg):
    seen = {}
    real = ip._su_evolve

    def capture(state, *a, **k):
        seen["state"] = state
        return real(state, *a, **k)

    monkeypatch.setattr(ip, "_su_evolve", capture)
    ipeps(gate, None, _cfg(**cfg), compute_energy=False)
    return seen["state"]


def _phys_of_start(t, D):
    """The physical vector of a start site, checking it is index 0 on every
    virtual leg and zero elsewhere."""
    assert t.labels() == ("u", "d", "l", "r", "phys")
    a = np.asarray(t.todense())
    rest = a.copy()
    rest[0, 0, 0, 0, :] = 0.0
    assert a.shape[:4] == (D, D, D, D) and not np.any(rest)
    v = a[0, 0, 0, 0, :]
    return v / np.max(np.abs(v))


def _assert_mostly(v, k):
    """``v`` is basis state ``k`` plus a perturbation of size about 1e-2 on
    every other state, none of them zero."""
    eps = ip._NEEL_PERTURBATION
    assert v[k] == pytest.approx(1.0)
    others = np.delete(np.abs(v), k)
    assert np.all(others >= 0.5 * eps) and np.all(others <= 1.5 * eps)


@pytest.mark.parametrize("D", [2, 3])
def test_the_default_start_is_the_neel_product_state(D, monkeypatch):
    """From ``initial_peps=None``: A mostly up, B mostly down, index 0 on
    every virtual leg, each other physical state at the perturbation."""
    state = _captured_start(monkeypatch, heisenberg_gate(), max_bond_dim=D)
    # Mostly up and mostly down; every other physical state present, so a
    # conserved quantity (total Sz) cannot trap the run in the start's sector.
    _assert_mostly(_phys_of_start(state.A, D), 0)
    _assert_mostly(_phys_of_start(state.B, D), 1)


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

    H = sublattice_rotate_gate(heisenberg_gate())
    state = _captured_start(monkeypatch, H)
    _assert_mostly(_phys_of_start(state.A, 2), 0)
    _assert_mostly(_phys_of_start(state.B, 2), 0)


@pytest.mark.parametrize("delta", [0.0, -0.5])
def test_an_exact_eigenstate_is_not_the_start(delta, monkeypatch):
    """Codex on #1314 (P1): on ``xxz_gate(delta <= 0)`` the polarised pair has
    the lowest (or a tied) diagonal energy, but it is an eigenstate of every
    bond gate, so the run stayed there (E = 0 at delta=0).  The start is the
    lowest pair the bond Hamiltonian can move: up, down."""
    from tenax import xxz_gate

    state = _captured_start(monkeypatch, xxz_gate(delta=delta))
    _assert_mostly(_phys_of_start(state.A, 2), 0)
    _assert_mostly(_phys_of_start(state.B, 2), 1)


def test_a_diagonal_gate_starts_from_its_classical_minimum(monkeypatch):
    """With nothing the bond Hamiltonian can move (a classical gate), the
    minimum is taken over all pairs: the antiparallel pair of Sz Sz."""
    Sz = np.diag([0.5, -0.5])
    H = np.kron(Sz, Sz).reshape(2, 2, 2, 2)
    state = _captured_start(monkeypatch, H)
    _assert_mostly(_phys_of_start(state.A, 2), 0)
    _assert_mostly(_phys_of_start(state.B, 2), 1)


def test_a_resize_the_first_svd_cannot_reach_is_refused():
    """Codex on #1314 (P2): a D=1 pair grown to max_bond_dim=3 at d=2 passed
    the whole-cycle rule, then failed at step 0, since its first SVD has at
    most 2 values.  It is refused up front, with the #890 message."""
    import jax.numpy as jnp

    up = jnp.zeros((1, 1, 1, 1, 2)).at[0, 0, 0, 0, 0].set(1.0)
    dn = jnp.zeros((1, 1, 1, 1, 2)).at[0, 0, 0, 0, 1].set(1.0)
    with pytest.raises(ValueError, match="#890"):
        ipeps(heisenberg_gate(), (up, dn), _cfg(max_bond_dim=3), compute_energy=False)
    # D=1 -> 2 is reachable (d * 1 = 2) and runs.
    _, (A2, _), _ = ipeps(
        heisenberg_gate(), (up, dn), _cfg(max_bond_dim=2), compute_energy=False
    )
    labels = A2.labels()
    assert {A2.indices[labels.index(x)].dim for x in "udlr"} == {2}


def test_the_two_sublattices_are_perturbed_independently(monkeypatch):
    """Codex on #1314: with one perturbation on both sites, the X-basis Ising
    gate (all diagonal entries tie, so a == b) started A = B, and at D=1 the
    run kept that symmetric state: E = 0, not -2.  A and B must differ, and
    not by a sign flip of the perturbation, which only moves the trap."""
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    state = _captured_start(monkeypatch, np.kron(X, X).reshape(2, 2, 2, 2))
    vA = _phys_of_start(state.A, 2)
    vB = _phys_of_start(state.B, 2)
    assert not np.allclose(vA, vB) and not np.allclose(vA[1], -vB[1])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_x_basis_ising_reaches_its_product_minimum_at_D1(sign):
    """The repro: H = +-X (x) X at D=1, 200 x 0.05 reaches the exact product
    minimum E = -2 (the rewrite started symmetric gave 0 for +X X)."""
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    H = (sign * np.kron(X, X)).reshape(2, 2, 2, 2)
    E, _, _ = ipeps(
        H,
        None,
        iPEPSConfig(
            max_bond_dim=1,
            num_imaginary_steps=200,
            dt=0.05,
            ctm=CTMConfig(chi=8, max_iter=100),
        ),
    )
    assert E == pytest.approx(-2.0, abs=1e-6)


# --- the AD start from the rewrite is perturbed off its near-symmetric state ---
#
# From the Neel start the rewrite keeps the structure of a conserved charge,
# and the CTM of optimize_gs_ad's first L-BFGS step stalled at chi = 6 to 12
# on it (#1314).  optimize_gs_ad(su_init=True) therefore adds
# ``_perturb_su_start`` to the rewrite's tensors; ``ipeps()`` returns them
# unperturbed, and the legacy engine's random start is left alone.


def test_the_perturbation_is_small_fixed_and_independent():
    A, B = ipeps(heisenberg_gate(), None, _cfg(), compute_energy=False)[1]
    pA, pB = ip._perturb_su_start((A, B))
    qA, qB = ip._perturb_su_start((A, B))
    for T, P, Q in ((A, pA, qA), (B, pB, qB)):
        t, p = np.asarray(T.todense()), np.asarray(P.todense())
        assert p.dtype == t.dtype
        assert np.linalg.norm(p - t) / np.linalg.norm(t) == pytest.approx(
            ip._SU_START_PERTURBATION, rel=1e-9
        )
        np.testing.assert_array_equal(p, np.asarray(Q.todense()))  # fixed seed
        assert P.indices == T.indices
    # Independent on the two tensors: not the same noise twice.
    dA = np.asarray(pA.todense()) - np.asarray(A.todense())
    dB = np.asarray(pB.todense()) - np.asarray(B.todense())
    assert not np.allclose(dA / np.linalg.norm(dA), dB / np.linalg.norm(dB))


class _Stop(Exception):
    pass


@pytest.mark.parametrize("unit_cell", ["1x1", "2site", "c4v_reference"])
@pytest.mark.parametrize("engine", ["rewrite", "legacy"])
def test_optimize_gs_ad_perturbs_the_rewrite_start_only(monkeypatch, unit_cell, engine):
    """Under the rewrite, ``_perturb_su_start`` gets exactly the tensors that
    ``ipeps()`` returned (A, and B on the 2-site cell) before the first
    energy evaluation; under the legacy engine it is not called."""
    from tenax import optimize_gs_ad
    from tenax.algorithms import ipeps_ad_policy

    su_out, perturbed = [], []
    real_ipeps, real_perturb = ip.ipeps, ip._perturb_su_start

    def spy_ipeps(*a, **kw):
        out = real_ipeps(*a, **kw)
        su_out.append(out[1])
        return out

    def spy_perturb(tensors):
        perturbed.append((tuple(tensors), len(evaluated)))
        return real_perturb(tensors)

    evaluated = []

    def factory(**_kw):
        def energy(site_tensors):
            evaluated.append(True)
            raise _Stop

        return energy

    monkeypatch.setattr(ip, "ipeps", spy_ipeps)
    monkeypatch.setattr(ip, "_perturb_su_start", spy_perturb)
    monkeypatch.setattr(ipeps_ad_policy, "make_ctm_energy_fn", factory)
    if unit_cell == "c4v_reference":
        import tenax.algorithms._ctm_tensor as _ctm_tensor

        def c4v_energy(*_a, **_kw):
            evaluated.append(True)
            raise _Stop

        monkeypatch.setattr(_ctm_tensor, "compute_energy_ctm_tensor", c4v_energy)
        cfg = iPEPSConfig(
            max_bond_dim=2,
            num_imaginary_steps=4,
            dt=0.05,
            ctm=CTMConfig(chi=4, max_iter=5, ctm_ad_mode="c4v_reference"),
            unit_cell="1x1",
            su_init=True,
            su_engine=engine,
            gs_num_steps=1,
            gs_c4v=True,
            gs_implicit_ad=True,
            gs_optimizer="adam",
        )
    else:
        cfg = _cfg(
            unit_cell=unit_cell,
            su_init=True,
            su_engine=engine,
            gs_num_steps=1,
            gs_c4v=False,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(_Stop):
            optimize_gs_ad(heisenberg_gate(), None, cfg)
    assert len(su_out) == 1 and evaluated
    if engine == "legacy":
        assert perturbed == []
        return
    assert len(perturbed) == 1
    tensors, n_evaluated_before = perturbed[0]
    assert n_evaluated_before == 0  # before the first energy evaluation
    A, B = su_out[0]
    want = (A, B) if unit_cell == "2site" else (A,)
    assert len(tensors) == len(want)
    assert all(t is w for t, w in zip(tensors, want))
