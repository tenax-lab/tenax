"""#1275: the exact-pair gate follows the forward's ``conv_tol``.

A CTM fixed point resolves an exact pair of corner values only to the
tolerance it converged to.  Measured on the D=3 Heisenberg SU state (chi 8
and 16, conv_tol 1e-5 to 1e-12): the widest in-pair gap is 4 to 12 times
``conv_tol``; the smallest gap between distinct values stays near 8e-4.  A
fixed ``_PAIR_GAP = 1e-9`` therefore missed every pair at ``conv_tol >= 1e-8``
(and three at chi=16, conv_tol=1e-10: 1.00e-9, 1.04e-9, 1.14e-9).  A missed
pair runs the plain sweep, whose M' SVD backward carries the full 1/gap.
"""

from __future__ import annotations

import warnings

import jax
import pytest

import tenax.algorithms._ctm_energy_ad as ead
import tenax.algorithms._ctm_python_loop as cpl
import tenax.algorithms._ctm_tensor_convergence as ctc
from tenax import CTMConfig, ipeps, iPEPSConfig
from tenax.algorithms._ctm_projector_align import (
    _PAIR_GAP,
    _PAIR_GAP_CAP,
    align_kwargs,
    has_exact_pair,
    pair_gap_for,
)
from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS as NB
from tenax.algorithms.ipeps import heisenberg_gate

jax.config.update("jax_enable_x64", True)


def test_the_pair_gap_is_100_conv_tol_between_the_floor_and_the_cap():
    assert pair_gap_for(1e-8) == pytest.approx(1e-6)
    assert pair_gap_for(1e-10) == pytest.approx(1e-8)
    # The floor keeps a tight run on the measured threshold.
    assert pair_gap_for(1e-14) == _PAIR_GAP
    # The cap stays below the smallest gap between distinct values that the
    # test states showed (3.1e-5, a transient).
    assert pair_gap_for(1e-4) == _PAIR_GAP_CAP
    assert _PAIR_GAP_CAP < 3.1e-5


def test_align_kwargs_carry_no_gap_when_the_sweep_does_not_align():
    # No gap static: a non-aligned run must not retrace once per conv_tol.
    assert align_kwargs("phase", "2x2", 1e-8) == {
        "align_projectors": False,
        "pair_gap": None,
    }
    assert align_kwargs("bond_phase", "2x2", 1e-8) == {
        "align_projectors": True,
        "pair_gap": pytest.approx(1e-6),
    }


@pytest.fixture(scope="module")
def degenerate_state():
    su = iPEPSConfig(
        max_bond_dim=3, num_imaginary_steps=100, dt=0.05, ctm=CTMConfig(chi=8)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(heisenberg_gate(), None, su, compute_energy=False)
    return {(0, 0): A * (1.0 / A.norm()), (1, 0): B * (1.0 / B.norm())}


def _gaps_seen(monkeypatch):
    """Record the gap every traced gate reads; trace afresh."""
    seen = []
    orig = ctc.has_exact_pair

    def spy(envs, gap=_PAIR_GAP):
        seen.append(gap)
        return orig(envs, gap)

    monkeypatch.setattr(ctc, "has_exact_pair", spy)
    cpl._JIT_STEP_CACHE.clear()
    ead._VJP_CACHE.clear()
    jax.clear_caches()
    return seen


def test_the_python_loop_gates_with_its_conv_tol(degenerate_state, monkeypatch):
    seen = _gaps_seen(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpl.python_loop_ctm_converge(
            degenerate_state,
            NB,
            chi=8,
            max_iter=3,
            min_iter=1,
            conv_tol=1e-8,
            forward_gauge="bond_phase",
        )
    cpl._JIT_STEP_CACHE.clear()
    jax.clear_caches()
    assert seen and all(g == pytest.approx(1e-6) for g in seen), seen


def test_the_implicit_forward_and_backward_gate_with_its_conv_tol(
    degenerate_state, monkeypatch
):
    seen = _gaps_seen(monkeypatch)
    sites = degenerate_state

    def loss(ps):
        return ead.ctm_energy_implicit(
            dict(zip(sites, ps)),
            NB,
            heisenberg_gate(),
            chi=8,
            max_iter=200,
            conv_tol=1e-8,
            conv_method="elementwise",
            forward_gauge="bond_phase",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jax.grad(lambda ps: loss(ps).real)(tuple(sites.values()))
    cpl._JIT_STEP_CACHE.clear()
    ead._VJP_CACHE.clear()
    jax.clear_caches()
    # Forward, stationarity check and backward: one gap, from conv_tol.
    assert len(seen) >= 2 and all(g == pytest.approx(1e-6) for g in seen), seen


def test_a_loose_fixed_point_is_gated(degenerate_state):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        envs, _, info = ead._sigma_gauged_ctm_converge(
            degenerate_state,
            NB,
            chi=8,
            max_iter=300,
            conv_tol=1e-6,
            projector_method="svd",
            renormalize=False,
            projector_backward="auto",
            qr_warmup_steps=3,
            env_init=None,
            forward_gauge="bond_phase",
            conv_method="elementwise",
            min_iter=4,
            return_info=True,
        )
    assert info.converged
    # The regime: at conv_tol=1e-6 the fixed threshold misses the pairs.
    assert not bool(has_exact_pair(envs, _PAIR_GAP))
    assert bool(has_exact_pair(envs, pair_gap_for(1e-6)))
