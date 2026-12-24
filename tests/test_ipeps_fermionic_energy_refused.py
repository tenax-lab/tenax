"""ipeps() must not return a sign-free energy for a fermionic state.

Its simple update is graded (``_graded_bond_update``), but its energy step
makes the pair dense and runs the dense 2x2 CTM and ``compute_energy_ctm_2site``,
which carry no fermionic signs.  Measured on a D=2 t-V pair (80 SU steps,
chi=12): ipeps() gave -0.1322 at V=1, mu=2, where the graded
``ctm_tensor_2site`` + ``compute_energy_ctm_tensor_2site`` on the same
returned pair gives -0.2113 (+0.1546 against -0.2194 at V=0).
"""

from __future__ import annotations

import jax
import pytest

import tenax.algorithms.ipeps as ip
from tenax import CTMConfig, FPEPSConfig, ipeps, iPEPSConfig, spinless_fermion_gate
from tenax.algorithms._ctm_graded import is_fermionic
from tenax.algorithms.fermionic_ipeps import _build_initial_fpeps_tensor

jax.config.update("jax_enable_x64", True)

FC = FPEPSConfig(D=2, t=1.0, V=1.0, mu=2.0, dt=0.05, num_imaginary_steps=2)
CFG = iPEPSConfig(
    max_bond_dim=2, num_imaginary_steps=2, dt=0.05, ctm=CTMConfig(chi=4, max_iter=5)
)


def _pair():
    A = _build_initial_fpeps_tensor(FC, jax.random.PRNGKey(1))
    B = _build_initial_fpeps_tensor(FC, jax.random.PRNGKey(2))
    assert is_fermionic(A) and is_fermionic(B)  # the regime
    return A, B


def _no_simple_update(monkeypatch):
    """The refusal comes before the simple update, so a bad call is cheap."""

    def _boom(*a, **k):
        raise AssertionError("the simple update ran before the refusal")

    monkeypatch.setattr(ip, "_simple_update_checkerboard_sweep", _boom)


def test_a_fermionic_pair_is_refused_before_the_simple_update(monkeypatch):
    gate = spinless_fermion_gate(FC)
    assert is_fermionic(gate)
    _no_simple_update(monkeypatch)
    with pytest.raises(NotImplementedError, match="fpeps"):
        ipeps(gate, _pair(), CFG)


def test_a_fermionic_gate_alone_is_refused(monkeypatch):
    """``initial_peps=None`` builds dense sites: still no signs."""
    _no_simple_update(monkeypatch)
    with pytest.raises(NotImplementedError, match="fermionic"):
        ipeps(spinless_fermion_gate(FC), None, CFG)


def test_compute_energy_false_still_returns_the_graded_su_state():
    A, B = _pair()
    E, (A2, B2), envs = ipeps(
        spinless_fermion_gate(FC), (A, B), CFG, compute_energy=False
    )
    assert E is None and envs is None
    assert is_fermionic(A2) and is_fermionic(B2)
