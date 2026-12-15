"""The fermionic SU applies a complex gate to a real state in full (#1256).

``_graded_bond_update`` used to cast the gate to the state's dtype. On a
real state that dropped ``Im(gate)`` with only a ``ComplexWarning``, and the
updated tensors stayed real, so every later update dropped it again:
``fpeps()`` evolved with ``Re(exp(-dt H))`` from start to end.

The reference is the Fock oracle of ``test_graded_simple_update``: before
truncation, a bond update on a 2x2 cluster must equal the Fock-space gate
applied to the cluster state. The hopping here carries a phase,
``h_st = -(e^{i phi} c_s^+ c_t + e^{-i phi} c_t^+ c_s)``.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _fermionic_fock_oracle import _annihilate, _create, sites_of
from _graded_cluster import production_site
from test_graded_simple_update import BONDS, ONES, TAU, _full_even_site, _state

import tenax.algorithms.ipeps_simple_update as su
from tenax.algorithms._tensor_utils import scale_bond_axis
from tenax.algorithms.fermionic_ipeps import (
    FPEPSConfig,
    _trotter_gate,
    spinless_fermion_gate,
)
from tenax.core.tensor import SymmetricTensor

jax.config.update("jax_enable_x64", True)

PHI = np.pi / 3


def _hopping_gate(phi: float) -> SymmetricTensor:
    """``exp(-TAU h)`` for ``h = -(e^{i phi} c_s^+ c_t + h.c.)``, in the layout
    of ``spinless_fermion_gate`` (basis ``|n_s n_t>``)."""
    H = spinless_fermion_gate(FPEPSConfig(D=2, t=1.0, V=0.0))
    h = np.array(H.todense()).reshape(4, 4).astype(complex)
    h[2, 1] = -np.exp(1j * phi)  # <10| h |01>: c_s^+ c_t
    h[1, 2] = -np.exp(-1j * phi)
    return _trotter_gate(
        SymmetricTensor.from_dense(jnp.asarray(h.reshape(2, 2, 2, 2)), H.indices), TAU
    )


def _fock_gate(psi: np.ndarray, a: int, b: int, phi: float) -> np.ndarray:
    """``exp(-TAU h_ab) psi`` in Fock space, ``a`` = the gate's first site."""
    n = psi.size
    h = np.zeros((n, n), dtype=complex)
    for col in range(n):
        e = np.zeros(n)
        e[col] = 1.0
        h[:, col] = -(
            np.exp(1j * phi) * _create(_annihilate(e, b), a)
            + np.exp(-1j * phi) * _create(_annihilate(e, a), b)
        )
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-TAU * w)) @ v.conj().T @ psi


def _as_complex(t: SymmetricTensor) -> SymmetricTensor:
    return SymmetricTensor(
        {k: v.astype(jnp.complex128) for k, v in t.blocks.items()}, t.indices
    )


@pytest.fixture
def real_cluster():
    rng = np.random.default_rng(7)
    return {s: production_site(_full_even_site(rng)) for s in sites_of(2, 2)}


def _update(cluster, gate, kind, s, t):
    update = (
        su._simple_update_2site_horizontal_tensor
        if kind == "h"
        else su._simple_update_2site_vertical_tensor
    )
    A_new, B_new, lam = update(
        cluster[s], cluster[t], gate, ONES, ONES, 16, pin_sectors=False
    )
    A_new = scale_bond_axis(A_new, "r" if kind == "h" else "d", lam)
    return _state({**cluster, s: A_new, t: B_new})


def _assert_is_fock(psi1, want):
    scale = np.vdot(psi1, want) / np.vdot(psi1, psi1)
    np.testing.assert_allclose(scale * psi1, want, atol=1e-12 * np.linalg.norm(want))


@pytest.mark.parametrize("dtype", ["real", "complex"])
@pytest.mark.parametrize("kind,s,t", BONDS, ids=[f"{k}{s}{t}" for k, s, t in BONDS])
def test_a_complex_gate_is_applied_in_full(real_cluster, dtype, kind, s, t):
    cluster = (
        real_cluster
        if dtype == "real"
        else {k: _as_complex(v) for k, v in real_cluster.items()}
    )
    gate = _hopping_gate(PHI)
    n = sites_of(2, 2)
    psi0 = _state(cluster)
    want = _fock_gate(psi0, n.index(s), n.index(t), PHI)
    # Regime: the phase is visible -- the conjugate phase gives another state.
    wrong = _fock_gate(psi0, n.index(s), n.index(t), -PHI)
    cos = abs(np.vdot(wrong, want)) / np.linalg.norm(wrong) / np.linalg.norm(want)
    assert cos < 1 - 1e-4

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        psi1 = _update(cluster, gate, kind, s, t)
    _assert_is_fock(psi1, want)


def test_a_real_gate_stored_complex_keeps_the_state_real(real_cluster):
    """A gate with ``Im == 0`` must not make a real state complex."""
    gate = _hopping_gate(0.0)
    assert np.max(np.abs(np.imag(np.asarray(gate.todense())))) == 0.0
    A_new, B_new, _ = su._simple_update_2site_horizontal_tensor(
        real_cluster[(0, 0)],
        real_cluster[(0, 1)],
        gate,
        ONES,
        ONES,
        16,
        pin_sectors=False,
    )
    for x in (A_new, B_new):
        assert not jnp.iscomplexobj(next(iter(x.blocks.values())))
