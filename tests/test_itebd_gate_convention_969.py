"""iTEBD applies ``exp(-dt H)``, not ``exp(-dt H^T)`` (#969).

``heisenberg_2site_h`` and ``_trotter_gate`` store a 2-site operator as
``O[k, l, i, j]``: it maps the ket legs ``(i, j)`` to ``(k, l)``. Before #969
the bond update and the bond energy contracted the ket with ``(k, l)``. That
applies ``O^T``. For a real symmetric ``H`` the two are equal, so the
Heisenberg tests could not see it. For a complex Hermitian ``H``,
``H^T = conj(H)``: iTEBD evolved to the ground state of ``conj(H)`` and
measured its energy with ``conj(H)`` too, so the reported energy looked right
while the state was the complex conjugate of the true one.

Every test here uses a complex Hermitian operator, and compares the code
against a direct matrix-vector product on the ``(d*d)``-dimensional bond
space.
"""

from __future__ import annotations

import numpy as np
import pytest

from tenax.algorithms.itebd import (
    _bond_energy,
    _bond_energy_left,
    _trotter_gate,
    _update_bond,
    _update_bond_hastings,
    itebd_groundstate,
    itebd_groundstate_hastings,
)

D_PHYS = 2
SY = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]])
SY_BOND = (np.kron(SY, np.eye(2)) + np.kron(np.eye(2), SY)).reshape(2, 2, 2, 2)


def _random_hermitian_2site(seed: int, d: int = D_PHYS) -> np.ndarray:
    rng = np.random.RandomState(seed)
    m = rng.standard_normal((d * d, d * d)) + 1j * rng.standard_normal((d * d, d * d))
    h = 0.5 * (m + m.conj().T)
    return h.reshape(d, d, d, d)


def _apply_exact(op: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """``(op . theta)`` with ``op`` as a ``(d*d, d*d)`` matrix on the bond legs."""
    chiL, d, _, chiR = theta.shape
    m = op.reshape(d * d, d * d)
    v = theta.transpose(1, 2, 0, 3).reshape(d * d, chiL * chiR)
    return (m @ v).reshape(d, d, chiL, chiR).transpose(2, 0, 1, 3)


def _fidelity(x: np.ndarray, y: np.ndarray) -> float:
    return float(abs(np.vdot(x, y)) / (np.linalg.norm(x) * np.linalg.norm(y)))


@pytest.fixture
def complex_h():
    h = _random_hermitian_2site(seed=7)
    hm = h.reshape(4, 4)
    # Regime: Hermitian, and not equal to its transpose (else the test is blind).
    assert np.allclose(hm, hm.conj().T)
    assert np.max(np.abs(hm - hm.T)) > 0.1
    return h


def test_trotter_gate_is_exp_minus_dt_h(complex_h):
    dt = 0.3
    w, v = np.linalg.eigh(complex_h.reshape(4, 4))
    expected = (v * np.exp(-dt * w)) @ v.conj().T
    gate = _trotter_gate(complex_h, dt)
    np.testing.assert_allclose(gate.reshape(4, 4), expected, atol=1e-13)


def test_vidal_update_applies_exp_minus_dt_h(complex_h):
    chi, dt = 3, 0.3
    rng = np.random.RandomState(1)
    G1 = rng.standard_normal((chi, D_PHYS, chi)) + 1j * rng.standard_normal(
        (chi, D_PHYS, chi)
    )
    G2 = rng.standard_normal((chi, D_PHYS, chi)) + 1j * rng.standard_normal(
        (chi, D_PHYS, chi)
    )
    l_in = np.array([0.8, 0.5, 0.3])
    l_out = np.array([0.7, 0.6, 0.4])  # no zeros: the pseudo-inverse is exact
    gate = _trotter_gate(complex_h, dt)

    theta0 = np.einsum("a,aib,b,bjc,c->aijc", l_out, G1, l_in, G2, l_out)
    G1n, S, G2n = _update_bond(G1, l_in, G2, l_out, gate, chi_max=chi * D_PHYS)
    theta = np.einsum("a,aik,k,kjc,c->aijc", l_out, G1n, S, G2n, l_out)

    f_h = _fidelity(theta, _apply_exact(gate, theta0))
    f_ht = _fidelity(
        theta, _apply_exact(_trotter_gate(complex_h.transpose(2, 3, 0, 1), dt), theta0)
    )
    assert f_h == pytest.approx(1.0, abs=1e-12), (f_h, f_ht)
    assert f_ht < 0.999, "regime: exp(-dt H) and exp(-dt H^T) must differ here"


def test_hastings_update_applies_exp_minus_dt_h(complex_h):
    chi, dt = 3, 0.3
    rng = np.random.RandomState(2)

    def left_canonical(seed):
        r = np.random.RandomState(seed)
        m = r.standard_normal((chi * D_PHYS, chi)) + 1j * r.standard_normal(
            (chi * D_PHYS, chi)
        )
        q, _ = np.linalg.qr(m)
        return q.reshape(chi, D_PHYS, chi)

    A, B = left_canonical(3), left_canonical(4)
    l_right = np.abs(rng.standard_normal(chi)) + 0.1
    gate = _trotter_gate(complex_h, dt)

    theta0 = np.einsum("aik,kjc->aijc", A, B)
    A_new, _S, B_new = _update_bond_hastings(A, B, l_right, gate, chi_max=chi * D_PHYS)
    # No truncation: A_new . B_new = X X^dagger theta = theta.
    theta = np.einsum("aik,kjc->aijc", A_new, B_new)

    np.testing.assert_allclose(theta, _apply_exact(gate, theta0), atol=1e-12)


@pytest.mark.parametrize("which", ["vidal", "left"])
def test_bond_energy_is_expectation_of_h(complex_h, which):
    chi = 2
    rng = np.random.RandomState(5)
    G1 = rng.standard_normal((chi, D_PHYS, chi)) + 1j * rng.standard_normal(
        (chi, D_PHYS, chi)
    )
    G2 = rng.standard_normal((chi, D_PHYS, chi)) + 1j * rng.standard_normal(
        (chi, D_PHYS, chi)
    )
    l_in = np.array([0.9, 0.4])
    l_out = np.array([0.8, 0.6])
    if which == "vidal":
        theta = np.einsum("a,aib,b,bjc,c->aijc", l_out, G1, l_in, G2, l_out)
        e = _bond_energy(G1, l_in, G2, l_out, complex_h)
    else:
        theta = np.einsum("aik,kjc,c->aijc", G1, G2, l_out)
        e = _bond_energy_left(G1, G2, l_out, complex_h)

    expected = np.vdot(theta, _apply_exact(complex_h, theta)) / np.vdot(theta, theta)
    assert abs(expected.imag) < 1e-12
    wrong = np.vdot(
        theta, _apply_exact(complex_h.transpose(2, 3, 0, 1), theta)
    ) / np.vdot(theta, theta)
    assert abs(expected.real - wrong.real) > 1e-2, "regime: <H> and <H^T> must differ"
    assert e == pytest.approx(expected.real, abs=1e-12)


def _sy_vidal(st):
    theta = np.einsum("a,aib,b,bjc,c->aijc", st.lB, st.GA, st.lA, st.GB, st.lB)
    return _sy_on_first_site(theta)


def _sy_left(st):
    theta = np.einsum("aik,kjc,c->aijc", st.A, st.B, st.lba)
    return _sy_on_first_site(theta)


def _sy_on_first_site(theta):
    sy1 = np.kron(SY, np.eye(2)).reshape(2, 2, 2, 2)
    return float(
        (np.vdot(theta, _apply_exact(sy1, theta)) / np.vdot(theta, theta)).real
    )


@pytest.mark.parametrize(
    "run, sy_of",
    [(itebd_groundstate, _sy_vidal), (itebd_groundstate_hastings, _sy_left)],
    ids=["vidal", "hastings"],
)
def test_end_to_end_sy_field_points_down(run, sy_of):
    """``H = Sy (x) 1 + 1 (x) Sy`` has the product ground state with
    ``<Sy> = -1/2`` on every site and ``E = -1`` per bond. Before #969 both
    drivers returned ``<Sy> = +1/2`` (the ground state of ``conj(H)``) and
    still reported ``E = -1``."""
    e, st = run(SY_BOND, chi_max=4, dts=(0.1, 0.01), steps_per_dt=200, seed=0)
    assert e == pytest.approx(-1.0, abs=1e-6)
    assert sy_of(st) == pytest.approx(-0.5, abs=1e-6)
