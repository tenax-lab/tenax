"""1-site DMRG must reach the ground state, not a wrong fixed point.

The 1-site L->R sweep stops at site L-2 and leaves site L-1 as the
orthogonality centre.  The R->L sweep began at L-2 too, so site L-1 was never
optimized and never made right-canonical: site L-2's right environment came
from a non-isometric tensor, and every later local solve was the wrong
eigenproblem.  On the Heisenberg chain the result was a state that is not an
eigenstate (variance 0.21 at L=10) with exactly half the ground-state energy
at L=4 and L=6.  The old tests only asked for "within 1.0 of exact".

Each test starts from a random MPS whose bonds already hold the exact state,
so 1-site DMRG needs no bond growth and must match exact diagonalization.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from tenax.algorithms.auto_mpo import build_auto_mpo
from tenax.algorithms.dmrg import DMRGConfig, dmrg
from tenax.core.mps import FiniteMPS
from tenax.core.symmetry import U1Symmetry


def _heisenberg_terms(L):
    terms = []
    for i in range(L - 1):
        terms.append((1.0, "Sz", i, "Sz", i + 1))
        terms.append((0.5, "Sp", i, "Sm", i + 1))
        terms.append((0.5, "Sm", i, "Sp", i + 1))
    return terms


def _dense_hamiltonian(mpo, L):
    """H from the MPO itself, so the check does not trust a second builder."""
    W = [np.asarray(mpo.get_tensor(i).todense()) for i in range(L)]
    H = W[0]
    for w in W[1:]:
        b, P, X, _ = H.shape
        H = np.einsum("bPXe,epxf->bPpXxf", H, w).reshape(
            b, P * w.shape[1], X * w.shape[2], w.shape[3]
        )
    return H[0, :, :, 0]


def _state_vector(mps, L):
    v = np.asarray(mps.get_tensor(0).todense())
    for i in range(1, L):
        v = np.tensordot(v, np.asarray(mps.get_tensor(i).todense()), axes=([-1], [0]))
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("L", [4, 6, 8])
def test_dense_one_site_dmrg_reaches_the_ground_state(L):
    mpo = build_auto_mpo(_heisenberg_terms(L), L)
    H = _dense_hamiltonian(mpo, L)
    e_exact = float(np.linalg.eigvalsh(H)[0])
    chi = 2 ** (L // 2)  # holds any state of the chain exactly
    mps = FiniteMPS.random(L, d=2, chi=chi, key=jax.random.PRNGKey(3))

    result = dmrg(
        mpo,
        mps,
        DMRGConfig(max_bond_dim=chi, num_sweeps=10, two_site=False, accelerator="off"),
    )

    assert result.energy == pytest.approx(e_exact, abs=1e-8)
    # The returned state, not only the reported number, is the ground state.
    v = _state_vector(result.mps, L)
    Hv = H @ v
    assert float(np.vdot(v, Hv).real) == pytest.approx(e_exact, abs=1e-8)
    assert float(np.vdot(Hv, Hv).real) - float(np.vdot(v, Hv).real) ** 2 < 1e-7


@pytest.mark.parametrize("numpy_blockwise", [True, False])
def test_symmetric_one_site_dmrg_reaches_the_ground_state(numpy_blockwise):
    L = 6
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=True)
    e_exact = float(np.linalg.eigvalsh(_dense_hamiltonian(mpo, L))[0])
    random = FiniteMPS.random(
        L,
        d=2,
        chi=8,
        key=jax.random.PRNGKey(3),
        symmetric=True,
        symmetry=U1Symmetry(),
        target_charge=0,
    )
    # A random symmetric MPS lacks the +-2 sectors on the middle bond, and
    # 1-site DMRG cannot add a sector.  One rough 2-site sweep (two Lanczos
    # steps) opens every sector and leaves the state far from converged.
    rough = dmrg(
        mpo,
        random,
        DMRGConfig(max_bond_dim=8, num_sweeps=1, lanczos_max_iter=2),
    )
    assert rough.energy > e_exact + 1e-3  # the 1-site sweeps have work to do

    result = dmrg(
        mpo,
        rough.mps,
        DMRGConfig(
            max_bond_dim=8,
            num_sweeps=10,
            two_site=False,
            numpy_blockwise=numpy_blockwise,
        ),
    )

    assert result.energy == pytest.approx(e_exact, abs=1e-8)


def test_one_site_dmrg_on_two_sites():
    """L=2: the R->L sweep now starts at site 1, the last site."""
    L = 2
    mpo = build_auto_mpo(_heisenberg_terms(L), L)
    e_exact = float(np.linalg.eigvalsh(_dense_hamiltonian(mpo, L))[0])
    mps = FiniteMPS.random(L, d=2, chi=2, key=jax.random.PRNGKey(0))
    result = dmrg(
        mpo,
        mps,
        DMRGConfig(max_bond_dim=2, num_sweeps=4, two_site=False, accelerator="off"),
    )
    assert result.energy == pytest.approx(e_exact, abs=1e-10)
