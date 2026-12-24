"""``ctm_tensor_c4v`` flags a general fixed point that breaks C4 (#833).

On some random C4v-symmetric D=3 states the general ``ctm_tensor`` converges
to an environment that breaks the C4 rotation (``E_h != E_v``).  A C4v
environment cannot represent it.  ``ctm_tensor_c4v`` converges instead to an
equal superposition of the two broken environments, and the energies differ
(7.6e-4 relative on seed 7, chi=12).  The tell is the C4v corner: its
eigenvalues come in exact (+l, -l) pairs.  Measured pair defect: at most
6e-16 on seeds 7 and 17 (chi 6, 12, 16), at least 0.16 on every other case.

A first version checked one general sweep from the C4v environment instead.
It gave false positives: at small chi the general 2x2 projectors truncate
differently from the C4v projector, so the sweep moved the corner spectrum
by up to 1e-2 on states whose energies agree (``test_ctm_tensor_c4v.py``).
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tenax.algorithms._ctm_tensor_c4v import ctm_tensor_c4v  # noqa: E402
from tenax.algorithms.ipeps import symmetrize_c4v  # noqa: E402
from tenax.core.index import FlowDirection, TensorIndex  # noqa: E402
from tenax.core.symmetry import U1Symmetry  # noqa: E402
from tenax.core.tensor import DenseTensor  # noqa: E402

_KW = dict(max_iter=1000, conv_tol=1e-10)


def _state(D, seed, d=2):
    """The #833 fixture: a random tensor projected onto C4v, trivial charges."""
    rng = np.random.RandomState(seed)
    data = symmetrize_c4v(jnp.array(rng.standard_normal((D, D, D, D, d))))
    data = data / (jnp.linalg.norm(data) + 1e-10)
    sym, zc, zp = U1Symmetry(), np.zeros(D, np.int32), np.zeros(d, np.int32)
    idx = (
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.OUT, label="u"),
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.IN, label="d"),
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.OUT, label="l"),
        TensorIndex.from_charges(sym, zc.copy(), FlowDirection.IN, label="r"),
        TensorIndex.from_charges(sym, zp.copy(), FlowDirection.IN, label="phys"),
    )
    return DenseTensor(data, idx)


def _check_warnings(A, chi):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        env = ctm_tensor_c4v(A, chi=chi, **_KW)
    return env, [w for w in rec if "#833" in str(w.message)]


@pytest.mark.parametrize("seed", [7, 17])
def test_a_c4_breaking_general_fixed_point_warns(seed):
    _, hits = _check_warnings(_state(3, seed), chi=12)
    assert len(hits) == 1, [str(w.message) for w in hits]
    assert hits[0].category is UserWarning
    assert "converged" in str(hits[0].message)
    assert hits[0].filename == __file__


def test_strict_raises():
    with pytest.raises(RuntimeError, match="#833"):
        ctm_tensor_c4v(_state(3, 7), chi=12, strict=True, **_KW)


@pytest.mark.parametrize(
    ("D", "seed", "chi"),
    [(3, 11, 12), (3, 13, 12), (3, 23, 12), (3, 29, 12), (2, 17, 8), (2, 7, 8)],
)
def test_a_c4v_general_fixed_point_does_not_warn(D, seed, chi):
    _, hits = _check_warnings(_state(D, seed), chi=chi)
    assert hits == [], [str(w.message) for w in hits]


def test_the_warned_state_has_a_c4_breaking_general_environment():
    """The regime the warning names: the general env breaks C4, the C4v one cannot.

    Measured (seed 7, chi=12): general E_h = 0.216598, E_v = 0.220623; C4v
    E_h = E_v = 0.218444.
    """
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor
    from tenax.algorithms._ctm_tensor_energy import _rdm1x2_tensor, _rdm2x1_tensor

    Sz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = np.array([[0.0, 1.0], [0.0, 0.0]])
    H = np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sp.T) + np.kron(Sp.T, Sp))

    def bond_energies(A, env):
        out = []
        for rdm in (_rdm2x1_tensor(A, env), _rdm1x2_tensor(A, env)):
            r = np.asarray(rdm).reshape(4, 4)
            out.append(float(np.real(np.trace(r @ H) / np.trace(r))))
        return out

    A = _state(3, 7)
    env_g, _ = ctm_tensor(A, chi=12, projector_method="eigh", **_KW)
    env_c, hits = _check_warnings(A, chi=12)
    assert hits
    h_g, v_g = bond_energies(A, env_g)
    h_c, v_c = bond_energies(A, env_c)
    assert abs(h_g - v_g) > 1e-3, (h_g, v_g)
    assert abs(h_c - v_c) < 1e-10, (h_c, v_c)


@pytest.mark.parametrize(
    ("eigs", "paired"),
    [
        ([1.0, -1.0, 0.5, -0.5], True),
        # Repeated magnitudes: a magnitude sort can put two same-sign
        # eigenvalues next to each other (Codex review of #1281).
        ([-1.0, -1.0, 1.0, 1.0], True),
        ([1.0, -1.0, 0.3, -0.3, 0.01], True),  # odd count, smallest left out
        ([1.0, 0.5, -0.5, 0.2], False),
        ([1.0, 1.0, 0.5, 0.5], False),
        ([1.0, -0.9, 0.5, -0.5], False),
        # An odd count leaves out the smallest eigenvalue, not the worst pair
        # (Codex P2 on #1281): the leading pair here is 10% off.
        ([1.0, -0.9, 0.5, -0.5, 0.0], False),
        ([1.0, -1.0, 0.5, -0.5, 1e-3], True),
    ],
)
def test_the_pair_defect_matches_signs_not_neighbours(eigs, paired):
    from tenax.algorithms._ctm_tensor_c4v import _C4_PAIR_TOL, _corner_pair_defect

    Q, _ = np.linalg.qr(np.random.RandomState(0).standard_normal((len(eigs),) * 2))
    M = Q @ np.diag(eigs) @ Q.T
    idx = (
        TensorIndex.from_charges(
            U1Symmetry(), np.zeros(len(eigs), np.int32), FlowDirection.IN, label="a"
        ),
        TensorIndex.from_charges(
            U1Symmetry(), np.zeros(len(eigs), np.int32), FlowDirection.OUT, label="b"
        ),
    )
    defect = _corner_pair_defect(DenseTensor(jnp.asarray(M), idx))
    assert (defect < _C4_PAIR_TOL) is paired, defect
