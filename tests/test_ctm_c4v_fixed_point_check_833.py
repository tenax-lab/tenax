"""``ctm_tensor_c4v`` flags a general fixed point that breaks C4 (#833).

On some random C4v-symmetric D=3 states the general ``ctm_tensor`` converges
to an environment that breaks the C4 rotation (``E_h != E_v``).  A C4v
environment cannot represent it.  ``ctm_tensor_c4v`` converges instead to an
equal superposition of the two broken environments, and the energies differ
(7.6e-4 relative on seed 7, chi=12).  The tell is the C4v corner: its
eigenvalues come in (+l, -l) pairs, exact at even chi (at most 6e-16 on seeds
7 and 17) and split by up to 6.9e-3 at odd chi, where the cut drops one
eigenvalue of a pair (#1284).

Pairing alone is not proof (#1284): D=2 seed 31 and D=3 seed 43 pair while
the general CTM keeps E_h = E_v.  So a paired corner goes to a second stage,
which runs the general CTM and compares its horizontal and vertical bond
RDMs.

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

from tenax.algorithms._ctm_tensor_c4v import (  # noqa: E402
    _C4_PAIR_TOL,
    _C4_PAIR_TOL_ODD,
    _corner_pair_defect,
    ctm_tensor_c4v,
)
from tenax.algorithms._ctm_tensor_convergence import ctm_tensor  # noqa: E402
from tenax.algorithms._ctm_tensor_energy import (  # noqa: E402
    _rdm1x2_tensor,
    _rdm2x1_tensor,
)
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


def _bond_energies(A, env):
    """Heisenberg ``(E_h, E_v)`` of ``env``: the oracle, independent of the check."""
    Sz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = np.array([[0.0, 1.0], [0.0, 0.0]])
    H = np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sp.T) + np.kron(Sp.T, Sp))
    out = []
    for rdm in (_rdm2x1_tensor(A, env), _rdm1x2_tensor(A, env)):
        r = np.asarray(rdm).reshape(4, 4)
        out.append(float(np.real(np.trace(r @ H) / np.trace(r))))
    return out


def _check_warnings(A, chi):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        env = ctm_tensor_c4v(A, chi=chi, **_KW)
    return env, [w for w in rec if "#833" in str(w.message)]


@pytest.mark.parametrize("seed", [7, 17])
def test_a_c4_breaking_general_fixed_point_warns(seed):
    # chi=6, not 12: the second stage runs the general CTM (#1284).
    _, hits = _check_warnings(_state(3, seed), chi=6)
    assert len(hits) == 1, [str(w.message) for w in hits]
    assert hits[0].category is UserWarning
    assert "converged" in str(hits[0].message)
    assert hits[0].filename == __file__


def test_strict_raises():
    with pytest.raises(RuntimeError, match="#833"):
        ctm_tensor_c4v(_state(3, 7), chi=6, strict=True, **_KW)


@pytest.mark.parametrize(
    ("D", "seed", "chi"),
    [(3, 11, 12), (3, 13, 12), (3, 23, 12), (3, 29, 12), (2, 17, 8), (2, 7, 8)],
)
def test_a_c4v_general_fixed_point_does_not_warn(D, seed, chi):
    _, hits = _check_warnings(_state(D, seed), chi=chi)
    assert hits == [], [str(w.message) for w in hits]


def test_the_warned_state_has_a_c4_breaking_general_environment():
    """The regime the warning names: the general env breaks C4, the C4v one cannot.

    Measured (seed 7, chi=8): general E_h = 0.216592, E_v = 0.220611; C4v
    E_h = E_v = 0.218485.  (chi=8, not 12: the check now runs the general
    CTM too, #1284.)
    """
    A = _state(3, 7)
    env_g, _ = ctm_tensor(A, chi=8, projector_method="eigh", **_KW)
    env_c, hits = _check_warnings(A, chi=8)
    assert hits
    h_g, v_g = _bond_energies(A, env_g)
    h_c, v_c = _bond_energies(A, env_c)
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


# ---------------------------------------------------------------------- #
# #1284: odd chi, and pairing without C4 breaking                         #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [7, 17])
def test_a_c4_breaking_general_fixed_point_warns_at_odd_chi(seed):
    """At chi=7 the pairs split (1.9e-4 / 9.0e-4), and the check still fires.

    Before #1284 the odd-chi defect had to pass the even-chi 1e-8 too, so
    the check was silent here.
    """
    A = _state(3, seed)
    env_c, hits = _check_warnings(A, chi=7)
    # The regime: an odd kept dimension, pairs split beyond the even-chi
    # tolerance, and a general fixed point that does break C4.
    assert env_c.C1.todense().shape[0] == 7
    defect = _corner_pair_defect(env_c.C1)
    assert _C4_PAIR_TOL < defect < _C4_PAIR_TOL_ODD, defect
    env_g, _ = ctm_tensor(A, chi=7, projector_method="eigh", **_KW)
    h_g, v_g = _bond_energies(A, env_g)
    assert abs(h_g - v_g) > 1e-3, (h_g, v_g)
    assert len(hits) == 1, [str(w.message) for w in hits]
    assert "breaks the C4" in str(hits[0].message)
    assert hits[0].filename == __file__


@pytest.mark.parametrize(("D", "seed", "chi"), [(2, 31, 8), (2, 31, 9), (3, 43, 6)])
def test_a_paired_corner_with_a_c4_symmetric_general_fixed_point_does_not_warn(
    D, seed, chi
):
    """The C4v corner pairs, the general CTM keeps E_h = E_v (#1284).

    D=2 seed 31: its general corner is itself doubly degenerate (singular
    values 1, 1, 0.240, 0.240, ...), so the pairing comes from some other
    two-fold structure, not from C4 breaking, and both energies agree.  Pair
    defect 4.4e-10 at chi=8 and 5.0e-16 on D=3 seed 43 at chi=6 (both below
    the even-chi 1e-8: the check fired on them before #1284), 8.0e-4 at
    chi=9.
    """
    A = _state(D, seed)
    env_c, hits = _check_warnings(A, chi=chi)
    defect = _corner_pair_defect(env_c.C1)
    tol = _C4_PAIR_TOL_ODD if chi % 2 else _C4_PAIR_TOL
    assert env_c.C1.todense().shape[0] == chi
    assert defect < tol, defect  # the first stage passes
    env_g, _ = ctm_tensor(A, chi=chi, projector_method="eigh", **_KW)
    h_g, v_g = _bond_energies(A, env_g)
    h_c, _ = _bond_energies(A, env_c)
    assert abs(h_g - v_g) < 1e-10, (h_g, v_g)
    assert abs(h_c - h_g) < 1e-8, (h_c, h_g)
    assert hits == [], [str(w.message) for w in hits]
