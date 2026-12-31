"""Both C4v AD engines on a state with a paired corner spectrum (#1327).

On some C4v states the converged corner spectrum comes in pairs: ``w, -w``
(the key-7 state below, chi=4) or ``w, w`` (the np0 state, chi=8).  Before
the fix, the sweep's gauge was fixed by aligning each projector to a fixed
reference projector.  That reference lives in the sweep's *input* space,
whose basis is itself gauge dependent, so on these states the aligned sweep
went round a two-element gauge orbit (``T -> S T S`` with ``S`` the sign
pattern of the pair) and never reached an element-wise fixed point.  The
``c4v_reference`` adjoint then had Jacobian eigenvalues +1 and -1, and the
root engine's polish stalled at ``||F(y*)|| = 0.17``, which its gate refuses.

The fix puts the sweep's *output* into a canonical gauge computed from the
output alone (``_c4v_canonical_rotation``).  These tests pin:

- the canonical gauge is a function of the gauge orbit only;
- the reference forward reaches an element-wise fixed point on the paired
  state, and its gradient matches finite differences;
- the root engine finds a root there, and its gradient matches too.

Measured before the fix, key-7 state: the reference polish stalled at a
relative change of 1.3e-5 per sweep, and the root engine raised
``RootResidualError`` (``||F(y*)|| = 0.17``).  After: polish 7.9e-11 in two
sweeps; gradient against central FD 3.0e-8 on both engines.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax import CTMConfig
from tenax.algorithms._ctm_tensor_c4v import (
    _c4v_canonical_rotation,
    _c4v_sweep_with_projector,
    _c4v_to_full_env,
)
from tenax.algorithms._ctm_tensor_c4v_reference_ad import (
    _ctm_tensor_c4v_reference_fixed_point_reduced,
    ctm_tensor_c4v_reference_converge_reduced,
)
from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor
from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor
from tenax.algorithms.ipeps import (
    _wrap_as_dense_tensor,
    build_c4v_basis,
    c4v_coeffs_from_tensor,
    c4v_tensor_from_coeffs,
    heisenberg_gate,
    sublattice_rotate_gate,
)

jax.config.update("jax_enable_x64", True)

_SHAPE = (2, 2, 2, 2, 2)

# Unit-norm coefficients in ``build_c4v_basis(2, 2)``.  KEY7 was drawn as
# ``jax.random.normal(PRNGKey(7))`` and NP0 as ``default_rng(0)``, each
# projected to C4v; stored as numbers so the fixture does not move with an
# RNG implementation.
_KEY7 = (
    0.003696123621,
    0.177624407320,
    0.254809099330,
    -0.332548742714,
    -0.426006582556,
    0.016781636392,
    0.283397470523,
    -0.149840467981,
    -0.108903673614,
    0.548764450888,
    0.301058233361,
    -0.323653439359,
)
_NP0 = (
    -0.172513697721,
    0.482914642058,
    0.038898261877,
    -0.227753549439,
    -0.040870440876,
    -0.345191094666,
    -0.412279605037,
    -0.312354437598,
    -0.064714483271,
    -0.481444530192,
    0.176847241416,
    -0.167418396665,
)


def _basis():
    return jnp.array(build_c4v_basis(2, 2))


def _state(coeffs) -> np.ndarray:
    data = np.array(c4v_tensor_from_coeffs(jnp.asarray(coeffs), _basis(), _SHAPE))
    return data / np.linalg.norm(data)


def _direction() -> np.ndarray:
    raw = np.random.default_rng(1).standard_normal(_SHAPE)
    v = np.array(
        c4v_tensor_from_coeffs(
            c4v_coeffs_from_tensor(jnp.asarray(raw), _basis()), _basis(), _SHAPE
        )
    )
    return v / np.linalg.norm(v)


def _gate():
    return sublattice_rotate_gate(heisenberg_gate())


def _cfg(chi: int) -> CTMConfig:
    return CTMConfig(
        chi=chi,
        max_iter=200,
        conv_tol=1e-10,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
        adjoint_solver="gmres",
        adjoint_maxiter=2000,
        adjoint_tol=1e-10,
        adjoint_tikhonov=0.0,
    )


def _rel(new, old) -> float:
    o = np.asarray(old.todense())
    return float(np.linalg.norm(np.asarray(new.todense()) - o) / np.linalg.norm(o))


def _central_fd(energy, A, v, h=1e-4) -> float:
    return (energy(A + h * v) - energy(A - h * v)) / (2 * h)


# --------------------------------------------------------------------------
# The canonical gauge
# --------------------------------------------------------------------------


def _random_unitary(rng, n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


def _canonical(c, t):
    d = _c4v_canonical_rotation(jnp.asarray(c), jnp.asarray(t))
    return (
        np.asarray(d.conj().T @ c @ d),
        np.asarray(jnp.einsum("ak,adb,bl->kdl", d.conj(), t, d)),
    )


@pytest.mark.parametrize(
    "spectrum",
    [
        (1.0, 0.6, 0.3, 0.1),  # generic
        (1.0, -1.0, 0.3, -0.3),  # w, -w pairs: the key-7 pattern
        (1.0, 1.0, 0.3, 0.3),  # w, w pairs: the np0 pattern
    ],
)
def test_canonical_gauge_depends_on_the_orbit_only(spectrum):
    """``(C, T)`` and ``(V^T C V, V^T T V)`` land on the same canonical pair."""
    rng = np.random.default_rng(3)
    n, d2 = len(spectrum), 4
    q = _random_unitary(rng, n)
    c = q @ np.diag(spectrum) @ q.T
    t = rng.standard_normal((n, d2, n))
    t = 0.5 * (t + t.transpose(2, 1, 0))  # C4v: T is symmetric in its chi legs
    v = _random_unitary(rng, n)
    c_v = v.T @ c @ v
    t_v = np.einsum("ak,adb,bl->kdl", v, t, v)
    assert np.linalg.norm(t_v - t) > 0.1  # the two inputs really differ

    c1, t1 = _canonical(c, t)
    c2, t2 = _canonical(c_v, t_v)
    np.testing.assert_allclose(c1, c2, atol=1e-12)
    np.testing.assert_allclose(t1, t2, atol=1e-12)


# --------------------------------------------------------------------------
# The c4v_reference engine
# --------------------------------------------------------------------------


def test_reference_reaches_an_elementwise_fixed_point_on_a_paired_spectrum():
    A = _wrap_as_dense_tensor(jnp.asarray(_state(_KEY7)))
    cfg = _cfg(4)
    C, T, meta = _ctm_tensor_c4v_reference_fixed_point_reduced(A, cfg)

    # Regime: the corner spectrum is w, -w pairs (else this is not #1327).
    w = np.sort(np.linalg.eigvalsh(np.asarray(C.todense())))
    np.testing.assert_allclose(w, -w[::-1], atol=1e-6)
    assert np.min(np.abs(w)) > 1e-2, w

    assert meta["converged"], meta
    assert meta["gauge_residual"] < cfg.conv_tol, meta
    a = _build_double_layer_tensor(A)
    C2, T2, _P = _c4v_sweep_with_projector(
        C, T, a, cfg.chi, "eigh", canonical_gauge=True
    )
    assert _rel(C2, C) < 1e-9
    assert _rel(T2, T) < 1e-9


def test_reference_gradient_matches_fd_on_a_paired_spectrum():
    """Measured 3.0e-8; the adjoint failed (eigenvalues +1 and -1) before."""
    gate = _gate()
    cfg = _cfg(4)

    def loss(data):
        A = _wrap_as_dense_tensor(data)
        C, T = ctm_tensor_c4v_reference_converge_reduced(A, cfg)
        return jnp.real(compute_energy_ctm_tensor(A, _c4v_to_full_env(C, T), gate))

    A = _state(_KEY7)
    v = _direction()
    g = np.asarray(jax.grad(loss)(jnp.asarray(A)))
    fd = _central_fd(lambda x: float(loss(jnp.asarray(x))), A, v)
    assert abs(float(np.sum(g * v)) - fd) <= 1e-6 * abs(fd)


# --------------------------------------------------------------------------
# The root engine
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("coeffs", "chi"), [(_KEY7, 4), (_NP0, 8)], ids=["w_minus_w", "w_w"]
)
def test_root_engine_finds_the_root_and_matches_fd(coeffs, chi):
    """Measured 3.0e-8 (key 7) and 1.6e-9 (np0); both raised before the fix."""
    from tenax.algorithms._ctm_c4v_root_implicit import (
        c4v_root_implicit_energy,
        c4v_root_implicit_energy_and_grad,
    )

    gate = _gate()
    A = _state(coeffs)
    v = _direction()
    _e, grad = c4v_root_implicit_energy_and_grad(
        _wrap_as_dense_tensor(jnp.asarray(A)), gate, chi=chi
    )
    g = np.asarray(grad.todense() if hasattr(grad, "todense") else grad)

    def energy(x):
        return float(
            c4v_root_implicit_energy(
                _wrap_as_dense_tensor(jnp.asarray(x)), gate, chi=chi
            )
        )

    fd = _central_fd(energy, A, v)
    assert abs(float(np.sum(np.real(g) * v)) - fd) <= 1e-6 * abs(fd)


def test_canonical_gauge_depends_on_the_orbit_only_for_complex_input():
    """The column phases are fixed for a complex unitary gauge too.

    With ``D' = D diag(phi)``, ``L'[0, k] = z_k phi_k`` (``phi_0 = 1``), so
    ``phi_k = conj(z_k) / |z_k|`` makes it real and positive.  On real input
    ``z_k / |z_k|`` is the same sign, so only a complex gauge tests this.
    """
    rng = np.random.default_rng(5)
    n, d2 = 4, 4
    q = _random_unitary(rng, n)
    c = (q @ np.diag([1.0, 0.6, 0.3, 0.1]) @ q.T).astype(np.complex128)
    t = rng.standard_normal((n, d2, n)) + 1j * rng.standard_normal((n, d2, n))
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    v, r = np.linalg.qr(z)
    v = v * (np.diag(r) / np.abs(np.diag(r)))[None, :]
    c_v = v.conj().T @ c @ v
    t_v = np.einsum("ak,adb,bl->kdl", v.conj(), t, v)
    # Regime: the gauge has non-real phases, and the inputs really differ.
    assert np.abs(np.imag(v)).max() > 0.1
    assert np.linalg.norm(t_v - t) > 0.1

    c1, t1 = _canonical(c, t)
    c2, t2 = _canonical(c_v, t_v)
    np.testing.assert_allclose(c1, c2, atol=1e-12)
    np.testing.assert_allclose(t1, t2, atol=1e-12)


def test_canonical_gauge_gradient_is_finite_on_a_rank_deficient_environment():
    """A null space shared by ``C`` and every ``T`` slice gives ``K`` a
    repeated zero eigenvalue; the gradient through the gauge stays finite.

    The rotation inside that null space does not change ``D^H C D`` or
    ``D^H T D``, so a regularized eigh backward (zero for a zero gap) is
    exact there, and a raw one gives ``inf * 0``.
    """
    rng = np.random.default_rng(7)
    n, d2, rank = 6, 4, 3
    # The null space is exact zero rows and columns, as a chi above the
    # environment's rank leaves them (a zero-padded corner and edge).
    q = _random_unitary(rng, rank)
    c = np.zeros((n, n))
    c[:rank, :rank] = q @ np.diag([1.0, 0.5, 0.2]) @ q.T
    t = np.zeros((n, d2, n))
    blk = rng.standard_normal((rank, d2, rank))
    t[:rank, :, :rank] = 0.5 * (blk + blk.transpose(2, 1, 0))
    # Regime: the eigh of K returns an exactly repeated zero eigenvalue.
    from tenax.algorithms._ctm_tensor_c4v import _gauge_probe

    p = _gauge_probe(d2, 0.3)
    h = np.einsum("kdl,d->kl", t, p)
    k_mat = c + 1e-2 * np.linalg.norm(c) / np.linalg.norm(h) * 0.5 * (h + h.T)
    w = np.asarray(jnp.linalg.eigvalsh(jnp.asarray(k_mat)))
    assert np.sum(w == 0.0) == n - rank, w

    def loss(c_, t_):
        d = _c4v_canonical_rotation(c_, t_)
        t_c = jnp.einsum("ak,adb,bl->kdl", d.conj(), t_, d)
        return jnp.sum(jnp.sin(3.0 * t_c)) + jnp.sum((d.conj().T @ c_ @ d) ** 2)

    gc, gt = jax.grad(loss, argnums=(0, 1))(jnp.asarray(c), jnp.asarray(t))
    assert np.all(np.isfinite(np.asarray(gc)))
    assert np.all(np.isfinite(np.asarray(gt)))
