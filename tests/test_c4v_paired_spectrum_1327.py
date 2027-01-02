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


def _wrap_like(template, data):
    from tenax.core.tensor import DenseTensor

    return DenseTensor(jnp.asarray(data), template.indices)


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


def _complex_state(seed: int) -> np.ndarray:
    basis = _basis().astype(jnp.complex128)
    rng = np.random.default_rng(seed)
    nb = basis.shape[0]
    coef = rng.standard_normal(nb) + 1j * rng.standard_normal(nb)
    data = np.array(c4v_tensor_from_coeffs(jnp.asarray(coef), basis, _SHAPE))
    return data / np.linalg.norm(data)


def test_canonical_gauge_is_real_orthogonal_on_complex_input():
    """For a complex state the C4v gauge group is real orthogonal, not unitary.

    ``_c4v_to_full_env`` builds the other orientations by transposing, so a
    complex unitary rotation changes the energy (a diagonal phase by 7.6e-4
    on this state) and only a real orthogonal one is a gauge.  The canonical
    ``D`` must be in that group, and the canonical pair must depend on the
    real orthogonal orbit only.
    """
    gate = _gate()
    A = _wrap_as_dense_tensor(jnp.asarray(_complex_state(0)))
    C, T = ctm_tensor_c4v_reference_converge_reduced(A, _cfg(4))
    c = np.asarray(C.todense())
    t = np.asarray(T.todense())
    # Regime: a genuinely complex environment.
    assert np.abs(t.imag).max() > 1e-2

    def energy(c_, t_):
        env = _c4v_to_full_env(_wrap_like(C, c_), _wrap_like(T, t_))
        return float(np.real(compute_energy_ctm_tensor(A, env, gate)))

    rng = np.random.default_rng(5)
    v = _random_unitary(rng, c.shape[0])  # real orthogonal
    c_v = v.T @ c @ v
    t_v = np.einsum("ak,adb,bl->kdl", v, t, v)
    assert np.linalg.norm(t_v - t) > 0.1

    d = np.asarray(_c4v_canonical_rotation(jnp.asarray(c_v), jnp.asarray(t_v)))
    assert np.abs(d.imag).max() == 0.0
    c1, t1 = _canonical(c, t)
    c2, t2 = _canonical(c_v, t_v)
    np.testing.assert_allclose(c1, c2, atol=1e-12)
    np.testing.assert_allclose(t1, t2, atol=1e-12)
    e0 = energy(c, t)
    assert abs(energy(c2, t2) - e0) <= 1e-12 * abs(e0)


def test_both_engines_match_fd_on_a_complex_state():
    """The complex root engine keeps its polar alignment (2e-9 against FD
    here); a real canonical ``D`` on top of eigh's complex phases gave 2e-6,
    and the unitary one 30% (Codex on #1331)."""
    from tenax.algorithms._ctm_c4v_root_implicit import (
        c4v_root_implicit_energy,
        c4v_root_implicit_energy_and_grad,
    )

    gate = _gate()
    cfg = _cfg(4)
    A = _complex_state(0)
    v = _complex_state(1)

    def ref_loss(data):
        a = _wrap_as_dense_tensor(data)
        C, T = ctm_tensor_c4v_reference_converge_reduced(a, cfg)
        return jnp.real(compute_energy_ctm_tensor(a, _c4v_to_full_env(C, T), gate))

    g_ref = np.asarray(jax.grad(ref_loss)(jnp.asarray(A)))
    fd_ref = _central_fd(lambda x: float(ref_loss(jnp.asarray(x))), A, v)
    assert abs(float(np.real(np.sum(g_ref * v))) - fd_ref) <= 1e-6 * abs(fd_ref)

    _e, g = c4v_root_implicit_energy_and_grad(
        _wrap_as_dense_tensor(jnp.asarray(A)), gate, chi=4
    )
    g = np.asarray(g.todense() if hasattr(g, "todense") else g)

    def root_energy(x):
        return float(
            np.real(
                c4v_root_implicit_energy(
                    _wrap_as_dense_tensor(jnp.asarray(x)), gate, chi=4
                )
            )
        )

    fd = _central_fd(root_energy, A, v)
    assert abs(float(np.real(np.sum(g * v))) - fd) <= 1e-6 * abs(fd)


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


def test_reference_polish_converges_on_a_complex_state():
    """Complex input polishes against a fixed reference projector (#1324).

    The real canonical gauge cannot remove the eigensolver's complex column
    phases: on this state its polish ended at a change of 0.591 after 200
    sweeps, and the adjoint did not converge (Codex on #1331).  This path
    gives main's numbers here.
    """
    from tenax.algorithms._ctm_tensor_c4v_reference_ad import (
        _ctm_tensor_c4v_reference_fixed_point_reduced,
    )

    gate = _gate()
    cfg = _cfg(4)
    A = _complex_state(5)
    _C, T, meta = _ctm_tensor_c4v_reference_fixed_point_reduced(
        _wrap_as_dense_tensor(jnp.asarray(A)), cfg
    )
    # Regime: a genuinely complex environment.
    assert np.abs(np.asarray(T.todense()).imag).max() > 1e-2
    assert meta["P_ref"] is not None
    # As on main: the aligned polish does not reach conv_tol on this state
    # (4.4e-7 after 200 sweeps, 2.2e-6 after 1000), but stays far below the
    # canonical-gauge 0.591, and the gradient below matches FD to ~1e-8.
    assert meta["gauge_residual"] < 1e-5

    def loss(data):
        a = _wrap_as_dense_tensor(data)
        C, T = ctm_tensor_c4v_reference_converge_reduced(a, cfg)
        return jnp.real(compute_energy_ctm_tensor(a, _c4v_to_full_env(C, T), gate))

    v = _complex_state(6)
    g = np.asarray(jax.grad(loss)(jnp.asarray(A)))
    fd = _central_fd(lambda x: float(loss(jnp.asarray(x))), A, v)
    assert abs(float(np.real(np.sum(g * v))) - fd) <= 1e-6 * abs(fd)
