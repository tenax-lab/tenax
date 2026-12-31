"""Tests for the dense C4v reference-mode path."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_tensor import compute_energy_ctm_tensor
from tenax.algorithms._ctm_tensor_c4v import _c4v_to_full_env
from tenax.algorithms._ctm_tensor_c4v_reference_ad import (
    _ctm_tensor_c4v_reference_fixed_point_reduced,
    _solve_linear_adjoint,
    _truncated_eigh_lorentzian_backward,
    ctm_tensor_c4v_reference_backward,
    ctm_tensor_c4v_reference_converge_reduced,
    ctm_tensor_c4v_reference_fixed_point,
    truncated_eigh_regularized,
)
from tenax.algorithms.ipeps_config import CTMConfig, adjoint_tikhonov_for, iPEPSConfig
from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor, optimize_gs_ad
from tenax.core.tensor import DenseTensor


@pytest.fixture
def heisenberg_gate():
    d = 2
    Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    H = jnp.kron(Sz, Sz) + 0.5 * jnp.kron(Sp, Sm) + 0.5 * jnp.kron(Sm, Sp)
    return H.reshape(d, d, d, d)


def test_c4v_reference_fixed_point_returns_meta():
    A = _wrap_as_dense_tensor(jax.random.normal(jax.random.PRNGKey(0), (2, 2, 2, 2, 2)))
    cfg = CTMConfig(
        chi=4,
        max_iter=8,
        min_iter=2,
        conv_tol=1e-8,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
    )
    env, meta = ctm_tensor_c4v_reference_fixed_point(A, cfg)

    assert np.isfinite(env.C1.todense()).all()
    assert np.isfinite(env.T1.todense()).all()
    assert set(meta) >= {"iters", "residual", "converged"}
    assert 1 <= meta["iters"] <= cfg.max_iter
    assert isinstance(meta["converged"], bool)
    assert np.isfinite(meta["residual"]) or np.isinf(meta["residual"])


def test_ctmconfig_reference_mode_defaults():
    cfg = CTMConfig()
    assert cfg.ctm_ad_mode is None
    assert cfg.adjoint_solver == "bicgstab"
    assert cfg.adjoint_maxiter == 50
    assert cfg.adjoint_tol == 1e-8
    assert cfg.adjoint_degen_tol == 1e-10
    assert cfg.adjoint_diag_shift == 1e-12
    # None selects each path's own Tikhonov term (#1327): 0.0 for the
    # reference mode, whose canonical-gauge sweep has no gauge eigenvalue
    # at 1; 1e-6 for the charged C4v path, not measured without damping.
    assert cfg.adjoint_tikhonov is None
    assert adjoint_tikhonov_for(cfg, "c4v_reference") == 0.0
    assert adjoint_tikhonov_for(cfg, "c4v_charged") == 1e-6
    assert adjoint_tikhonov_for(cfg, "c4v_reference_complex") == 1e-6
    # An explicit value wins on both paths, 0.0 included.
    for tau in (0.0, 2.5e-4):
        explicit = CTMConfig(adjoint_tikhonov=tau)
        assert adjoint_tikhonov_for(explicit, "c4v_reference") == tau
        assert adjoint_tikhonov_for(explicit, "c4v_charged") == tau


def test_invalid_ctm_ad_mode_raises():
    with pytest.raises(ValueError, match="ctm_ad_mode"):
        CTMConfig(ctm_ad_mode="bad_mode")


def test_invalid_adjoint_solver_raises():
    with pytest.raises(ValueError, match="adjoint_solver"):
        CTMConfig(adjoint_solver="bad_solver")


def test_reference_mode_dispatch_is_strictly_gated(heisenberg_gate, monkeypatch):
    """Reference path dispatch should trigger only for the strict mode gate."""
    import tenax.algorithms.ipeps_optimize as _opt

    class _ReferenceCalled(Exception):
        pass

    class _DefaultCalled(Exception):
        pass

    def _reference_spy(*_args, **_kwargs):
        raise _ReferenceCalled

    def _default_spy(*_args, **_kwargs):
        raise _DefaultCalled

    monkeypatch.setattr(_opt, "_optimize_gs_ad_tensor_reference_c4v", _reference_spy)
    monkeypatch.setattr(_opt, "_optimize_gs_ad_tensor", _default_spy)

    A0 = jax.random.normal(jax.random.PRNGKey(123), (2, 2, 2, 2, 2))

    cfg_reference = iPEPSConfig(
        max_bond_dim=2,
        ctm=CTMConfig(chi=4, max_iter=3, ctm_ad_mode="c4v_reference"),
        gs_num_steps=0,
        gs_implicit_ad=True,
        gs_c4v=True,
        unit_cell="1x1",
        su_init=False,
    )
    with pytest.raises(_ReferenceCalled):
        optimize_gs_ad(heisenberg_gate, A0, cfg_reference)

    cfg_not_reference = iPEPSConfig(
        max_bond_dim=2,
        ctm=CTMConfig(chi=4, max_iter=3, ctm_ad_mode="c4v_reference"),
        gs_num_steps=0,
        gs_implicit_ad=True,
        gs_c4v=False,
        unit_cell="1x1",
        su_init=False,
    )
    with pytest.raises(_DefaultCalled):
        optimize_gs_ad(heisenberg_gate, A0, cfg_not_reference)


def test_optimize_gs_ad_reference_mode_zero_steps_runs(heisenberg_gate):
    A0 = jax.random.normal(jax.random.PRNGKey(1), (2, 2, 2, 2, 2))
    config = iPEPSConfig(
        max_bond_dim=2,
        ctm=CTMConfig(chi=4, max_iter=10, min_iter=2, ctm_ad_mode="c4v_reference"),
        gs_num_steps=0,
        gs_implicit_ad=True,
        gs_c4v=True,
        unit_cell="1x1",
        su_init=False,
    )
    A_opt, env, E = optimize_gs_ad(heisenberg_gate, A0, config)

    assert isinstance(A_opt, DenseTensor)
    assert np.isfinite(env.C1.todense()).all()
    assert np.isfinite(E)


def test_optimize_gs_ad_reference_mode_nonzero_steps_runs(heisenberg_gate):
    A0 = jax.random.normal(jax.random.PRNGKey(2), (2, 2, 2, 2, 2))
    config = iPEPSConfig(
        max_bond_dim=2,
        ctm=CTMConfig(chi=4, max_iter=10, min_iter=2, ctm_ad_mode="c4v_reference"),
        gs_num_steps=1,
        gs_implicit_ad=True,
        gs_c4v=True,
        unit_cell="1x1",
        su_init=False,
    )
    A_opt, env, E = optimize_gs_ad(heisenberg_gate, A0, config)
    assert isinstance(A_opt, DenseTensor)
    assert np.isfinite(env.C1.todense()).all()
    assert np.isfinite(E)


def test_truncated_eigh_regularized_gradient_finite_degenerate():
    key = jax.random.PRNGKey(77)
    Q, _ = jnp.linalg.qr(jax.random.normal(key, (6, 6)))
    w = jnp.array([3.0, 3.0, 2.0, 2.0, 1.0, 0.5])
    M = Q @ jnp.diag(w) @ Q.T
    M = 0.5 * (M + M.T)

    def loss(M_in):
        vals, vecs = truncated_eigh_regularized(M_in, 3)
        return jnp.sum(vals**2) + jnp.sum(vecs[:, 0] ** 2)

    grad = jax.grad(loss)(M)
    assert jnp.all(jnp.isfinite(grad))


def _finite_difference_grad(loss_fn, M, eps=1e-5):
    M_np = np.array(M)
    grad = np.zeros_like(M_np)
    for i, j in itertools.product(range(M_np.shape[0]), range(M_np.shape[1])):
        d = np.zeros_like(M_np)
        d[i, j] = eps
        plus = M_np + d
        minus = M_np - d
        grad[i, j] = (
            float(loss_fn(jnp.array(plus))) - float(loss_fn(jnp.array(minus)))
        ) / (2 * eps)
    return grad


def test_truncated_eigh_regularized_finite_difference_agreement():
    key = jax.random.PRNGKey(1234)
    M0 = jax.random.normal(key, (5, 5))
    M0 = 0.5 * (M0 + M0.T)
    key_w = jax.random.PRNGKey(1235)
    W = jax.random.normal(key_w, (5, 5))
    W = 0.5 * (W + W.T)

    def loss(M_in):
        vals, vecs = truncated_eigh_regularized(M_in, 3)
        P = vecs @ vecs.T
        return jnp.sum(vals**2) + 0.2 * jnp.trace(P @ W)

    g_ad = jax.grad(loss)(M0)
    g_fd = _finite_difference_grad(loss, M0)
    max_diff = float(jnp.max(jnp.abs(g_ad - g_fd)))
    assert max_diff < 1.5e-1, (
        f"Regularized truncated eigh FD mismatch too large: {max_diff}"
    )


def test_regularized_truncation_correction_improves_fd_error():
    key = jax.random.PRNGKey(999)
    Q, _ = jnp.linalg.qr(jax.random.normal(key, (6, 6)))
    # Near-degenerate boundary between kept/discarded sectors for k=3.
    w_spec = jnp.array([4.0, 3.0, 2.0000, 1.9999, 1.0, 0.5])
    M = Q @ jnp.diag(w_spec) @ Q.T
    M = 0.5 * (M + M.T)
    key_w = jax.random.PRNGKey(1000)
    W = jax.random.normal(key_w, (6, 6))
    W = 0.5 * (W + W.T)
    w, v = jnp.linalg.eigh(M)
    k = 3

    def loss(M_in):
        vals, vecs = truncated_eigh_regularized(M_in, k)
        P = vecs @ vecs.T
        return jnp.sum(vals**2) + 0.3 * jnp.trace(P @ W)

    g_fd = _finite_difference_grad(loss, M)
    vals, vecs = truncated_eigh_regularized(M, k)
    dvals = 2.0 * vals
    dvecs = 0.6 * (W @ vecs)
    g_ref = _truncated_eigh_lorentzian_backward(w, v, dvals, dvecs, k=k)

    # Naive backward: keep-kept only (omit kept-discarded correction)
    V_k = v[:, :k]
    w_k = w[:k]
    A = jnp.conj(V_k).T @ dvecs
    A_anti = 0.5 * (A - jnp.conj(A).T)
    gap = w_k[:, None] - w_k[None, :]
    F = gap / (gap**2 + 1e-12**2)
    F = F - jnp.diag(jnp.diag(F))
    g_naive = (
        V_k @ jnp.diag(dvals) @ jnp.conj(V_k).T + V_k @ (F * A_anti) @ jnp.conj(V_k).T
    )
    g_naive = 0.5 * (g_naive + jnp.conj(g_naive).T)

    err_ref = float(jnp.linalg.norm(g_ref - g_fd))
    err_naive = float(jnp.linalg.norm(g_naive - g_fd))
    assert err_ref <= err_naive + 1e-8, (
        f"Expected corrected regularized backward to beat/equal naive: "
        f"err_ref={err_ref}, err_naive={err_naive}"
    )


def test_reference_mode_backward_gradient_is_finite_and_deterministic(heisenberg_gate):
    cfg = CTMConfig(
        chi=4,
        max_iter=8,
        min_iter=2,
        conv_tol=1e-8,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
    )
    A0 = jax.random.normal(jax.random.PRNGKey(321), (2, 2, 2, 2, 2))

    def loss(A_data):
        A = _wrap_as_dense_tensor(A_data)
        A = A * (1.0 / (A.norm() + 1e-10))
        C, T = ctm_tensor_c4v_reference_converge_reduced(A, cfg)
        env = _c4v_to_full_env(C, T)
        return compute_energy_ctm_tensor(A, env, heisenberg_gate, 2)

    g1 = jax.grad(loss)(A0)
    g2 = jax.grad(loss)(A0)
    assert jnp.all(jnp.isfinite(g1))
    assert jnp.all(jnp.isfinite(g2))
    assert jnp.allclose(g1, g2, rtol=1e-10, atol=1e-10)


def test_reference_mode_krylov_backward_residual_below_threshold():
    cfg = CTMConfig(
        chi=4,
        max_iter=8,
        min_iter=2,
        conv_tol=1e-8,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
        adjoint_solver="bicgstab",
        adjoint_maxiter=30,
        adjoint_tol=1e-8,
    )
    A = _wrap_as_dense_tensor(
        jax.random.normal(jax.random.PRNGKey(404), (2, 2, 2, 2, 2))
    )
    A = A * (1.0 / (A.norm() + 1e-10))
    C, T, _fwd = _ctm_tensor_c4v_reference_fixed_point_reduced(A, cfg)
    g_c = C * 0.1
    g_t = T * 0.1
    dA, meta = ctm_tensor_c4v_reference_backward(
        A, C, T, g_c, g_t, cfg, P_ref=_fwd["P_ref"]
    )
    assert isinstance(dA, DenseTensor)
    assert jnp.all(jnp.isfinite(dA.todense()))
    assert meta["residual"] <= max(cfg.adjoint_tol * 10.0, 1e-12)


def test_reference_mode_krylov_fallback_to_gmres(monkeypatch):
    import tenax.algorithms._ctm_tensor_c4v_reference_ad as reference_mod

    cfg = CTMConfig(
        ctm_ad_mode="c4v_reference",
        adjoint_solver="bicgstab",
        adjoint_maxiter=20,
        adjoint_tol=1e-8,
    )

    def _apply(v):
        return v

    rhs = (jnp.array([1.0, -2.0, 3.0]),)

    def _bad_bicg(*_args, **_kwargs):
        bad = (jnp.array([100.0, 100.0, 100.0]),)
        return bad, None

    monkeypatch.setattr(reference_mod, "_krylov_bicgstab", _bad_bicg)
    _lam, meta = _solve_linear_adjoint(_apply, rhs, cfg)
    assert meta["used_fallback"] is True
    assert meta["solver_used"] == "gmres"
    assert meta["residual"] <= max(cfg.adjoint_tol * 10.0, 1e-12)


def test_complex_adjoint_gradient_is_hermitian():
    key_r = jax.random.PRNGKey(2001)
    key_i = jax.random.PRNGKey(2002)
    X = jax.random.normal(key_r, (5, 5)) + 1j * jax.random.normal(key_i, (5, 5))
    M = 0.5 * (X + jnp.conj(X).T)
    key_wr = jax.random.PRNGKey(2003)
    key_wi = jax.random.PRNGKey(2004)
    W = jax.random.normal(key_wr, (5, 5)) + 1j * jax.random.normal(key_wi, (5, 5))
    W = 0.5 * (W + jnp.conj(W).T)

    def loss(M_in):
        vals, vecs = truncated_eigh_regularized(M_in, 3)
        P = vecs @ jnp.conj(vecs).T
        return jnp.real(jnp.sum(vals**2) + 0.15 * jnp.trace(P @ W))

    grad = jax.grad(loss)(M)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.max(jnp.abs(grad - jnp.conj(grad).T)) < 1e-10


def test_complex_adjoint_backward_output_is_hermitian():
    key = jax.random.PRNGKey(2010)
    X = jax.random.normal(key, (4, 4)) + 1j * jax.random.normal(
        jax.random.PRNGKey(2011), (4, 4)
    )
    M = 0.5 * (X + jnp.conj(X).T)
    w, v = jnp.linalg.eigh(M)
    k = 2
    dw = jax.random.normal(jax.random.PRNGKey(2012), (k,))
    dV = jax.random.normal(jax.random.PRNGKey(2013), (4, k)) + 1j * jax.random.normal(
        jax.random.PRNGKey(2014), (4, k)
    )
    dM = _truncated_eigh_lorentzian_backward(w, v, dw, dV, k=k)
    assert jnp.all(jnp.isfinite(dM))
    assert jnp.max(jnp.abs(dM - jnp.conj(dM).T)) < 1e-10


# ---------------------------------------------------------------------------
# Tikhonov damping on the linear adjoint system
# ---------------------------------------------------------------------------


def _reference_backward_on_random_A(cfg: CTMConfig, seed: int = 512):
    """Run one reference-mode adjoint backward on a normalized random A."""
    A = _wrap_as_dense_tensor(
        jax.random.normal(jax.random.PRNGKey(seed), (2, 2, 2, 2, 2))
    )
    A = A * (1.0 / (A.norm() + 1e-10))
    C, T, _fwd = _ctm_tensor_c4v_reference_fixed_point_reduced(A, cfg)
    g_c = C * 0.1
    g_t = T * 0.1
    dA, meta = ctm_tensor_c4v_reference_backward(
        A, C, T, g_c, g_t, cfg, P_ref=_fwd["P_ref"]
    )
    return dA, meta


def _make_reference_cfg(**overrides) -> CTMConfig:
    base = dict(
        chi=4,
        max_iter=8,
        min_iter=2,
        conv_tol=1e-8,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
        adjoint_solver="bicgstab",
        adjoint_maxiter=30,
        adjoint_tol=1e-8,
    )
    base.update(overrides)
    return CTMConfig(**base)


def test_adjoint_tikhonov_is_surfaced_in_meta():
    """Backward meta should report the tau value actually used."""
    cfg = _make_reference_cfg(adjoint_tikhonov=2.5e-4)
    _dA, meta = _reference_backward_on_random_A(cfg)
    assert meta["tikhonov"] == pytest.approx(2.5e-4)


def test_the_reference_backward_is_undamped_by_default():
    """With ``adjoint_tikhonov`` unset, the solve runs with tau = 0 (#1327)."""
    cfg = _make_reference_cfg()
    assert cfg.adjoint_tikhonov is None
    _dA, meta = _reference_backward_on_random_A(cfg)
    assert meta["tikhonov"] == 0.0


def test_the_complex_reference_backward_keeps_a_damped_default():
    """Complex input keeps 1e-6: the undamped solve is measured on real input
    only, and the complex forward keeps the #1324 alignment (#1327)."""
    cfg = _make_reference_cfg()
    A = jax.random.normal(jax.random.PRNGKey(404), (2, 2, 2, 2, 2)) * (1 + 0.5j)
    A = _wrap_as_dense_tensor(A / jnp.linalg.norm(A))
    C, T, fwd = _ctm_tensor_c4v_reference_fixed_point_reduced(A, cfg)
    assert fwd["P_ref"] is not None  # regime: the complex path
    _dA, meta = ctm_tensor_c4v_reference_backward(
        A, C, T, C * 0.1, T * 0.1, cfg, P_ref=fwd["P_ref"]
    )
    assert meta["tikhonov"] == 1e-6


def test_an_explicit_tikhonov_overrides_the_reference_default():
    cfg = _make_reference_cfg(adjoint_tikhonov=1e-6)
    _dA, meta = _reference_backward_on_random_A(cfg)
    assert meta["tikhonov"] == 1e-6


def test_adjoint_tikhonov_zero_meta_reflects_zero():
    cfg = _make_reference_cfg(adjoint_tikhonov=0.0)
    _dA, meta = _reference_backward_on_random_A(cfg)
    assert meta["tikhonov"] == 0.0


def test_adjoint_tikhonov_changes_gradient():
    """Non-zero tau must visibly change ``dA`` compared to tau=0.

    This is the wiring check: if the Tikhonov branch were ever
    accidentally dropped, the gradient would be identical across any
    choice of tau and this test would fail.
    """
    cfg_zero = _make_reference_cfg(adjoint_tikhonov=0.0)
    cfg_damped = _make_reference_cfg(adjoint_tikhonov=1e-2)

    dA_zero, _ = _reference_backward_on_random_A(cfg_zero)
    dA_damped, _ = _reference_backward_on_random_A(cfg_damped)

    assert jnp.all(jnp.isfinite(dA_zero.todense()))
    assert jnp.all(jnp.isfinite(dA_damped.todense()))

    diff_norm = float(jnp.linalg.norm(dA_zero.todense() - dA_damped.todense()))
    zero_norm = float(jnp.linalg.norm(dA_zero.todense()))
    # 1e-2 is a large tau — the gradient should differ well above
    # floating-point noise but not be degenerate (still similar order).
    assert diff_norm > 1e-6 * max(zero_norm, 1.0), (
        f"Gradients look identical across tau=0 and tau=1e-2 "
        f"(diff_norm={diff_norm:.3e}); the Tikhonov branch may have "
        f"regressed."
    )


def test_adjoint_tikhonov_damped_system_converges_to_biased_solution():
    """Hand-crafted near-singular ``(I - J^T)``: verify Tikhonov math.

    Bypasses the full CTM backward and calls ``_solve_linear_adjoint``
    directly with a diagonal matvec whose spectrum has one ~zero
    eigenvalue. Wrapping the matvec with ``+ tau * I`` makes the system
    well-conditioned; the resulting solution is the Tikhonov-biased
    ``lam_i = rhs_i / (spec_i + tau)``.

    This documents the mathematical principle the integration tests
    above depend on.
    """
    spec = jnp.array([1e-10, 0.5, 1.0, 1.5, 2.0])
    rhs = (jnp.ones(5),)

    def apply_raw(v):
        return (v[0] * spec,)

    tau = 1e-3

    def apply_damped(v):
        base = apply_raw(v)
        return (base[0] + tau * v[0],)

    cfg_damped = _make_reference_cfg(
        adjoint_solver="bicgstab",
        adjoint_maxiter=20,
        adjoint_tol=1e-10,
        adjoint_tikhonov=tau,
    )
    lam, meta = _solve_linear_adjoint(apply_damped, rhs, cfg_damped)
    assert meta["converged"] is True
    # Tikhonov-biased solution: lam_i = rhs_i / (spec_i + tau).
    expected = rhs[0] / (spec + tau)
    assert jnp.allclose(lam[0], expected, atol=1e-6)
    # Sanity check the shift: for the near-null mode, damped solution is
    # ~1/tau, not ~1/spec, because tau dominates.
    assert jnp.abs(lam[0][0] - 1.0 / tau) < 1e-3


# Tikhonov damping is covered by:
#   - test_adjoint_tikhonov_damped_system_converges_to_biased_solution
#     (mathematical principle: ``+ tau * I`` shift gives the expected
#     Tikhonov-biased solution on a hand-crafted near-singular system).
#   - test_adjoint_tikhonov_changes_gradient
#     (integration: tau=0 vs tau=1e-2 produces different gradients on a
#     real CTM backward).
# A separate "L-BFGS escapes the -0.5 saddle within 3 steps" assertion
# was fragile on CPU and is dropped — it tested optimizer step count more
# than Tikhonov correctness.


# ---------------------------------------------------------------------------
# #1324: the forward fixed point must hold element-wise, and the gradient
# must match finite differences
# ---------------------------------------------------------------------------

# A D=2 C4v state from ten c4v_reference L-BFGS steps on the rotated
# Heisenberg gate (benchmarks/bench_c4v_root_implicit.py, seed 0), stored as
# its coefficients in the build_c4v_basis(2, 2) basis.  Its corner spectrum
# at chi=8 is non-degenerate; before #1324 the c4v_reference gradient missed
# finite differences by a factor of 3 on it.  A random C4v tensor does not
# show the defect.
_STATE_1324 = (
    0.045200089198,
    -0.176833009406,
    0.049128480972,
    -0.179761818799,
    0.129526241742,
    -0.286101526047,
    -0.234207994529,
    -0.338146813039,
    -0.571158478683,
    -0.550333120934,
    0.184095004900,
    0.033938394279,
)


def _state_1324():
    from tenax.algorithms.ipeps import build_c4v_basis, c4v_tensor_from_coeffs

    basis = jnp.array(build_c4v_basis(2, 2))
    data = c4v_tensor_from_coeffs(jnp.asarray(_STATE_1324), basis, (2, 2, 2, 2, 2))
    return np.array(data), basis


def _cfg_1324(**overrides) -> CTMConfig:
    base = dict(
        chi=8,
        max_iter=200,
        conv_tol=1e-10,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
        adjoint_solver="gmres",
        adjoint_maxiter=2000,
        adjoint_tol=1e-10,
        adjoint_tikhonov=0.0,
    )
    base.update(overrides)
    return CTMConfig(**base)


def _rel(new, old) -> float:
    return float(
        jnp.linalg.norm(new.todense() - old.todense()) / jnp.linalg.norm(old.todense())
    )


def test_reference_forward_is_an_elementwise_fixed_point_1324():
    """One more canonical-gauge sweep leaves (C, T) unchanged, element-wise.

    The implicit backward differentiates ``x* = f(x*)``.  A plain sweep
    rephases the projector freely, so the converged T changes by O(1) on the
    next sweep; the fixture must show that (else it cannot see #1324), and
    the sweep in the canonical gauge must not.
    """
    from tenax.algorithms._ctm_tensor_c4v import _c4v_sweep_with_projector
    from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

    data, _ = _state_1324()
    A = _wrap_as_dense_tensor(jnp.asarray(data))
    cfg = _cfg_1324()
    C, T, meta = _ctm_tensor_c4v_reference_fixed_point_reduced(A, cfg)
    assert meta["converged"], meta
    assert meta["gauge_residual"] < cfg.conv_tol

    # Regime: the corner spectrum is non-degenerate (a phase gauge is all
    # there is to fix), and a plain sweep does move T element-wise.
    s = np.sort(np.abs(np.diag(np.asarray(C.todense()))))[::-1]
    assert np.min(-np.diff(s) / s[0]) > 1e-3, s
    a = _build_double_layer_tensor(A)
    _C, T_plain, _P = _c4v_sweep_with_projector(C, T, a, cfg.chi, "eigh")
    assert _rel(T_plain, T) > 1e-2

    C2, T2, _P = _c4v_sweep_with_projector(
        C, T, a, cfg.chi, "eigh", canonical_gauge=True
    )
    assert _rel(C2, C) < 1e-9
    assert _rel(T2, T) < 1e-9


def test_reference_gradient_matches_finite_differences_1324():
    """The full c4v_reference gradient agrees with a central difference.

    Measured: relative error 1.0e-7 with the fix, 2.0 before it (#1324).
    The direction is a fixed random C4v tensor; the FD is stable in h
    (0.0246173 / 0.0246171 / 0.0246171 at h = 1e-3 / 3e-4 / 1e-4).
    """
    from tenax.algorithms._ctm_tensor_energy import (
        compute_energy_ctm_tensor as energy_fn,
    )
    from tenax.algorithms.ipeps import (
        c4v_coeffs_from_tensor,
        c4v_tensor_from_coeffs,
        heisenberg_gate,
        sublattice_rotate_gate,
    )

    data, basis = _state_1324()
    shape = data.shape
    gate = sublattice_rotate_gate(heisenberg_gate())
    cfg = _cfg_1324()

    def loss(d):
        At = _wrap_as_dense_tensor(d)
        C, T = ctm_tensor_c4v_reference_converge_reduced(At, cfg)
        return energy_fn(At, _c4v_to_full_env(C, T), gate)

    rng = np.random.default_rng(1)
    v = np.array(
        c4v_tensor_from_coeffs(
            c4v_coeffs_from_tensor(jnp.asarray(rng.standard_normal(shape)), basis),
            basis,
            shape,
        )
    )
    v /= np.linalg.norm(v)

    g = np.asarray(jax.grad(loss)(jnp.asarray(data)))
    gv = float(np.sum(np.real(g) * v))
    h = 1e-4
    e_plus = float(np.real(loss(jnp.asarray(data + h * v))))
    e_minus = float(np.real(loss(jnp.asarray(data - h * v))))
    fd = (e_plus - e_minus) / (2 * h)
    assert abs(fd) > 1e-2  # the direction is not a near-null one
    # 1e-6 sits 10x above the fixed path (1.0e-7, the FD floor here) and
    # 25-80x below the mutants that drop the alignment from either half of
    # the backward or from the sweep (2.5e-5 to 8.1e-5).
    assert abs(gv - fd) / abs(fd) < 1e-6, (gv, fd)
