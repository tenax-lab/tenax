"""#1275: the covariant M' SVD backward (D1) and the quarter roots (D3).

At a pair of singular values the SVD can return any rotation inside the
pair, so ``U`` and ``V`` have no derivative there.  Two quantities the 2x2
projector depends on stay smooth:

* the truncated pseudo-inverse ``X = V_k S_k^{-1} U_k^T`` (the projector
  ``P_top P_bot`` is ``A X B``), whatever happens inside a kept pair;
* the roots ``(M M^T)^{1/4}`` and ``(M^T M)^{1/4}`` of a half.

These tests check the custom backward of each against finite differences on
a spectrum with pairs split by 1e-11, which is where the shipped Lorentzian
backward fails.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_tensor_projector_2x2 import (
    _covariant_dense_svd,
    _quarter_roots,
    _regularized_dense_svd,
)

jax.config.update("jax_enable_x64", True)

N, K = 8, 4
H = 1e-6


def _matrix(values, seed):
    rng = np.random.RandomState(seed)
    q1 = np.linalg.qr(rng.standard_normal((N, N)))[0]
    q2 = np.linalg.qr(rng.standard_normal((N, N)))[0]
    return jnp.asarray(q1 @ np.diag(values) @ q2.T)


def _paired(gap):
    # Two kept pairs, a clean cut at K, then two discarded pairs.  The second
    # kept pair sits at 0.05 as in the #1275 fixture (s = 0.046, gap 9e-12):
    # there s_i^2 - s_j^2 is about the Lorentzian's eps (1e-12 of s_0^2).
    return np.array(
        [1.0, 1.0 - gap, 0.05, 0.05 - gap, 0.01, 0.01 - gap, 0.005, 0.005 - gap]
    )


def _generic():
    return np.array([1.0, 0.8, 0.5, 0.35, 0.1, 0.07, 0.05, 0.02])


def _pinv_k(svd):
    def f(M):
        U, s, Vh = svd(M)
        return (Vh[:K].T / s[:K][None, :]) @ U[:, :K].T

    return f


def _covariant(M):
    return _covariant_dense_svd(M, jnp.asarray(True), K)


def _rel_error(f, M, seed):
    rng = np.random.RandomState(seed)
    G = jnp.asarray(rng.standard_normal(f(M).shape))
    D = jnp.asarray(rng.standard_normal(M.shape))
    ad = float(jnp.sum(jax.grad(lambda m: jnp.sum(G * f(m)))(M) * D))
    fd = float(jnp.sum(G * (f(M + H * D) - f(M - H * D)))) / (2 * H)
    return abs(ad - fd) / abs(fd)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_covariant_backward_differentiates_the_projector_at_a_pair(seed):
    M = _matrix(_paired(1e-11), seed)
    assert _rel_error(_pinv_k(_covariant), M, seed) < 1e-6


def test_the_shipped_backward_fails_the_same_check():
    # The regime: the shipped backward damps the two halves of each 1/gap term
    # unequally, so they no longer cancel in X.  Under the Lorentzian F-matrix
    # this was above 1e-2; since #1328 it keeps the relative rotation and the
    # error is 5.8e-4, still 500x the covariant backward's bound.
    M = _matrix(_paired(1e-11), 0)
    assert _rel_error(_pinv_k(_regularized_dense_svd), M, 0) > 1e-4


@pytest.mark.parametrize("seed", [0, 1])
def test_the_covariant_backward_is_exact_on_a_generic_spectrum(seed):
    M = _matrix(_generic(), seed)
    assert _rel_error(_pinv_k(_covariant), M, seed) < 1e-6


def test_the_flag_off_gives_the_shipped_backward():
    M = _matrix(_paired(1e-4), 0)
    G = jnp.asarray(np.random.RandomState(5).standard_normal((N, N)))

    def loss(svd):
        return jax.grad(lambda m: jnp.sum(G * _pinv_k(svd)(m)))(M)

    off = loss(lambda m: _covariant_dense_svd(m, jnp.asarray(False), K))
    np.testing.assert_allclose(off, loss(_regularized_dense_svd), rtol=1e-12)


def _roots_sum(seed):
    rng = np.random.RandomState(seed + 10)
    GL = jnp.asarray(rng.standard_normal((N, N)))
    GR = jnp.asarray(rng.standard_normal((N, N)))

    def f(M):
        L, R = _quarter_roots(M)
        return jnp.stack([jnp.sum(GL * L), jnp.sum(GR * R)])

    return f


@pytest.mark.parametrize("values", ["paired", "generic"])
def test_the_quarter_roots_backward_matches_fd(values):
    spectrum = _paired(1e-11) if values == "paired" else _generic()
    M = _matrix(spectrum, 3)
    assert _rel_error(_roots_sum(3), M, 3) < 1e-6


def test_the_quarter_roots_are_the_svd_factor_times_an_orthogonal_matrix():
    # (M M^T)^{1/4} = (U sqrt(S)) U^T: the rotation that cancels in P.
    M = _matrix(_paired(1e-11), 4)
    L, R = _quarter_roots(M)
    U, s, Vh = jnp.linalg.svd(M)
    np.testing.assert_allclose(L, (U * jnp.sqrt(s)) @ U.T, atol=1e-12)
    np.testing.assert_allclose(R, (Vh.T * jnp.sqrt(s)) @ Vh, atol=1e-12)


def test_the_quarter_roots_backward_is_finite_on_a_rank_deficient_half():
    # Exact zero modes are truncated; their divided difference is 0, not 1/0.
    values = np.array([1.0, 1.0 - 1e-11, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0])
    M = _matrix(values, 5)
    g = jax.grad(lambda m: jnp.sum(_roots_sum(5)(m)))(M)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.max(jnp.abs(g))) < 1e7
