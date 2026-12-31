"""AD-vs-finite-difference gates on the decomposition adjoints (#750, #751, #753).

Primarily the SVD kernel ``_svd_sector_backward``; the sibling
``regularized_eigh`` is covered at the end, because it shared the same complex
cotangent-convention defect (#753).

This is the test that was missing.  Before it, 107 core tests passed
*identically* with and without a bug that put the off-diagonal (F-matrix)
contribution of ``_svd_sector_backward`` at exactly -0.5x its correct value:
nothing compared an SVD-path gradient to a trustworthy independent reference.
The existing gates assert finiteness, direction, determinism, or
``implicit == explicit`` -- and that last one *cancels* the bug, because both
sides share the same primitive.

Finite differences are taken on exactly the gauge-fixed forward being
differentiated, so every sign/phase convention cancels: the comparison is
gauge-free by construction and needs no analytic reference.

Three defects are pinned here:

* **#750** ``F_ij`` index order and a spurious ``1/2`` on the antisymmetric
  projections, together giving ``-0.5x`` on terms 2 and 3.
* **#751a** ``_fix_svd_signs`` scaled ``U[:, j]`` and ``Vh[j, :]`` by the *same*
  ``conj(phase_j)``, multiplying term ``j`` of ``U diag(s) Vh`` by
  ``conj(phase_j)**2``.  That is 1 only for real ``+-1``; for a genuine complex
  phase it destroyed the reconstruction (measured 100% error).
* **#751b** the kernel was stated in the textbook cotangent convention while
  JAX's cotangents for a real-valued loss of a complex input are the conjugate
  of that, and the complex-only Wan & Zhang phase term was missing.

Scope note -- what is deliberately *not* asserted to machine precision:

* **Truncation.**  Terms 4/5 are the ``s_discarded -> 0`` limit of the
  kept/discarded coupling.  The error vanishes with the discarded weight (see
  ``test_truncation_error_vanishes_with_discarded_weight``), so it is a
  controlled approximation, not a defect.  Tracked in #752.
* **Phase-dependent complex losses.**  A loss that reads ``U`` or ``Vh``
  entrywise depends on the gauge that ``_fix_svd_signs`` pins, and the adjoint
  does not differentiate through that gauge fixing.  Every physical loss
  (energies, observables, CTM projectors composed into a fixed point) is
  gauge-invariant, which is what the complex gates below use.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tenax.algorithms._ad_primitives import (
    _fix_svd_signs,
    _svd_sector_backward,
    regularized_eigh,
    regularized_svd,
    truncated_svd_ad,
)
from tenax.linalg import _dense_svd


def _fd_grad(fn, M, h=1e-6):
    """Central-difference gradient in JAX's cotangent convention.

    For a real-valued ``fn`` of a complex input JAX's ``grad`` returns
    ``dL/dRe - i dL/dIm``; for a real input it is just ``dL/dRe``.  Calibrated
    against closed-form gradients in ``test_the_fd_harness_is_itself_correct``.
    """
    M = np.asarray(M)
    out = np.zeros_like(M)
    shifts = ((h + 0j, 1.0), (1j * h, -1j)) if np.iscomplexobj(M) else ((h, 1.0),)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            for step, mul in shifts:
                Mp, Mm = M.copy(), M.copy()
                Mp[i, j] += step
                Mm[i, j] -= step
                out[i, j] += (
                    mul
                    * (float(fn(jnp.asarray(Mp))) - float(fn(jnp.asarray(Mm))))
                    / (2 * h)
                )
    return out


def _agreement(fn, M):
    """Return ``(relative_error, cosine)`` between AD and FD gradients."""
    g_ad = np.asarray(jax.grad(fn)(jnp.asarray(M)))
    g_fd = _fd_grad(fn, M)
    cos = float(np.vdot(g_ad, g_fd).real) / (
        np.linalg.norm(g_ad) * np.linalg.norm(g_fd)
    )
    rel = float(np.linalg.norm(g_ad - g_fd) / np.linalg.norm(g_fd))
    return rel, cos


def _rng(seed=7):
    return np.random.default_rng(seed)


def _mat(rng, shape, complex_):
    if complex_:
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return rng.standard_normal(shape)


# ---------------------------------------------------------------------------
# 0. The harness must be trustworthy before it can judge the kernel.
# ---------------------------------------------------------------------------


def test_the_fd_harness_is_itself_correct():
    """Calibrate ``_fd_grad`` on functions with closed-form gradients.

    Without this, a wrong FD convention reads as a kernel defect.  That trap
    fired during the #750 investigation: an FD built as ``d/dRe + i d/dIm``
    made *JAX's own* SVD VJP look broken (cos = -0.03).
    """
    rng = _rng()
    n = 5
    for complex_ in (False, True):
        M = _mat(rng, (n, n), complex_)
        W = _mat(rng, (n, n), complex_)
        for tag, fn in (
            ("linear", lambda A, W=W: jnp.real(jnp.sum(jnp.conj(W) * A))),
            ("bilinear", lambda A, W=W: jnp.real(jnp.sum(jnp.conj(W) * (A @ A)))),
            ("norm^2", lambda A: jnp.sum(jnp.abs(A) ** 2)),
        ):
            rel, cos = _agreement(fn, M)
            assert rel < 1e-6, (
                f"FD harness wrong on {tag} (complex={complex_}): {rel:.2e}"
            )
            assert cos > 1 - 1e-9, f"FD harness direction wrong on {tag}: {cos}"

    # ...and against a reference SVD VJP that is known-good.
    M = _mat(rng, (n, n), True)
    W = _mat(rng, (n, n), True)

    def ref(A):
        U, s, Vh = jnp.linalg.svd(A, full_matrices=False)
        return jnp.real(jnp.sum(jnp.conj(W) * (U @ jnp.diag(s**2) @ Vh)))

    rel, cos = _agreement(ref, M)
    assert rel < 1e-6 and cos > 1 - 1e-9, (
        f"harness disagrees with jnp SVD VJP: {rel:.2e}"
    )


# ---------------------------------------------------------------------------
# 1. #751a -- the forward gauge fix must preserve the factorisation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_fix_svd_signs_preserves_the_reconstruction(complex_):
    """``U diag(s) Vh == M`` must survive gauge fixing.

    The shipped version scaled both ``U[:, j]`` and ``Vh[j, :]`` by
    ``conj(phase_j)``, so the reconstruction picked up ``conj(phase_j)**2``.
    Harmless for real ``+-1`` signs, catastrophic for complex: this assertion
    failed at ``1.1e+01`` on a norm-10 matrix.
    """
    rng = _rng(3)
    n = 6
    M = jnp.asarray(_mat(rng, (n, n), complex_))

    U0, s0, Vh0 = _dense_svd(M, full_matrices=False)
    U, s, Vh = _fix_svd_signs(U0, s0, Vh0)

    err = float(jnp.linalg.norm(U @ jnp.diag(s) @ Vh - M))
    scale = float(jnp.linalg.norm(M))
    assert err / scale < 1e-12, (
        f"gauge fixing broke the SVD: ||U s Vh - M||/||M|| = {err / scale:.3e}"
    )

    # the gauge fix must still be a gauge fix: U, Vh stay isometric
    assert float(jnp.linalg.norm(U.conj().T @ U - jnp.eye(n))) < 1e-10
    assert float(jnp.linalg.norm(Vh @ Vh.conj().T - jnp.eye(n))) < 1e-10


def test_fix_svd_signs_actually_fixes_the_gauge():
    """The point of the helper: max-|U| entry of each column is real-positive."""
    rng = _rng(4)
    n = 6
    M = jnp.asarray(_mat(rng, (n, n), True))
    U, _s, _Vh = _fix_svd_signs(*_dense_svd(M, full_matrices=False))
    lead = U[jnp.argmax(jnp.abs(U), axis=0), jnp.arange(n)]
    assert np.allclose(np.asarray(jnp.imag(lead)), 0.0, atol=1e-12)
    assert np.all(np.asarray(jnp.real(lead)) > 0)


# ---------------------------------------------------------------------------
# 2. #750/#751b -- the adjoint, full rank (no truncation terms in play).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_full_rank_svd_gradient_matches_finite_differences(complex_):
    """The headline gate.  With the -0.5x bug this gave cos ~ -0.57."""
    rng = _rng(11)
    n = 6
    M = _mat(rng, (n, n), complex_)
    W = _mat(rng, (n, n), complex_)

    def loss(A):
        U, s, Vh = regularized_svd(A)
        return jnp.real(jnp.sum(jnp.conj(W) * (U @ jnp.diag(s**2) @ Vh)))

    rel, cos = _agreement(loss, M)
    assert cos > 1 - 1e-9, f"gradient DIRECTION wrong: cos={cos:.9f}"
    assert rel < 1e-6, f"gradient MAGNITUDE wrong: rel={rel:.3e}"


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_singular_value_gradient_matches_finite_differences(complex_):
    """``sum(s)`` exercises term 1 alone -- isolates the conjugation convention."""
    rng = _rng(12)
    n = 6
    M = _mat(rng, (n, n), complex_)
    rel, cos = _agreement(lambda A: jnp.sum(regularized_svd(A)[1]), M)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


def test_real_gradient_is_exact_for_a_phase_dependent_loss():
    """Reading ``U``/``Vh`` entrywise is fine in the real case.

    The real gauge fix is a discrete ``+-1``, locally constant in ``M``, so it
    contributes nothing to the derivative.  (Its complex counterpart is a
    continuous phase and does contribute -- see the module docstring.)  This is
    the exact configuration reported in #750: ``cos = -0.570746546``.
    """
    rng = _rng(13)
    n = 6
    M = rng.standard_normal((n, n))
    W = rng.standard_normal((n, n))
    Z = rng.standard_normal((n, n))

    def loss(A):
        U, s, Vh = regularized_svd(A)
        return jnp.sum(W * U) + jnp.sum(Z * Vh) + jnp.sum(s)

    rel, cos = _agreement(loss, M)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


def test_off_diagonal_contribution_is_not_halved():
    """Scale-sensitive gate on terms 2/3 in isolation.

    The ``s`` term is omitted so the loss depends *only* on the off-diagonal
    (``dU``/``dVh``) contribution -- the part #750 put at ``-0.5x``.  A cosine
    gate cannot see a constant factor, so this asserts the magnitude against
    FD, and reports the measured ratio on failure.

    The reference is finite differences, deliberately not ``jnp.linalg.svd``:
    JAX does not gauge-fix, so its ``U``/``Vh`` differ from the gauge-fixed
    ones by a per-column sign and the two gradients answer different questions.
    """
    rng = _rng(14)
    n = 6
    M = rng.standard_normal((n, n))
    W = rng.standard_normal((n, n))
    Z = rng.standard_normal((n, n))

    def loss(A):
        U, _s, Vh = regularized_svd(A)
        return jnp.sum(W * U) + jnp.sum(Z * Vh)

    g_ad = np.asarray(jax.grad(loss)(jnp.asarray(M)))
    g_fd = _fd_grad(loss, M)
    ratio = float(np.vdot(g_fd, g_ad).real / np.vdot(g_fd, g_fd).real)
    rel = float(np.linalg.norm(g_ad - g_fd) / np.linalg.norm(g_fd))
    assert abs(ratio - 1.0) < 1e-5 and rel < 1e-6, (
        f"off-diagonal contribution is {ratio:.9f}x finite differences "
        f"(rel={rel:.3e}); -0.5 is the #750 signature"
    )


# ---------------------------------------------------------------------------
# 3. #752 -- truncation is exact, at any discarded weight.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_truncated_gradient_is_exact_when_nothing_is_discarded(complex_):
    """Baseline: negligible discarded weight, where even the old limit was exact."""
    rng = _rng(15)
    n, k = 6, 3
    Ug, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    Vg, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    M = Ug @ np.diag([4.0, 3.0, 2.0, 1e-7, 5e-8, 2e-8]) @ Vg.conj().T
    W = _mat(rng, (n, n), complex_)

    def loss(A):
        U, s, Vh = truncated_svd_ad(A, k)
        return jnp.real(jnp.sum(jnp.conj(W) * (U @ jnp.diag(s**2) @ Vh)))

    rel, cos = _agreement(loss, M)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


@pytest.mark.parametrize("tail", [2e-1, 2e-2, 2e-3])
def test_truncated_gradient_is_exact_at_any_discarded_weight(tail):
    """#752: the truncated adjoint is exact, not a small-discarded-weight limit.

    Terms 4/5 used to handle the kept/discarded coupling with weight
    ``1/s_kept``, the ``s_discarded -> 0`` limit of the exact
    ``s_j / (s_j^2 - s_r^2)``.  Its error tracked the discarded weight -- 2.2e-02
    at ``s_disc/s_kept = 0.1``, falling ~10x per decade -- so it was a genuine
    approximation, and a test could only assert that it *shrank*.

    Zero-padding the cotangents onto the full spectrum makes the adjoint exact
    instead, because the truncated factors are a slice of the full SVD.  The
    error is now flat at the finite-difference noise floor (~2.4e-09) across
    this whole sweep, so the assertion is exactness at every point.

    The largest ``tail`` here discards 10% of the leading singular value -- well
    past where the old limit was defensible.
    """
    rng = _rng(16)
    n, k = 6, 3
    Ug, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Vg, _ = np.linalg.qr(rng.standard_normal((n, n)))
    W = rng.standard_normal((n, n))

    def loss(A):
        U, s, Vh = truncated_svd_ad(A, k)
        return jnp.sum(W * (U @ jnp.diag(s**2) @ Vh))

    M = Ug @ np.diag([4.0, 3.0, 2.0, tail, tail / 2, tail / 4]) @ Vg.T
    rel, cos = _agreement(loss, M)
    assert cos > 1 - 1e-9, f"direction lost at discarded={tail}: cos={cos:.9f}"
    assert rel < 1e-6, (
        f"truncated adjoint is not exact at discarded={tail}: rel={rel:.3e} "
        "-- the s_discarded -> 0 approximation has come back (#752)"
    )


def test_truncated_gradient_is_exact_for_non_square_matrices():
    """Padding must not disturb the genuine null space (``m > p``).

    After padding, terms 4/5 no longer carry the kept/discarded coupling -- they
    carry only the true null space, which exists solely for tall inputs.  Both
    orientations are checked so a null-space regression cannot hide.
    """
    rng = _rng(17)
    for m, n in ((8, 5), (5, 8)):
        k = 3
        M = rng.standard_normal((m, n))
        W = rng.standard_normal((m, n))

        def loss(A, W=W, k=k):
            U, s, Vh = truncated_svd_ad(A, k)
            return jnp.sum(W * (U @ jnp.diag(s**2) @ Vh))

        rel, cos = _agreement(loss, M)
        assert cos > 1 - 1e-9 and rel < 1e-6, f"({m}x{n}) rel={rel:.3e} cos={cos:.9f}"


def test_truncated_gradient_is_finite_on_rank_deficient_input():
    """Exact zeros in the spectrum must stay finite, not divide by sigma=0.

    The rank mask covers kept-but-zero columns, whose cotangents are gauge-
    arbitrary.  Discarded indices are deliberately left unmasked -- their padded
    cotangents are zero, so they inject nothing -- and this pins that the choice
    does not produce NaN/inf through the 1/(s_j^2 - s_r^2) entries.
    """
    rng = _rng(18)
    n = 6
    Ug, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Vg, _ = np.linalg.qr(rng.standard_normal((n, n)))
    M = Ug @ np.diag([4.0, 3.0, 0.0, 0.0, 0.0, 0.0]) @ Vg.T
    W = rng.standard_normal((n, n))

    def loss(A):
        U, s, Vh = truncated_svd_ad(A, 4)
        return jnp.sum(W * (U @ jnp.diag(s**2) @ Vh))

    g = np.asarray(jax.grad(loss)(jnp.asarray(M)))
    assert np.all(np.isfinite(g)), "rank-deficient input produced a non-finite gradient"


# ---------------------------------------------------------------------------
# 4. #753 -- the sibling eigh adjoint shares the complex convention defect.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_eigh_eigenvector_gradient_matches_finite_differences(complex_):
    """``regularized_eigh`` on an eigen*vector*-dependent loss.

    The F-matrix orientation here was already corrected in #316, so the real
    path was fine.  Complex Hermitian input was not: it needed the same
    conj-in/conj-out bridge as the SVD kernel, and gave cos = 0.122 without it.
    """
    rng = _rng(21)
    n = 6
    A = _mat(rng, (n, n), complex_)
    H = A + A.conj().T
    W = rng.standard_normal((n, n))
    Wh = jnp.asarray(W + W.T)

    def loss(M):
        w, v = regularized_eigh(M)
        return jnp.real(jnp.sum(Wh * (v @ jnp.diag(w**2) @ v.conj().T)))

    rel, cos = _agreement(loss, H)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_eigh_eigenvalue_gradient_matches_finite_differences(complex_):
    """``sum(w)`` -- passed even *with* the #753 bug, so it cannot stand alone.

    Its gradient is the identity, which is real, so a missing conjugation is
    invisible.  Kept as the companion that shows why the eigenvector test above
    is the one that actually gates the convention.
    """
    rng = _rng(22)
    n = 6
    A = _mat(rng, (n, n), complex_)
    H = A + A.conj().T
    rel, cos = _agreement(lambda M: jnp.sum(regularized_eigh(M)[0]), H)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


# ---------------------------------------------------------------------------
# 5. The adjoint must not depend on the matrix's absolute scale, and must keep
#    the coupling between a live mode and a kept-but-zero one.
# ---------------------------------------------------------------------------
#
# Both tests use the reconstruction loss ``sum(W * U diag(s) Vh)``.  The forward
# returns ``M`` itself (up to the sub-1e-12 floor), so the exact gradient is
# ``W`` -- an analytic reference, no finite differences needed.  Both kernels
# that ship this adjoint are checked: ``truncated_svd_ad`` (every traced
# symmetric SVD, per charge sector) and ``_regularized_dense_svd`` (the dense
# 2x2 projector under ``projector_backward="flow"``), and ``_split_dense_svd``,
# the same projector in compute_spectrum's sweep (section 6).


def _reconstruction_error(svd_fn, svals, rng, complex_=False):
    n = len(svals)
    Ug, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    Vg, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    M = Ug @ np.diag(svals) @ Vg.conj().T
    W = _mat(rng, (n, n), complex_)

    def loss(A):
        U, s, Vh = svd_fn(A)
        return jnp.real(jnp.sum(jnp.conj(W) * ((U * s) @ Vh)))

    def reference(A):  # the same loss with the SVD round trip removed
        return jnp.real(jnp.sum(jnp.conj(W) * A))

    g = np.asarray(jax.grad(loss)(jnp.asarray(M)))
    g_ref = np.asarray(jax.grad(reference)(jnp.asarray(M)))
    return float(np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref))


def _svd_kernels():
    from tenax.algorithms._ctm_tensor_projector_2x2 import (
        _regularized_dense_svd,
        _split_dense_svd,
    )

    return {
        "truncated_svd_ad": lambda A: truncated_svd_ad(A, A.shape[0]),
        "regularized_dense_svd": _regularized_dense_svd,
        "split_dense_svd": _split_dense_svd,
    }


_KERNELS = ("truncated_svd_ad", "regularized_dense_svd", "split_dense_svd")


@pytest.mark.parametrize("kernel", _KERNELS)
@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_svd_adjoint_is_independent_of_the_matrix_scale(kernel, complex_):
    """The Lorentzian width must be RELATIVE to the spectrum, not absolute.

    ``F_ij = d / (d**2 + eps**2)`` with ``d = s_j**2 - s_i**2`` and an absolute
    ``eps = 1e-12`` treats every pair whose squared gap is below 1e-12 as
    degenerate, so the same matrix differentiates correctly at one scale and
    wrongly at another.  CTM sector matrices have no fixed scale: on the D=2
    chi=8 fermionic fixture of ``test_frozen_layout_ad.py`` the 2x2 projector's
    M1/M2 sectors have ``s_max`` 0.05-0.2 and ``s_min`` ~1e-8, and this very
    loss measured 11% and 26% gradient error on two of them.  That bias is the
    ~1% implicit-AD vs finite-difference residual that ``projector_backward=
    "flow"`` showed there.

    Measured before the fix, both kernels: real 3.3e-09 / 1.6e-01 / 4.1e-01 and
    complex 2.1e-09 / 1.1e-01 / 3.7e-01 at scales 1 / 1e-2 / 1e-4.  After it the
    error is the scale-1 value at every scale.
    """
    svd_fn = _svd_kernels()[kernel]
    spectrum = np.array([1.0, 0.3, 0.05, 1e-2, 1e-3, 1e-4, 1e-5])
    errs = {
        c: _reconstruction_error(svd_fn, c * spectrum, _rng(31), complex_)
        for c in (1.0, 1e-2, 1e-4)
    }
    for c, err in errs.items():
        assert err < 1e-7, (
            f"{kernel}: reconstruction gradient off by {err:.2e} at scale {c:g} "
            f"(all scales: { {k: f'{v:.1e}' for k, v in errs.items()} }) -- the "
            "SVD adjoint's Lorentzian width is not relative to the spectrum"
        )


@pytest.mark.parametrize("kernel", _KERNELS)
def test_svd_adjoint_keeps_the_live_to_null_coupling(kernel):
    """A kept-but-zero mode must not cut the live modes off from the null space.

    For a rank-(n-1) matrix the derivative of a live singular vector ``u_j``
    has a component ``u_0 (u_0^T dM v_j) / s_j`` along the zero mode ``u_0``;
    it is finite and it is needed.  The rank-aware mask used to zero the whole
    row and column of ``F`` for the zero mode, which dropped that term along
    with the gauge-arbitrary cotangent it was aimed at.  Zeroing the cotangent
    on the zero mode instead keeps the intent (nothing arbitrary is pumped in)
    without dropping the coupling.  Rank-deficient sectors are routine in the
    fermionic 2x2 projector (exact zeros in M1/M2 on the D=2 fixture).

    Measured before the fix: 5.1e-01 on both kernels.
    """
    svd_fn = _svd_kernels()[kernel]
    spectrum = np.array([1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.0])
    err = _reconstruction_error(svd_fn, spectrum, _rng(32))
    assert err < 1e-10, f"{kernel}: rank-(n-1) reconstruction gradient off by {err:.2e}"


@pytest.mark.parametrize("kernel", _KERNELS)
def test_svd_adjoint_is_finite_on_a_small_float32_sector(kernel):
    """The relative width must not underflow in float32.

    Forming the width as ``eps * s_max**2`` and then squaring it gives
    ``1e-24 * s_max**4``, which is 0 in float32 once ``s_max`` is below ~1e-5.
    The zero-gap diagonal of ``F`` is then 0/0 = NaN, which ``diag``
    subtraction does not remove, and the whole gradient goes non-finite.
    A float32 input reaches the backward in float32 even under x64 mode (this
    test is RED on the pre-normalization code), so the case is reachable.
    Normalizing the gaps by ``s_max**2`` before squaring avoids it.
    """
    svd_fn = _svd_kernels()[kernel]
    rng = _rng(33)
    n = 5
    Ug, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Vg, _ = np.linalg.qr(rng.standard_normal((n, n)))
    M = (Ug @ np.diag(1e-6 * np.array([1.0, 0.5, 0.3, 0.2, 0.1])) @ Vg.T).astype(
        np.float32
    )
    W = rng.standard_normal((n, n)).astype(np.float32)

    def loss(A):
        U, s, Vh = svd_fn(A)
        return jnp.sum(W * ((U * s) @ Vh))

    g = np.asarray(jax.grad(loss)(jnp.asarray(M)))
    assert np.all(np.isfinite(g)), f"{kernel}: non-finite float32 SVD gradient"
    # The SVD round trip is the identity, so the gradient is W itself.
    err = float(np.linalg.norm(g - W) / np.linalg.norm(W))
    assert err < 1e-3, f"{kernel}: float32 reconstruction gradient off by {err:.2e}"


# ---------------------------------------------------------------------------
# 6. The split backward of compute_spectrum's sweep: a close pair keeps its
#    relative rotation, and only the common rotation is broadened.
# ---------------------------------------------------------------------------
#
# For the reconstruction loss the backward has a closed form.  With ``X = U^T W V``
# the exact answer is ``U^T g V = X``.  The Lorentzian scales each off-diagonal
# entry by ``d^2 / (d^2 + eps^2)``, ``d = (s_j^2 - s_i^2) / s_0^2``.  The split form
# scales the symmetric part ``X_ij + X_ji`` (common rotation of u and v) and the
# antisymmetric part ``X_ij - X_ji`` (relative rotation) apart, by the same function
# of ``(s_j - s_i) / s_0`` and of ``(s_j + s_i) / s_0``.  ``X_ii - X_jj`` and
# ``X_ij + X_ji`` are two components of one traceless block, so the diagonal is
# averaged over a pair with the complement of that function as the weight.


def _pair_spectrum(gap):
    return np.array([1.0, 0.03 + gap / 2, 0.03 - gap / 2, 1e-3, 1e-4])


def _gradient_in_the_singular_basis(svd_fn, svals):
    """``(U^T g V, U^T W V, s)`` of the reconstruction gradient of ``svd_fn``."""
    rng = _rng(41)
    n = len(svals)
    Ug, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Vg, _ = np.linalg.qr(rng.standard_normal((n, n)))
    M = Ug @ np.diag(svals) @ Vg.T
    W = rng.standard_normal((n, n))

    def loss(A):
        U, s, Vh = svd_fn(A)
        return jnp.sum(W * ((U * s) @ Vh))

    g = np.asarray(jax.grad(loss)(jnp.asarray(M)))
    U, s, Vh = (np.asarray(factor) for factor in svd_fn(jnp.asarray(M)))
    return U.T @ g @ Vh.T, U.T @ W @ Vh.T, s


def _lorentzian(x, width):
    return x**2 / (x**2 + width**2)


# Squared gap at the Lorentzian width, then a gap at the split width, then an exact pair.
_PAIR_GAPS = [1e-12 / 0.06, 1e-12, 0.0]


@pytest.mark.parametrize("gap", _PAIR_GAPS)
def test_flow_backward_takes_the_split_core(gap):
    """Ground-state gradients take the split form too since #1328.

    Until then this test pinned the Lorentzian here, which also damps the regular
    relative rotation of a pair (section 7).
    """
    from tenax.algorithms._ctm_tensor_projector_2x2 import _regularized_dense_svd

    got, X, s = _gradient_in_the_singular_basis(
        _regularized_dense_svd, _pair_spectrum(gap)
    )
    common = _lorentzian((s[None, :] - s[:, None]) / s[0], 1e-12)
    relative = _lorentzian((s[None, :] + s[:, None]) / s[0], 1e-12)
    expected = 0.5 * (common * (X + X.T) + relative * (X - X.T))
    weight = (1.0 - common) / (1.0 + common)
    np.fill_diagonal(expected, (weight @ np.diag(X)) / weight.sum(axis=1))
    assert np.abs(got - expected).max() < 1e-3


@pytest.mark.parametrize("gap", _PAIR_GAPS)
def test_split_backward_damps_only_the_common_rotation(gap):
    """The relative rotation of a pair is regular; only the common one has a pole."""
    from tenax.algorithms._ctm_tensor_projector_2x2 import _split_dense_svd

    got, X, s = _gradient_in_the_singular_basis(_split_dense_svd, _pair_spectrum(gap))
    common = _lorentzian((s[None, :] - s[:, None]) / s[0], 1e-12)
    relative = _lorentzian((s[None, :] + s[:, None]) / s[0], 1e-12)
    expected = 0.5 * (common * (X + X.T) + relative * (X - X.T))
    weight = (1.0 - common) / (1.0 + common)
    np.fill_diagonal(expected, (weight @ np.diag(X)) / weight.sum(axis=1))
    assert np.abs(got - expected).max() < 1e-3


@pytest.mark.parametrize("gap", _PAIR_GAPS)
@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_split_backward_does_not_depend_on_the_basis_of_a_pair(gap, complex_):
    """The SVD picks the basis of an exact pair from roundoff, and the matrix gradient
    must not see it.  On the exact-U(1) D=2 state a basis-dependent diagonal put 1e-3
    of noise into the columns whose direction keeps the pair exact.

    The kernel takes any rotated basis, so this holds at each gap: the pair's whole
    traceless block takes one factor, and a block scaled as a whole is covariant.
    """
    rng = _rng(44)
    n = 5
    U, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    V, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    W = _mat(rng, (n, n), complex_)
    s = _pair_spectrum(gap)
    angle = 0.7
    rotation = np.eye(n)
    rotation[np.ix_([1, 2], [1, 2])] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]

    def gradient(U, V):
        # The cotangents of ``sum(conj(W) * U diag(s) Vh)``, conjugated into JAX's
        # convention for a complex input.
        Vh = V.conj().T
        dU = (W @ V * s).conj()
        ds = np.real(np.diag(U.conj().T @ W @ V))
        dVh = (s[:, None] * (U.conj().T @ W)).conj()
        args = (jnp.asarray(x) for x in (U, s, Vh, dU, ds, dVh))
        return np.asarray(_svd_sector_backward(*args, split_eps=1e-12))

    # At a gap, the common rotation divides roundoff by the gap: 4e-6 at most here.
    atol = 1e-4 if gap else 1e-12
    np.testing.assert_allclose(
        gradient(U @ rotation, V @ rotation), gradient(U, V), atol=atol
    )


@pytest.mark.parametrize("shape", [(6, 6), (7, 4), (4, 7)])
@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_split_backward_matches_finite_differences(shape, complex_):
    """Away from a pair the split is an identity, so this is the same adjoint."""
    from tenax.algorithms._ctm_tensor_projector_2x2 import _split_dense_svd

    rng = _rng(42)
    M = _mat(rng, shape, complex_)
    W = _mat(rng, shape, complex_)

    def loss(A):
        U, s, Vh = _split_dense_svd(A)
        return jnp.real(jnp.sum(jnp.conj(W) * (U @ jnp.diag(s**2) @ Vh)))

    rel, cos = _agreement(loss, M)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_split_backward_is_exact_with_a_zero_cotangent_on_discarded_modes(complex_):
    """The 2x2 projector slices after the SVD, so this cotangent is what it sees."""
    from tenax.algorithms._ctm_tensor_projector_2x2 import _split_dense_svd

    rng = _rng(43)
    n, k = 6, 3
    M = _mat(rng, (n, n), complex_)
    W = _mat(rng, (n, n), complex_)

    def loss(A):
        U, s, Vh = _split_dense_svd(A)
        kept = U[:, :k] @ jnp.diag(s[:k] ** 2) @ Vh[:k, :]
        return jnp.real(jnp.sum(jnp.conj(W) * kept))

    rel, cos = _agreement(loss, M)
    assert cos > 1 - 1e-9 and rel < 1e-6, f"rel={rel:.3e} cos={cos:.9f}"


def test_split_backward_is_finite_on_a_pair_of_zero_modes():
    """Both denominators of a pair of zero modes vanish; so must their entry."""
    from tenax.algorithms._ctm_tensor_projector_2x2 import _split_dense_svd

    got, X, _ = _gradient_in_the_singular_basis(
        _split_dense_svd, np.array([1.0, 0.5, 0.3, 0.0, 0.0])
    )
    assert np.all(np.isfinite(got))
    assert np.abs(got - X)[:3, :3].max() < 1e-10


def test_split_backward_is_finite_on_an_all_zero_matrix():
    """A CTM sector can vanish; ``s[0] = 0`` must not give 0 / 0."""
    from tenax.algorithms._ctm_tensor_projector_2x2 import _split_dense_svd

    W = _rng(46).standard_normal((4, 4))

    def loss(A):
        U, s, Vh = _split_dense_svd(A)
        return jnp.sum(W * ((U * s) @ Vh))

    assert np.all(np.isfinite(np.asarray(jax.grad(loss)(jnp.zeros((4, 4))))))


# ---------------------------------------------------------------------------
# 7. Every shipped kernel at an exactly degenerate kept pair (#1328).
# ---------------------------------------------------------------------------
#
# The plain Lorentzian F-matrix gives ``0 / eps^2 = 0`` for the whole entry of an
# exact pair: right for the common rotation (the pair's gauge freedom), wrong for
# the relative rotation, whose denominator ``s_j + s_i`` is regular.  Section 6
# pinned the split form on compute_spectrum's sweep only; the ground-state
# kernels kept the Lorentzian and lost 11-28% of the gradient below.
#
# The loss is the polar factor ``U_k V_k^H``.  It does not depend on the basis of
# a pair, so FD is a reference, and its cotangent has no common-rotation part
# (``J + K = 0`` identically), so the whole gradient is one the backward can
# recover.  A loss with a common-rotation part, such as ``U_k S_k V_k^H``, needs
# ``(J + K) / (s_j - s_i)`` in the limit of an exact pair, a finite 0 / 0 that
# no kernel can recover from its cotangents; the split damps that term as the
# Lorentzian did.

_EXACT_PAIRS = np.array([1.0, 1.0, 0.4, 0.4, 0.1, 0.05])


def _kept_pair_kernels():
    from tenax.algorithms._ctm_tensor_projector_2x2 import _regularized_dense_svd

    return {
        "truncated_svd_ad": lambda A: truncated_svd_ad(A, 4),
        "regularized_svd": lambda A: tuple(regularized_svd(A)),
        "regularized_dense_svd": _regularized_dense_svd,
    }


def _pair_matrix(complex_, hermitian=False):
    rng = _rng(53)
    n = len(_EXACT_PAIRS)
    Q, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    W, _ = np.linalg.qr(_mat(rng, (n, n), complex_))
    return Q @ np.diag(_EXACT_PAIRS) @ (Q if hermitian else W).conj().T


def _polar_loss(svd_fn):
    probe = _mat(_rng(54), (len(_EXACT_PAIRS),) * 2, False)

    def loss(A):
        U, _s, Vh = svd_fn(A)
        return jnp.real(jnp.sum(probe * (U @ Vh)))

    return loss


@pytest.mark.parametrize(
    "kernel", ["truncated_svd_ad", "regularized_svd", "regularized_dense_svd"]
)
@pytest.mark.parametrize("hermitian", [False, True], ids=["general", "hermitian"])
@pytest.mark.parametrize("complex_", [False, True], ids=["real", "complex"])
def test_an_exact_kept_pair_keeps_its_relative_rotation(kernel, hermitian, complex_):
    """Measured with the plain Lorentzian: 1.1e-1 to 2.8e-1 off (#1328)."""
    M = _pair_matrix(complex_, hermitian)
    rel, _cos = _agreement(_polar_loss(_kept_pair_kernels()[kernel]), M)
    assert rel < 1e-6, f"{kernel}: {rel:.2e}"


def test_the_plain_lorentzian_is_still_reachable_and_still_drops_it():
    """``split_eps=None`` keeps the old form; on the same pair it is wrong.

    This pins that the fixture sees the defect, so the test above is not
    vacuous, and that ``split_eps=None`` still selects the F-matrix.
    """
    U, s, Vh = (
        np.asarray(f)
        for f in _dense_svd(jnp.asarray(_pair_matrix(False)), full_matrices=False)
    )
    probe = _mat(_rng(54), (len(_EXACT_PAIRS),) * 2, False)
    # Cotangents of sum(probe * U Vh): dU = probe Vh^T, dVh = U^T probe.
    dU, dVh, ds = probe @ Vh.T, U.T @ probe, np.zeros_like(s)
    args = tuple(jnp.asarray(x) for x in (U, s, Vh, dU, ds, dVh))
    exact = np.asarray(_svd_sector_backward(*args))
    plain = np.asarray(_svd_sector_backward(*args, split_eps=None))
    assert np.linalg.norm(plain - exact) > 0.05 * np.linalg.norm(exact)
