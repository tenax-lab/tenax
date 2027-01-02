"""Protocol-level AD primitives shared by CTM and other algorithms.

These pieces are deliberately CTM-agnostic so that low-level CTM modules
(``_ctm_projector`` etc.) can depend on them without pulling the broader
``ad_utils`` module — which would re-introduce the
``algorithms → linalg → contraction → algorithms`` SCC.

What lives here:
  - :class:`CTMRGGradientError` — sentinel exception.
  - :class:`AdjointResidualError` — its subclass for an unconverged adjoint
    solve (#1004).
  - :func:`_fix_svd_signs` — gauge-fix SVD vectors.
  - :func:`truncated_svd_ad` (+ helpers) — regularized truncated SVD.
  - :func:`truncated_svd_ad_vh_only` — half-SVD variant returning ``(s, Vh)``.
  - :func:`regularized_svd` — full-SVD wrapper with regularized backward.
  - :func:`regularized_eigh` — Hermitian eigendecomposition with regularized
    backward.
  - :func:`truncated_svd_symmetric_ad` — SymmetricTensor wrapper around the
    dense regularized SVD.

Reference: Francuz et al., Phys. Rev. Research 7, 013237 (2025).
"""

from __future__ import annotations

import math
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tenax.linalg import _dense_svd


class CTMRGGradientError(RuntimeError):
    """Raised when the CTM adjoint system is non-contractive (rho(J^T) >= 1)."""

    def __init__(self, spectral_radius: float):
        self.spectral_radius = spectral_radius
        super().__init__(
            f"CTM adjoint non-contractive: spectral radius {spectral_radius:.4f} >= 1.0"
        )


class AdjointResidualError(CTMRGGradientError):
    """Raised when a step gradient's adjoint solve ended above the ceiling (#1004).

    ``residual`` is the relative residual ``||(I - J^T) lam - b|| / ||b||`` of
    the solve, and ``ceiling`` is ``CTMConfig.adjoint_residual_ceiling``.  A
    subclass, so the optimizers' ``CTMRGGradientError`` recovery takes it
    unchanged.  It has no spectral radius: nothing measured one.
    """

    def __init__(self, residual: float, ceiling: float):
        self.residual = residual
        self.ceiling = ceiling
        RuntimeError.__init__(
            self,
            f"CTM adjoint solve not converged: relative residual {residual:.3e} "
            f"> adjoint_residual_ceiling {ceiling:.1e}",
        )


class RootResidualError(RuntimeError):
    """Raised when a converged environment is not a root of ``F(y, p) = 0``.

    The root-implicit gradient (#715) solves the adjoint of the characteristic
    equations *at* ``y*``.  If ``y*`` does not satisfy them, the gradient is
    the exact answer to the wrong question — and it comes back finite,
    plausibly scaled, and silently wrong (paper Fig. 1).  Nothing downstream
    can detect that, so callers running unattended must be able to fail on it
    rather than read a warning nobody is watching.

    Carries ``residual`` and ``tolerance`` so a caller that *can* recover --
    an optimizer line search rejecting a trial step, say -- can catch this and
    fall back instead of aborting the run.
    """

    def __init__(self, message: str, *, residual: float, tolerance: float):
        self.residual = residual
        self.tolerance = tolerance
        super().__init__(message)


_ROOT_RESIDUAL_POLICIES = ("raise", "warn")


def _check_root_residual_policy(on_root_residual: str) -> None:
    """Validate the policy up front, so a typo fails before the expensive part."""
    if on_root_residual not in _ROOT_RESIDUAL_POLICIES:
        raise ValueError(
            f"on_root_residual must be one of {_ROOT_RESIDUAL_POLICIES}, "
            f"got {on_root_residual!r}"
        )


def _residual_exceeds(value: float, tolerance: float) -> bool:
    """``True`` when ``value`` is not provably within ``tolerance``.

    Spelled ``not (value <= tolerance)`` rather than ``value > tolerance``.
    The two differ only on NaN -- and that is the case that matters: ``nan``
    compares ``False`` to everything, so the naive form takes the *silent*
    branch exactly when the quantity is most obviously invalid, and the caller
    proceeds to build a gradient on a root it could not even measure.  Every
    root-implicit gate is a guard, so every one of them must fail closed.

    This lives here, next to :func:`_report_root_residual`, because the
    comparison drifting *away* from the reporter is how the engines diverged in
    the first place: the asymmetric path was fixed in #791 while the C4v,
    symmetric and multisite engines kept the fail-open spelling (#796).
    """
    return not (value <= tolerance)


def _gauge_consistency(tilde_bar, tilde, y_bar_norm: float) -> float:
    """Largest relative component of the energy cotangent along a phase null direction.

    Returns NaN if any pair is NaN, rather than skipping it.  The obvious
    ``acc = max(acc, ratio)`` loop is silently wrong here: ``max`` picks by
    ``>``, and ``nan > 0.0`` is ``False``, so an accumulator starting at 0.0
    *keeps the 0.0* and the diagnostic reports **perfect** gauge consistency
    for a NaN cotangent -- silent and inverted, on the one input (#772's NaN
    cotangent) it exists to catch (#787).

    Note the swallowing is order-dependent -- ``max(nan, 0.0)`` does keep the
    NaN -- so the accumulator's 0.0 seed is what makes the broken ordering the
    one that always occurs.  Both orders are pinned by tests.
    """
    ratios: list[float] = []
    for bar, tensor in zip(tilde_bar, tilde):
        pairing = float(jnp.real(jnp.sum(bar * (1j * tensor))))
        scale = y_bar_norm * float(jnp.linalg.norm(tensor)) + 1e-300
        ratios.append(abs(pairing) / scale)
    if any(math.isnan(r) for r in ratios):
        return math.nan
    return max(ratios, default=0.0)


def _report_root_residual(
    on_root_residual: str, message: str, *, residual: float, tolerance: float
) -> None:
    """Raise or warn on a non-vanishing root residual, per policy."""
    if on_root_residual == "raise":
        raise RootResidualError(message, residual=residual, tolerance=tolerance)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# 0. SVD sign-fixing helper
# ---------------------------------------------------------------------------


def _unit_phase(z: jax.Array) -> jax.Array:
    """``z / |z|`` where ``z`` is non-zero and ``1`` where it is not, NaN-free under AD.

    The obvious spelling selects against the *result* of the division::

        jnp.where(jnp.abs(z) > 0, z / jnp.abs(z), 1.0)

    That is correct in value and wrong in gradient.  ``jnp.where`` does not
    short-circuit a VJP: the unselected branch still evaluates ``0/0 = NaN``
    and contributes ``0 * NaN = NaN``.  Only the zero entries are poisoned, so
    the cotangent looks healthy everywhere else and the failure does not
    announce itself -- it silently NaNs one column of whatever consumes it
    (#789).

    Fencing the *argument* keeps the division from ever seeing zero, which is
    the house style already used by the ``S_rsqrt`` idiom in
    ``_ctm_projector`` and by the norm floor in ``_normalise_rdm``.

    Values are bit-identical to the unfenced form -- this changes gradients
    only.  Four sites shared this idiom by copy; they now share this function,
    and ``test_phase_fix_nan_vjp_789.py`` scans the tree so a fifth copy
    cannot be written by hand.
    """
    nonzero = jnp.abs(z) > 0
    safe = jnp.where(nonzero, z, 1.0)
    return jnp.where(nonzero, safe / jnp.abs(safe), 1.0)


def _fix_svd_signs(
    U: jax.Array, s: jax.Array, Vh: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fix SVD gauge: rotate each singular vector so max-|U| element is real-positive.

    For each column j of U, find the row with the largest absolute value and
    multiply both U[:, j] and Vh[j, :] by the sign (or phase for complex)
    that makes that element real-positive.

    Reference: YASTN fix_svd_signs, variPEPS gauge_fixed_svd.
    """
    max_idx = jnp.argmax(jnp.abs(U), axis=0)  # shape (k,)
    signs = U[max_idx, jnp.arange(U.shape[1])]
    phases = _unit_phase(signs)
    # The two factors must be inverses, not equal: column j of U and row j of
    # Vh both contribute to term j of `U diag(s) Vh`, so scaling both by
    # conj(p_j) multiplies that term by conj(p_j)^2.  That is 1 only for real
    # p_j = +-1; for a genuine complex phase it destroys the reconstruction
    # (measured ||U s Vh - M|| = 1.1e+01 on a norm-10 complex matrix, #751).
    # Pairing conj(p_j) with p_j gives |p_j|^2 = 1 and still lands the
    # max-|U| element on the real-positive axis.
    U = U * jnp.conj(phases)[None, :]
    Vh = Vh * phases[:, None]
    return U, s, Vh


def _zero_subrank_singular_values(
    s_trunc: jax.Array,
    s_full: jax.Array,
    k: int,
    rel_tol: float = 1e-12,
) -> jax.Array:
    """Zero out singular values below ``rel_tol * s_full[0]`` AND boundary multiplets.

    Combines two pruning rules:

    1. Rank-aware: any ``s_trunc[i]`` with ``s_trunc[i] < rel_tol * s_full[0]``
       is set to exactly 0. Preserves the static chi output dim (s_trunc.shape
       stays ``(k,)``) but marks rank-deficient modes for the backward to treat
       as discarded.
    2. Multiplet-aware boundary: when ``k < s_full.shape[0]`` and the chi cut
       lands inside a near-degenerate group, zero out any kept member matching
       ``s_full[k-1]`` within tolerance.

    The multiplet tolerance is relative to the value at the cut,
    ``1e-6 * s_full[k-1] + rel_tol * s_full[0]``.  It used to be
    ``1e-6 * s_full[0]``.  A C4v sweep decomposes ``Qf^H Qf``, whose spectrum
    is the corner spectrum squared, and the absolute tolerance then fired on
    modes that are well separated: at D=2, chi=16 it zeroed 6 of 16 kept
    modes, whose cut gap was 17% of the value at the cut (#1330).  The
    ``rel_tol * s_full[0]`` floor keeps a roundoff-split pair of very small
    modes detected.

    Every projector that truncates with this rule must apply it on its eager
    path too: the implicit-AD paths converge the forward eagerly and
    differentiate a traced sweep, and the two must be one function (#1330).

    Returns ``s_trunc`` with the appropriate slots set to 0.
    """
    abs_floor = rel_tol * (s_full[0] + 1e-30)
    s_trunc = jnp.where(s_trunc < abs_floor, 0.0, s_trunc)

    if k < s_full.shape[0]:
        boundary_val = s_full[k - 1]
        next_val = s_full[k]
        gap = boundary_val - next_val
        mult_threshold = 1e-6 * boundary_val + rel_tol * (s_full[0] + 1e-30)
        is_in_split_multiplet = (gap < mult_threshold) & (
            jnp.abs(s_trunc - boundary_val) < mult_threshold
        )
        s_trunc = jnp.where(is_in_split_multiplet, 0.0, s_trunc)

    return s_trunc


# ---------------------------------------------------------------------------
# 1. Truncated SVD with stable backward pass
# ---------------------------------------------------------------------------


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def truncated_svd_ad(
    M: jax.Array,
    chi: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Truncated SVD with correct and stable backward pass.

    Forward: standard SVD truncated to *chi* singular values.
    Backward: the split core of :func:`_split_core` (the common rotation of a
    pair broadened, the relative rotation kept, #1328), with the
    kept/discarded coupling handled exactly via zero-padded cotangents (#752).

    Args:
        M:   2-D matrix of shape ``(m, n)``.
        chi: Number of singular values/vectors to keep.

    Returns:
        ``(U, s, Vh)`` truncated to *chi*.
    """
    U, s_full, Vh = _dense_svd(M, full_matrices=False)
    k = min(chi, s_full.shape[0])
    s_trunc = s_full[:k]
    s_trunc = _zero_subrank_singular_values(s_trunc, s_full, k)

    U, s_trunc, Vh = U[:, :k], s_trunc, Vh[:k, :]
    U, s_trunc, Vh = _fix_svd_signs(U, s_trunc, Vh)
    return U, s_trunc, Vh


def _truncated_svd_ad_fwd(
    M: jax.Array,
    chi: int,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple]:
    """Forward pass — store full SVD for backward."""
    U_full, s_full, Vh_full = _dense_svd(M, full_matrices=False)
    U_full, s_full, Vh_full = _fix_svd_signs(U_full, s_full, Vh_full)
    k = min(chi, s_full.shape[0])
    s_trunc = s_full[:k]
    s_trunc = _zero_subrank_singular_values(s_trunc, s_full, k)

    U = U_full[:, :k]
    Vh = Vh_full[:k, :]
    # Store the *unmodified* full SVD in residuals for the backward pass
    residuals = (U_full, s_full, Vh_full, M, k)
    return (U, s_trunc, Vh), residuals


# Width of the split SVD backward, RELATIVE to ``s[0]`` (see ``_split_core``).
# The default of every kernel since #1328; compute_spectrum's sweep pins the
# same value separately (``_ctm_tensor_projector_2x2._SPLIT_BACKWARD_WIDTH``).
_SPLIT_BACKWARD_WIDTH = 1e-12


def _split_core(
    s_k: jax.Array,
    s_max: jax.Array,
    ds: jax.Array,
    UtdU_anti: jax.Array,
    VtdV_anti: jax.Array,
    eps: float,
) -> jax.Array:
    """Terms 1, 2 and 3 of the SVD adjoint, with only the common rotation broadened.

    With ``F_ij = 1 / (s_j^2 - s_i^2)``, ``J = UtdU_anti`` and ``K = VtdV_anti``::

        F_ij (J_ij s_j + s_i K_ij) = (J + K)_ij / (2 (s_j - s_i))
                                     + (J - K)_ij / (2 (s_j + s_i))

    ``J + K`` rotates ``u`` and ``v`` together.  This is the gauge freedom of a
    degenerate pair, and the only part with a pole.  ``J - K`` rotates them against
    each other, and its denominator is regular.  A Lorentzian on ``s_j^2 - s_i^2``
    damps both, so a pair with its squared gap near the width loses part of a
    derivative that exists.  This form broadens each denominator apart, by ``eps``
    in units of ``s_max``; a pair of zero modes gives ``0 / eps^2 = 0`` in both.
    The same split is in peps-torch (``SVDGESDD_legacy``).

    At an exact pair the common rotation is 0 / 0, and the SVD picks the basis of the
    pair from roundoff.  In the singular basis, the matrix gradient ``X`` has
    ``X_ii - X_jj`` and ``X_ij + X_ji`` as two components of one traceless block, so
    ``ds`` takes the same damping: a mean over the pair, with the weight that scales
    the pair's difference by the Lorentzian on the gap.  A block scaled as a whole does
    not depend on the basis of the pair, at any gap.
    """
    s_max = jnp.maximum(s_max, jnp.finfo(s_k.dtype).tiny)
    minus = (s_k[None, :] - s_k[:, None]) / s_max
    plus = (s_k[None, :] + s_k[:, None]) / s_max
    off_diagonal = 1.0 - jnp.eye(s_k.shape[0], dtype=s_k.dtype)
    common = minus / (minus**2 + eps**2) / s_max
    relative = off_diagonal * plus / (plus**2 + eps**2) / s_max
    weight = eps**2 / (2.0 * minus**2 + eps**2)
    mean = (weight @ ds) / jnp.sum(weight, axis=1)
    rotation = common * (UtdU_anti + VtdV_anti) + relative * (UtdU_anti - VtdV_anti)
    return jnp.diag(mean) + 0.5 * rotation


def _svd_sector_backward(
    U: jax.Array,
    s: jax.Array,
    Vh: jax.Array,
    dU: jax.Array,
    ds: jax.Array,
    dVh: jax.Array,
    eps: float = 1e-12,
    split_eps: float | None = _SPLIT_BACKWARD_WIDTH,
) -> jax.Array:
    """Regularized SVD backward for one dense matrix sector.

    Computes the gradient of the input matrix from the gradients of the
    truncated SVD factors, using the Lorentzian broadening from Francuz
    et al., PRR 7, 013237 to regularize degenerate singular values.

    *U*, *s*, *Vh* are the **full** (untruncated) SVD factors of the
    sector matrix.  *dU*, *ds*, *dVh* are the incoming gradients,
    which may be truncated to *k* values (``k <= len(s)``).

    Args:
        U:   Left singular vectors, shape ``(m, p)`` where ``p = min(m, n)``.
        s:   Singular values, shape ``(p,)``.
        Vh:  Right singular vectors, shape ``(p, n)``.
        dU:  Gradient w.r.t. truncated U, shape ``(m, k)``.
        ds:  Gradient w.r.t. truncated s, shape ``(k,)``.
        dVh: Gradient w.r.t. truncated Vh, shape ``(k, n)``.
        eps: Lorentzian broadening width, RELATIVE to ``s[0]**2`` (the
             F-matrix is built from squared singular values).
        split_eps: Width of :func:`_split_core`, which forms terms 1 to 3,
             RELATIVE to ``s[0]``.  ``None`` uses the Lorentzian F-matrix
             instead.  That form also damps the regular relative rotation of
             a pair, so at an exactly degenerate kept pair it drops a term of
             a basis-independent gradient: 10-50% of the gradient on the
             fixtures of #1328.  It is kept for comparison only.

    Returns:
        dM: Gradient w.r.t. the input matrix, shape ``(m, n)``.
    """
    k = ds.shape[0]
    m = U.shape[0]
    n = Vh.shape[1]

    # Convention bridge (#751).  The adjoint assembled below is the textbook
    # one (Townsend 2016; Wan & Zhang 2019), stated in the convention where a
    # cotangent is dL/dX.  JAX's cotangents for a real-valued loss of a
    # complex input are the conjugate of that (`grad` returns
    # dL/dRe - i dL/dIm).  Conjugating in and out converts between the two.
    # On real dtypes `conj` is the identity, so the real path is bit-identical.
    dU = dU.conj()
    ds = ds.conj()
    dVh = dVh.conj()

    # --- Exact truncation via zero-padding (#752) ---
    #
    # ``(U_k, s_k, Vh_k)`` is a *slice* of the full SVD, so the exact VJP of
    # the truncated map is the FULL-SVD adjoint evaluated with the cotangents
    # zero-padded onto the discarded columns.  Doing that makes the F-matrix
    # span the whole spectrum, which is what carries the kept/discarded
    # coupling exactly.
    #
    # The previous formulation instead handled that coupling in terms 4/5 with
    # weight ``1/s_kept``, which is the ``s_discarded -> 0`` limit of the exact
    # weight ``s_j / (s_j^2 - s_r^2)``.  Its error was proportional to the
    # discarded weight (2.2e-02 at s_disc/s_kept = 0.1).  After padding, terms
    # 4/5 are left carrying only the genuine null space (``m > p``), which is
    # exactly what they are correct for.
    #
    # When ``k == p`` (no truncation) this is a no-op and the full-rank path is
    # bit-identical.
    k_kept = k  # width of the genuinely-kept block, before padding
    p = s.shape[0]
    if k < p:
        pad = p - k
        dU = jnp.pad(dU, ((0, 0), (0, pad)))
        ds = jnp.pad(ds, (0, pad))
        dVh = jnp.pad(dVh, ((0, pad), (0, 0)))
    k = p

    # Full spectrum (post-padding `k == p`, so these are the full factors)
    U_k = U[:, :k]
    s_k = s[:k]
    V_k = Vh[:k, :].conj().T  # (n, k)

    # Rank-aware cotangent mask.  The columns of U/Vh that belong to a
    # KEPT-but-zero singular value (below the rank threshold) are an arbitrary
    # basis of the null space, so any upstream cotangent on them is a gauge
    # artifact and must not reach the gradient: zero it here.
    #
    # Mask the COTANGENT, not F.  This used to zero the whole row and column of
    # F for such a mode, which also dropped the (live j, zero i) coupling
    # ``u_i (u_i^H dU_j) / s_j`` -- the rotation of a LIVE singular vector into
    # the null space.  That term is finite (F_ij -> 1/s_j^2, times s_j) and is
    # needed: without it a rank-(n-1) reconstruction gradient was 51% wrong,
    # and the fermionic 2x2 projector, whose M1/M2 sectors are routinely rank
    # deficient, lost a piece of every flowing gradient.  Pairs of two zero
    # modes need no mask either: their Lorentzian F is 0/(0 + eps^2) = 0.
    #
    # Discarded indices (>= the original chi) are deliberately NOT masked: their
    # padded cotangents are identically zero, so they inject nothing arbitrary,
    # and their F entries 1/(s_j^2 - s_r^2) are exactly the kept/discarded
    # coupling that replaces the old terms 4/5. Masking them would silently
    # reintroduce the very approximation this padding removes.
    #
    # NOTE: we deliberately do NOT mask U_k, V_k, or proj_U_perp. Doing so
    # would change the discarded-subspace projector for full-SVD on rank-
    # deficient inputs (square unitary U has U @ U^T = I → proj_U_perp = 0
    # natively; masking would make it nonzero and route upstream null-space
    # dU components through 1/sigma_kept, producing a wrong answer that
    # disagrees with finite-difference gradients).
    eps_rank = 1e-12 * jnp.maximum(s[0], 1e-30)
    is_kept = jnp.arange(k) < k_kept
    keep_mask = jnp.where(is_kept, (s_k > eps_rank).astype(s.dtype), 1.0)
    dU = dU * keep_mask[None, :]
    dVh = dVh * keep_mask[:, None]

    # --- Lorentzian-regularized F-matrix ---
    #
    # F_ij = 1 / (s_j^2 - s_i^2), Lorentzian-broadened.  The index order is
    # NOT free: the standard SVD adjoint pairs `F ∘ (J - J^H)` with this
    # orientation, and transposing it flips the sign of the whole off-diagonal
    # contribution (#750).  `regularized_eigh` below carries the same warning
    # for `w_i - w_j` after the identical bug was fixed there in #316.
    #
    # The broadening is RELATIVE: ``eps`` is a width in units of ``s_max**2``.
    # An absolute width is not scale covariant -- it declares every pair whose
    # squared gap is below 1e-12 degenerate, whatever the matrix's scale -- and
    # CTM sector matrices have no fixed scale.  On the fermionic D=2 chi=8
    # fixture the 2x2 projector's M1/M2 sectors have s_max 0.05-0.2 and s_min
    # ~1e-8, where the absolute width put the reconstruction gradient 11-26%
    # off; the same matrix scaled up by 1e3 was exact.  For s_max ~ 1 (the
    # regime the tests were written in) nothing moves.
    #
    # The gaps are normalized by ``s_max**2`` BEFORE squaring: forming the
    # width as ``eps * s_max**2`` and then squaring it underflows to 0 in
    # float32 once ``s_max`` is below ~1e-5 (``1e-24 * s_max**4``), turning
    # the zero-gap diagonal into 0/0 = NaN that ``diag`` subtraction cannot
    # remove.  ``scale`` is floored at the dtype's ``tiny`` so an all-zero
    # sector gives F = 0 rather than 0/0.
    if split_eps is None:
        s2 = s_k**2
        scale = jnp.maximum(s[0] ** 2, jnp.finfo(s2.dtype).tiny)
        diff = (s2[None, :] - s2[:, None]) / scale
        F = diff / (diff**2 + eps**2) / scale
        F = F - jnp.diag(jnp.diag(F))

    # Antisymmetric parts of projected cotangents.  These are the FULL
    # `J - J^H`, not `(J - J^H)/2`: the 1/2 belongs to the symmetric/
    # antisymmetric decomposition, but the adjoint formula takes the plain
    # difference.  Halving it (with the F transpose above) put terms 2 and 3
    # at exactly -0.5x their correct value (#750).
    UtdU = U_k.conj().T @ dU  # (k, k)
    VtdV = V_k.conj().T @ dVh.conj().T  # (k, k)
    UtdU_anti = UtdU - UtdU.conj().T
    VtdV_anti = VtdV - VtdV.conj().T

    # Inverse singular values — sanitize input so JAX backward never
    # evaluates 1/0 (jnp.where evaluates both branches during AD).
    s_safe = jnp.where(s_k > eps, s_k, 1.0)
    s_inv = jnp.where(s_k > eps, 1.0 / s_safe, 0.0)

    # Projectors onto the complement of the FULL range (UNMASKED — see note
    # above).  Post-padding these span only the genuine null space, which is
    # non-trivial solely for non-square input: for m <= n, U is m x m unitary
    # and proj_U_perp is exactly 0.
    proj_U_perp = jnp.eye(m) - U_k @ U_k.conj().T
    proj_V_perp = jnp.eye(n) - V_k @ V_k.conj().T

    # Assemble gradient (Wan & Narayanan 2023 / Francuz et al.):
    Vh_k = Vh[:k, :]
    dM = jnp.zeros((m, n), dtype=U.dtype)

    if split_eps is None:
        # 1. Diagonal part from ds
        dM = dM + U_k @ jnp.diag(ds) @ Vh_k

        # 2. Off-diagonal from dU.  Spans the full spectrum, so this now carries
        #    the kept/discarded coupling exactly (it used to be approximated in
        #    term 4 -- see the padding note above, #752).
        dM = dM + U_k @ (F * UtdU_anti) @ jnp.diag(s_k) @ Vh_k

        # 3. Off-diagonal from dVh (same, for the right factors)
        dM = dM + U_k @ jnp.diag(s_k) @ (F * VtdV_anti) @ Vh_k
    else:
        # 1. to 3. together, with the same kept/discarded coupling.
        core = _split_core(s_k, s[0], ds, UtdU_anti, VtdV_anti, split_eps)
        dM = dM + U_k @ core @ Vh_k

    # 4. Null-space contribution from dU (non-square input only)
    dM = dM + proj_U_perp @ dU @ jnp.diag(s_inv) @ Vh_k

    # 5. Null-space contribution from dVh (non-square input only)
    dM = dM + U_k @ jnp.diag(s_inv) @ dVh @ proj_V_perp

    # 6. Complex-only phase term (Wan & Zhang 2019, arXiv:1909.02659).  The
    #    pair (u_j, v_j) is fixed only up to a common phase, and the diagonal
    #    of V^H dV carries that residual freedom.  `L^H - L` is a purely
    #    imaginary diagonal, so this term is exactly zero for real input and
    #    the real path is unaffected.
    L_diag = jnp.diag(VtdV)
    dM = dM + U_k @ jnp.diag(0.5 * s_inv * (L_diag.conj() - L_diag)) @ Vh_k

    # Back to JAX's cotangent convention -- see the note at the top.
    return dM.conj()


def _truncated_svd_ad_bwd(
    chi: int,
    residuals: tuple,
    g: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array]:
    """Backward pass with the split core and exact truncation.

    Implements the stable SVD adjoint from Francuz et al. PRR 7, 013237:
    - Lorentzian broadening ``s_i^2 - s_j^2 / ((s_i^2-s_j^2)^2 + eps^2)``
      prevents divergences from degenerate singular values.
    - The kept/discarded coupling (the dominant error source identified by
      Francuz et al.) is handled *exactly*, by evaluating the full-SVD adjoint
      with the cotangents zero-padded onto the discarded columns rather than
      taking the ``s_discarded -> 0`` limit (#752).
    """
    U_full, s_full, Vh_full, M, k = residuals
    dU, ds, dVh = g
    dM = _svd_sector_backward(U_full, s_full, Vh_full, dU, ds, dVh)
    return (dM,)


truncated_svd_ad.defvjp(_truncated_svd_ad_fwd, _truncated_svd_ad_bwd)


# ---------------------------------------------------------------------------
# 1a-half. Half-SVD: only S and Vh (no U), saves memory in backward
# ---------------------------------------------------------------------------


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def truncated_svd_ad_vh_only(
    M: jax.Array,
    chi: int,
) -> tuple[jax.Array, jax.Array]:
    """Truncated SVD returning only ``(s, Vh)`` — U is discarded.

    Uses the same regularized backward as ``truncated_svd_ad``
    but with ``dU=0``, saving memory by not storing U in residuals.
    """
    U, s_full, Vh = _dense_svd(M, full_matrices=False)
    k = min(chi, s_full.shape[0])
    s_trunc = s_full[:k]
    s_trunc = _zero_subrank_singular_values(s_trunc, s_full, k)

    _, s_trunc, Vh = _fix_svd_signs(U[:, :k], s_trunc, Vh[:k, :])
    return s_trunc, Vh


def _truncated_svd_ad_vh_only_fwd(M, chi):
    """Forward pass — store full SVD for backward but return only (s, Vh)."""
    U_full, s_full, Vh_full = _dense_svd(M, full_matrices=False)
    U_full, s_full, Vh_full = _fix_svd_signs(U_full, s_full, Vh_full)
    k = min(chi, s_full.shape[0])
    s_trunc = s_full[:k]
    s_trunc = _zero_subrank_singular_values(s_trunc, s_full, k)

    Vh = Vh_full[:k, :]
    residuals = (U_full, s_full, Vh_full, M, k)
    return (s_trunc, Vh), residuals


def _truncated_svd_ad_vh_only_bwd(chi, residuals, g):
    """Backward pass with dU=0 (U was not used)."""
    U_full, s_full, Vh_full, M, k = residuals
    ds, dVh = g
    dU = jnp.zeros((M.shape[0], k), dtype=M.dtype)
    dM = _svd_sector_backward(U_full, s_full, Vh_full, dU, ds, dVh)
    return (dM,)


truncated_svd_ad_vh_only.defvjp(
    _truncated_svd_ad_vh_only_fwd, _truncated_svd_ad_vh_only_bwd
)


# ---------------------------------------------------------------------------
# 1a-bis. Full SVD with regularized backward (used by QR projectors)
# ---------------------------------------------------------------------------


@partial(jax.custom_vjp)
def regularized_svd(M: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full SVD with regularized backward pass.

    Same as ``jnp.linalg.svd(M, full_matrices=False)`` but the VJP uses
    the Lorentzian-regularized F-matrix to prevent NaN gradients from
    degenerate singular values.

    Returns a plain ``(U, s, Vh)`` tuple (not ``SVDResult``).
    """
    U0, s0, Vh0 = _dense_svd(M, full_matrices=False)
    return _fix_svd_signs(U0, s0, Vh0)


def _regularized_svd_fwd(M):
    U0, s0, Vh0 = _dense_svd(M, full_matrices=False)
    U, s, Vh = _fix_svd_signs(U0, s0, Vh0)
    return (U, s, Vh), (U, s, Vh)


def _regularized_svd_bwd(residuals, g):
    U, s, Vh = residuals
    dU, ds, dVh = g
    dM = _svd_sector_backward(U, s, Vh, dU, ds, dVh)
    return (dM,)


regularized_svd.defvjp(_regularized_svd_fwd, _regularized_svd_bwd)


# ---------------------------------------------------------------------------
# 1a-quater. Thin QR with regularized backward (used by QR-CTMRG projectors)
# ---------------------------------------------------------------------------

# Floor applied to ``diag(R)`` in the backward triangular solve. This is the
# only place where ``diag(R) -> 0`` (a fully truncated bond) would divide by
# zero and produce NaN gradients; flooring keeps the backward finite without
# changing the well-conditioned answer (the floor only activates when
# ``|diag(R)| < _R_FLOOR``).
_R_FLOOR = 1e-12


def _qr_H(X):
    """Conjugate transpose."""
    return X.conj().T


@partial(jax.custom_vjp)
def regularized_qr(M: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Thin QR with a backward stable through rank-deficient bonds.

    Same forward as ``jnp.linalg.qr(M)`` (reduced/thin mode), but the VJP
    floors ``diag(R)`` below ``_R_FLOOR`` in the backward triangular solve so
    gradients stay finite when a bond is near- or exactly rank-deficient.
    Raw ``jnp.linalg.qr``'s VJP divides by ``diag(R)`` and produces NaN when a
    bond is fully truncated.

    Valid for real **and complex** input, and for square, tall **and wide**
    ``M`` -- because the rule is not hand-derived (#917).  See
    :func:`_regularized_qr_bwd`.

    Returns:
        ``(Q, R)`` as in ``jnp.linalg.qr(M)``.  Returned as a plain ``tuple``
        (not the ``QRResult`` namedtuple of newer ``jnp.linalg.qr``) so the
        primal output's pytree structure matches the ``custom_vjp`` fwd rule.
    """
    Q, R = jnp.linalg.qr(M)
    return (Q, R)


def _regularized_qr_fwd(M):
    Q, R = jnp.linalg.qr(M)
    return (Q, R), (Q, R)


def _regularized_qr_bwd(residuals, g):
    """VJP of the thin QR: JAX's own rule, evaluated at a floored factorization.

    This used to be a hand-transposed copy of JAX's thin-QR JVP, and every
    limitation it had came from being hand-written:

    * it assumed ``m >= n``, so the wide ``M`` the QR projector actually builds
      crashed with a broadcasting ``TypeError`` (#912);
    * it was the *real* branch -- it omitted the complex diagonal correction --
      so complex input got a finite, plausible gradient wrong by 115%-191%
      relative at **every** shape (#917).

    Rather than hand-derive the missing pieces, note what ``regularized_qr``
    actually adds over ``jnp.linalg.qr``: **only** the ``diag(R)`` floor, which
    keeps the backward finite when a bond is rank-deficient.  Everything else
    is supposed to be JAX's rule.  So apply the floor and then *ask JAX*:

        R_reg = floor(diag(R));  M_reg = Q R_reg;  return vjp(qr at M_reg)

    Correctness splits cleanly along whether the floor engages:

    * **Well-conditioned** -- ``R_reg == R``, so ``M_reg == M`` and this is
      literally ``jax.vjp(jnp.linalg.qr, M)``.  Parity is by construction, not
      by derivation, for real and complex alike.
    * **Rank-deficient** -- the true derivative does not exist (that is why a
      floor is needed at all), and this evaluates JAX's rule at a nearby
      non-singular factorization.  That *is* the regularization, stated
      directly instead of smuggled into a triangular solve.

    Hand-deriving the complex branch was tried first and abandoned: the
    textbook copyltu form (real part on the diagonal) disagrees with
    ``jax.vjp`` by 1.17-1.59 relative, because JAX pairs complex cotangents
    unconjugated while the published derivations assume the conjugated
    Wirtinger pairing.  A rule transcribed from a paper lands O(1) off while
    still returning finite, plausible numbers -- so deferring to JAX is not
    merely shorter here, it removes the entire class of error.

    Cost: one extra QR of ``M_reg`` in the backward, replacing a triangular
    solve.  Measured parity vs ``jax.vjp(jnp.linalg.qr, .)`` is ~1e-15
    relative across square/tall/wide x real/complex.
    """
    Q, R = residuals
    dQ, dR = g

    k = min(R.shape[-2], R.shape[-1])
    d = jnp.diagonal(R)[:k]
    safe = jnp.where(jnp.abs(d) > _R_FLOOR, d, _R_FLOOR)
    idx = jnp.arange(k)
    R_reg = R.at[idx, idx].set(safe)

    def _qr_tuple(A):
        q, r = jnp.linalg.qr(A)
        return (q, r)

    _, vjp_qr = jax.vjp(_qr_tuple, Q @ R_reg)
    return vjp_qr((dQ, dR))


regularized_qr.defvjp(_regularized_qr_fwd, _regularized_qr_bwd)


def truncated_lowrank_svd(
    M: jax.Array, k: int, *, oversampling: int = 8, n_power_iter: int = 0
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """AD-stable top-*k* SVD, fast when ``rank(M) <= k`` and ``M`` is large.

    For a matrix whose numerical rank is ``<= k`` (e.g. the 2x2 CTM projector
    half-systems, which are exactly rank-χ), this returns the same top-*k*
    ``(U, s, Vh)`` as a full ``jnp.linalg.svd`` truncated to *k*, but avoids the
    full ``min(m, n)``-sized SVD: a randomized range finder reduces the problem
    to a stable truncated SVD of a small ``(k+oversample, n)`` matrix.

    Forward: ``Y = M Ω`` (deterministic Ω) → ``Q = qr(Y)`` → ``B = Qᴴ M`` →
    ``truncated_svd_ad(B, k)`` → ``U = Q U_B``. Backward inherits the stable
    Lorentzian VJP of :func:`truncated_svd_ad` on the small ``B`` plus the
    :func:`regularized_qr` VJP — far better-conditioned than a full-SVD VJP at
    ``χD²`` size. Exact (to round-off) whenever ``rank(M) <= k``.

    ``n_power_iter`` (subspace iteration, re-orthogonalized each step) sharpens
    the captured subspace when the spectrum *decays* rather than having a sharp
    rank cliff; 0 is exact for a genuinely rank-``<= k`` matrix.

    Shares the HMT range-finder core (:func:`tenax._rsvd_core.hmt_rsvd`) with
    :func:`tenax.linalg.rsvd`; this is the **AD-stable** specialization, injecting
    :func:`regularized_qr` and :func:`truncated_svd_ad` (Lorentzian-regularized
    VJPs) because it sits on the CTM fixed-point AD backward — the plain
    ``jnp.linalg.svd`` VJP that ``rsvd`` uses produces NaN/blow-up through
    near-degenerate singular values (cf. #570). The matrix-level signature (vs
    ``rsvd``'s Tensor+labels API) and the small-``M`` fallback below are the only
    other differences. (``_ad_primitives`` cannot import ``tenax.linalg`` — it
    would re-introduce the ``algorithms → linalg`` SCC — but both reach the core,
    a ``jax``-only leaf.)

    Ω uses a fixed seed (a compile-time constant → no gradient, reproducible).
    Falls back to ``truncated_svd_ad(M, k)`` when ``M`` is already small
    (``k + oversampling >= min(m, n)``), where the range finder gives no benefit.
    """
    from tenax._rsvd_core import hmt_rsvd

    m, n = M.shape
    if k + oversampling >= min(m, n):
        return truncated_svd_ad(M, k)
    return hmt_rsvd(
        M,
        k,
        oversampling=oversampling,
        n_power_iter=n_power_iter,
        key=jax.random.PRNGKey(0),
        qr_fn=regularized_qr,
        svd_fn=lambda b: truncated_svd_ad(b, k),
    )


# ---------------------------------------------------------------------------
# 1a-ter. Symmetric eigendecomposition with regularized backward pass
# ---------------------------------------------------------------------------

_EIGH_LORENTZ_EPS = 1e-12
_EIGH_LORENTZ_REL = (
    1e-7  # relative broadening: eps = max(_EIGH_LORENTZ_EPS, _REL * max|w|)
)


@partial(jax.custom_vjp)
def regularized_eigh(M: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetric eigendecomposition with Lorentzian-regularized backward.

    Same as ``jnp.linalg.eigh(M)`` but the VJP uses Lorentzian broadening
    to prevent NaN gradients from degenerate eigenvalues.

    Returns:
        ``(eigenvalues, eigenvectors)`` sorted ascending.
    """
    w, v = jnp.linalg.eigh(M)
    return w, v


def _regularized_eigh_fwd(M):
    w, v = jnp.linalg.eigh(M)
    return (w, v), (w, v)


def _regularized_eigh_bwd(residuals, g):
    """Lorentzian-regularized eigh backward.

    Standard eigh backward: F_ij = 1/(lambda_i - lambda_j) diverges for
    degenerate eigenvalues.
    Regularized: F_ij = (lambda_i - lambda_j) / ((lambda_i - lambda_j)^2 + eps^2)
    """
    w, v = residuals
    dw, dv = g
    # Convention bridge, exactly as in `_svd_sector_backward` (#751).  The
    # assembly below is the textbook eigh adjoint (cotangent = dL/dX); JAX's
    # cotangents for a real-valued loss of a complex input are the conjugate.
    # `conj` is the identity on real dtypes, so the real path is unchanged.
    # Without this, eigenvector-dependent losses on complex Hermitian input
    # came out at cos = 0.12 vs finite differences (eigenvalue-only losses
    # happened to pass, because their gradient is real).
    dw = dw.conj()
    dv = dv.conj()
    # Adaptive Lorentzian broadening: scale with largest |w| to cap F at ~1/eps.
    # Hardcoded eps=1e-12 broadcast gradient spikes to O(1e12) when two
    # eigenvalues of the projector density matrix were numerically degenerate;
    # scaling eps with max|w| caps F at O(_EIGH_LORENTZ_REL^-1) and preserves
    # directional information for non-degenerate modes (issue #299).
    w_scale = jnp.maximum(jnp.max(jnp.abs(w)), _EIGH_LORENTZ_EPS)
    eps = jnp.maximum(_EIGH_LORENTZ_EPS, _EIGH_LORENTZ_REL * w_scale)

    # Lorentzian-regularized F-matrix.
    # JAX reverse-mode convention for symmetric eigh wants
    #   F_ij = 1 / (w_j - w_i)
    # so ``diff[i, j] = w_j - w_i``.  The previous formulation used
    # ``w_i - w_j`` which flipped the sign of the backward (issue #316).
    diff = w[None, :] - w[:, None]
    F = diff / (diff**2 + eps**2)
    F = F - jnp.diag(jnp.diag(F))  # zero diagonal

    # Backward: dM = V (diag(dw) + F * (V^T dV)) V^T
    inner = v.conj().T @ dv
    dM = v @ (jnp.diag(dw) + F * inner) @ v.conj().T

    # Symmetrize output (input was symmetric)
    dM = 0.5 * (dM + dM.conj().T)
    # Back to JAX's cotangent convention -- see the note above.  Conjugation
    # commutes with the Hermitian symmetrisation, so the order here is free.
    return (dM.conj(),)


regularized_eigh.defvjp(_regularized_eigh_fwd, _regularized_eigh_bwd)


# ---------------------------------------------------------------------------
# 1b. Truncated SVD with stable backward for SymmetricTensor
# ---------------------------------------------------------------------------


def truncated_svd_symmetric_ad(
    M,
    left_labels,
    right_labels,
    chi: int,
    new_bond_label: str = "bond",
):
    """Truncated SVD of a SymmetricTensor with Lorentzian-regularized backward.

    This is a convenience wrapper that densifies the SymmetricTensor, applies
    :func:`truncated_svd_ad` on the dense matrix, and reconstructs the result
    as a ``DenseTensor``.  The Lorentzian regularization from Francuz et al.
    (PRR 7, 013237) prevents NaN gradients from degenerate singular values
    within charge sectors.

    While a native per-sector custom_vjp would be more efficient (avoiding
    the dense round-trip), this implementation is correct and much simpler.
    The round-trip cost is acceptable for the moderate tensor sizes used in
    current AD iPEPS calculations.

    Args:
        M:               SymmetricTensor (or DenseTensor) to decompose.
        left_labels:     Labels forming the left (U) factor.
        right_labels:    Labels forming the right (Vh) factor.
        chi:             Number of singular values to keep.
        new_bond_label:  Label for the new virtual bond.

    Returns:
        ``(U, s, Vh)`` where U and Vh are ``DenseTensor`` objects and
        s is a 1-D ``jax.Array`` of length ``min(chi, min(m, n))``.
    """
    from tenax.core.index import FlowDirection, TensorIndex
    from tenax.core.tensor import DenseTensor

    # Resolve label ordering: left_labels then right_labels
    all_labels = list(left_labels) + list(right_labels)
    all_indices = []
    perm = []
    current_labels = M.labels()
    for lbl in all_labels:
        ax = current_labels.index(lbl)
        perm.append(ax)
        all_indices.append(M.indices[ax])

    # Densify and permute to (left_labels..., right_labels...)
    dense = M.todense()
    dense = jnp.transpose(dense, perm)

    # Reshape to matrix
    left_shape = tuple(dense.shape[i] for i in range(len(left_labels)))
    right_shape = tuple(
        dense.shape[i] for i in range(len(left_labels), len(all_labels))
    )
    m = 1
    for s in left_shape:
        m *= s
    n = 1
    for s in right_shape:
        n *= s
    matrix = dense.reshape(m, n)

    # Apply regularized SVD
    U_mat, s_vals, Vh_mat = truncated_svd_ad(matrix, chi)
    k = s_vals.shape[0]

    # Reshape back to tensor form
    U_data = U_mat.reshape(left_shape + (k,))
    Vh_data = Vh_mat.reshape((k,) + right_shape)

    # Build indices for the output tensors
    left_indices = tuple(all_indices[i] for i in range(len(left_labels)))
    right_indices = tuple(
        all_indices[i] for i in range(len(left_labels), len(all_labels))
    )

    # Determine symmetry from input (if available)
    sym = M.indices[0].symmetry
    bond_charges = np.zeros(k, dtype=np.int32)
    bond_out = TensorIndex.from_charges(
        sym, bond_charges, FlowDirection.OUT, label=new_bond_label
    )
    bond_in = TensorIndex.from_charges(
        sym, bond_charges, FlowDirection.IN, label=new_bond_label
    )

    U_tensor = DenseTensor(U_data, left_indices + (bond_out,))
    Vh_tensor = DenseTensor(Vh_data, (bond_in,) + right_indices)

    return U_tensor, s_vals, Vh_tensor
