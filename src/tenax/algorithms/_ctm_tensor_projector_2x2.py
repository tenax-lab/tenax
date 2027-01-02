"""2x2 plaquette enlarged-corner builder for the multisite CTM projector.

Implements the standard CTMRG enlarged-corner construction (Corboz, Penc,
Mila, Lauchli, PRB 84, 041108(R) (2011)). For each plaquette quarter,
contracts one corner C, two adjacent edges T_h and T_v, and the double-
layer site tensor a into a rank-4 tensor with two seam legs (the chi
and D^2 legs that connect to the adjacent quarter in the 2x2).

Used by ``_ctm_tensor_move_*_2x2`` in ``_ctm_tensor_moves.py``.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms import _ctm_graded as G
from tenax.algorithms._ad_primitives import _unit_phase
from tenax.contraction.contractor import contract
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor
from tenax.linalg import _dense_svd

__all__ = ["_build_enlarged_corner", "_compute_2x2_projector"]


# The single ``projector_backward`` value that lets ``dP/dA`` reach the
# gradient on the 2x2 recipe.  Every other value -- including an unresolved
# "auto", and the "none" spelling #983 proposed for the explicit freeze --
# keeps the projectors as ``stop_gradient`` constants.
#
# It was opt-in until #1028.  The original reason, measured before #841 was
# fixed: the implicit-AD backward solves ``(I - J^T) λ = dE/denv``, and
# restoring ``dP/denv`` puts the CTM gauge mode back into ``J``.  On the D=2
# chi=4 fixture of ``tests/test_adjoint_convergence_gate.py``, with
# restart=200 and gmres_maxiter=600, the flowing adjoint residual went
# 4.2e-13 / 4.5e-15 / 5.1e-01 / 8.1e-02 / 7.9e-01 at ctm_max_iter
# 20/40/80/150/300 under forward_gauge="phase" (and 5.6e-13 / 2.0e-02 /
# 7.2e-01 / 9.2e-01 / 4.2e-12 under "sigma"); the frozen control was 1e-16 at
# every one of those points.  Not a Krylov-budget stall -- flat in both
# restart and maxiter -- but a system with no solution, because the 2x2
# forward had no element-wise fixed point (#841): the M1/M2 SVD gauge read the
# sign of the largest-|U| entry, which the exact ket<->bra swap symmetry ties
# between swapped D^2 rows, so the chi signs flipped at random every sweep.
#
# #841 is fixed (``_swap_robust_phases``).  Re-measured after the fix, phase
# gauge, same restart/maxiter, gmres_tol=1e-12, on fixtures whose forward
# converges: D=2 chi=6 flowing residual 6.0e-15, then 1.6e-14 at 40..300
# (before: 2.1e-02, then 1.5e-02 flat), forward stationarity 3.3e-08 (before
# 0.41); chi=8 1.3e-11, then 3.5e-13 (before 1.4e-02, then 4.4e-02).  At chi=6,
# ctm_max_iter=150, conv_tol=1e-10 the flowing implicit gradient matches
# central FD of the energy to AD/FD = 0.9999..1.0001 on three directions; the
# frozen one is off by 1.023..1.051.  The chi=4 fixture above is a genuine
# period-3 limit cycle of the forward (the corner spectrum itself does not
# converge; stationarity 0.02-0.16), so its adjoint -- now 2e-15..5e-13 --
# linearizes around a point that is not a fixed point and certifies nothing.
#
# So "flow" is now solvable where the forward converges, and #1028 made it the
# implicit-path default under the "bond_phase" gauge
# (``CTMConfig.effective_projector_backward``; ``ctm_energy_implicit``'s own
# default since the #841 follow-up): at D=3 chi=16/32 the frozen
# gradient was 6.8-74% off FD, the flowing one 1-5e-6.  Paths with no adjoint
# solve (explicit AD, a bare sweep) had no such obstruction and should pass
# "flow" regardless -- measured AD/FD on ctm_energy_explicit at the chi=4
# fixture before #841: 0.229..0.928 frozen against 0.944..0.994 flowing.
_PROJECTOR_BACKWARD_FLOW = "flow"
# compute_spectrum's sweep: "flow" with ``_split_dense_svd`` in place of
# ``_regularized_dense_svd``.  Private and dense-only; not a config value.
_PROJECTOR_BACKWARD_FLOW_SPLIT = "flow_split"

# #1098 layout probe.  While ``_ctm_python_loop``'s jitted step traces with
# ``probe=True`` this is a list, and every traced symmetric chi cut appends one
# record (see :func:`_layout_probe_record`); the step returns the list as an
# extra output.  ``None`` otherwise, so no other trace changes.
_LAYOUT_PROBE: list | None = None


def _layout_probe_record(M_prime_T, left_labels, right_labels, U_Mp_T, base_charges):
    """What the host needs to tell whether this traced cut is the eager cut.

    The traced cut keeps each sector's size from the leg it overwrites (#929);
    the eager cut keeps the global top-``chi`` with a one-slot floor per
    charge in ``base_charges`` (:func:`_ctm_utils._select_chi_slots`).  The
    record holds every sector's full spectrum (including sectors the traced
    cut gives nothing), the traced allocation, and the floor.  Shapes are
    static per layout, so recording adds no recompile per call.
    """
    from tenax.algorithms._ctm_utils import _sector_floor
    from tenax.linalg import sector_singular_values

    spectra = sector_singular_values(M_prime_T, left_labels, right_labels)
    bond = U_Mp_T.indices[-1]
    alloc = {
        int(q): int(m)
        for q, m in zip(np.asarray(bond.sectors), np.asarray(bond.multiplicities))
    }
    floor = _sector_floor(base_charges, floor=1)
    qs = sorted(spectra)
    return {
        "q": np.asarray(qs, dtype=np.int32),
        "alloc": np.asarray([alloc.get(q, 0) for q in qs], dtype=np.int32),
        "floor": np.asarray([floor.get(q, 0) for q in qs], dtype=np.int32),
        "s": tuple(jax.lax.stop_gradient(spectra[q]) for q in qs),
    }


@jax.custom_vjp
def _regularized_dense_svd(M: jax.Array):
    """``_dense_svd`` forward, regularized backward (``_svd_sector_backward``).

    Deliberately *not* :func:`tenax.algorithms._ad_primitives.regularized_svd`:
    that helper applies ``_fix_svd_signs`` in its forward, and the 2x2 path
    fixes the gauge itself in :func:`_gauge_fixed_svd`.  Wrapping the bare
    ``_dense_svd`` instead keeps the forward bit-identical to the pre-#983
    path -- only the VJP changes -- so eager CTM numbers cannot move.

    The regularization is required, not cosmetic: the Fishman halves are
    routinely rank deficient (``_fishman_truncate_S`` zeroes the sub-floor
    tail), and a repeated EXACT zero makes the textbook adjoint's
    ``F_ij = 1/(s_i^2 - s_j^2)`` evaluate ``1/(0-0)``.  Measured on a D=2
    chi=4 random site (seed 3, 2 zeroed of 16): 32 NaN gradient entries
    unregularized, finite and FD-consistent with the Lorentzian F.  Since
    #1328 the backward is the split of ``_split_core``, as in
    :func:`_split_dense_svd`: the Lorentzian also damped the regular relative
    rotation of an exact pair.

    Note the trigger is rank deficiency, *not* the near-degeneracy the old
    comment here blamed: a seed with a 2.2e-06 adjacent gap and no exact
    zero differentiates cleanly through the unregularized backward.
    """
    return _dense_svd(M, full_matrices=False)


def _regularized_dense_svd_fwd(M):
    U, s, Vh = _dense_svd(M, full_matrices=False)
    return (U, s, Vh), (U, s, Vh)


def _regularized_dense_svd_bwd(residuals, g):
    from tenax.algorithms._ad_primitives import _svd_sector_backward

    U, s, Vh = residuals
    dU, ds, dVh = g
    return (_svd_sector_backward(U, s, Vh, dU, ds, dVh),)


_regularized_dense_svd.defvjp(_regularized_dense_svd_fwd, _regularized_dense_svd_bwd)


# Relative to ``s[0]``.  It stays below the gap of a pair that splits in a column,
# which goes as ``h^2``: on the exact-U(1) D=2 state at fd_step=1e-4 the largest error
# against FD-FD is 8e-5 at this width and 7e-4 from 1e-10 up.  No width blows up.
_SPLIT_BACKWARD_WIDTH = 1e-12


@jax.custom_vjp
def _split_dense_svd(M: jax.Array):
    """``_dense_svd`` forward, backward with the split of ``_split_core``.

    The backward of compute_spectrum's reverse sweeps, pinned to its own width.
    The Lorentzian F-matrix also damps the regular relative rotation of a
    pair.  On a state with an exact U(1), a pair of the 2x2 projector's matrices
    splits as ``h^2`` at a finite-difference point of a column.  Whichever column
    brings the squared gap near the Lorentzian width then grows 3-7 decades per
    reverse sweep (1e84 at D=3), and moving the width or ``h`` only moves the bad
    column.

    With the split, those columns agree with FD-FD at D=2.  At D=3, a block of 72
    columns with 6 bad under the Lorentzian (up to 1e18) gives an H asymmetry of 4e-9.

    Since #1328 the ground-state path (:func:`_regularized_dense_svd`) takes the
    same split, at the default width of ``_svd_sector_backward``.
    """
    return _dense_svd(M, full_matrices=False)


def _split_dense_svd_bwd(residuals, g):
    from tenax.algorithms._ad_primitives import _svd_sector_backward

    U, s, Vh = residuals
    dU, ds, dVh = g
    return (
        _svd_sector_backward(U, s, Vh, dU, ds, dVh, split_eps=_SPLIT_BACKWARD_WIDTH),
    )


_split_dense_svd.defvjp(_regularized_dense_svd_fwd, _split_dense_svd_bwd)


# Golden-ratio Weyl step of the gauge reference vector (#841).
_GAUGE_REF_STEP = (np.sqrt(5.0) - 1.0) / 2.0
# Relative |<w, u>| below which the in-block reference phase is undefined.
_GAUGE_REF_FLOOR = 1e-8


def _covariant_tangent(U, s, Vh, dM, k):
    """First-order ``(dU, ds, dVh)`` of ``M = U diag(s) Vh`` with the kept
    bond's unitary rotation dropped (#1275, design D1).

    Square real ``M``.  Write ``K = U^T dM V``.  For ``i != j`` the common
    rotation ``Sigma = (Omega_U + Omega_V)/2`` is ``(K_ij + K_ji) / (2 (s_j -
    s_i))`` (singular at a pair) and the opposite one ``Delta = (Omega_U -
    Omega_V)/2`` is ``(K_ij - K_ji) / (2 (s_i + s_j))`` (finite).  The
    projectors use ``V`` as ``V S^{-1/2}`` and ``U`` as ``S^{-1/2} U^T``, so on
    the kept bond ``Sigma`` acts as ``g + r``: a skew ``g`` (a unitary bond
    rotation, carrying the whole ``1/gap``) plus the finite remainder

        r_ij = -(K_ij + K_ji) / (4 sqrt(s_i s_j)).

    The #1136 alignment ``V``, differentiated implicitly, absorbs any unitary
    rotation of the bond, so the kept-kept ``Sigma`` is replaced by the part
    that gives ``r`` on both projectors: ``-(K_ij + K_ji) / (4 s_i)`` on both
    ``U`` and ``V`` (``U`` enters the projector transposed, so this entry gives
    ``S^{-1/2} Omega_U^T S^{1/2} = r``).  Kept/discarded entries keep the exact
    ``Sigma``.  Only the kept columns are returned (the rest are zero).
    """
    n = s.shape[0]
    V = Vh.T
    K = U.T @ dM @ V
    Kp, Km = K + K.T, K - K.T
    si, sj = s[:, None], s[None, :]
    tiny = jnp.finfo(s.dtype).tiny
    kept = jnp.arange(n) < k
    both = kept[:, None] & kept[None, :]
    off = ~jnp.eye(n, dtype=bool)

    def safe_div(a, b):
        ok = jnp.abs(b) > tiny
        return jnp.where(ok, a / jnp.where(ok, b, 1.0), 0.0)

    Delta = jnp.where(off, safe_div(Km, 2 * (si + sj)), 0.0)
    Sig_exact = jnp.where(off & ~both, safe_div(Kp, 2 * (sj - si)), 0.0)
    Sig_U = Sig_exact - jnp.where(off & both, safe_div(Kp, 4 * si), 0.0)
    Sig_V = Sig_exact - jnp.where(off & both, safe_div(Kp, 4 * si), 0.0)
    col = kept[None, :]
    Om_U = jnp.where(col, Sig_U + Delta, 0.0)
    Om_V = jnp.where(col, Sig_V - Delta, 0.0)
    ds = jnp.where(kept, jnp.diag(K), 0.0)
    return U @ Om_U, ds, (V @ Om_V).T


@jax.custom_vjp
def _quarter_roots(M: jax.Array):
    """``((M M^T)^{1/4}, (M^T M)^{1/4}) = (U sqrt(S) U^T, V sqrt(S) V^T)`` of a
    real square ``M``, with ``S`` Fishman-truncated (#1275, design D3).

    The 2x2 projector reads its halves only through a square-root factor whose
    rotation cancels in ``P``.  These roots are that factor times an
    orthogonal matrix, so ``P`` is unchanged, but they are functions of ``M``
    alone.  Their Daleckii-Krein backward has the divided difference

        Gamma_ij = (r_i - r_j) / (s_i^2 - s_j^2) = 1 / ((r_i + r_j)(s_i + s_j)),

    ``r = sqrt(s)``, which is finite at a pair.  ``s`` is floored at the
    truncation threshold in ``Gamma``, and two truncated values give 0.
    """
    return _quarter_roots_fwd(M)[0]


def _quarter_roots_parts(M):
    U, s, Vh = _dense_svd(M, full_matrices=False)
    s_t = _fishman_truncate_S(s, 1e-12)
    return U, s_t, Vh


def _quarter_roots_fwd(M):
    U, s, Vh = _quarter_roots_parts(M)
    r = jnp.sqrt(s)
    out = ((U * r[None, :]) @ U.T, (Vh.T * r[None, :]) @ Vh)
    return out, (M, U, s, Vh)


def _quarter_roots_bwd(res, g):
    M, U, s, Vh = res
    gL, gR = g
    V = Vh.T
    floor = 1e-12 * jnp.max(s)
    s_f = jnp.maximum(s, floor)
    r_f = jnp.sqrt(s_f)
    den = (r_f[:, None] + r_f[None, :]) * (s_f[:, None] + s_f[None, :])
    both_cut = (s[:, None] == 0) & (s[None, :] == 0)
    Gam = jnp.where(both_cut, 0.0, 1.0 / den)
    symL = 0.5 * (gL + gL.T)
    symR = 0.5 * (gR + gR.T)
    AL = U @ (Gam * (U.T @ symL @ U)) @ U.T
    AR = V @ (Gam * (V.T @ symR @ V)) @ V.T
    # (M M^T)^{1/4} = f(M M^T): d = 2 sym(AL) M dM^T ... -> M-cotangent 2 AL M.
    return (2.0 * AL @ M + 2.0 * M @ AR,)


_quarter_roots.defvjp(_quarter_roots_fwd, _quarter_roots_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _covariant_dense_svd(M: jax.Array, covariant: jax.Array, k: int):
    """``_dense_svd`` of a square real ``M``; the backward is the shipped
    Lorentzian one, or, where ``covariant`` is true, the transpose of
    :func:`_covariant_tangent` (#1275).  ``covariant`` is a traced flag: the
    sweep's ``has_exact_pair`` decision, which also gates the alignment."""
    U, s, Vh = _dense_svd(M, full_matrices=False)
    return U, s, Vh


def _covariant_dense_svd_fwd(M, covariant, k):
    U, s, Vh = _dense_svd(M, full_matrices=False)
    return (U, s, Vh), (U, s, Vh, covariant)


def _covariant_dense_svd_bwd(k, residuals, g):
    from tenax.algorithms._ad_primitives import _svd_sector_backward

    U, s, Vh, covariant = residuals
    dU, ds, dVh = g
    shipped = _svd_sector_backward(U, s, Vh, dU, ds, dVh)
    _, transpose = jax.vjp(
        lambda dM: _covariant_tangent(U, s, Vh, dM, k), jnp.zeros_like(U)
    )
    (cov,) = transpose((dU, ds, dVh))
    return jnp.where(covariant, cov, shipped), None


_covariant_dense_svd.defvjp(_covariant_dense_svd_fwd, _covariant_dense_svd_bwd)


def _gauge_reference_vector(n_rows: int) -> np.ndarray:
    """Fixed, generic reference weights ``w`` for the swap-robust gauge (#841).

    ``w_i = 1/2 + frac((i + 1) * g)`` with ``g = (sqrt(5) - 1) / 2``: a Weyl
    sequence in ``(1/2, 3/2)`` whose entries are pairwise DISTINCT (``g`` is
    irrational; in float64 the three-gap theorem keeps them ~1/n apart, far
    above rounding).  It depends only on the static row count, so it is a
    trace-time constant -- jit-safe, and the gauge fix stays a pure function
    of its input with no memory of a previous iterate.
    """
    i = np.arange(1, n_rows + 1, dtype=np.float64)
    return 0.5 + np.mod(i * _GAUGE_REF_STEP, 1.0)


def _swap_robust_phases(U: jax.Array, row_group: np.ndarray | None) -> jax.Array:
    """Per-column gauge phase of ``U``, robust to the ket<->bra swap tie (#841).

    ``row_group=None`` is the variPEPS / YASTN rule this file always used: the
    phase of the largest-``|U|`` entry of each column.

    ``row_group`` (a static int array, one group id per row) switches on the
    #841 rule for matrices whose rows are ``(chi, D^2)``, grouped by ``chi``:
    take the group holding the largest-``|U|`` entry, as before, but read the
    phase off the overlap ``<w_g, u_g>`` of the column with the fixed weights
    :func:`_gauge_reference_vector` over the rows of THAT GROUP only.

    Why the argmax entry alone is ill-posed there: the double corners
    ``M1``/``M2`` carry an EXACT ket<->bra swap symmetry ``S M T = M``, ``S`` =
    (+-1 per chi index) x (ket<->bra permutation ``P`` of the ``D^2`` leg)
    (double-layer Hermiticity, measured to 3e-16).  Each singular vector obeys
    ``S u = e u`` (``e = +-1``), so ``|u_i| = |u_{P i}|`` EXACTLY on every
    swapped pair -- with opposite signs on half of them.  The argmax between
    two exactly tied rows is decided by rounding, so the column sign was a coin
    flip per sweep: the forward had no element-wise fixed point, the
    stationarity guard fired, and the flowing implicit adjoint had no solution.

    Why the in-group overlap breaks that tie for BOTH parities: ``S`` maps a
    chi group to itself (its chi action is diagonal), so on the chosen group
    ``u_g`` obeys ``tau_g P u_g = e u_g`` and ``<w_g, u_g> = <Pi w_g, u_g>``
    with ``Pi = (1 + e tau_g P) / 2``.  That vanishes for every such ``u_g``
    only if ``P w_g = -e tau_g w_g``, i.e. ``|w_i| = |w_{P i}|`` on a swapped
    pair ``i != P i`` -- impossible, the entries of ``w`` are distinct.  What
    remains is the generic codimension-1 set ``<w_g, u_g> = 0``, which no
    symmetry selects.  The swapped partners of the argmax row sit in the same
    chi group, so the CHOICE of group is tie-free too.

    Why only within the group, not ``<w, u>`` over the whole column: the input
    environment's chi legs carry a +-1 gauge ``sigma_a`` per chi index, which
    multiplies group ``a`` of ``u``.  With the group choice the output sign
    copies exactly one ``sigma_a`` -- the covariance of the old argmax rule,
    under which the chi basis can align with itself at the fixed point.  A
    whole-column overlap makes the output sign ``sign(sum_a sigma_a x_a)``, a
    threshold function of the input gauge, and was measured to lock the dense
    D=2 chi=6 forward into an exact period-2 chi-sign cycle (env residual
    0.60 at every sweep, env(t) = env(t-2) to 1e-14).

    Fallback: where ``|<w_g, u_g>| <= _GAUGE_REF_FLOOR |w_g| |u_g|`` the
    overlap phase is rounding noise; the argmax entry's phase is used instead.
    That keeps the result a deterministic function of ``U`` and is reached
    only on a 1e-8-thin slab around a generic hyperplane (a zero column falls
    through to phase 1).  Both branches go through :func:`_unit_phase`, so
    neither poisons the VJP (#789).

    Returns ``p`` with ``|p| = 1`` (real +-1 for real ``U``); the caller puts
    ``conj(p)`` on the column of ``U`` and ``p`` on the row of ``Vh``, which
    preserves ``U diag(s) Vh``.
    """
    cols = jnp.arange(U.shape[1])
    max_idx = jnp.argmax(jnp.abs(U), axis=0)  # (k,)
    at_max = U[max_idx, cols]
    if row_group is None:
        return _unit_phase(at_max)
    row_group = np.asarray(row_group)
    if row_group.shape != (U.shape[0],):
        raise ValueError(
            f"row_group has shape {row_group.shape}, expected ({U.shape[0]},)"
        )
    groups = jnp.asarray(row_group)
    in_group = groups[:, None] == groups[max_idx][None, :]  # (R, k)
    w = jnp.asarray(_gauge_reference_vector(U.shape[0]), dtype=jnp.real(U).dtype)
    w_g = jnp.where(in_group, w[:, None], 0.0)
    overlap = jnp.sum(w_g * U, axis=0)  # (k,)
    w_norm = jnp.sqrt(jnp.sum(w_g**2, axis=0))
    u_norm = jnp.sqrt(jnp.sum(jnp.where(in_group, jnp.abs(U) ** 2, 0.0), axis=0))
    defined = jnp.abs(overlap) > _GAUGE_REF_FLOOR * w_norm * u_norm
    return jnp.where(defined, _unit_phase(overlap), _unit_phase(at_max))


def _gauge_fixed_svd(
    M: jax.Array,
    *,
    regularized: bool = False,
    split: bool = False,
    swap_block: int | None = None,
    covariant: tuple | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reconstruction-preserving gauge-fixed SVD for the 2x2 projector.

    Returns ``(U, s, Vh)`` with each column of ``U`` and matching row of
    ``Vh`` rephased so the row of largest ``|U|`` is real-positive -- or, with
    ``swap_block``, so the overlap of the column with fixed generic weights
    over that row's chi group is (#841, see :func:`_swap_robust_phases`).
    Uses the variPEPS / YASTN convention of putting ``conj(phase)`` on ``U``
    and the *bare* ``phase`` on ``Vh``, which preserves the SVD reconstruction
    ``U @ diag(s) @ Vh == M`` even for complex inputs.

    The shared :func:`tenax.algorithms._ad_primitives._fix_svd_signs` used to
    put ``conj(phase)`` on *both* factors, so ``U @ diag(s) @ Vh`` picked up a
    ``conj(phase)**2`` factor -- tolerable for the 1x1 Fishman closure
    ``P1^H @ M @ P2 = I``, where the middle ``M`` absorbs the phase mismatch,
    but fatal for the 2x2 closure ``P_bot @ P_top = I``, which has no
    intervening matrix.  That is why this local copy exists.

    As of #751 the shared helper uses this same convention and the two are
    now equivalent; the workaround was masking a defect that also corrupted
    the complex SVD *backward* (#750/#751).  This copy is kept only to avoid
    churn in a correctness fix -- deduplicating it is safe follow-up work.

    Args:
        M: Matrix to decompose.
        regularized: Route the *backward* through
            :func:`_regularized_dense_svd`.  The forward is bit-identical
            either way; set this whenever the projectors are actually
            differentiated (#983), since the Fishman halves are routinely
            rank deficient.
        split: Route the *backward* through :func:`_split_dense_svd` instead.
        covariant: ``(flag, k)`` with ``regularized``: route the backward through
            :func:`_covariant_dense_svd` (traced ``flag``, ``k`` kept values; #1275).
        swap_block: Rows of ``M`` are ``(chi, D^2)`` row-major with
            ``swap_block = D^2``: the ket<->bra swap permutes rows within each
            consecutive block of this many rows.  Pass it for the double
            corners ``M1``/``M2`` (#841).  ``None`` (default) keeps the plain
            largest-``|U|`` rule, right for ``M_prime``, whose rows are Fishman
            bonds on which the swap acts diagonally.
    """
    if split:
        U, s, Vh = _split_dense_svd(M)
    elif regularized and covariant is not None:
        U, s, Vh = _covariant_dense_svd(M, covariant[0], covariant[1])
    elif regularized:
        U, s, Vh = _regularized_dense_svd(M)
    else:
        U, s, Vh = _dense_svd(M, full_matrices=False)
    row_group = None
    if swap_block is not None:
        if swap_block < 1 or U.shape[0] % swap_block:
            raise ValueError(
                f"swap_block={swap_block} does not divide the {U.shape[0]} rows"
            )
        row_group = np.arange(U.shape[0]) // swap_block
    phases = _swap_robust_phases(U, row_group)  # (k,)
    U = U * jnp.conj(phases)[None, :]
    Vh = Vh * phases[:, None]
    return U, s, Vh


def _gauge_fix_symmetric_svd(
    U_T: SymmetricTensor,
    Vh_T: SymmetricTensor,
    *,
    swap_outer_legs: int | None = None,
) -> tuple[SymmetricTensor, SymmetricTensor]:
    """Per-sector gauge fix for SymmetricTensor SVD outputs.

    Mirrors :func:`_gauge_fixed_svd` (the dense 2x2 gauge convention) at the
    block level: for each kept singular vector j, finds the entry of largest
    ``|U[:, j]|`` across all U-blocks that share its bond charge, rotates U's
    column and Vh's row by ``conj(phase)`` / ``phase`` so that
    ``U @ diag(s) @ Vh == M`` is preserved.  Critical for the 2x2 closure
    ``P_bot · P_top = I`` (no intervening matrix to absorb a ``conj(phase)**2``
    factor — see the docstring of :func:`_gauge_fixed_svd`).

    With ``swap_outer_legs`` the phase is instead read off the overlap with
    fixed generic weights over the chi group of that entry (#841, see
    :func:`_swap_robust_phases`): the leading ``swap_outer_legs`` legs of ``U``
    are the chi legs, the remaining row legs (all but the last, the bond) the
    ``D^2`` rows the ket<->bra swap permutes.  Pass ``1`` for the double
    corners ``M1``/``M2``; ``None`` (default) keeps the plain largest-``|U|``
    rule, right for ``M_prime``.  A chi element's rows may span several
    U-blocks of the sector (when the swapped legs carry separate charges); the
    groups are keyed by chi charge and in-sector position, so they do.  The
    stacking order is static, so groups and weights are trace-time constants.

    Vectorized over bond-charge sectors (#566): instead of looping over every
    bond column, we process each (static) bond charge once — stacking that
    sector's U-blocks into one matrix, computing all column phases in a single
    ``argmax``, and applying them with one broadcast-multiply per block.  The
    block concatenation order matches the column-order oracle, so ``argmax``
    (including ties) and the output are byte-identical to the per-column loop.
    """
    bond_idx = U_T.indices[-1]  # last leg of U is the SVD bond
    bond_charges = np.asarray(bond_idx.charges, dtype=np.int32)

    # Group U-blocks by bond charge (last key entry) and Vh-blocks by bond
    # charge (first key entry). SymmetricTensor.blocks iterates in sorted-key
    # order, so u_keys_by_q[q] preserves that order — the stacked M_q columns
    # then match the original per-column loop's concatenation order, keeping
    # the argmax (incl. ties) byte-identical.
    u_keys_by_q: dict[int, list] = {}
    for key in U_T.blocks:
        u_keys_by_q.setdefault(int(key[-1]), []).append(key)
    vh_keys_by_q: dict[int, list] = {}
    for key in Vh_T.blocks:
        vh_keys_by_q.setdefault(int(key[0]), []).append(key)

    new_u_blocks: dict[tuple[int, ...], jax.Array] = dict(U_T.blocks)
    new_vh_blocks: dict[tuple[int, ...], jax.Array] = dict(Vh_T.blocks)

    # Detect dtype statically so we don't promote real blocks to complex.
    # Read it off the tensor rather than a sample block: an empty ``U_T``
    # (no charge sectors -- a confined environment, #905/#907) has no block to
    # sample, and the per-sector loop below is already a no-op on it, so the
    # gauge fix must pass an empty tensor through unchanged rather than raise a
    # ``StopIteration`` four frames down.
    is_complex = jnp.issubdtype(U_T.dtype, jnp.complexfloating)

    for q in np.unique(bond_charges):
        q_int = int(q)
        u_keys = u_keys_by_q.get(q_int, [])
        if not u_keys:
            continue

        # All U-blocks of this sector share the bond multiplicity n_q (last axis).
        n_q = new_u_blocks[u_keys[0]].shape[-1]

        # Stack each U-block's (rows_i, n_q) view → (R, n_q), same order as the
        # per-column reference's `candidates` concatenation.
        M_q = jnp.concatenate(
            [jnp.reshape(new_u_blocks[key], (-1, n_q)) for key in u_keys], axis=0
        )
        row_group = None
        if swap_outer_legs is not None:
            # Row-major reshape of a (*chi, *D2, n_q) block: each chi element
            # owns a contiguous run of prod(D2) rows.  A chi element is named
            # by its chi charges (the key's leading entries) and its position
            # inside that charge sector, which is the same in every block, so
            # the id below is shared by all blocks the element's rows span.
            group_id: dict[tuple, int] = {}
            parts = []
            for key in u_keys:
                shape = new_u_blocks[key].shape[:-1]
                n_outer = int(np.prod(shape[:swap_outer_legs], dtype=np.int64))
                n_inner = int(np.prod(shape[swap_outer_legs:], dtype=np.int64))
                outer_q = tuple(int(c) for c in key[:swap_outer_legs])
                ids = [
                    group_id.setdefault((outer_q, a), len(group_id))
                    for a in range(n_outer)
                ]
                parts.append(np.repeat(np.asarray(ids, dtype=np.int64), n_inner))
            row_group = np.concatenate(parts)
        phase = _swap_robust_phases(M_q, row_group)  # (n_q,)
        if is_complex:
            conj_phase = jnp.conj(phase)
            bare_phase = phase
        else:
            conj_phase = jnp.real(phase)
            bare_phase = jnp.real(phase)

        # U columns (last axis) by conj(phase); Vh rows (first axis) by phase.
        for key in u_keys:
            new_u_blocks[key] = new_u_blocks[key] * conj_phase
        for key in vh_keys_by_q.get(q_int, []):
            blk = new_vh_blocks[key]
            bcast = jnp.reshape(bare_phase, (n_q,) + (1,) * (blk.ndim - 1))
            new_vh_blocks[key] = blk * bcast

    U_out = SymmetricTensor._from_blocks_unchecked(new_u_blocks, U_T.indices)
    Vh_out = SymmetricTensor._from_blocks_unchecked(new_vh_blocks, Vh_T.indices)
    return U_out, Vh_out


def _require_svd_connected(
    M_T: SymmetricTensor,
    U_T: SymmetricTensor,
    *,
    left_labels: tuple[str, ...],
    right_labels: tuple[str, ...],
    direction: str,
    matrix_name: str,
) -> None:
    """Raise a diagnosis if a projector SVD produced an empty (rank-0) bond.

    ``M_T`` is a double-layer corner contraction; the SVD splits its left and
    right label groups over a shared bond.  When ``M_T`` carries no charge
    blocks -- the corners it was contracted from share no sector on their
    internal bond -- the SVD bond has dimension zero: ``U_T`` has no blocks and
    the singular-value vector is length zero.  Left unguarded this surfaces far
    from its cause -- a ``StopIteration`` in :func:`_gauge_fix_symmetric_svd`
    (``next(iter(U_T.blocks))`` on an empty tensor) or a zero-size reduction
    in :func:`_fishman_truncate_S` (``max`` of a size-0 array).

    On the symmetric CTM path this is the confined-environment limitation of
    #905 -- the corners occupy a charge sector that cannot connect the two
    halves of the double-layer plaquette, so no 2x2 projector exists.  The dense
    path densifies and never sees an absent sector, which is why it runs on the
    same state.  Raise a named diagnosis rather than let an empty projector flow
    into the sweep and certify a wrong environment (#907).
    """
    if U_T.blocks:
        return

    def _sectors(labels: tuple[str, ...]) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        m_labels = M_T.labels()
        for lbl in labels:
            charges = M_T.indices[m_labels.index(lbl)].charges
            out[lbl] = sorted({int(c) for c in charges})
        return out

    raise ValueError(
        f"symmetric 2x2 projector: {matrix_name} (direction={direction!r}) has "
        f"a rank-0 SVD bond -- the contracted double-corner tensor has "
        f"{len(M_T.blocks)} charge blocks, so the SVD produces an empty bond and "
        f"no projector can be built. This is the confined symmetric CTM "
        f"environment of #905: the corners occupy a charge sector that does not "
        f"connect the plaquette halves (their leg sectors are left="
        f"{_sectors(left_labels)}, right={_sectors(right_labels)}, but no fused "
        f"block survives the contraction). The dense path densifies and does "
        f"not hit this -- pass DenseTensor inputs, or use ctm_tensor_c4v for a "
        f"C4v-symmetric state. See #907."
    )


def _scale_bond_by_diag(
    T: SymmetricTensor, diag: jax.Array, bond_label: str
) -> SymmetricTensor:
    """Multiply each block of ``T`` along its ``bond_label`` axis by ``diag``.

    The bond's TensorIndex charges encode each slot's sector; ``diag[j]`` is
    applied to slot ``j`` of every block whose bond key matches sector
    ``bond_charges[j]``.

    Used to express ``T @ diag(s)`` (or ``diag(s) @ T``) in the symmetric
    pipeline without densifying.
    """
    bond_axis = T.labels().index(bond_label)
    bond_idx = T.indices[bond_axis]
    bond_charges = np.asarray(bond_idx.charges, dtype=np.int32)

    new_blocks: dict[tuple[int, ...], jax.Array] = {}
    for key, block in T.blocks.items():
        q = int(key[bond_axis])
        positions = [j for j, cq in enumerate(bond_charges) if int(cq) == q]
        diag_slice = jnp.asarray(diag)[jnp.array(positions, dtype=np.int32)]
        shape = [1] * block.ndim
        shape[bond_axis] = len(positions)
        new_blocks[key] = block * diag_slice.reshape(shape)
    return SymmetricTensor._from_blocks_unchecked(new_blocks, T.indices)


def _build_enlarged_corner(
    C: Tensor,
    T_h: Tensor,
    T_v: Tensor,
    a: Tensor,
    *,
    position: str,
) -> Tensor:
    """Enlarged corner Q = C . T_h . T_v . a for one plaquette quarter.

    For ``position="top_left"``:
      C   = C1   (labels: c1_d, c1_r)
      T_h = T1   (labels: t1_l, u2, t1_r)
      T_v = T4   (labels: t4_d, l2, t4_u)
      a   = double-layer tensor (labels: u2, d2, l2, r2)

    Contractions (auto-pair by shared label):
      C1.c1_r <-> T1.t1_l    (top-left corner connects to T1's left)
      C1.c1_d <-> T4.t4_d    (top-left corner connects to T4's top)
      T1.u2   <-> a.u2       (T1 absorbs a's top virtual)
      T4.l2   <-> a.l2       (T4 absorbs a's left virtual)

    Output free legs (rank-4):
      t1_r -> relabel chi_R   (right seam to Q_TR)
      r2                       (right D^2 seam, original label kept)
      t4_u -> relabel chi_B   (bottom seam to Q_BL)
      d2                       (bottom D^2 seam, original label kept)

    Analogous recipes apply for the other three positions:

      ``"top_right"``:
        C   = C2   (c2_l, c2_d)
        T_h = T1   (t1_l, u2, t1_r)
        T_v = T2   (t2_u, r2, t2_d)
        seams: t1_l -> chi_L, t2_d -> chi_B; l2 / d2 are open D^2 seams.

      ``"bottom_left"``:
        C   = C4   (c4_r, c4_u)
        T_h = T3   (t3_r, d2, t3_l)
        T_v = T4   (t4_d, l2, t4_u)
        seams: t4_d -> chi_T, t3_l -> chi_R; u2 / r2 are open D^2 seams.

      ``"bottom_right"``:
        C   = C3   (c3_u, c3_l)
        T_h = T3   (t3_r, d2, t3_l)
        T_v = T2   (t2_u, r2, t2_d)
        seams: t3_r -> chi_L, t2_u -> chi_T; l2 / u2 are open D^2 seams.
    """
    if position == "top_left":
        # C1.c1_r <-> T1.t1_l
        C_r = C.relabel("c1_r", "t1_l")
        CT_h = G.contract(C_r, T_h)  # -> (c1_d, u2, t1_r)
        # C1.c1_d <-> T4.t4_d
        T_v_r = T_v.relabel("t4_d", "c1_d")
        CTT = G.contract(CT_h, T_v_r)  # -> (u2, t1_r, l2, t4_u)
        # T1.u2 <-> a.u2 ; T4.l2 <-> a.l2
        Q = G.contract(CTT, a)  # -> (t1_r, t4_u, d2, r2) free legs
        # Relabel seams to chi_R, chi_B; r2 / d2 keep original labels.
        return Q.relabels({"t1_r": "chi_R", "t4_u": "chi_B"})

    if position == "top_right":
        # C2.c2_l <-> T1.t1_r
        C_r = C.relabel("c2_l", "t1_r")
        CT_h = G.contract(C_r, T_h)  # -> (c2_d, t1_l, u2)
        # C2.c2_d <-> T2.t2_u
        T_v_r = T_v.relabel("t2_u", "c2_d")
        CTT = G.contract(CT_h, T_v_r)  # -> (t1_l, u2, r2, t2_d)
        # T1.u2 <-> a.u2 ; T2.r2 <-> a.r2
        Q = G.contract(CTT, a)  # -> (t1_l, t2_d, l2, d2) free legs
        return Q.relabels({"t1_l": "chi_L", "t2_d": "chi_B"})

    if position == "bottom_left":
        # C4.c4_r <-> T4.t4_u  (natural init adjacency — c4_r/c4_u names are
        # historically swapped vs geometry; #670/#702.  Valid because the
        # sweep keeps corner labels in the init convention at every point.)
        C_r = C.relabel("c4_r", "t4_u")
        CT_v = G.contract(C_r, T_v)  # -> (c4_u, t4_d, l2)
        # C4.c4_u <-> T3.t3_r
        T_h_r = T_h.relabel("t3_r", "c4_u")
        CTT = G.contract(CT_v, T_h_r)  # -> (t4_d, l2, d2, t3_l)
        # T3.d2 <-> a.d2 ; T4.l2 <-> a.l2
        Q = G.contract(CTT, a)  # -> (t4_d, t3_l, u2, r2) free legs
        return Q.relabels({"t4_d": "chi_T", "t3_l": "chi_R"})

    if position == "bottom_right":
        # C3.c3_l <-> T3.t3_l
        C_r = C.relabel("c3_l", "t3_l")
        CT_h = G.contract(C_r, T_h)  # -> (c3_u, t3_r, d2)
        # C3.c3_u <-> T2.t2_d
        T_v_r = T_v.relabel("t2_d", "c3_u")
        CTT = G.contract(CT_h, T_v_r)  # -> (t3_r, d2, t2_u, r2)
        # T3.d2 <-> a.d2 ; T2.r2 <-> a.r2
        Q = G.contract(CTT, a)  # -> (t3_r, t2_u, l2, u2) free legs
        return Q.relabels({"t3_r": "chi_L", "t2_u": "chi_T"})

    raise ValueError(f"unsupported position={position!r}")


# ---------------------------------------------------------------- #
# Fishman 2x2 plaquette cross-projector                              #
# ---------------------------------------------------------------- #


def _fishman_truncate_S(S: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    """Zero out singular values whose ratio to the largest falls below eps.

    Mirrors the Fishman SVD truncation used in the 1x1 projector path
    (`_ctm_projector.py`).

    The reference is the GLOBAL maximum, not ``S[0]``.  A dense SVD returns
    ``S`` sorted descending, so the two agree there, but the symmetric path
    passes the block-sparse SVD's singular values concatenated sector by
    sector, where ``S[0]`` is the largest value of the lowest-charge sector
    only.  With ``S[0]`` a spectrum whose leading sector is weak kept values
    far below ``eps`` times the true maximum (and, if the leading sector's max
    were tiny, kept everything).
    """
    s_max = jnp.max(S)
    return jnp.where(S / (s_max + 1e-30) >= eps, S, 0.0)


# ---- Design note: ket/bra fuse convention vs variPEPS ----------------------
#
# Tenax uses a UNIFORM (ket, bra) ket-slow fused convention for the virtual
# D^2 legs of the enlarged corners (`d2 = ket*D + bra` everywhere), threaded
# through the precomputed double-layer `a` tensor.  variPEPS uses
# PER-QUADRANT axis ordering on its rank-6 quarter tensors -- e.g.
# `ctmrg_top_left` outputs (ket_d, bra_d, ..., ket_r, bra_r) while
# `ctmrg_top_right` outputs (..., bra_d, ket_d) -- so that variPEPS's
# M_prime row/column bases have *deliberately mismatched* ket-bra orders
# that align with the natural Z2 of the absorption maps.
#
# Tenax's M_prime is related to variPEPS's by a constant permutation.  Same
# spectrum, identical results outside degenerate subspaces.  But for
# PAIRED-DEGENERATE singular values the LAPACK SVD picks a basis within the
# 2D subspace that depends on the matrix entries; the permutation rotates
# that basis relative to variPEPS's, and the rotation is not a symmetry of
# the iteration map.  Compounds across iterations and breaks Z2 pairing
# from rank-D padded-identity init (visible at iter 2).
#
# This is documented in issue #425 (closed as known limitation).  The bug
# only manifests on Z2-symmetric inits; post-bug-3a Tenax's standard init
# is rank-1, which never triggers it.  Fixing it would require either
# per-quadrant `a` tensors, a rank-6 "lightly split" rewrite of standard
# CTM, or pivoting to split-CTM as canonical (#392 first).
# -----------------------------------------------------------------------------


def _compute_2x2_projector(
    Q_TL: Tensor,
    Q_TR: Tensor,
    Q_BL: Tensor,
    Q_BR: Tensor,
    chi: int,
    *,
    direction: str = "left",
    base_charges: np.ndarray | None = None,
    projector_backward: str = "auto",
    incoming_chi_charges: np.ndarray | None = None,
    covariant_pairs: bool | None = None,
) -> tuple[Tensor, Tensor, jax.Array]:
    r"""Fishman 2x2 plaquette cross-projector for the multisite CTM move.

    Implements the two-projector recipe of Corboz, Penc, Mila, Lauchli
    (PRB 84, 041108(R) (2011)) on the four enlarged corners returned by
    :func:`_build_enlarged_corner`.  For ``direction="left"`` we cut the
    LEFT column of the 2x2 plaquette: form the top row matrix
    ``top_M = Q_TL.Q_TR`` (contracting the top seam) and the bottom row
    matrix ``bot_M = Q_BR.Q_BL`` (contracting the bottom seam, with the
    reversed ordering so that the LEFT side of ``bot_M`` corresponds to
    Q_BL's top seam).  Fishman SVD on each row and a small SVD of
    ``bot_half @ top_half`` produce the cross-projector pair
    ``(P_top, P_bot)`` satisfying ``P_bot.P_top = I`` (closure) on the
    truncated chi_new subspace.

    Args:
        Q_TL: Top-left enlarged corner (chi_R, r2, chi_B, d2).
        Q_TR: Top-right enlarged corner (chi_L, l2, chi_B, d2).
        Q_BL: Bottom-left enlarged corner (chi_R, r2, chi_T, u2).
        Q_BR: Bottom-right enlarged corner (chi_L, l2, chi_T, u2).
        chi:  Target bond dimension of the new chi_new leg.
        direction: One of ``"left"``, ``"right"``, ``"top"``, ``"bottom"``
            selecting which seam of the 2x2 plaquette is truncated:

            - ``"left"``  truncates the LEFT-column chi seam (T4's chi),
            - ``"right"`` truncates the RIGHT-column chi seam (T2's chi),
            - ``"top"``   truncates the TOP-row chi seam (T1's chi),
            - ``"bottom"`` truncates the BOTTOM-row chi seam (T3's chi).
        base_charges: Optional 1-D ``np.ndarray`` of bond charges.  In the
            symmetric branch each named charge is floored at one ``chi_new``
            slot; the rest of the budget follows the singular values (#922).
            Ignored on the dense path (no charge sectors).
        projector_backward: ``"flow"`` lets the projector response reach
            the gradient, with the Fishman SVDs' backward regularized
            (the split of ``_split_core``, #1328).  Every other value -- including the
            ``"auto"`` default -- returns the projectors as
            ``stop_gradient`` constants, so ``dP/dA`` is dropped.  Use
            ``"flow"`` on paths with no fixed-point adjoint solve (explicit
            AD, a bare sweep); see ``_PROJECTOR_BACKWARD_FLOW`` for why it
            is not yet the default under implicit AD (#983, blocked on
            #841).
        incoming_chi_charges: Charges of the environment leg that ``chi_new``
            replaces, supplied by a multisite sweep that knows which cell the
            new bond is written to.  Consulted only by the traced symmetric
            path; see :func:`_incoming_chi_charges` for why the enlarged
            corners cannot name that leg themselves on a multi-cell unit
            cell.

    Returns:
        Triple ``(P_top, P_bot, eps_T)`` of rank-3 :class:`DenseTensor`
        projectors and the variPEPS §2.8.2 truncation-error scalar:

        - ``P_top`` axes ``("chi_outer", "fused_D2", "chi_new_top")``,
          dims ``(chi, D**2, chi_new)``, flows ``(IN, IN, OUT)``.
        - ``P_bot`` axes ``("chi_new_bot", "chi_outer", "fused_D2")``,
          dims ``(chi_new, chi, D**2)``, flows ``(IN, OUT, OUT)``.
        - ``eps_T`` is the discarded-SV norm fraction from the cross-projector
          SVD truncation at ``chi``; ``stop_gradient`` applied so it never
          back-propagates through the SVD F-matrix singularity (Issue #474).

        ``chi_outer`` and ``fused_D2`` share names so :func:`contract`
        auto-pairs them to give the closure tensor on the free legs
        ``(chi_new_top, chi_new_bot)``.  For ``direction="top"``/``"bottom"``
        the same shared label names are reused (the two projectors still
        truncate to the same chi_new), even though the seam being cut is
        physically a vertical row rather than a horizontal column.  Callers
        of :func:`_compute_2x2_projector` are responsible for absorbing the
        projectors into the appropriate sublattice edges.

    Note:
        ``SymmetricTensor`` inputs whose blocks are eager arrays dispatch to
        :func:`_compute_2x2_projector_symmetric`, which runs the block-sparse
        Fishman pipeline per charge sector and preserves U(1) quantum
        numbers.  ``DenseTensor`` inputs and tracer-bearing symmetric inputs
        (AD backward through ``custom_vjp`` GMRES) fall through to the dense
        pipeline below, which densifies symmetric blocks before SVD.

    Raises:
        ValueError: For unrecognized ``direction``.

    References:
        Fishman, White, Stoudenmire, PRB 98, 235148 (2018).
        Corboz, Penc, Mila, Lauchli, PRB 84, 041108(R) (2011).
        variPEPS (Naumann et al.) Fishman two-projector implementation.
    """
    if direction not in ("left", "right", "top", "bottom"):
        raise ValueError(f"unsupported direction={direction!r}")

    # Track whether any input is a SymmetricTensor.  When true and the
    # block-sparse path is unavailable (tracer-bearing blocks under AD), the
    # dense fallback below must still return SymmetricTensor projectors so
    # downstream contractions don't trip
    # ``Cannot mix DenseTensor and SymmetricTensor`` (Issue #416).
    inputs_are_symmetric = any(
        isinstance(q, SymmetricTensor) for q in (Q_TL, Q_TR, Q_BL, Q_BR)
    )

    # Dispatch: any SymmetricTensor input routes to the block-sparse path,
    # whether tracer-bearing (AD backward) or eager (forward CTM).  The
    # symmetric pipeline is tracer-safe end-to-end (Issue #435).  The dense
    # fallback below is reached only for all-DenseTensor inputs.
    if inputs_are_symmetric:
        return _compute_2x2_projector_symmetric(
            Q_TL,
            Q_TR,
            Q_BL,
            Q_BR,
            chi,
            direction=direction,
            base_charges=base_charges,
            projector_backward=projector_backward,
            incoming_chi_charges=incoming_chi_charges,
        )

    # ---- Step 1: form the two halves (M1, M2) for the chosen direction. ----
    # Each direction contracts one OUTER seam between two adjacent quarters,
    # producing a 2D matrix whose rows/cols index the two remaining outer
    # seams (chi+D^2 each).  The variPEPS analogues are:
    #   "left"  -> M1=top row (TL.TR), M2=bottom row (BR.BL)
    #   "right" -> M1=top row (TL.TR), M2=bottom row (BR.BL)  [different SVD halves]
    #   "top"   -> M1=left  col (BL.TL), M2=right col (TR.BR)
    #   "bottom"-> M1=left  col (BL.TL), M2=right col (TR.BR) [different SVD halves]
    if direction in ("left", "right"):
        # Top row product: Q_TL.right <-> Q_TR.left
        # rows of M1 = TL.bottom (chi_B_TL, d2_TL); cols = TR.bottom (chi_B_TR, d2_TR).
        Q_TL_relab = Q_TL.relabels({"chi_B": "chi_B_TL", "d2": "d2_TL"})
        Q_TR_relab = Q_TR.relabels(
            {"chi_L": "chi_R", "l2": "r2", "chi_B": "chi_B_TR", "d2": "d2_TR"}
        )
        top_T = contract(Q_TL_relab, Q_TR_relab)
        top_order = ("chi_B_TL", "d2_TL", "chi_B_TR", "d2_TR")
        top_axes = tuple(top_T.labels().index(lbl) for lbl in top_order)
        top_T = top_T.transpose(top_axes)
        chi_M1_row_idx, D2_M1_row_idx, chi_M1_col_idx, D2_M1_col_idx = top_T.indices
        chi_M1_row, D2_M1_row, chi_M1_col, D2_M1_col = (
            idx.dim for idx in top_T.indices
        )
        M1 = jnp.asarray(top_T.todense()).reshape(
            chi_M1_row * D2_M1_row, chi_M1_col * D2_M1_col
        )

        # Bottom row product: Q_BR.left <-> Q_BL.right (REVERSED ordering).
        # rows of M2 = BR.top (chi_T_BR, u2_BR); cols = BL.top (chi_T_BL, u2_BL).
        Q_BR_relab = Q_BR.relabels(
            {"chi_L": "chi_R", "l2": "r2", "chi_T": "chi_T_BR", "u2": "u2_BR"}
        )
        Q_BL_relab = Q_BL.relabels({"chi_T": "chi_T_BL", "u2": "u2_BL"})
        bot_T = contract(Q_BR_relab, Q_BL_relab)
        bot_order = ("chi_T_BR", "u2_BR", "chi_T_BL", "u2_BL")
        bot_axes = tuple(bot_T.labels().index(lbl) for lbl in bot_order)
        bot_T = bot_T.transpose(bot_axes)
        chi_M2_row_idx, D2_M2_row_idx, chi_M2_col_idx, D2_M2_col_idx = bot_T.indices
        chi_M2_row, D2_M2_row, chi_M2_col, D2_M2_col = (
            idx.dim for idx in bot_T.indices
        )
        M2 = jnp.asarray(bot_T.todense()).reshape(
            chi_M2_row * D2_M2_row, chi_M2_col * D2_M2_col
        )
    else:
        # direction in ("top", "bottom"): vertical cut.
        # Left column product: Q_BL.top <-> Q_TL.bottom (analogue of variPEPS
        # left_matrix = bottom_left_matrix @ top_left_matrix).
        # rows of M1 = BL.right (chi_R_BL, r2_BL); cols = TL.right (chi_R_TL, r2_TL).
        Q_BL_relab = Q_BL.relabels(
            {"chi_T": "chi_B", "u2": "d2", "chi_R": "chi_R_BL", "r2": "r2_BL"}
        )
        Q_TL_relab = Q_TL.relabels({"chi_R": "chi_R_TL", "r2": "r2_TL"})
        left_T = contract(Q_BL_relab, Q_TL_relab)
        left_order = ("chi_R_BL", "r2_BL", "chi_R_TL", "r2_TL")
        left_axes = tuple(left_T.labels().index(lbl) for lbl in left_order)
        left_T = left_T.transpose(left_axes)
        chi_M1_row_idx, D2_M1_row_idx, chi_M1_col_idx, D2_M1_col_idx = left_T.indices
        chi_M1_row, D2_M1_row, chi_M1_col, D2_M1_col = (
            idx.dim for idx in left_T.indices
        )
        M1 = jnp.asarray(left_T.todense()).reshape(
            chi_M1_row * D2_M1_row, chi_M1_col * D2_M1_col
        )

        # Right column product: Q_TR.bottom <-> Q_BR.top (analogue of variPEPS
        # right_matrix = top_right_matrix @ bottom_right_matrix).
        # rows of M2 = TR.left (chi_L_TR, l2_TR); cols = BR.left (chi_L_BR, l2_BR).
        Q_TR_relab = Q_TR.relabels(
            {"chi_B": "chi_T", "d2": "u2", "chi_L": "chi_L_TR", "l2": "l2_TR"}
        )
        Q_BR_relab = Q_BR.relabels({"chi_L": "chi_L_BR", "l2": "l2_BR"})
        right_T = contract(Q_TR_relab, Q_BR_relab)
        right_order = ("chi_L_TR", "l2_TR", "chi_L_BR", "l2_BR")
        right_axes = tuple(right_T.labels().index(lbl) for lbl in right_order)
        right_T = right_T.transpose(right_axes)
        chi_M2_row_idx, D2_M2_row_idx, chi_M2_col_idx, D2_M2_col_idx = right_T.indices
        chi_M2_row, D2_M2_row, chi_M2_col, D2_M2_col = (
            idx.dim for idx in right_T.indices
        )
        M2 = jnp.asarray(right_T.todense()).reshape(
            chi_M2_row * D2_M2_row, chi_M2_col * D2_M2_col
        )

    # ---- Step 2: Fishman SVD on both halves. ----
    # Gauge-fix each SVD via _gauge_fixed_svd: rotates U/Vh columns so the
    # row of largest |U| is real-positive (variPEPS convention, preserves
    # reconstruction even for complex inputs) -- on M1/M2 read through the
    # swap-robust in-group overlap (#841: their rows are (chi, D^2) and the
    # exact ket<->bra swap symmetry ties |U| between swapped D^2 rows).  This is critical for AD —
    # raw jnp.linalg.svd's gauge has tiny sign flips across iterations
    # which produce non-smooth gradients (mirrors the 1x1 path in
    # _ctm_projector.py, which uses _fix_svd_signs there).
    eps = 1e-12
    # #983: when the projectors are differentiated, the halves' SVD backward
    # must be regularized -- these matrices are routinely rank deficient.
    _reg = projector_backward == _PROJECTOR_BACKWARD_FLOW
    _split = projector_backward == _PROJECTOR_BACKWARD_FLOW_SPLIT
    M1_U, M1_S, M1_Vh = _gauge_fixed_svd(
        M1, regularized=_reg, split=_split, swap_block=D2_M1_row
    )
    M1_S = _fishman_truncate_S(M1_S, eps)
    M2_U, M2_S, M2_Vh = _gauge_fixed_svd(
        M2, regularized=_reg, split=_split, swap_block=D2_M2_row
    )
    M2_S = _fishman_truncate_S(M2_S, eps)

    # ---- Step 3: pick which side of each Fishman SVD becomes the half. ----
    # Each direction selects one side of M1 and one side of M2 such that the
    # contracted axis of M_prime corresponds to the cut seam.
    #
    #   direction  | M1 half (rows / cols of M_prime)  | M2 half          | M_prime
    #   -----------+-----------------------------------+------------------+--------
    #   left       | M1_U sqrt(S)  rows = TL.bottom    | sqrt(S) M2_Vh    | M2 @ M1
    #              |   (LEFT-col-top side)             |   cols = BL.top  | (cuts LEFT col)
    #              |                                   |   (LEFT-col-bot) |
    #   right      | sqrt(S) M1_Vh cols = TR.bottom    | M2_U sqrt(S)     | M1 @ M2
    #              |   (RIGHT-col-top side)            |   rows = BR.top  | (cuts RIGHT col)
    #              |                                   |   (RIGHT-col-bot)|
    #   top        | sqrt(S) M1_Vh cols = TL.right     | M2_U sqrt(S)     | M1 @ M2
    #              |   (TOP-row-left side)             |   rows = TR.left | (cuts TOP row)
    #              |                                   |   (TOP-row-right)|
    #   bottom     | M1_U sqrt(S)  rows = BL.right     | sqrt(S) M2_Vh    | M2 @ M1
    #              |   (BOT-row-left side)             |   cols = BR.left | (cuts BOTTOM row)
    #              |                                   |   (BOT-row-right)|
    M1_sqrtS = jnp.sqrt(M1_S)
    M2_sqrtS = jnp.sqrt(M2_S)
    if direction in ("left", "bottom"):
        # M_prime = M2 @ M1: P_first from M1's row side, P_second from M2's col side.
        first_half = M1_U * M1_sqrtS[None, :]  # (rows_M1, k1)
        second_half = M2_sqrtS[:, None] * M2_Vh  # (k2, cols_M2)
        first_size = (chi_M1_row, D2_M1_row)
        second_size = (chi_M2_col, D2_M2_col)
        first_chi_idx, first_D2_idx = chi_M1_row_idx, D2_M1_row_idx
        second_chi_idx, second_D2_idx = chi_M2_col_idx, D2_M2_col_idx
        prime_order = "second_first"  # M_prime = second_half @ first_half
    else:
        # direction in ("right", "top"): M_prime = M1 @ M2.
        first_half = M1_sqrtS[:, None] * M1_Vh  # (k1, cols_M1)
        second_half = M2_U * M2_sqrtS[None, :]  # (rows_M2, k2)
        first_size = (chi_M1_col, D2_M1_col)
        second_size = (chi_M2_row, D2_M2_row)
        first_chi_idx, first_D2_idx = chi_M1_col_idx, D2_M1_col_idx
        second_chi_idx, second_D2_idx = chi_M2_row_idx, D2_M2_row_idx
        prime_order = "first_second"  # M_prime = first_half @ second_half

    # #1275 (D3): on an aligned sweep, read the halves through the roots
    # ``(M M^T)^{1/4}`` / ``(M^T M)^{1/4}``.  They are the factor above times
    # an orthogonal matrix, so ``P`` is unchanged, and their backward is finite
    # at the halves' pairs (see ``_quarter_roots``).  Real square halves only.
    # The forward must not depend on ``projector_backward``: the roots follow
    # the aligned branch alone, for every backward mode.
    if (
        covariant_pairs is not None
        and not jnp.iscomplexobj(M1)
        and not jnp.iscomplexobj(M2)
        and M1.shape[0] == M1.shape[1]
        and M2.shape[0] == M2.shape[1]
    ):
        left_side = direction in ("left", "bottom")

        def _roots(halves):
            L1, R1 = _quarter_roots(M1)
            L2, R2 = _quarter_roots(M2)
            return (L1, R2) if left_side else (R1, L2)

        shapes_match = (M1.shape[0], M1.shape[0]) == first_half.shape and (
            M2.shape[1],
            M2.shape[1],
        ) == second_half.shape
        if shapes_match:
            first_half, second_half = _roots((first_half, second_half))

    # variPEPS-style normalization for stability.
    first_norm = jnp.linalg.norm(first_half) + 1e-30
    second_norm = jnp.linalg.norm(second_half) + 1e-30
    first_half = first_half / first_norm
    second_half = second_half / second_norm

    # ---- Step 4: small SVD of M_prime. ----
    # Gauge-fix this SVD too so the truncated U_M / V_M_h are smooth
    # under AD (see Step 2 comment).
    if prime_order == "second_first":
        # M_prime = second @ first. SVD: M_prime = U_M S_M V_M_h.
        # P_first  ~ first  @ V_M S^-1/2  (row side -> chi_new)
        # P_second ~ U_M^H S^-1/2 @ second (chi_new -> col side)
        M_prime = second_half @ first_half
    else:
        # M_prime = first @ second. SVD: M_prime = U_M S_M V_M_h.
        # P_first  ~ U_M^H S^-1/2 @ first (chi_new -> col side)
        # P_second ~ second @ V_M S^-1/2 (row side -> chi_new)
        M_prime = first_half @ second_half

    # ``covariant_pairs`` (#1275): the sweep aligns this bond and
    # differentiates the alignment, so the backward may drop the bond's
    # unitary rotation (see ``_covariant_tangent``).  Real square M' only.
    _cov = None
    if (
        covariant_pairs is not None
        and _reg
        and not jnp.iscomplexobj(M_prime)
        and M_prime.shape[0] == M_prime.shape[1]
    ):
        _cov = (covariant_pairs, min(chi, M_prime.shape[0]))
    U_M, S_M, V_M_h = _gauge_fixed_svd(
        M_prime, regularized=_reg, split=_split, covariant=_cov
    )
    k = min(chi, S_M.shape[0])
    # ε_T from the FULL spectrum (before truncation) — variPEPS §2.8.2
    # indicator that drives ``chi_auto_bump``.  Issue #474.
    from tenax.algorithms._ctm_truncation_error import compute_truncation_error

    eps_T = compute_truncation_error(S_M, k)
    # variPEPS ``norm_smallest_S`` indicator for in-CTM χ-bump (#492):
    # smallest kept SV normalised by the largest.  Bump when this is
    # still large (truncation cut hasn't reached a clean gap yet).
    smallest_S = S_M[k - 1] / (S_M[0] + 1e-30)
    U_M = U_M[:, :k]
    S_M = S_M[:k]
    V_M_h = V_M_h[:k, :]

    # S^{-1/2} with safe guard against zeros (for AD-friendliness).
    s_max = S_M[0]
    cutoff = eps * (s_max + 1e-30)
    mask = S_M > cutoff
    S_safe = jnp.where(mask, S_M, 1.0)
    S_inv_sqrt = jnp.where(mask, 1.0 / jnp.sqrt(S_safe), 0.0)

    # ---- Step 5: form Fishman cross-projectors. ----
    if prime_order == "second_first":
        # P_first ~ first @ V_M S^-1/2 with shape (rows_M1_size, k);
        # P_second ~ S^-1/2 U_M^H @ second with shape (k, cols_M2_size).
        V_M = V_M_h.conj().T  # (kept, k)
        P_first_dense = first_half @ V_M * S_inv_sqrt[None, :]
        P_second_dense = (S_inv_sqrt[:, None] * U_M.conj().T) @ second_half
    else:
        # P_first ~ S^-1/2 U_M^H @ first with shape (k, cols_M1_size);
        # P_second ~ second @ V_M S^-1/2 with shape (rows_M2_size, k).
        V_M = V_M_h.conj().T
        P_first_dense = (S_inv_sqrt[:, None] * U_M.conj().T) @ first_half
        P_second_dense = second_half @ V_M * S_inv_sqrt[None, :]

    # ---- Step 6: reshape and wrap. ----
    # Per-direction packing: each of (P_first, P_second) corresponds to one
    # of the two halves of the cut seam.  The labels chi_outer / fused_D2 are
    # the SAME on both projectors so contract() auto-pairs them in the closure
    # check.  P_top wraps with leading (chi_outer, fused_D2) and trailing
    # chi_new_top; P_bot wraps with leading chi_new_bot and trailing
    # (chi_outer, fused_D2).  Naming is "top"/"bot" regardless of direction
    # for label uniformity (the closure test only checks ranks + identity).
    chi_new = k
    if prime_order == "second_first":
        # P_first has shape (rows_size, k) -- wrap as P_top (legs first).
        # P_second has shape (k, cols_size) -- wrap as P_bot (k first).
        P_top_dense = P_first_dense
        P_bot_dense = P_second_dense
        chi_top, D2_top = first_size
        chi_bot, D2_bot = second_size
        chi_top_in_idx, D2_top_in_idx = first_chi_idx, first_D2_idx
        chi_bot_in_idx, D2_bot_in_idx = second_chi_idx, second_D2_idx
    else:
        # P_first has shape (k, cols_size); P_second has shape (rows_size, k).
        # We want P_top to lead with (chi_outer, fused_D2) so wrap P_second
        # there.  P_bot leads with k so wrap P_first there.
        P_top_dense = P_second_dense  # (rows_size, k)
        P_bot_dense = P_first_dense  # (k, cols_size)
        chi_top, D2_top = second_size
        chi_bot, D2_bot = first_size
        chi_top_in_idx, D2_top_in_idx = second_chi_idx, second_D2_idx
        chi_bot_in_idx, D2_bot_in_idx = first_chi_idx, first_D2_idx

    # Derive charges for the output indices.  When inputs are SymmetricTensor,
    # use the seam TensorIndex charges captured from M1/M2's 4-leg form so the
    # output projector legs carry the same U(1) labels as the upstream env.
    # All-DenseTensor inputs continue to use trivial-zero charges (matching
    # those inputs' implicit ``np.zeros`` charges in TensorIndex.from_charges).
    sym = chi_top_in_idx.symmetry if inputs_are_symmetric else U1Symmetry()
    if inputs_are_symmetric:
        chi_top_charges = np.asarray(chi_top_in_idx.charges, dtype=np.int32)
        D2_top_charges = np.asarray(D2_top_in_idx.charges, dtype=np.int32)
        chi_bot_charges = np.asarray(chi_bot_in_idx.charges, dtype=np.int32)
        D2_bot_charges = np.asarray(D2_bot_in_idx.charges, dtype=np.int32)
    else:
        chi_top_charges = np.zeros(chi_top, dtype=np.int32)
        D2_top_charges = np.zeros(D2_top, dtype=np.int32)
        chi_bot_charges = np.zeros(chi_bot, dtype=np.int32)
        D2_bot_charges = np.zeros(D2_bot, dtype=np.int32)
    # chi_new charges: pragmatic trivial.  The SymmetricTensor wrap below uses
    # ``tol=float("inf")`` so block-sector selection is not enforced at wrap
    # time; the backward AD path treats projectors as ``stop_gradient``
    # constants, so the bond-charge structure does not propagate further.
    new_top_charges = np.zeros(chi_new, dtype=np.int32)
    new_bot_charges = np.zeros(chi_new, dtype=np.int32)

    # Shared legs (chi_outer, fused_D2): pair via opposite flows on the
    # two projectors so contract() succeeds for both Dense and Symmetric
    # paths.
    P_top_idx = (
        TensorIndex.from_charges(
            sym, chi_top_charges, FlowDirection.IN, label="chi_outer"
        ),
        TensorIndex.from_charges(
            sym, D2_top_charges, FlowDirection.IN, label="fused_D2"
        ),
        TensorIndex.from_charges(
            sym, new_top_charges, FlowDirection.OUT, label="chi_new_top"
        ),
    )
    P_bot_idx = (
        TensorIndex.from_charges(
            sym, new_bot_charges, FlowDirection.IN, label="chi_new_bot"
        ),
        TensorIndex.from_charges(
            sym, chi_bot_charges, FlowDirection.OUT, label="chi_outer"
        ),
        TensorIndex.from_charges(
            sym, D2_bot_charges, FlowDirection.OUT, label="fused_D2"
        ),
    )

    P_top_arr = P_top_dense.reshape(chi_top, D2_top, chi_new)
    P_bot_arr = P_bot_dense.reshape(chi_new, chi_bot, D2_bot)

    if inputs_are_symmetric:
        # Wrap as SymmetricTensor so downstream contractions with symmetric
        # envs don't raise ``Cannot mix DenseTensor and SymmetricTensor``
        # (Issue #416).  ``tol=float("inf")`` skips per-sector validation: the
        # dense fallback is reached under AD tracing where projectors are
        # taken as ``stop_gradient`` constants downstream, so the projector
        # block sectors need not exactly satisfy charge selection at the wrap
        # layer.
        P_top = SymmetricTensor.from_dense(P_top_arr, P_top_idx, tol=float("inf"))
        P_bot = SymmetricTensor.from_dense(P_bot_arr, P_bot_idx, tol=float("inf"))
    else:
        P_top = DenseTensor(P_top_arr, P_top_idx)
        P_bot = DenseTensor(P_bot_arr, P_bot_idx)
    # #983: the projectors carry a real ``dP/dA``, and freezing them here
    # silently dropped it from every gradient taken through ``recipe="2x2"``
    # -- which is the default recipe.  Measured on ONE sweep (no fixed-point
    # premise, so uncontaminated by #841), AD/FD on a gauge-invariant
    # functional at D=2 chi=4 and D=3 chi=9: frozen gave ratios spanning
    # -7.98 to +14.95 -- wrong by up to 15x and sometimes wrong in SIGN --
    # against 1.000000 (7 digits) once the response flows.
    #
    # The older reasoning here was that the SVD backward NaN-s on
    # "near-degenerate singular values of M_prime (typical at small D)".
    # The NaN is real but the trigger was misdiagnosed: it is EXACT rank
    # deficiency (``_fishman_truncate_S`` zeroes the sub-floor tail, and a
    # repeated zero makes ``F_ij = 1/(s_i^2 - s_j^2)`` evaluate ``1/(0-0)``).
    # A point with a 2.2e-06 adjacent gap and no exact zero differentiates
    # cleanly unregularized; the points that NaN are exactly the rank-
    # deficient ones.  ``_regularized_dense_svd`` above handles that, so the
    # freeze is no longer load-bearing for finiteness.
    #
    # ``eps_T`` and ``smallest_S`` stay frozen unconditionally -- both are
    # consumed only by the CTM convergence loop's chi-bump logic (#474 /
    # #492), which is non-AD.
    if not (_reg or _split):
        P_top = jax.tree.map(jax.lax.stop_gradient, P_top)
        P_bot = jax.tree.map(jax.lax.stop_gradient, P_bot)
    return (
        P_top,
        P_bot,
        jax.lax.stop_gradient(eps_T),
        jax.lax.stop_gradient(smallest_S),
    )


def _charge_ordered_slots(keep: list[int], charges: np.ndarray) -> list[int]:
    """``keep`` reordered by ascending charge, stable within each sector.

    The full SVD's bond runs in singular-value order, so a top-chi cut taken
    in that order gives a value-dependent charge *sequence* on the new bond.
    Every jitted consumer keys on that sequence (``TensorIndex`` aux data), so
    each eager sweep retraced them.  The jitted projector and the cold init
    emit ascending charge order; this makes the eager cut do the same.  Stable,
    so each sector keeps its slot order and its block columns.
    """
    q = np.asarray(charges)[np.asarray(keep, dtype=np.int64)]
    return [keep[i] for i in np.argsort(q, kind="stable")]


def _retruncate_chi_bond(
    U_T: SymmetricTensor,
    S: jax.Array,
    Vh_T: SymmetricTensor,
    *,
    base_charges: np.ndarray,
    chi: int,
) -> tuple[SymmetricTensor, jax.Array, SymmetricTensor]:
    """Cut a full SymmetricTensor SVD down to ``chi`` bond slots.

    Global top-``chi`` by singular value, with :func:`_select_chi_slots`
    reserving one slot per charge in ``base_charges`` so no sector can be
    deleted from the bond outright.

    Until #922 this pinned the per-sector counts to
    ``_derive_charges(base_charges, chi)``, which capped every sector at its
    tiled share and allocated *nothing* to charges outside ``base_charges``.
    On a D=2 U(1)-Sz pair that left the ``|q| = 4`` sectors permanently empty
    and the converged energy short of the dense reference by 2.6e-3 at chi=24,
    a gap that grew with chi instead of shrinking.

    The returned U/S/Vh are gauge-consistent with the input (same U/Vh slot
    values, just a subset of bond columns/rows).
    """
    from tenax.algorithms._ctm_utils import _select_chi_slots

    bond_charges_full = np.asarray(U_T.indices[-1].charges, dtype=np.int32)

    in_sector_idx_of: dict[int, list[int]] = {}
    for j, q in enumerate(bond_charges_full):
        in_sector_idx_of.setdefault(int(q), []).append(j)

    keep_global = _select_chi_slots(
        np.asarray(S, dtype=float),
        bond_charges_full,
        base_charges=base_charges,
        chi=chi,
    )

    keep_global = _charge_ordered_slots(keep_global, bond_charges_full)
    new_bond_charges = bond_charges_full[np.asarray(keep_global, dtype=np.int32)]
    S_new = jnp.asarray(S)[jnp.asarray(keep_global)]

    sym = U_T.indices[0].symmetry
    new_bond_out = TensorIndex.from_charges(
        sym, new_bond_charges, FlowDirection.OUT, label=U_T.indices[-1].label
    )
    new_bond_in = TensorIndex.from_charges(
        sym, new_bond_charges, FlowDirection.IN, label=Vh_T.indices[0].label
    )
    new_U_indices = U_T.indices[:-1] + (new_bond_out,)
    new_Vh_indices = (new_bond_in,) + Vh_T.indices[1:]

    keep_set = set(keep_global)
    new_U_blocks: dict[tuple[int, ...], jax.Array] = {}
    for key, block in U_T.blocks.items():
        q = int(key[-1])
        in_sector_positions = in_sector_idx_of.get(q, [])
        kept_within_sector = [
            pos for pos, j in enumerate(in_sector_positions) if j in keep_set
        ]
        if not kept_within_sector:
            continue
        idx_arr = jnp.array(kept_within_sector, dtype=np.int32)
        new_U_blocks[key] = jnp.take(block, idx_arr, axis=-1)

    new_Vh_blocks: dict[tuple[int, ...], jax.Array] = {}
    for key, block in Vh_T.blocks.items():
        q = int(key[0])
        in_sector_positions = in_sector_idx_of.get(q, [])
        kept_within_sector = [
            pos for pos, j in enumerate(in_sector_positions) if j in keep_set
        ]
        if not kept_within_sector:
            continue
        idx_arr = jnp.array(kept_within_sector, dtype=np.int32)
        new_Vh_blocks[key] = jnp.take(block, idx_arr, axis=0)

    return (
        SymmetricTensor._from_blocks_unchecked(new_U_blocks, new_U_indices),
        S_new,
        SymmetricTensor._from_blocks_unchecked(new_Vh_blocks, new_Vh_indices),
    )


def _incoming_chi_charges(
    Q_TL: SymmetricTensor,
    Q_TR: SymmetricTensor,
    Q_BL: SymmetricTensor,
    Q_BR: SymmetricTensor,
    direction: str,
    chi: int,
) -> np.ndarray | None:
    """Charges of the chi leg whose bond ``chi_new`` is about to replace.

    Under ``jax.jit`` the per-sector block shapes are baked at trace time, so
    the traced SVD cannot choose its chi inventory from the singular values the
    way :func:`_retruncate_chi_bond` does eagerly (#922).  Its fallback was the
    double-layer ``u2`` charge list tiled to ``chi``, which is a guess about the
    environment made from the *state*; the environment's own chi leg is a much
    better one, and it is static metadata even under tracing.

    At a CTM fixed point the two are the same bond, so inheriting the incoming
    leg's multiset reproduces whatever inventory the environment converged to.
    Measured on a D=3 U(1)-Sz pair at chi=16: the tiled guess keeps
    ``{-2: 3, 0: 9, 2: 4}`` and lands 1.8e-07 off the dense reference, while
    inheriting keeps ``{-4: 1, -2: 4, 0: 6, 2: 4, 4: 1}`` and reproduces the
    eager environment *exactly* (#929).

    Returns ``None`` when the leg is missing or is not ``chi`` wide -- during a
    chi ramp the environment is still at the old width, and a stale inventory
    is worse than the tiled guess.

    **Only right on a one-cell unit cell.**  The leg read here belongs to the
    cell whose column/row is being *absorbed*, but ``chi_new`` is written into
    the env of the neighbouring cell -- e.g. the bottom projector anchored at
    ``X`` becomes ``T3[X].t3_l``, while this reads ``T3[X.bottom].t3_l``.  On a
    2-site checkerboard that is the other sublattice's bond, so every traced
    sweep swapped the A->B and B->A inventories and a seeded fixed point
    oscillated between two layouts (#1035 Task 3).  Multisite sweeps therefore
    pass the destination leg explicitly (``incoming_chi_charges``, built by
    ``_ctm_tensor_convergence._seam_chi_charges``); this reader is the fallback
    for callers without a unit-cell map.
    """
    corner, label = {
        "left": (Q_TL, "chi_B"),
        "right": (Q_TR, "chi_B"),
        "top": (Q_TL, "chi_R"),
        "bottom": (Q_BL, "chi_R"),
    }[direction]
    if not isinstance(corner, SymmetricTensor):
        return None
    labels = corner.labels()
    if label not in labels:
        return None
    idx = corner.indices[labels.index(label)]
    if idx.dim != chi:
        return None
    return np.asarray(idx.charges, dtype=np.int32)


def _prime_meta(direction: str) -> dict:
    """The static labels of the symmetric 2x2 projector for ``direction``.

    Pure function of ``direction``; the three projector stages
    (:func:`_symmetric_projector_prime`, :func:`_symmetric_projector_cut`,
    :func:`_symmetric_projector_finish`) read their label tuples from here.
    """
    if direction in ("left", "right"):
        m1_left_labels = ("chi_B_TL", "d2_TL")
        m1_right_labels = ("chi_B_TR", "d2_TR")
        m2_left_labels = ("chi_T_BR", "u2_BR")
        m2_right_labels = ("chi_T_BL", "u2_BL")
    else:  # "top", "bottom"
        m1_left_labels = ("chi_R_BL", "r2_BL")
        m1_right_labels = ("chi_R_TL", "r2_TL")
        m2_left_labels = ("chi_L_TR", "l2_TR")
        m2_right_labels = ("chi_L_BR", "l2_BR")
    if direction in ("left", "bottom"):
        prime_order = "second_first"
        first_outer_labels = m1_left_labels
        second_outer_labels = m2_right_labels
    else:  # "right", "top"
        prime_order = "first_second"
        first_outer_labels = m1_right_labels
        second_outer_labels = m2_left_labels
    if prime_order == "second_first":
        mp_left_labels = ("m2_bond",)
        mp_right_labels = ("m1_bond",)
    else:
        mp_left_labels = ("m1_bond",)
        mp_right_labels = ("m2_bond",)
    return {
        "m1_left_labels": m1_left_labels,
        "m1_right_labels": m1_right_labels,
        "m2_left_labels": m2_left_labels,
        "m2_right_labels": m2_right_labels,
        "prime_order": prime_order,
        "first_outer_labels": first_outer_labels,
        "second_outer_labels": second_outer_labels,
        "mp_left_labels": mp_left_labels,
        "mp_right_labels": mp_right_labels,
    }


def _symmetric_projector_prime(
    Q_TL: SymmetricTensor,
    Q_TR: SymmetricTensor,
    Q_BL: SymmetricTensor,
    Q_BR: SymmetricTensor,
    *,
    direction: str,
) -> tuple[SymmetricTensor, SymmetricTensor, SymmetricTensor]:
    """Stages 1-4 of :func:`_compute_2x2_projector_symmetric` up to ``M_prime``.

    Returns ``(M_prime_T, first_half, second_half)``.  Needs no concrete
    values, so an eager sweep runs it under ``jax.jit`` (#1098).
    """
    from tenax.algorithms import _ctm_graded as G

    meta = _prime_meta(direction)
    m1_left_labels = meta["m1_left_labels"]
    m1_right_labels = meta["m1_right_labels"]
    m2_left_labels = meta["m2_left_labels"]
    m2_right_labels = meta["m2_right_labels"]
    prime_order = meta["prime_order"]

    # ---- Stage 1: form M1, M2 as 4-leg SymmetricTensors. ----
    if direction in ("left", "right"):
        Q_TL_relab = Q_TL.relabels({"chi_B": "chi_B_TL", "d2": "d2_TL"})
        Q_TR_relab = Q_TR.relabels(
            {"chi_L": "chi_R", "l2": "r2", "chi_B": "chi_B_TR", "d2": "d2_TR"}
        )
        M1_T = G.contract(Q_TL_relab, Q_TR_relab)

        Q_BR_relab = Q_BR.relabels(
            {"chi_L": "chi_R", "l2": "r2", "chi_T": "chi_T_BR", "u2": "u2_BR"}
        )
        Q_BL_relab = Q_BL.relabels({"chi_T": "chi_T_BL", "u2": "u2_BL"})
        M2_T = G.contract(Q_BR_relab, Q_BL_relab)
    else:  # "top", "bottom"
        Q_BL_relab = Q_BL.relabels(
            {"chi_T": "chi_B", "u2": "d2", "chi_R": "chi_R_BL", "r2": "r2_BL"}
        )
        Q_TL_relab = Q_TL.relabels({"chi_R": "chi_R_TL", "r2": "r2_TL"})
        M1_T = G.contract(Q_BL_relab, Q_TL_relab)

        Q_TR_relab = Q_TR.relabels(
            {"chi_B": "chi_T", "d2": "u2", "chi_L": "chi_L_TR", "l2": "l2_TR"}
        )
        Q_BR_relab = Q_BR.relabels({"chi_L": "chi_L_BR", "l2": "l2_BR"})
        M2_T = G.contract(Q_TR_relab, Q_BR_relab)

    # ---- Stage 2: SVDs of M1, M2 with per-sector gauge fix. ----
    U_M1_T, M1_S, Vh_M1_T, _ = G.svd(
        M1_T,
        left_labels=m1_left_labels,
        right_labels=m1_right_labels,
        new_bond_label="m1_bond",
        max_singular_values=None,
    )
    _require_svd_connected(
        M1_T,
        U_M1_T,
        left_labels=m1_left_labels,
        right_labels=m1_right_labels,
        direction=direction,
        matrix_name="M1 (upper double-corner)",
    )
    U_M1_T, Vh_M1_T = _gauge_fix_symmetric_svd(U_M1_T, Vh_M1_T, swap_outer_legs=1)
    M1_S = _fishman_truncate_S(M1_S, eps=1e-12)

    U_M2_T, M2_S, Vh_M2_T, _ = G.svd(
        M2_T,
        left_labels=m2_left_labels,
        right_labels=m2_right_labels,
        new_bond_label="m2_bond",
        max_singular_values=None,
    )
    _require_svd_connected(
        M2_T,
        U_M2_T,
        left_labels=m2_left_labels,
        right_labels=m2_right_labels,
        direction=direction,
        matrix_name="M2 (lower double-corner)",
    )
    U_M2_T, Vh_M2_T = _gauge_fix_symmetric_svd(U_M2_T, Vh_M2_T, swap_outer_legs=1)
    M2_S = _fishman_truncate_S(M2_S, eps=1e-12)

    M1_sqrtS = jnp.sqrt(M1_S)
    M2_sqrtS = jnp.sqrt(M2_S)

    # ---- Stage 3: form halves, normalize. ----
    if direction in ("left", "bottom"):
        first_half = _scale_bond_by_diag(U_M1_T, M1_sqrtS, bond_label="m1_bond")
        second_half = _scale_bond_by_diag(Vh_M2_T, M2_sqrtS, bond_label="m2_bond")
    else:  # "right", "top"
        first_half = _scale_bond_by_diag(Vh_M1_T, M1_sqrtS, bond_label="m1_bond")
        second_half = _scale_bond_by_diag(U_M2_T, M2_sqrtS, bond_label="m2_bond")

    first_norm = jnp.sqrt(jnp.sum(M1_S) + 1e-30)
    second_norm = jnp.sqrt(jnp.sum(M2_S) + 1e-30)
    first_half = _scale_bond_by_diag(
        first_half, jnp.ones_like(M1_S) / first_norm, bond_label="m1_bond"
    )
    second_half = _scale_bond_by_diag(
        second_half, jnp.ones_like(M2_S) / second_norm, bond_label="m2_bond"
    )

    # ---- Stage 4: form M_prime by renaming cut seam + contract. ----
    if prime_order == "second_first":
        cut_relabel = dict(zip(m1_left_labels, m2_right_labels))
        first_half_for_mp = first_half.relabels(cut_relabel)
        M_prime_T = G.contract(second_half, first_half_for_mp)
    else:
        cut_relabel = dict(zip(m1_right_labels, m2_left_labels))
        first_half_for_mp = first_half.relabels(cut_relabel)
        M_prime_T = G.contract(first_half_for_mp, second_half)

    return M_prime_T, first_half, second_half


def _symmetric_projector_cut(
    M_prime_T: SymmetricTensor,
    *,
    direction: str,
    chi: int,
    base_charges: np.ndarray | None,
    incoming_chi_charges: np.ndarray | None,
    Q_TL: SymmetricTensor,
    Q_TR: SymmetricTensor,
    Q_BL: SymmetricTensor,
    Q_BR: SymmetricTensor,
) -> tuple[SymmetricTensor, jax.Array, SymmetricTensor]:
    """Stage 4 SVD of ``M_prime``: ``(U_Mp_T, S_Mp, Vh_Mp_T)`` before the gauge fix.

    On eager input with ``base_charges`` this reads the singular values
    (:func:`_retruncate_chi_bond`), so it is the one stage an eager sweep
    does not jit.  The Q tensors decide traced vs eager, as before the split,
    and name the incoming chi leg on the traced branch.
    """
    from tenax.algorithms import _ctm_graded as G

    meta = _prime_meta(direction)
    mp_left_labels = meta["mp_left_labels"]
    mp_right_labels = meta["mp_right_labels"]

    # Pass base_charges through; the linalg.svd dispatcher will route to the
    # traced path if blocks carry tracers, or the eager+retruncate path
    # otherwise.
    if base_charges is None:
        U_Mp_T, S_Mp, Vh_Mp_T, _ = G.svd(
            M_prime_T,
            left_labels=mp_left_labels,
            right_labels=mp_right_labels,
            new_bond_label="chi_new",
            max_singular_values=chi,
        )
    else:
        # Eager path: full-spectrum SVD then per-sector re-truncation honoring
        # base_charges (mirrors _retruncate_chi_bond).  Under tracing,
        # the dispatcher in _truncated_svd_symmetric routes to the traced
        # variant which consumes base_charges directly.
        # Probe the flat buffer, not ``q.blocks``: on a concrete tensor that
        # slices every block eagerly and caches a full copy.  A block is a
        # tracer when ``_data`` is one and there is a block.  (A concrete tensor
        # read inside an enclosing trace would slice to tracers; the Q tensors
        # here are either jit outputs or values of that trace.)
        is_traced_inputs = any(
            q.n_blocks > 0 and isinstance(q._data, jax.core.Tracer)
            for q in (Q_TL, Q_TR, Q_BL, Q_BR)
            if isinstance(q, SymmetricTensor)
        )
        if is_traced_inputs:
            # The traced allocation is static, so it cannot read the singular
            # values.  Give it the environment's own chi inventory rather than
            # the double-layer charges tiled to chi -- see
            # :func:`_incoming_chi_charges` (#929).
            traced_base = incoming_chi_charges
            if traced_base is None or len(traced_base) != chi:
                traced_base = _incoming_chi_charges(
                    Q_TL, Q_TR, Q_BL, Q_BR, direction, chi
                )
            if traced_base is None:
                traced_base = base_charges
            U_Mp_T, S_Mp, Vh_Mp_T, _ = G.svd(
                M_prime_T,
                left_labels=mp_left_labels,
                right_labels=mp_right_labels,
                new_bond_label="chi_new",
                max_singular_values=chi,
                base_charges=traced_base,
            )
            if _LAYOUT_PROBE is not None:
                _LAYOUT_PROBE.append(
                    _layout_probe_record(
                        M_prime_T, mp_left_labels, mp_right_labels, U_Mp_T, base_charges
                    )
                )
        else:
            U_Mp_T, S_Mp, Vh_Mp_T, _ = G.svd(
                M_prime_T,
                left_labels=mp_left_labels,
                right_labels=mp_right_labels,
                new_bond_label="chi_new",
                max_singular_values=None,
            )
            U_Mp_T, S_Mp, Vh_Mp_T = _retruncate_chi_bond(
                U_Mp_T, S_Mp, Vh_Mp_T, base_charges=base_charges, chi=chi
            )
    _require_svd_connected(
        M_prime_T,
        U_Mp_T,
        left_labels=mp_left_labels,
        right_labels=mp_right_labels,
        direction=direction,
        matrix_name="M_prime (combined projector)",
    )
    return U_Mp_T, S_Mp, Vh_Mp_T


def _symmetric_projector_finish(
    M_prime_T: SymmetricTensor,
    first_half: SymmetricTensor,
    second_half: SymmetricTensor,
    U_Mp_T: SymmetricTensor,
    S_Mp: jax.Array,
    Vh_Mp_T: SymmetricTensor,
    *,
    direction: str,
    projector_backward: str,
) -> tuple[SymmetricTensor, SymmetricTensor, jax.Array, jax.Array]:
    """Gauge fix, ``eps_T``/``smallest_S`` and stages 5-6 after the ``M_prime`` cut.

    Needs no concrete values, so an eager sweep runs it under ``jax.jit``.
    """
    from tenax.algorithms import _ctm_graded as G

    meta = _prime_meta(direction)
    prime_order = meta["prime_order"]
    first_outer_labels = meta["first_outer_labels"]
    second_outer_labels = meta["second_outer_labels"]

    U_Mp_T, Vh_Mp_T = _gauge_fix_symmetric_svd(U_Mp_T, Vh_Mp_T)

    # ε_T via the Frobenius identity (Issue #474).  Block-sparse SVD
    # truncates to ``chi`` so the discarded SVs aren't materialised; use
    # ``‖M_prime‖_F² = ∑ σ²`` and subtract the kept tail.  Same metric as
    # the dense path's ``compute_truncation_error(S_full, k)``.
    mp_full_norm_sq = M_prime_T.norm() ** 2
    kept_norm_sq = jnp.sum(jnp.abs(S_Mp) ** 2)
    discarded_norm_sq = jnp.maximum(mp_full_norm_sq - kept_norm_sq, 0.0)
    safe_total = jnp.where(mp_full_norm_sq > 0.0, mp_full_norm_sq, 1.0)
    eps_T = jnp.where(
        mp_full_norm_sq > 0.0,
        jnp.sqrt(discarded_norm_sq / safe_total),
        jnp.array(0.0, dtype=S_Mp.dtype).real,
    )
    # variPEPS ``norm_smallest_S`` indicator for in-CTM χ-bump (#492).
    # Block-sparse SVs aren't in global-descending order under tracing,
    # so use jnp.min / jnp.max of the absolute spectrum.
    s_abs = jnp.abs(S_Mp)
    smallest_S = jnp.min(s_abs) / (jnp.max(s_abs) + 1e-30)

    # ---- Stage 5: cross-projectors via bar() for the SVD adjoint. ----
    # Under tracing, the bond axis emerges in sector-block order rather than
    # global-descending order, so use jnp.max(S_Mp) for the spectrum max
    # (mirrors the dense path at _compute_2x2_projector). Keeping this as a
    # traced JAX scalar avoids TracerArrayConversionError under jax.jit.
    s_max = jnp.max(S_Mp)
    cutoff = 1e-12 * (s_max + 1e-30)
    mask = S_Mp > cutoff
    S_safe = jnp.where(mask, S_Mp, 1.0)
    S_inv_sqrt = jnp.where(mask, 1.0 / jnp.sqrt(S_safe), 0.0)

    if prime_order == "second_first":
        # P_first  = first_half · V_Mp · S^{-1/2}   = G.contract(first_half, Vh_Mp.bar())
        # P_second = S^{-1/2} · U_Mp^† · second_half = G.contract(U_Mp.bar(), second_half)
        P_first_unscaled = G.contract(first_half, G.bar(Vh_Mp_T))
        P_second_unscaled = G.contract(G.bar(U_Mp_T), second_half)
    else:  # "first_second"
        P_first_unscaled = G.contract(G.bar(U_Mp_T), first_half)
        P_second_unscaled = G.contract(second_half, G.bar(Vh_Mp_T))

    P_first = _scale_bond_by_diag(P_first_unscaled, S_inv_sqrt, bond_label="chi_new")
    P_second = _scale_bond_by_diag(P_second_unscaled, S_inv_sqrt, bond_label="chi_new")

    # ---- Stage 6: relabel and reorder axes to match the dense path's output. ----
    if prime_order == "second_first":
        P_top_unwrapped, top_outer = P_first, first_outer_labels
        P_bot_unwrapped, bot_outer = P_second, second_outer_labels
    else:
        P_top_unwrapped, top_outer = P_second, second_outer_labels
        P_bot_unwrapped, bot_outer = P_first, first_outer_labels

    chi_lbl_top, D2_lbl_top = top_outer
    chi_lbl_bot, D2_lbl_bot = bot_outer

    P_top = P_top_unwrapped.relabels(
        {
            chi_lbl_top: "chi_outer",
            D2_lbl_top: "fused_D2",
            "chi_new": "chi_new_top",
        }
    )
    P_bot = P_bot_unwrapped.relabels(
        {
            chi_lbl_bot: "chi_outer",
            D2_lbl_bot: "fused_D2",
            "chi_new": "chi_new_bot",
        }
    )

    P_top = P_top.transpose(
        tuple(
            P_top.labels().index(lbl)
            for lbl in ("chi_outer", "fused_D2", "chi_new_top")
        )
    )
    P_bot = P_bot.transpose(
        tuple(
            P_bot.labels().index(lbl)
            for lbl in ("chi_new_bot", "chi_outer", "fused_D2")
        )
    )
    # Same treatment as the dense path — see the comment at the end of
    # _compute_2x2_projector.  (#474 / #492 / #983.)  This branch needs no
    # regularization switch of its own: under tracing ``tenax.linalg.svd``
    # already routes each charge sector through ``truncated_svd_ad``, whose
    # backward carries the same split core (#1328).
    if projector_backward != _PROJECTOR_BACKWARD_FLOW:
        P_top = jax.tree.map(jax.lax.stop_gradient, P_top)
        P_bot = jax.tree.map(jax.lax.stop_gradient, P_bot)
    return (
        P_top,
        P_bot,
        jax.lax.stop_gradient(eps_T),
        jax.lax.stop_gradient(smallest_S),
    )


def _compute_2x2_projector_symmetric(
    Q_TL: SymmetricTensor,
    Q_TR: SymmetricTensor,
    Q_BL: SymmetricTensor,
    Q_BR: SymmetricTensor,
    chi: int,
    *,
    direction: str,
    base_charges: np.ndarray | None = None,
    projector_backward: str = "auto",
    incoming_chi_charges: np.ndarray | None = None,
) -> tuple[SymmetricTensor, SymmetricTensor, jax.Array, jax.Array]:
    """Block-sparse 2x2 Fishman projector for SymmetricTensor inputs.

    Mirrors the dense pipeline in :func:`_compute_2x2_projector` stage-for-stage
    via :func:`tenax.linalg.svd` and the per-sector gauge-fix helper
    :func:`_gauge_fix_symmetric_svd`.

    See ``docs/superpowers/specs/2026-05-11-2x2-projector-symmetric-design.md``
    for the cut-seam relabel rationale and flow conventions.

    Args:
        Q_TL, Q_TR, Q_BL, Q_BR: 4-leg enlarged corners.  Must all be SymmetricTensor.
        chi: Target bond dimension of the new chi_new leg.
        direction: One of ``"left"``, ``"right"``, ``"top"``, ``"bottom"``.
        base_charges: Optional 1-D ``np.ndarray`` of charges. When supplied,
            each named charge keeps at least one ``chi_new`` slot; the rest
            of the budget is the global top-chi (#922).

    Returns:
        ``(P_top, P_bot, eps_T)`` SymmetricTensor projectors with the same
        label / flow conventions as the dense path's output, plus the
        variPEPS §2.8.2 truncation-error scalar.  ``eps_T`` uses the
        Frobenius identity ``‖S_full‖² = ‖M_prime‖_F²`` so the discarded
        singular values aren't required explicitly — the block-sparse
        SVD already truncates to ``chi`` (Issue #474).
    """
    if direction not in ("left", "right", "top", "bottom"):
        raise ValueError(f"unsupported direction={direction!r}")

    M_prime_T, first_half, second_half = _symmetric_projector_prime(
        Q_TL, Q_TR, Q_BL, Q_BR, direction=direction
    )
    U_Mp_T, S_Mp, Vh_Mp_T = _symmetric_projector_cut(
        M_prime_T,
        direction=direction,
        chi=chi,
        base_charges=base_charges,
        incoming_chi_charges=incoming_chi_charges,
        Q_TL=Q_TL,
        Q_TR=Q_TR,
        Q_BL=Q_BL,
        Q_BR=Q_BR,
    )
    return _symmetric_projector_finish(
        M_prime_T,
        first_half,
        second_half,
        U_Mp_T,
        S_Mp,
        Vh_Mp_T,
        direction=direction,
        projector_backward=projector_backward,
    )
