"""DMRG3S subspace expansion for 1-site DMRG.

Implements the Hubig-McCulloch-Schollwöck-Wolf (2015) enrichment step:
after each 1-site optimization, expand the site tensor by concatenating
P_i = α · L · M · W (L→R) or P_i = α · R · M · W (R→L), then
SVD-truncate back to the target bond dimension.

Reference: Phys. Rev. B 91, 155115 (2015), arXiv:1501.05504
"""

from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import numpy as np

from tenax.core.index import TensorIndex
from tenax.core.tensor import SymmetricTensor, Tensor
from tenax.linalg import _dense_svd


def build_expansion_tensor_dense(
    env: Tensor | jax.Array,
    site: Tensor | jax.Array,
    mpo: Tensor | jax.Array,
    alpha: float,
    direction: str,
) -> jax.Array:
    """Build the DMRG3S expansion tensor as a raw JAX array.

    For L→R (env = left environment):
      P[c, x, (e,d)] = α · L[a,b,c] · M[a,p,d] · W[b,p,x,e]
      Output shape: (chi_L_bra, d_phys, w_R * chi_R)

    For R→L (env = right environment):
      P[(b,a), x, f] = α · M[a,p,d] · W[b,p,x,e] · R[d,e,f]
      Output shape: (w_L * chi_L, d_phys, chi_R_bra)

    Args:
        env:       Left environment (L→R) or right environment (R→L).
        site:      Current MPS site tensor (3 legs).
        mpo:       MPO site tensor (4 legs).
        alpha:     Mixing factor.
        direction: ``"left_to_right"`` or ``"right_to_left"``.

    Returns:
        3D JAX array with the expansion directions.
    """
    E = env.todense() if hasattr(env, "todense") else env
    M = site.todense() if hasattr(site, "todense") else site
    W = mpo.todense() if hasattr(mpo, "todense") else mpo

    if direction == "left_to_right":
        # L[a,b,c] M[a,p,d] W[b,p,x,e] → P[c,x,e,d]
        P = alpha * jnp.einsum("abc,apd,bpxe->cxed", E, M, W)
        c, x, e, d = P.shape
        return P.reshape(c, x, e * d)
    else:
        # M[a,p,d] W[b,p,x,e] R[d,e,f] → P[b,a,x,f]
        P = alpha * jnp.einsum("apd,bpxe,def->baxf", M, W, E)
        b, a, x, f = P.shape
        return P.reshape(b * a, x, f)


def expand_and_truncate_dense(
    site: jax.Array,
    neighbor: jax.Array,
    env: Tensor,
    mpo: Tensor,
    alpha: float,
    max_bond_dim: int,
    direction: str,
    svd_trunc_err: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Expand site with DMRG3S enrichment, SVD-truncate, absorb into neighbor.

    For L→R:
      M̃ = [M | P] along right bond → SVD → A, remainder
      B̃ = [B; 0] zero-padded → new_B = remainder @ B̃

    For R→L:
      M̃ = [P; M] along left bond → SVD → B, remainder
      Ã = [A | 0] zero-padded → new_A = Ã @ remainder

    Args:
        site:          3D JAX array of the optimized site tensor.
        neighbor:      3D JAX array of the neighbor site tensor.
        env:           Left env (L→R) or right env (R→L).
        mpo:           MPO site tensor.
        alpha:         Mixing factor.
        max_bond_dim:  Maximum bond dimension after truncation.
        direction:     ``"left_to_right"`` or ``"right_to_left"``.
        svd_trunc_err: Optional max truncation error (can reduce bond dim further).

    Returns:
        ``(new_site, new_neighbor)`` as JAX arrays with matching bond dims.
    """
    P = build_expansion_tensor_dense(env, site, mpo, alpha, direction)
    # The bond cannot usefully exceed what the neighbor carries on its far side.
    if direction == "left_to_right":
        max_bond_dim = min(max_bond_dim, neighbor.shape[1] * neighbor.shape[2])
    else:
        max_bond_dim = min(max_bond_dim, neighbor.shape[0] * neighbor.shape[1])

    if direction == "left_to_right":
        expanded = jnp.concatenate([site, P], axis=-1)
        chi_l, d, chi_exp = expanded.shape
        mat = expanded.reshape(chi_l * d, chi_exp)
        U, S, Vh = _dense_svd(mat, full_matrices=False)

        k = _truncation_bond_dim(S, max_bond_dim, svd_trunc_err)
        A = U[:, :k].reshape(chi_l, d, k)
        remainder = jnp.diag(S[:k]) @ Vh[:k, :]

        chi_r_orig = site.shape[-1]
        pad_rows = chi_exp - chi_r_orig
        B_padded = jnp.concatenate(
            [
                neighbor,
                jnp.zeros((pad_rows,) + neighbor.shape[1:], dtype=neighbor.dtype),
            ],
            axis=0,
        )
        new_B = jnp.einsum("ij,jqf->iqf", remainder, B_padded)
        return A, new_B
    else:
        expanded = jnp.concatenate([P, site], axis=0)
        chi_exp, d, chi_r = expanded.shape
        mat = expanded.reshape(chi_exp, d * chi_r)
        U, S, Vh = _dense_svd(mat, full_matrices=False)

        k = _truncation_bond_dim(S, max_bond_dim, svd_trunc_err)
        B = Vh[:k, :].reshape(k, d, chi_r)
        remainder = U[:, :k] @ jnp.diag(S[:k])

        # Zero-pad neighbor: [0 | A] along right bond.
        # P occupies the leading rows of expanded, site the trailing rows,
        # so the neighbor's right bond aligns with the trailing block.
        chi_l_orig = site.shape[0]
        pad_cols = chi_exp - chi_l_orig
        A_padded = jnp.concatenate(
            [
                jnp.zeros(neighbor.shape[:-1] + (pad_cols,), dtype=neighbor.dtype),
                neighbor,
            ],
            axis=-1,
        )
        new_A = jnp.einsum("apj,jk->apk", A_padded, remainder)
        return B, new_A


def adapt_alpha(
    alpha: float,
    delta_e_opt: float,
    delta_e_trunc: float,
    target_ratio: float = 0.3,
    growth_factor: float = 2.0,
    shrink_factor: float = 0.5,
) -> float:
    """Adapt mixing factor based on optimization/truncation energy balance.

    Target: ``|ΔE_T| ≈ target_ratio · |ΔE_O|``.
    If truncation error too small → increase α.
    If truncation error too large → decrease α.

    Args:
        alpha:         Current mixing factor.
        delta_e_opt:   Energy change from optimization (negative = lowered energy).
        delta_e_trunc: Energy change from truncation (positive = raised energy).
        target_ratio:  Target |ΔE_T|/|ΔE_O| ratio.
        growth_factor: Multiply α by this when truncation error too small.
        shrink_factor: Multiply α by this when truncation error too large.

    Returns:
        Updated mixing factor.
    """
    if abs(delta_e_opt) < 1e-15:
        return alpha
    ratio = abs(delta_e_trunc) / abs(delta_e_opt)
    if ratio < target_ratio * 0.5:
        return alpha * growth_factor
    elif ratio > target_ratio * 2.0:
        return alpha * shrink_factor
    return alpha


def _truncation_bond_dim(
    singular_values: jax.Array, max_bond_dim: int, svd_trunc_err: float | None
) -> int:
    """Determine bond dimension from singular values, respecting both thresholds.

    Also caps at the numerical rank (drops near-zero singular values) to
    avoid inflating the bond dimension with null Schmidt directions.
    """
    # Cap at numerical rank: drop singular values below machine epsilon
    # relative to the largest
    s_max = float(singular_values[0]) if len(singular_values) > 0 else 0.0
    eps = s_max * 1e-14 if s_max > 0 else 1e-14
    rank = int(jnp.sum(singular_values > eps))
    k = min(max_bond_dim, rank, len(singular_values))

    if svd_trunc_err is not None:
        total = float(jnp.sum(singular_values**2))
        if total > 0:
            cumulative_discarded = jnp.cumsum(singular_values[::-1] ** 2)[::-1]
            for j in range(1, len(singular_values)):
                if float(cumulative_discarded[j]) / total < svd_trunc_err**2:
                    k = min(k, j)
                    break
    return max(k, 1)


# ------------------------------------------------------------------ #
# Post-expansion (``hybrid_mixing=True``), dense                      #
# ------------------------------------------------------------------ #


def default_num_extra(max_bond_dim: int, num_extra: int) -> int:
    """Number of expansion states Delta for a post-expansion step.

    ``num_extra <= 0`` means auto: 10% of ``max_bond_dim``, at least 1.
    """
    if num_extra <= 0:
        return max(1, max_bond_dim // 10)
    return num_extra


def _kept_dim(s_full, max_bond_dim, svd_trunc_err) -> int:
    """Kept states: the ``max_bond_dim`` / ``svd_trunc_err`` / rank cut."""
    s_sorted = np.sort(np.abs(np.asarray(s_full)))[::-1]
    return _truncation_bond_dim(jnp.asarray(s_sorted), max_bond_dim, svd_trunc_err)


#: The cut of :func:`_null_tol`, in units of the dtype's machine epsilon.  The
#: projection ``P - U U^dagger P`` leaves rounding of a few ``eps * ||P||``.
_NULL_EPS_FACTOR = 1e3


def _null_tol(P_norm: float, dtype) -> float:
    """Singular values of the null-space projection below this are dropped.

    ``max(1e-12, 1e3 * eps) * ||P||``: in float64 the rounding of the
    projection is below ``1e-12 * ||P||``, but in float32 it is about
    ``1e-7 * ||P||``, and a fixed ``1e-12`` took that noise as new directions
    (#1312 review: the bond grew with nothing to add, and the site was no
    longer an isometry).
    """
    eps = float(jnp.finfo(dtype).eps)
    return max(1e-12, _NULL_EPS_FACTOR * eps) * P_norm


def post_expand_dense(
    site: jax.Array,
    neighbor: jax.Array,
    env: Tensor | jax.Array,
    mpo: Tensor | jax.Array,
    max_bond_dim: int,
    direction: str,
    num_extra: int = 0,
    svd_trunc_err: float | None = None,
    grow: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """McCulloch post-expansion of a 1-site DMRG bond (dense arrays).

    1. SVD the optimized site across the bond being expanded and keep
       ``k`` states: the usual cut (``max_bond_dim``, ``svd_trunc_err``,
       numerical rank).
    2. Build the expansion tensor ``P = env . M . W`` and project it off the
       whole range of ``M`` (its numerical rank), not only the ``k`` kept
       states: ``P`` overlaps ``range(M)`` strongly, so at a full bond the
       strongest directions outside the kept states would be ``M``'s own
       dropped states, and nothing new would be added.
    3. Add the ``Delta`` strongest directions of that projection (an SVD,
       not a QR, so the choice does not depend on column order) to the kept
       states, at zero weight.  Directions with no weight are not added.
    4. The site becomes the isometry ``A = [U_k | Q]``; the neighbor absorbs
       ``A^dagger M``.  The next local solve gives the new states their weight.

    During the sweeps a bond holds up to ``max_bond_dim + Delta`` states;
    the next SVD across it cuts it back to ``max_bond_dim`` after the local
    solve has weighted the new states.  ``grow=False`` adds nothing, so a
    final sweep with it leaves every bond within ``max_bond_dim``.

    Args:
        site:          3D array, the optimized site ``(chi_l, d, chi_r)``.
        neighbor:      3D array, the next site in the sweep direction.
        env:           Left env (L->R) or right env (R->L).
        mpo:           MPO site tensor.
        max_bond_dim:  Bond-dimension cap after expansion.
        direction:     ``"left_to_right"`` or ``"right_to_left"``.
        num_extra:     Delta; ``<= 0`` means auto (:func:`default_num_extra`).
        svd_trunc_err: Optional truncation-error cut for the kept states.
        grow:          ``False`` adds no state (the closing sweep).

    Returns:
        ``(new_site, new_neighbor)``.
    """
    n_extra = default_num_extra(max_bond_dim, num_extra) if grow else 0
    P = build_expansion_tensor_dense(env, site, mpo, alpha=1.0, direction=direction)
    chi_l, d, chi_r = site.shape
    ltr = direction == "left_to_right"
    # Work on the matrix whose columns span the expanded bond's other side.
    M_mat = site.reshape(chi_l * d, chi_r) if ltr else site.reshape(chi_l, d * chi_r).T
    P_mat = P.reshape(chi_l * d, -1) if ltr else P.reshape(-1, d * chi_r).T

    U, S, _ = _dense_svd(M_mat, full_matrices=False)
    k = _kept_dim(S, max_bond_dim, svd_trunc_err)
    U_k = U[:, :k]
    # Project P off the site's whole range, not only the kept states: P
    # overlaps range(M) strongly, so at a full bond its strongest directions
    # outside U_k would be M's own dropped states, and nothing new is added.
    rank = _truncation_bond_dim(S, len(S), None)
    U_r = U[:, :rank]

    # A bond state the neighbor cannot carry (beyond its other-side
    # dimension) only adds an empty state, so the room stops there too.
    other = (
        neighbor.shape[1] * neighbor.shape[2]
        if ltr
        else neighbor.shape[0] * neighbor.shape[1]
    )
    room = min(n_extra, other - k)
    if room > 0:
        P_null = P_mat - U_r @ (U_r.conj().T @ P_mat)
        Q, Sq, _ = _dense_svd(P_null, full_matrices=False)
        tol = _null_tol(float(jnp.linalg.norm(P_mat)), P_mat.dtype)
        n = int(min(room, int(jnp.sum(Sq > tol))))
        A = jnp.concatenate([U_k, Q[:, :n]], axis=1) if n > 0 else U_k
    else:
        A = U_k

    R = A.conj().T @ M_mat  # (k + n, chi_r) for L->R, (k + n, chi_l) for R->L
    kk = A.shape[1]
    if ltr:
        return A.reshape(chi_l, d, kk), jnp.einsum("ij,jqf->iqf", R, neighbor)
    return A.T.reshape(kk, d, chi_r), jnp.einsum("apj,kj->apk", neighbor, R)


# ------------------------------------------------------------------ #
# Symmetric (SymmetricTensor) DMRG3S expansion, block-sparse          #
# ------------------------------------------------------------------ #


def _as_symmetric(t):
    """A ``SymmetricTensor`` view of a numpy-path ``BlockArray``."""
    from tenax.core._block_array import BlockArray, ba_to_symmetric

    return ba_to_symmetric(t) if isinstance(t, BlockArray) else t


def _direct_sum(a: SymmetricTensor, b: SymmetricTensor, axis: int, label):
    """Direct sum of two tensors along one leg; every other leg must match.

    The new leg lists ``a``'s states, then ``b``'s.  Within each charge sector
    the j-th state is the j-th occurrence of that charge in the leg's charges,
    so concatenating the charges and concatenating each sector's blocks
    describe the same basis.
    """
    ia, ib = a.indices[axis], b.indices[axis]
    if ia.flow != ib.flow:
        raise ValueError("_direct_sum: the two legs have opposite flows")
    for j in range(a.ndim):
        if j == axis:
            continue
        ja, jb = a.indices[j], b.indices[j]
        if ja.flow != jb.flow or not np.array_equal(ja.charges, jb.charges):
            raise ValueError(f"_direct_sum: leg {j} differs between the two tensors")
    combined = TensorIndex.from_charges(
        ia.symmetry,
        np.concatenate([np.asarray(ia.charges), np.asarray(ib.charges)]),
        ia.flow,
        label=label,
    )
    dtype = jnp.result_type(a.dtype, b.dtype)
    ab, bb = a.blocks, b.blocks

    def _shape(t, key):
        return tuple(int(t.indices[j].multiplicity(key[j])) for j in range(t.ndim))

    blocks = {}
    for key in list(ab) + [k for k in bb if k not in ab]:
        xa = ab.get(key)
        xb = bb.get(key)
        xa = jnp.zeros(_shape(a, key), dtype) if xa is None else xa.astype(dtype)
        xb = jnp.zeros(_shape(b, key), dtype) if xb is None else xb.astype(dtype)
        blocks[key] = jnp.concatenate([xa, xb], axis=axis)
    indices = a.indices[:axis] + (combined,) + a.indices[axis + 1 :]
    return SymmetricTensor(blocks, indices)


def _svd_rank_capped(T, left, right, label, max_dim, svd_trunc_err):
    """Block-sparse SVD that keeps ``_kept_dim`` states (drops zero values).

    ``tenax.linalg.svd`` keeps up to ``max_singular_values`` even when they
    are zero, which grows the bond with empty states (a first bond of 12 at
    d=2).  The kept count follows the dense rule instead.
    """
    from tenax.linalg import svd as _svd

    U, s, Vh, s_full = _svd(T, left, right, new_bond_label=label)
    k = _kept_dim(s_full, max_dim, svd_trunc_err)
    if k < len(s):
        U, s, Vh, _ = _svd(T, left, right, new_bond_label=label, max_singular_values=k)
    return U, s, Vh


def _expansion_tensor_symmetric(site, env, mpo, direction):
    """``P = env . M . W`` with the expanded bond fused, in the site's basis.

    The 1-site matvec writes ``H_eff v`` back with the site's own indices;
    ``P`` is the same contraction without the far environment, so its legs
    are the site's legs plus the MPO bond leg the far environment would have
    contracted.  That leg takes the opposite flow (it stands where the ket's
    environment leg would be).  The constructor checks charge conservation,
    so a wrong assignment raises rather than dropping blocks.  The two free
    legs are then fused into the expanded bond with the site's bond flow.
    """
    from tenax.algorithms._tensor_utils import fuse_indices

    _blockwise_contract = importlib.import_module(
        "tenax.algorithms.dmrg"
    )._blockwise_contract
    if direction == "left_to_right":
        out = (
            site.indices[0],
            site.indices[1],
            mpo.indices[3].flip_flow(),
            site.indices[2],
        )
        P4 = _blockwise_contract(
            [env, site, mpo], "abc,apd,bpxe->cxed", output_indices=out
        )
        fuse_at, bond = (2, 3), site.indices[2]
    else:
        out = (
            mpo.indices[0].flip_flow(),
            site.indices[0],
            site.indices[1],
            site.indices[2],
        )
        P4 = _blockwise_contract(
            [site, mpo, env], "apd,bpxe,def->baxf", output_indices=out
        )
        fuse_at, bond = (0, 1), site.indices[0]
    P4 = SymmetricTensor(dict(P4.blocks), out)  # validates conservation
    return fuse_indices(P4, fuse_at[0], fuse_at[1], bond.label, bond.flow)


def _absorb(site, neighbor, A, direction):
    """Neighbor absorbs ``A^dagger M``; relabel the bond to the MPS label.

    ``A`` is an isometry on the expanded bond (labels: site legs, bond).  The
    contracted pairs follow the environment convention: a ket leg against its
    ``bar()`` (flipped flow, same charges).
    """
    _blockwise_contract = importlib.import_module(
        "tenax.algorithms.dmrg"
    )._blockwise_contract
    Ab = A.bar()
    if direction == "left_to_right":
        R = _blockwise_contract(
            [Ab, site], "lpb,lpr->br", output_indices=(Ab.indices[2], site.indices[2])
        )
        new_n = _blockwise_contract(
            [R, neighbor],
            "br,rqs->bqs",
            output_indices=(Ab.indices[2], neighbor.indices[1], neighbor.indices[2]),
        )
        A = A.relabel(A.indices[2].label, site.indices[2].label)
        return A, new_n.relabel(new_n.indices[0].label, neighbor.indices[0].label)
    R = _blockwise_contract(
        [site, Ab], "lpr,bpr->lb", output_indices=(site.indices[0], Ab.indices[0])
    )
    new_n = _blockwise_contract(
        [neighbor, R],
        "aql,lb->aqb",
        output_indices=(neighbor.indices[0], neighbor.indices[1], Ab.indices[0]),
    )
    A = A.relabel(A.indices[0].label, site.indices[0].label)
    return A, new_n.relabel(new_n.indices[2].label, neighbor.indices[2].label)


def expand_and_truncate_symmetric(
    site: SymmetricTensor,
    neighbor: SymmetricTensor,
    env: SymmetricTensor,
    mpo: SymmetricTensor,
    alpha: float,
    max_bond_dim: int,
    direction: str,
    svd_trunc_err: float | None = None,
) -> tuple[SymmetricTensor, SymmetricTensor]:
    """Fixed-alpha DMRG3S expansion (``hybrid_mixing=False``), block-sparse.

    ``[M | alpha P]`` (L->R) or ``[alpha P ; M]`` (R->L) as a direct sum of
    block-sparse tensors, a block-sparse SVD that honours ``max_bond_dim``,
    ``svd_trunc_err`` and the numerical rank, and the neighbor absorbs
    ``A^dagger M``.  No step makes a tensor dense.
    """
    site, neighbor = _as_symmetric(site), _as_symmetric(neighbor)
    env, mpo = _as_symmetric(env), _as_symmetric(mpo)
    P = _expansion_tensor_symmetric(site, env, mpo, direction) * alpha
    bond = "_dmrg3s_bond"
    nd = [ix.dim for ix in neighbor.indices]
    far = nd[1] * nd[2] if direction == "left_to_right" else nd[0] * nd[1]
    max_bond_dim = min(max_bond_dim, far)
    if direction == "left_to_right":
        lab = site.indices[2].label
        expanded = _direct_sum(site, P, 2, lab)
        A, _, _ = _svd_rank_capped(
            expanded,
            [site.indices[0].label, site.indices[1].label],
            [lab],
            bond,
            max_bond_dim,
            svd_trunc_err,
        )
    else:
        lab = site.indices[0].label
        expanded = _direct_sum(P, site, 0, lab)
        _, _, A = _svd_rank_capped(
            expanded,
            [lab],
            [site.indices[1].label, site.indices[2].label],
            bond,
            max_bond_dim,
            svd_trunc_err,
        )
    # The neighbor absorbs A^dagger M.  The P half of the expanded bond
    # meets the neighbor's zero padding, so only M contributes.
    return _absorb(site, neighbor, A, direction)


def post_expand_symmetric(
    site: SymmetricTensor,
    neighbor: SymmetricTensor,
    env: SymmetricTensor,
    mpo: SymmetricTensor,
    max_bond_dim: int,
    direction: str,
    num_extra: int = 0,
    svd_trunc_err: float | None = None,
    grow: bool = True,
) -> tuple[SymmetricTensor, SymmetricTensor]:
    """McCulloch post-expansion (``hybrid_mixing=True``), block-sparse.

    The algorithm of :func:`post_expand_dense`, with block-sparse SVDs,
    projections and a direct sum.  The ``Delta`` new states are ranked
    across charge sectors, so the expansion can open a sector the site did
    not have.
    """
    _blockwise_contract = importlib.import_module(
        "tenax.algorithms.dmrg"
    )._blockwise_contract
    site, neighbor = _as_symmetric(site), _as_symmetric(neighbor)
    env, mpo = _as_symmetric(env), _as_symmetric(mpo)
    n_extra = default_num_extra(max_bond_dim, num_extra) if grow else 0
    P = _expansion_tensor_symmetric(site, env, mpo, direction)
    ltr = direction == "left_to_right"
    l0, l1, l2 = (ix.label for ix in site.indices)
    kb, qb = "_dmrg3s_keep", "_dmrg3s_new"
    left, right = ([l0, l1], [l2]) if ltr else ([l0], [l1, l2])
    bond_ax = 2 if ltr else 0

    def _basis(max_dim, err):
        U, _, Vh = _svd_rank_capped(site, left, right, kb, max_dim, err)
        return U if ltr else Vh  # (l, p, kb) or (kb, p, r)

    # The whole numerical range of M, then the kept states inside it.  P is
    # projected off the whole range (see post_expand_dense).
    full = _basis(10**9, None)
    K = _basis(max_bond_dim, svd_trunc_err)
    if K.indices[bond_ax].dim == full.indices[bond_ax].dim:
        K = full
    k = K.indices[bond_ax].dim
    nd = [ix.dim for ix in neighbor.indices]
    other = nd[1] * nd[2] if ltr else nd[0] * nd[1]
    room = min(n_extra, other - k)
    A = K
    if room > 0:
        Fb = full.bar()
        if ltr:
            X = _blockwise_contract(
                [Fb, P], "lpb,lpr->br", output_indices=(Fb.indices[2], P.indices[2])
            )
            proj = _blockwise_contract(
                [full, X], "lpb,br->lpr", output_indices=P.indices
            )
        else:
            X = _blockwise_contract(
                [P, Fb], "lpr,bpr->lb", output_indices=(P.indices[0], Fb.indices[0])
            )
            proj = _blockwise_contract(
                [X, full], "lb,bpr->lpr", output_indices=P.indices
            )
        P_null = P - proj
        from tenax.linalg import svd as _svd

        p_norm = float(P.norm())
        if ltr:
            Q, sq, _, _ = _svd(P_null, [l0, l1], [l2], new_bond_label=qb)
        else:
            _, sq, Q, _ = _svd(P_null, [l0], [l1, l2], new_bond_label=qb)
        n = int(min(room, int(np.sum(np.asarray(sq) > _null_tol(p_norm, P.dtype)))))
        if n > 0:
            if n < len(sq):
                if ltr:
                    Q, _, _, _ = _svd(
                        P_null, [l0, l1], [l2], new_bond_label=qb, max_singular_values=n
                    )
                else:
                    _, _, Q, _ = _svd(
                        P_null, [l0], [l1, l2], new_bond_label=qb, max_singular_values=n
                    )
            if ltr:
                A = _direct_sum(K, Q.relabel(qb, kb), 2, kb)
            else:
                A = _direct_sum(K, Q.relabel(qb, kb), 0, kb)
    return _absorb(site, neighbor, A, direction)
