"""C4v-symmetric CTM with Tensor protocol.

Uses a single corner C and single edge T to exploit the full C4v
point-group symmetry of the square lattice iPEPS.  One sweep performs
a single "down" move instead of four directional moves, which avoids
the charge-sector mismatch problem that arises when independent
projectors produce chi legs with different block structures.

Charged input (a bosonic ``SymmetricTensor`` with a virtual charge that is
not self-dual) describes a 2-sublattice state.  ``ctm_tensor_c4v`` sends it
to ``_ctm_tensor_c4v_staggered`` (#762, #763); ``_c4v_sweep`` and
``_c4v_to_full_env`` serve dense and self-dual input only.
"""

from __future__ import annotations

__all__ = [
    "_c4v_sweep",
    "_c4v_to_full_env",
    "ctm_tensor_c4v",
]


import warnings

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms._ctm_c4v_charges import (
    _C4V_FACES,
    _first_unequal_c4v_face,
    _is_charged_c4v,
)
from tenax.algorithms._ctm_projector import _compute_projector_tensor
from tenax.algorithms._ctm_tensor_c4v_staggered import _ctm_tensor_c4v_staggered
from tenax.algorithms._ctm_tensor_convergence import (
    _ctm_sv_diff,
    _forced_corner_rank,
    _max_virtual_bond_dim,
)
from tenax.algorithms._ctm_tensor_init import (
    IN,
    OUT,
    CTMTensorEnv,
    _build_double_layer_tensor,
    _fuse_pair_by_label,
    initialize_ctm_tensor_env,
)
from tenax.algorithms._ctm_tensor_moves import _flip_leg_flow
from tenax.contraction.contractor import contract
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor
from tenax.linalg import _dense_svd


def _c4v_sweep(
    C: Tensor,
    T: Tensor,
    a: Tensor,
    chi: int,
    projector_method: str = "eigh",
) -> tuple[Tensor, Tensor]:
    """One C4v CTM sweep (single "down" move).

    See :func:`_c4v_sweep_with_projector`, which this calls and which also
    returns the projector.
    """
    C_new, T_new, _P = _c4v_sweep_with_projector(C, T, a, chi, projector_method)
    return C_new, T_new


def _c4v_sweep_with_projector(
    C: Tensor,
    T: Tensor,
    a: Tensor,
    chi: int,
    projector_method: str = "eigh",
    *,
    canonical_gauge: bool = False,
    align_to: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """One C4v CTM sweep (single "down" move), returning its projector too.

    Args:
        C: Corner tensor with labels ``(c_a=IN, c_b=OUT)``.
        T: Edge tensor with labels ``(t_l=IN, D2=IN, t_r=OUT)``.
        a: Double-layer tensor with labels ``(u2, d2, l2, r2)``.
        chi: Environment bond dimension.
        projector_method: ``"eigh"`` or ``"qr"``.
        canonical_gauge: Rotate the new projector inside its column span so
            that ``(C_new, T_new)`` is in the canonical gauge of
            :func:`_c4v_canonical_rotation`.  Dense, real input: for complex
            input the C4v gauge group is real orthogonal, which cannot
            remove the eigensolver's complex column phases.
        align_to: A projector from an earlier sweep.  When given, each kept
            column of the new projector is multiplied by the phase that
            makes its overlap with the same column of ``align_to`` real and
            positive (:func:`_align_projector_phases`).  Dense input only;
            the complex-input gauge of the ``c4v_reference`` path (#1324).

    Without ``canonical_gauge`` the eigensolver's arbitrary column basis
    passes into ``T``.  A converged ``(C, T)`` is then a fixed point only up
    to a gauge transform: the diagonal ``C`` does not see it, but ``T``
    changes element-wise on every sweep.  Fixed-point AD needs
    ``f(x*) = x*`` element-wise, so the C4v AD paths sweep in the canonical
    gauge (#1324, #1327).

    Returns:
        ``(C_new, T_new, P)`` with the same label conventions; ``P`` is the
        projector after any alignment.
    """
    # 1. Enlarged corner: Q = C · T_top · T_left · a  (top-left quadrant).
    #
    #    The corner must absorb the double-layer tensor, exactly as
    #    ``_build_enlarged_corner`` does for the general sweep.  This used to
    #    be ``Cg = C · T`` — one edge, with ``a`` contracted only into the
    #    *edge* and never into the corner — whose implicit density matrix is
    #    ``C·T·T†·C†``: two copies of the same edge, one conjugated, and no
    #    site tensor.  That converges cleanly to the *wrong* fixed point, so
    #    nothing reports a failure while the energy is simply wrong (#760).
    #
    #    C.c_b joins the top edge's t_l and C.c_a joins the left edge's t_r,
    #    matching the adjacency ``_c4v_to_full_env`` builds (C1.c1_r -> T1.t1_l,
    #    C1.c1_d -> T4.t4_u).  The top edge's D2 is a.u2, the left edge's is
    #    a.l2, leaving the right face (t_r, r2) and bottom face (t_l, d2) open.
    C_top = C.relabel("c_b", "t_l")
    Q = contract(C_top, T)  # (c_a, D2, t_r)
    Q = Q.relabels({"D2": "u2", "t_r": "o_r"})
    T_left = T.relabels({"t_r": "c_a", "D2": "l2", "t_l": "o_d"})
    Q = contract(Q, T_left)  # (u2, o_r, o_d, l2)
    Q = contract(Q, a)  # (o_r, o_d, d2, r2)
    Qf = _fuse_pair_by_label(Q, "o_d", "d2", "fused", IN)
    Qf = _fuse_pair_by_label(Qf, "o_r", "r2", "col", OUT)  # (fused, col)

    # 2. Grow edge: Tg = T · a  (connect T.D2 to a.u2)
    T_conn = T.relabel("D2", "u2")
    T_with_a = contract(T_conn, a)  # (t_l, t_r, d2, l2, r2)
    Tg = _fuse_pair_by_label(T_with_a, "t_l", "l2", "fl", IN)
    Tg = _fuse_pair_by_label(Tg, "t_r", "r2", "fr", OUT)  # (fl, d2, fr)

    # 3. Projector from the enlarged corner (C4v: both faces are equivalent).
    #    Use Qf for both corner slots — the density matrix is ρ = 2 * Qf · Qf†.
    #    Qf is symmetric for a C4v state, so its eigenvectors are those of
    #    ρ = Qf², i.e. the same subspace, ordered identically by |λ|.
    #    No base_charges: the C4v sweep uses a single corner, so there is no
    #    charge-sector drift between independent projectors.
    P, _, _eps_t = _compute_projector_tensor(
        Qf, Qf, chi, projector_method
    )  # C4v eigh/qr: P_1 == P_2, second slot intentionally discarded
    if canonical_gauge and align_to is not None:
        raise ValueError("canonical_gauge and align_to are exclusive.")
    if align_to is not None:
        P = _align_projector_phases(P, align_to)

    # 4. Apply projector to edge: T_new = P† · Tg · P (paired projector
    # contraction; see _ctm_tensor_moves note for why this stays .bar())
    P_bar = P.bar()
    P_left = P_bar.relabel("fused", "fl")
    step = contract(P_left, Tg)  # (chi_new, d2, fr)
    P_right = P.relabels({"fused": "fr", "chi_new": "chi_new_r"})
    T_new = contract(step, P_right)  # (chi_new, d2, chi_new_r)
    T_new = T_new.relabels({"chi_new": "t_l", "d2": "D2", "chi_new_r": "t_r"})

    # 5. New corner: C_new = P† · Q · P — the enlarged corner projected on
    #    *both* faces, mirroring ``new_C1 = (C1·T1) projected by P_bot`` in
    #    the general sweep.  Both faces of Qf carry the same charge structure
    #    for a C4v state, so the single projector applies to each.
    #
    #    This replaces a ``half · half†`` construction (half = P†·Cg), which
    #    stored the projected *density matrix* rather than the projected
    #    corner.  That was introduced to keep the corner PSD for fermionic
    #    symmetries; the paired P†·Q·P contraction here is the same shape as
    #    the general sweep's projector application, which is Koszul-correct
    #    by construction (see the ``.bar()`` note above).
    C_half = contract(P_bar, Qf)  # (chi_new, col)
    P_col = P.relabels({"fused": "col", "chi_new": "chi_new_r"})
    C_new = contract(C_half, P_col)  # (chi_new, chi_new_r)
    C_new = C_new.relabels({"chi_new": "c_a", "chi_new_r": "c_b"})

    # 6. Canonical gauge: P -> P D acts as C -> D^H C D, T -> D^H T D.
    if canonical_gauge:
        C_new, T_new, P = _apply_canonical_gauge(C_new, T_new, P)

    # 7. Normalize
    C_norm = C_new.max_abs()
    C_new = C_new * (1.0 / (C_norm + 1e-15))
    T_norm = T_new.max_abs()
    T_new = T_new * (1.0 / (T_norm + 1e-15))

    return C_new, T_new, P


def _gauge_probe(n: int, offset: float) -> np.ndarray:
    """A fixed, generic weight vector over the double-layer index.

    Generic means no symmetry of ``a`` maps it to itself, so contracting
    ``T`` with it breaks the degeneracies a virtual symmetry leaves in ``C``.
    Deterministic, so every sweep uses the same one.
    """
    k = np.arange(n, dtype=np.float64)
    return np.cos(1.7 * k + offset) + 0.5 * np.sin(0.9 * k * k + 2.0 * offset)


# Weight of the edge probe in the gauge-fixing matrix, relative to ``C``.
# Small, so ``K`` keeps the eigenvectors of a non-degenerate ``C`` to
# O(eps / gap); large enough to split an exactly degenerate pair of ``C``
# well above rounding.
_PROBE_WEIGHT = 1e-2


def _c4v_canonical_rotation(c: jax.Array, t: jax.Array) -> jax.Array:
    """The orthogonal ``D`` that puts a C4v ``(C, T)`` into its canonical gauge.

    ``(C, T)`` and ``(D^T C D, D^T T D)`` are the same environment for any
    real orthogonal ``D``.  This returns the ``D`` that depends on that orbit
    only, not on the element of it it is given:
    ``D(V^T C V, V^T T V) = V^T D(C, T)`` up to a column sign it then fixes.  A sweep that ends in this gauge
    satisfies ``f(V x V) = f(x)`` for every gauge ``V`` of its input, so

    - a converged environment is an element-wise fixed point, with no
      reference projector: a gauge orbit that the sweep would otherwise go
      round, such as the sign pattern of a paired ``w, -w`` corner spectrum,
      collapses to one point (#1327);
    - the gauge directions are in the null space of the sweep's Jacobian,
      so the adjoint system ``(1 - J^T)`` has no unit eigenvalue from them.

    Steps:

    1. ``K = C + eps * Herm(sum_d p_d T[:, d, :])`` with the fixed probe
       ``p``.  ``K`` is covariant, ``K -> V^T K V``.  The probe term
       splits a degenerate eigenvalue of ``C`` (a ``w, w`` pair).
    2. ``eigh(K)``, columns ordered by descending signed eigenvalue.  The
       two members of a ``w, -w`` pair have distinct eigenvalues here, so
       their order is fixed.
    3. Column signs: with ``L = D^T (sum_d q_d T[:, d, :]) D`` for a second
       probe ``q``, make ``Re + Im`` of ``L[0, k]`` positive for ``k >= 1``.
       Only sign *differences* enter ``D^T T D``, so column 0 keeps its sign.

    ``D`` is real orthogonal (``K`` is built from real symmetric parts), the
    gauge group of a complex C4v environment as well as of a real one.
    """
    # Real symmetric parts only, so D is real orthogonal.  For a complex
    # state the C4v environment's gauge group is O(n), not U(n): the full
    # environment's other orientations are transposes, not conjugate
    # transposes (``_c4v_to_full_env``).  Measured on a complex D=2 state at
    # chi=4: a real orthogonal rotation changes the energy by 3e-17, a
    # diagonal phase by 7.6e-4, a complex unitary by 1.6e-2.  The real and
    # imaginary parts are each covariant under a real V; on real input this
    # is exactly the Hermitian part.
    sym = lambda x: 0.5 * (x + x.T)  # noqa: E731
    n = t.shape[1]
    p = jnp.asarray(_gauge_probe(n, 0.3), dtype=t.dtype)
    q = jnp.asarray(_gauge_probe(n, 1.1), dtype=t.dtype)
    c_s = sym(jnp.real(c))
    tp = jnp.einsum("kdl,d->kl", t, p)
    h = sym(jnp.real(tp)) + sym(jnp.imag(tp))
    scale = jnp.linalg.norm(c_s) / jnp.maximum(jnp.linalg.norm(h), 1e-300)
    k_mat = c_s + _PROBE_WEIGHT * scale * h
    # Lorentzian-regularized backward, as for the projector's own eigh: a
    # null space shared by C and every T slice (chi above the environment's
    # rank) is a repeated zero eigenvalue of K, where the raw backward gives
    # inf * 0.  The rotation inside it does not change D^T C D or D^T T D.
    from tenax.algorithms._ad_primitives import regularized_eigh

    _w, v = regularized_eigh(k_mat)
    v = v[:, ::-1]
    lq = v.T @ jnp.einsum("kdl,d->kl", t, q) @ v
    # Column signs: D' = D diag(s) gives L'[0, k] = s_k L[0, k] (s_0 = 1), so
    # s_k = sign(Re + Im of L[0, k]) makes that combination positive.
    z = jnp.real(lq[0, :]) + jnp.imag(lq[0, :])
    # Fence the argument, not the result, so the VJP stays finite (#789).
    z = jnp.where(z != 0, z, jnp.ones_like(z))
    sign = z / jnp.abs(z)
    sign = sign.at[0].set(1.0)
    return v * sign[None, :]


def _apply_canonical_gauge(
    C: Tensor, T: Tensor, P: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Rotate ``(C, T, P)`` by :func:`_c4v_canonical_rotation`."""
    if not all(isinstance(x, DenseTensor) for x in (C, T, P)):
        raise TypeError(
            "canonical_gauge supports dense tensors only; got "
            f"{type(C).__name__}, {type(T).__name__}, {type(P).__name__}."
        )
    c = C.todense()
    t = T.todense()
    d = _c4v_canonical_rotation(c, t)
    dh = d.conj().T
    c_new = dh @ c @ d
    t_new = jnp.einsum("ak,adb,bl->kdl", d.conj(), t, d)
    p_new = P.todense() @ d
    return (
        DenseTensor(c_new, C.indices),
        DenseTensor(t_new, T.indices),
        DenseTensor(p_new, P.indices),
    )


def _align_projector_phases(P: Tensor, P_ref: Tensor) -> Tensor:
    """Rephase each column of ``P`` so its overlap with ``P_ref``'s is positive.

    ``eigh`` fixes each kept eigenvector only up to a phase (a sign for real
    input).  Choosing it against a *fixed* reference makes the sweep map
    single-valued, so its fixed point holds element-wise (#1324).  The phase
    ``conj(o) / |o|`` of the column overlap ``o`` is smooth in ``P`` while
    ``o != 0``.  A degenerate kept eigenvalue leaves a rotation free that
    this does not fix; there the eigh backward is singular too.  A column
    with zero overlap (a zero padding column, past the corner's rank) is
    left as it is.  Used for complex input; real input uses the canonical
    gauge (#1327).
    """
    if not isinstance(P, DenseTensor) or not isinstance(P_ref, DenseTensor):
        raise TypeError(
            "align_to supports dense projectors only; got "
            f"{type(P).__name__} and {type(P_ref).__name__}."
        )
    p = P.todense()
    overlap = jnp.sum(jnp.conj(P_ref.todense()) * p, axis=0)
    # Fence the argument, not the result, so the VJP stays finite (#789).
    overlap = jnp.where(jnp.abs(overlap) > 0, overlap, jnp.ones_like(overlap))
    return DenseTensor(p * (jnp.conj(overlap) / jnp.abs(overlap))[None, :], P.indices)


def _c4v_to_full_env(C: Tensor, T: Tensor) -> CTMTensorEnv:
    """Expand one corner + one edge to the full 8-tensor CTMTensorEnv.

    The flow conventions reproduced below are the **pre-#905** ones, and they
    are not self-consistent: four of the eight chi bonds come out same-flow
    (C2.c2_d~T2.t2_u, C3.c3_l~T3.t3_l, C4.c4_r~T4.t4_u, T4.t4_d~C1.c1_d) and
    every edge's D² leg has the same flow as the double-layer face it meets.
    ``_contract_symmetric`` pairs blocks by charge value and drops products
    outside the output's valid set, so on those bonds the charged sectors are
    deleted -- which is #762/#760, and was #905 on the general path until
    ``_STD_EDGE_SPECS`` / ``_STD_CORNER_SPECS`` were made to alternate.  This
    function has NOT been ported to the #905 convention; do not read the list
    below as the environment convention, only as what this function emits.

    Charged C4v input never comes here: ``ctm_tensor_c4v`` sends it to
    ``_c4v_staggered_to_full_env``, which uses the #905 flows.  The note above
    holds for dense and self-dual input, where every charge is its own dual,
    so the same-flow bonds still join the right states.

    C has labels ``(c_a=IN, c_b=OUT)``.
    T has labels ``(t_l=IN, D2=IN, t_r=OUT)``.

        C1: (c1_d=IN, c1_r=OUT)
        C2: (c2_l=IN, c2_d=OUT)
        C3: (c3_u=OUT, c3_l=IN)
        C4: (c4_r=OUT, c4_u=IN)
        T1: (t1_l=IN, u2=IN, t1_r=OUT)
        T2: (t2_u=OUT, r2=OUT, t2_d=IN)
        T3: (t3_r=OUT, d2=OUT, t3_l=IN)
        T4: (t4_d=IN, l2=IN, t4_u=OUT)
    """
    # C1: c_a(IN)->c1_d(IN), c_b(OUT)->c1_r(OUT) — flows match
    C1 = C.relabels({"c_a": "c1_d", "c_b": "c1_r"})

    # C2: needs (c2_l=IN, c2_d=OUT). Map c_b(OUT)->c2_l, c_a(IN)->c2_d
    # But c_b has OUT and c2_l needs IN, c_a has IN and c2_d needs OUT → flip both
    C2 = C.relabels({"c_b": "c2_l", "c_a": "c2_d"})
    C2 = _flip_leg_flow(C2, "c2_l")
    C2 = _flip_leg_flow(C2, "c2_d")

    # C3: needs (c3_u=OUT, c3_l=IN). Map c_b(OUT)->c3_u, c_a(IN)->c3_l
    # c_b(OUT)->c3_u(OUT) OK, c_a(IN)->c3_l(IN) OK — but wait, the position
    # matters. Let's think about which legs connect where.
    # Actually for C3, c3_u connects to T2.t2_d and c3_l connects to T3.t3_l.
    # C3: c_b(OUT)->c3_u(OUT), c_a(IN)->c3_l(IN) — flows match!
    C3 = C.relabels({"c_b": "c3_u", "c_a": "c3_l"})

    # C4: needs (c4_r=OUT, c4_u=IN). Map c_a(IN)->c4_r, c_b(OUT)->c4_u
    # c_a(IN)->c4_r(OUT) MISMATCH, c_b(OUT)->c4_u(IN) MISMATCH → flip both
    C4 = C.relabels({"c_a": "c4_r", "c_b": "c4_u"})
    C4 = _flip_leg_flow(C4, "c4_r")
    C4 = _flip_leg_flow(C4, "c4_u")

    # T1: t_l(IN)->t1_l(IN), D2(IN)->u2(IN), t_r(OUT)->t1_r(OUT) — all match
    T1 = T.relabels({"t_l": "t1_l", "D2": "u2", "t_r": "t1_r"})

    # T2: needs (t2_u=OUT, r2=OUT, t2_d=IN)
    # Map t_l(IN)->t2_d(IN), D2(IN)->r2(OUT), t_r(OUT)->t2_u(OUT)
    # D2(IN)->r2(OUT) MISMATCH → flip r2
    T2 = T.relabels({"t_l": "t2_d", "D2": "r2", "t_r": "t2_u"})
    T2 = _flip_leg_flow(T2, "r2")

    # T3: needs (t3_r=OUT, d2=OUT, t3_l=IN)
    # Map t_l(IN)->t3_l(IN), D2(IN)->d2(OUT), t_r(OUT)->t3_r(OUT)
    # D2(IN)->d2(OUT) MISMATCH → flip d2
    T3 = T.relabels({"t_l": "t3_l", "D2": "d2", "t_r": "t3_r"})
    T3 = _flip_leg_flow(T3, "d2")

    # T4: needs (t4_d=IN, l2=IN, t4_u=OUT)
    # Map t_l(IN)->t4_d(IN), D2(IN)->l2(IN), t_r(OUT)->t4_u(OUT) — all match
    T4 = T.relabels({"t_l": "t4_d", "D2": "l2", "t_r": "t4_u"})

    return CTMTensorEnv(C1=C1, C2=C2, C3=C3, C4=C4, T1=T1, T2=T2, T3=T3, T4=T4)


def _check_c4v_faces(A: SymmetricTensor) -> None:
    """Refuse a bosonic ``SymmetricTensor`` that is not C4v input.

    The labels u, d, l, r and phys must exist, and the four faces must carry
    the same flow-weighted charge at each position (u, l OUT with charges q;
    d, r IN with ``sym.dual(q)``): only then does ``symmetrize_c4v`` keep the
    block structure.  Index metadata only; the C4v data is not checked.
    """
    labels = set(A.labels())
    missing = [label for label in (*_C4V_FACES, "phys") if label not in labels]
    if missing:
        raise ValueError(
            "ctm_tensor_c4v: A has no leg labelled "
            f"{', '.join(repr(label) for label in missing)}; expected the labels "
            "('u', 'd', 'l', 'r', 'phys')."
        )
    face = _first_unequal_c4v_face(A)
    if face is not None:
        raise ValueError(
            f"ctm_tensor_c4v: face {face!r} of A carries different flow-weighted "
            "charges than face 'u'. C4v input needs the same flow-weighted charge "
            "on all four faces at each position: u, l OUT with charges q, and "
            "d, r IN with sym.dual(q). A tensor that conserves the uniform U(1) "
            "(d IN with the charges of u) is not C4v input; use ctm_tensor."
        )


#: The C4 check (#833) fails when the C4v corner's eigenvalues pair as
#: (+lambda, -lambda) to this relative precision.  Measured at conv_tol=1e-10
#: on random C4v states: the pair defect (see ``_corner_pair_defect``) is at
#: most 6e-16 on the two D=3 seeds whose general fixed point breaks C4 (seeds
#: 7 and 17, at chi 6, 12 and 16), and at least 0.16 on every other case
#: (four D=3 seeds at chi 6/12/16, six D=2 seeds at chi=8, a near-product
#: D=2 state at chi=4).  Not at odd chi: there the same two seeds give
#: 1.3e-4 to 8.0e-4 (chi 11 and 13), so the check is silent; the other cases
#: give at least 0.24 (D=3 at chi 11/13, D=2 at chi 7).
_C4_PAIR_TOL = 1e-8


def _corner_pair_defect(C: Tensor) -> float:
    """How far the corner's eigenvalues are from pairing as (+l, -l) (#833).

    Matches the positive eigenvalues of the (symmetric) C4v corner against the
    magnitudes of its negative ones, each list sorted in decreasing order and
    the shorter one padded with zeros, and returns ``max |l+_k - |l-_k|| /
    |l_0|``.  Matching by sign, not by adjacency in a magnitude sort, keeps a
    repeated magnitude (``[-1, -1, 1, 1]``) paired.  An odd count leaves out
    the eigenvalue of smallest magnitude, before the matching.  Zero means
    every pair is exact.
    """
    M = np.asarray(C.todense())
    w = np.linalg.eigvalsh(0.5 * (M + M.conj().T))
    top = float(np.max(np.abs(w))) if w.size else 0.0
    if w.size < 2 or top == 0.0:
        return float("inf")
    if w.size % 2:
        # The leftover of an exact pairing is the smallest eigenvalue, not the
        # largest difference (Codex P2 on #1281).
        w = np.delete(w, np.argmin(np.abs(w)))
    pos = np.sort(w[w > 0])[::-1]
    neg = np.sort(-w[w < 0])[::-1]
    m = max(len(pos), len(neg))
    pos = np.pad(pos, (0, m - len(pos)))
    neg = np.pad(neg, (0, m - len(neg)))
    diff = np.abs(pos - neg)
    return float(np.max(diff)) / top if diff.size else float("inf")


def ctm_tensor_c4v(
    A: Tensor,
    chi: int,
    max_iter: int = 100,
    conv_tol: float = 1e-10,
    renormalize: bool = True,
    projector_method: str = "eigh",
    *,
    strict: bool = False,
) -> CTMTensorEnv:
    """Run C4v-symmetric CTM to convergence.

    Uses a single corner and single edge, performing one move per sweep
    to maintain identical charge-sector structure across all environment
    tensors.

    **Charged input.**  A bosonic ``SymmetricTensor`` is C4v input only when
    its four faces carry the same flow-weighted charge at each position:
    ``u``, ``l`` OUT with charges q, and ``d``, ``r`` IN with
    ``sym.dual(q)``.  If a virtual charge q is not self-dual
    (``q != sym.dual(q)``, as for U(1) ``[-1, 1]`` or Z3 charge 1), the bonds
    conserve the staggered U(1) (staggered Z_n for Z_n input), and ``A``
    describes the 2-sublattice state ``(A, negate(A))``: ``A`` on the sites
    with x + y even, and ``A`` with every charge replaced by its dual on the
    others.  The data is the same, so this is the uniform state of
    ``A.todense()``.  peps-torch builds its U(1) C4v state the same way
    (``IPEPS_ABELIAN_C4V.get_bipartite_state``; Hasik, Poilblanc and Becca,
    SciPost Phys. 10, 012 (2021)).  The env that comes back is that of an
    A-site; measure it with ``compute_energy_ctm_tensor(A, env, gate, d)``
    and the same ``A``.

    Routing:

    - ``DenseTensor``: ``_c4v_sweep``.
    - Fermionic ``SymmetricTensor``: densified, then ``_c4v_sweep``.
    - Bosonic ``SymmetricTensor`` with self-dual virtual charges (Z2,
      all-zero U(1), Z4 charge 2): ``_c4v_sweep``.
    - Bosonic ``SymmetricTensor`` with a charge that is not self-dual: the
      2-sublattice sweep of ``_ctm_tensor_c4v_staggered`` (#762, #763).

    Args:
        A:                 iPEPS site tensor with 5 legs ``(u, d, l, r, phys)``.
        chi:               Environment bond dimension.
        max_iter:          Maximum CTM iterations.
        conv_tol:          Convergence tolerance on corner singular values.
        renormalize:       (unused, kept for API compatibility).
        projector_method:  ``"eigh"`` or ``"qr"``.  Charged input takes
                           ``"eigh"`` only (the 2-sublattice block projector).
        strict:            If true, raise ``RuntimeError`` instead of a
                           ``UserWarning`` when the C4 check fails.

    **C4 check (#833).**  The C4v sweep can only reach a C4v-symmetric
    environment.  On some states the general CTM's fixed point breaks the C4
    rotation (``E_h != E_v``).  The C4v sweep then converges to an equal
    superposition of the two broken environments: its corner eigenvalues come
    in exact (+l, -l) pairs, so chi holds only chi/2 distinct values, and the
    energy differs from the general CTM's (7.6e-4 relative on a random D=3
    state at chi=12).  So, on ``DenseTensor`` input with bosonic indices, the
    function warns, or raises with ``strict=True``, when every eigenvalue pair
    of the returned corner cancels to ``1e-8`` relative.  The returned
    environment is the C4v one in both cases.  At odd ``chi`` the pairs do not
    cancel to that precision (1.3e-4 to 8.0e-4 on the two measured states),
    so the check does not fire there.  Compare with
    :func:`ctm_tensor` on the same ``A``.  Other input (charged, self-dual
    ``SymmetricTensor``, fermionic) is not checked.

    Returns:
        Converged CTMTensorEnv (full 8-tensor environment).  On charged
        input the chi legs can carry fewer than ``chi`` states: the block
        projector keeps each mirror pair (q, ``sym.dual(q)``) whole, so a
        cut that falls inside a pair drops that pair, and the env is the env
        of the smaller chi.  Read the kept dimension from ``env.C1`` when
        you scan chi.

    Raises:
        ValueError: ``A`` is a bosonic ``SymmetricTensor`` without the labels
            u, d, l, r and phys, or with a face whose flow-weighted charges
            differ from those of ``u`` at some position (the message names
            the face).
        NotImplementedError: charged input with a ``projector_method`` other
            than ``"eigh"``, or with complex data (the mirror pairing of the
            2-sublattice sweep holds for real data only).
    """
    # Fermionic SymmetricTensors: densify before running C4v CTM.
    # The C4v expansion (_c4v_to_full_env) flips flows on C2/C4 corners,
    # which changes Koszul signs during RDM contraction and causes
    # cancellation to zero.  Densifying removes the fermionic grading
    # from the CTM loop; the energy computation still works correctly
    # because the open double-layer is numerically identical for
    # DenseTensor and SymmetricTensor.
    if isinstance(A, SymmetricTensor):
        from tenax.core.symmetry import BraidingStyle

        if A.indices[0].symmetry.braiding_style == BraidingStyle.FERMIONIC:
            A = DenseTensor(A.todense(), A.indices)
        else:
            _check_c4v_faces(A)
            if _is_charged_c4v(A):
                if projector_method != "eigh":
                    raise NotImplementedError(
                        f"ctm_tensor_c4v: projector_method={projector_method!r} "
                        "is not supported on charged input; the 2-sublattice "
                        "sweep has only its block projector "
                        "(projector_method='eigh')."
                    )
                if jnp.issubdtype(A.dtype, jnp.complexfloating):
                    raise NotImplementedError(
                        "ctm_tensor_c4v: complex data is not supported on "
                        "charged input; the mirror pairing of the 2-sublattice "
                        "sweep holds only for real data."
                    )
                return _ctm_tensor_c4v_staggered(A, chi, max_iter, conv_tol)

    a = _build_double_layer_tensor(A)
    env = initialize_ctm_tensor_env(A, chi)

    # Extract C1 and T1 with generic C4v labels
    C = env.C1.relabels({"c1_d": "c_a", "c1_r": "c_b"})
    T = env.T1.relabels({"t1_l": "t_l", "u2": "D2", "t1_r": "t_r"})

    prev_sv = None
    converged = False
    n_sweeps = 0
    for _ in range(max_iter):
        C, T = _c4v_sweep(C, T, a, chi, projector_method)
        n_sweeps += 1
        # #903 P1: rank 1 is a collapse only if more was reachable.
        _mr = _forced_corner_rank(_max_virtual_bond_dim(a))

        current_sv = _dense_svd(C.todense(), compute_uv=False)
        if prev_sv is not None:
            diff = _ctm_sv_diff(current_sv, prev_sv, max_rank=_mr)
            if float(diff) < conv_tol:
                converged = True
                break
        prev_sv = current_sv

    env = _c4v_to_full_env(C, T)
    if isinstance(A, DenseTensor) and not A.indices[0].symmetry.is_fermionic:
        defect = _corner_pair_defect(C)
        if defect < _C4_PAIR_TOL:
            msg = (
                "ctm_tensor_c4v: the C4v corner's eigenvalues come in exact "
                f"(+l, -l) pairs (pair defect {defect:.1e}; C4v loop "
                f"{'converged' if converged else 'NOT converged'} after "
                f"{n_sweeps} sweeps). This is the sign of a general CTM fixed "
                "point that breaks the C4 rotation (E_h != E_v), which a C4v "
                "environment cannot represent: the C4v env is an equal "
                "superposition of the two broken ones, and its energy differs "
                "from that of ctm_tensor(A, ...) (#833)."
            )
            if strict:
                raise RuntimeError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
    return env
