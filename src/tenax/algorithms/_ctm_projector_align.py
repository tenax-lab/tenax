"""Projector alignment of the 2x2 CTM sweep (#1136).

The projector SVD of a CTM move fixes the basis of each new chi bond only up
to a unitary inside every block of degenerate singular values (and a sign or
phase per simple value).  When the corner spectrum has exactly degenerate
values, every sweep draws a new basis.  The move's per-tensor phase rule
(:func:`~tenax.algorithms._ctm_tensor_moves._phase_fix_normalize_tensor`:
the first element with ``|x| >= 0.1 max`` is made real-positive) then picks
its anchor element in that rotated basis, so each output tensor also carries
its own sign.  Measured on a D=3 chi=16 simple-update Heisenberg state (16
kept corner values = 8 exact pairs): the step output is an exact bond-family
gauge of its input times one sign per tensor (one of the 2^9 sign classes
gives s/s0 = 2.7e-14, the next one 0.19), so a gauge applied to the env
after the sweep must solve a sign-assignment problem, and the element-wise
residual stays at 0.6.

This module removes the freedom where it is created.  After a direction's
moves, every bond family made by that direction (the four legs that one
projector pair produced, see
:func:`~tenax.algorithms._ctm_bond_blocks._bond_gauge_families`) is rotated by a
unitary ``V`` that maps the new tensors onto the input env: ``V`` on
out-legs and ``conj(V)`` on in-legs, so every contracted pair, the energy and
the next moves are unchanged.

Which tensors can serve as the reference matters.  A corner is touched by two
moves per sweep; only after its second move does it match the input env (the
sweep order is left, top, right, bottom, so C1 is final after "top", C2 after
"right", C3 and C4 after "bottom").  Before that it differs from the input by
the truncation of the move still to come, not by a gauge (measured 4e-4 to
2.4e-3 in the corner spectra on the state above, against 2e-15 for a final
tensor).  So ``V`` is found in two stages:

1. Start: one polar factor per family and charge sector of the corner
   overlaps, each corner first turned to a common phase.  A family with a
   leg on a final corner starts from its final corners only (their other
   leg was aligned by an earlier direction, so this is exact where the
   corner has full rank); the first direction's families start from the
   intermediate corners (within the truncation difference of the answer).
2. Refinement: alternating polar factors per family over all tensors that
   are final after this direction (its edge tensors and its final corners),
   each tensor's global phase removed in every round.  It fixes the null
   directions of a rank-deficient corner, which only the edges see, and the
   first direction (measured on the "left" move above: 9e-4 -> 1.2e-13 in
   32 rounds).  Where the start is exact, the first increment is the
   identity and the loop stops.

The rotated tensors then get the move's own phase rule again: a rotated
tensor is close to its input, so the rule picks the same anchor and the same
sign.  At a fixed point the sweep therefore returns its input element by
element.

``V`` is a gauge choice computed from ``stop_gradient`` inputs and applied
as a constant.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

# Chi legs that each direction's 2x2 moves create (``_ctm_tensor_absorb_*``).
_DIRECTION_LABELS = {
    "left": frozenset({"c1_d", "t4_d", "t4_u", "c4_r"}),
    "right": frozenset({"c2_d", "t2_u", "t2_d", "c3_u"}),
    "top": frozenset({"c1_r", "t1_l", "t1_r", "c2_l"}),
    "bottom": frozenset({"c4_u", "t3_r", "t3_l", "c3_l"}),
}

# The sweep order of ``_ctm_tensor_sweep_multisite`` (recipe "2x2").
SWEEP_ORDER = ("left", "top", "right", "bottom")

# Env fields that no later move of the sweep touches, per direction.
_FINAL_FIELDS = {
    "left": frozenset({"T4"}),
    "top": frozenset({"T1", "C1"}),
    "right": frozenset({"T2", "C2"}),
    "bottom": frozenset({"T3", "C3", "C4"}),
}

# Refinement: stop when every family's last increment is within this of the
# identity (Frobenius), or after this many rounds.
_REFINE_TOL = 1e-13
_REFINE_MAX_ROUNDS = 100


def aligns(forward_gauge, recipe) -> bool:
    """Whether a CTM loop with this gauge and recipe runs the aligned sweep.

    The ``"bond_phase"`` gauge is the element-wise path (#841), and the 2x2
    recipe is the one :func:`align_direction` knows the moves of.  Every
    step that must share the loop's fixed point (the forward, the
    stationarity check, the implicit backward) binds the flag through this
    one rule.
    """
    return forward_gauge == "bond_phase" and recipe == "2x2"


# The sweep aligns only where it is needed (#1136 review of the default path):
# a bosonic env (dense or symmetric, #1274) whose kept corner values hold an
# exact pair.  Elsewhere the
# plain bond_phase loop already converges element-wise, and the alignment
# would only move it: a round-off floor near 1e-14, and on a fermionic SU
# state (no pairs) a first direction that starts in the wrong sign basin and
# never converges (0.24 against 1.5e-13 without it).
#: Relative gap below which two neighbouring corner values are a pair.
#: Measured: pairs < 1e-10 (D=3 SU); smallest gap over 80 sweeps of the
#: non-degenerate test states 3.1e-5 (a transient) to 5.7e-3.
_PAIR_GAP = 1e-9
#: Values below this fraction of the largest are a rank-deficient tail
#: (pairs of 1e-16 there are round-off, not a degenerate block).
_PAIR_FLOOR = 1e-8
#: Largest gate gap: below the smallest gap between distinct values that the
#: test states showed (3.1e-5, a transient).  A false pair runs the aligned
#: sweep on a pair-free state, which can stop it converging (see above).
_PAIR_GAP_CAP = 1e-5


def pair_gap_for(conv_tol: float) -> float:
    """The gate's pair gap for a forward that converges to ``conv_tol``.

    A fixed point resolves an exact pair only to its tolerance.  Measured on
    the D=3 Heisenberg SU state (#1275; chi 8 and 16, conv_tol 1e-5 to
    1e-12): the widest in-pair gap is 4 to 12 times ``conv_tol``.  So the gap
    is ``100 * conv_tol``, kept between ``_PAIR_GAP`` (a tight run gates as
    before) and ``_PAIR_GAP_CAP``.
    """
    return float(min(max(100.0 * float(conv_tol), _PAIR_GAP), _PAIR_GAP_CAP))


def align_kwargs(forward_gauge: str | None, recipe: str, conv_tol: float) -> dict:
    """The jitted step's static alignment arguments for one forward.

    ``pair_gap`` is ``None`` when the sweep does not align, so a run that
    never aligns does not trace once per ``conv_tol``.
    """
    on = aligns(forward_gauge, recipe)
    return {"align_projectors": on, "pair_gap": pair_gap_for(conv_tol) if on else None}


def bosonic_envs(envs) -> bool:
    """Static: no C or T of ``envs`` is fermionic.

    Dense and bosonic ``SymmetricTensor`` envs are aligned; :func:`align_direction`
    rotates each charge sector by its own polar factor.  Measured (#1274) on
    a D=3 simple-update Heisenberg state at chi=8, relabelled from U(1) to Z2
    so that its two exact corner pairs lie inside one charge block: the plain
    bond_phase loop did not converge element-wise in 300 sweeps (0.35), the
    aligned one did in 18 (3.7e-13).  The U(1) original, whose pairs are
    split across the +q and -q blocks, converged in 18 sweeps either way.
    A fermionic env is not aligned: on a fermionic SU state the first
    direction starts in the wrong sign basin (0.24 against 1.5e-13 plain;
    #1274 keeps that open).
    """
    from tenax.algorithms._ctm_graded import is_fermionic

    return not any(
        is_fermionic(getattr(e, f))
        for e in envs.values()
        for f in ("C1", "C2", "C3", "C4", "T1", "T2", "T3", "T4")
    )


def has_exact_pair(envs, gap: float = _PAIR_GAP):
    """Traced bool: some corner of ``envs`` has two kept values within
    ``gap`` of each other (relative to its largest), both above
    ``_PAIR_FLOOR``.  Read under ``stop_gradient``: a gauge decision.
    The sweep passes ``gap = pair_gap_for(conv_tol)``."""
    flags = []
    for e in envs.values():
        for f in ("C1", "C2", "C3", "C4"):
            m = jax.lax.stop_gradient(getattr(e, f).todense())
            s = jnp.linalg.svd(m, compute_uv=False)
            s = s / jnp.maximum(s[0], jnp.finfo(s.dtype).tiny)
            pair = (s[:-1] - s[1:] < gap) & (s[1:] > _PAIR_FLOOR)
            flags.append(jnp.any(pair))
    return jnp.any(jnp.stack(flags))


def _apply(blk, axis, M):
    """Contract ``blk``'s ``axis`` with the rows of ``M`` (result in place)."""
    return jnp.moveaxis(jnp.tensordot(blk, M, axes=([axis], [0])), -1, axis)


def _polar(W):
    u, _s, vh = jnp.linalg.svd(W)
    return u @ vh


def _unit(z):
    """``z / |z|``, and 1 where ``z == 0``."""
    a = jnp.abs(z)
    return jnp.where(a > 0, z / jnp.where(a > 0, a, 1.0), 1.0)


def align_direction(envs_new, envs_old, neighbors, direction):
    """Rotate the bonds ``direction`` created in ``envs_new`` onto ``envs_old``.

    ``envs_old`` is the sweep's input env (not the env this direction read:
    a corner that an earlier direction moved is an intermediate there).
    Returns
    ``envs_new`` unchanged when a touched tensor's chi inventory differs from
    the reference (a static check: chi bump, cold start, sector reshuffle),
    where no index-by-index alignment exists.
    """
    from tenax.algorithms._ctm_bond_blocks import (
        _BOND_CHI_LEGS,
        _BOND_LABEL_FIELD,
        _BOND_OUT_LABELS,
        _bond_blocks,
        _bond_gauge_families,
        _bond_leg_signature,
        _bond_rebuild,
        _bond_ref_blocks,
        _index_by_label,
    )
    from tenax.algorithms._ctm_tensor_moves import _phase_fix_normalize_tensor

    labels = _DIRECTION_LABELS[direction]
    coords = tuple(envs_new)
    families = [
        fam
        for fam in _bond_gauge_families(coords, neighbors)
        if all(lab in labels for _c, lab in fam)
    ]
    if not families:
        return envs_new
    fam_of = {leg: fi for fi, fam in enumerate(families) for leg in fam}
    touched = sorted(
        {(c, _BOND_LABEL_FIELD[lab]) for fam in families for c, lab in fam}
    )
    for c, f in touched:
        t_new, t_old = getattr(envs_new[c], f), getattr(envs_old[c], f)
        if t_new.ndim != t_old.ndim:
            return envs_new
        for lab in _BOND_CHI_LEGS[f]:
            if _bond_leg_signature(t_new, lab) != _bond_leg_signature(t_old, lab):
                return envs_new

    tensors = {key: getattr(envs_new[key[0]], key[1]) for key in touched}
    blocks = {key: _bond_blocks(t) for key, t in tensors.items()}
    refs_live = {
        key: _bond_ref_blocks(t, getattr(envs_old[key[0]], key[1]), stop=False)
        for key, t in tensors.items()
    }

    # Static geometry per touched tensor: the (family, axis, is_out) of each
    # of its legs that this direction created.
    geo = {}
    for key in touched:
        c, f = key
        labs = tuple(i.label for i in tensors[key].indices)
        geo[key] = [
            (fam_of[(c, lab)], labs.index(lab), lab in _BOND_OUT_LABELS)
            for lab in _BOND_CHI_LEGS[f]
            if (c, lab) in fam_of
        ]

    dims, sectors = [], []
    for fam in families:
        c0, lab0 = fam[0]
        idx = _index_by_label(tensors[(c0, _BOND_LABEL_FIELD[lab0])], lab0)
        q = getattr(idx, "charges", None)
        charges = (
            np.zeros(idx.dim, np.int64) if q is None else np.asarray(q).astype(np.int64)
        )
        dims.append(idx.dim)
        sectors.append([np.where(charges == qv)[0] for qv in np.unique(charges)])

    def sector_polar(fi, W):
        V = jnp.zeros_like(W)
        for sel in sectors[fi]:
            V = V.at[np.ix_(sel, sel)].set(_polar(W[np.ix_(sel, sel)]))
        return V

    def transform(key, blks, Vs):
        out = []
        for (_bk, _b, pos), blk in zip(blocks[key], blks):
            g = blk
            for fi, ax, is_out in geo[key]:
                M = Vs[fi] if is_out else jnp.conj(Vs[fi])
                g = _apply(g, ax, M[np.ix_(pos[ax], pos[ax])])
            out.append(g)
        return out

    # Static block layout per touched tensor (no arrays: the solver below is a
    # ``custom_vjp`` and must not close over traced values).
    meta = {key: [(bk, pos) for bk, _b, pos in blocks[key]] for key in touched}

    def leg_overlaps(key, blks, rs, fi_only=None):
        """``{fi: P}`` with ``new x_leg M ~ old`` for ``M = polar(P)``, in V form."""
        out = {}
        for fi, ax, is_out in geo[key]:
            if fi_only is not None and fi != fi_only:
                continue
            P = jnp.zeros((dims[fi], dims[fi]), dtype=blks[0].dtype)
            for (bk, pos), blk in zip(meta[key], blks):
                rblk = rs[key].get(bk)
                if rblk is None:
                    continue
                nb = blk.shape[ax]
                x = jnp.moveaxis(blk, ax, -1).reshape(-1, nb)
                y = jnp.moveaxis(rblk, ax, -1).reshape(-1, nb)
                P = P.at[np.ix_(pos[ax], pos[ax])].add(jnp.conj(x.T) @ y)
            out[fi] = P if is_out else jnp.conj(P)
        return out

    def global_phase(key, blks, rs):
        """``conj(<ref, new>) / |.|``: turns ``new`` to the reference's phase."""
        ov = jnp.zeros((), dtype=blks[0].dtype)
        for (bk, _pos), blk in zip(meta[key], blks):
            rblk = rs[key].get(bk)
            if rblk is not None:
                ov = ov + jnp.sum(jnp.conj(rblk) * blk)
        return jnp.conj(_unit(ov))

    final = [key for key in touched if key[1] in _FINAL_FIELDS[direction]]
    final_corners = [key for key in final if key[1].startswith("C")]
    refine = list(range(len(families)))
    edges = final

    def stage1_Vs(xs, rs):
        """Stage 1 below: the start ``Vs0`` from the corner overlaps."""
        # A family with a leg on a final corner starts from that corner: its
        # other leg was aligned by an earlier direction, so one polar factor is
        # exact where the corner has full rank.  The rest (the first
        # direction's, which has no final corner) start from the intermediate
        # corners.
        pinned = {fi for key in final_corners for fi, _ax, _o in geo[key]}

        # Stage 1: corner overlaps, each corner turned to the first one's phase.
        acc = [None] * len(families)
        for key in touched:
            if not key[1].startswith("C"):
                continue
            for fi, P in leg_overlaps(key, xs[key], rs).items():
                if fi in pinned and key not in final_corners:
                    continue
                if acc[fi] is None:
                    acc[fi] = (P, _polar(P))
                else:
                    W, ref_dir = acc[fi]
                    ph = _unit(jnp.trace(jnp.conj(ref_dir.T) @ _polar(P)))
                    acc[fi] = (W + P * jnp.conj(ph), ref_dir)
        Vs0 = [
            jnp.eye(d, dtype=xs[touched[0]][0].dtype)
            if a is None
            else sector_polar(fi, a[0])
            for fi, (a, d) in enumerate(zip(acc, dims))
        ]
        return Vs0

    def solve_Vs(xs, rs):
        """Stage 1 and Stage 2 below, from the blocks ``xs`` and reference ``rs``."""
        Vs0 = stage1_Vs(xs, rs)

        # Stage 2: alternating polar factors on all final tensors.  A final
        # corner alone pins its family only where it has full rank: in a null
        # direction of the corner its polar factor is arbitrary, and only the
        # edges see that.  Where it has full rank the start is exact and the
        # first round's increment is the identity.
        def one_round(Vs):
            delta = jnp.zeros((), dtype=jnp.real(Vs[0]).dtype)
            Vs = list(Vs)
            for fi in refine:
                W = jnp.zeros((dims[fi], dims[fi]), dtype=Vs[fi].dtype)
                for key in edges:
                    cur = transform(key, xs[key], Vs)
                    ph = global_phase(key, cur, rs)
                    for _f, P in leg_overlaps(
                        key, [b * ph for b in cur], rs, fi
                    ).items():
                        W = W + P
                inc = sector_polar(fi, W)
                delta = jnp.maximum(
                    delta, jnp.linalg.norm(inc - jnp.eye(dims[fi], dtype=inc.dtype))
                )
                Vs[fi] = Vs[fi] @ inc
            return Vs, delta

        def cond(state):
            k, _Vs, delta = state
            return (k < _REFINE_MAX_ROUNDS) & (delta > _REFINE_TOL)

        def body(state):
            k, Vs, _delta = state
            Vs, delta = one_round(Vs)
            return k + 1, Vs, delta

        if refine and edges:
            init = (0, Vs0, jnp.asarray(jnp.inf, dtype=jnp.real(Vs0[0]).dtype))
            _k, Vs, _delta = jax.lax.while_loop(cond, body, init)
        else:
            Vs = Vs0
        return Vs

    def stationarity_W(Vs, xs, rs):
        """Every family's overlap ``W`` at ``Vs`` (all families at once)."""
        Ws = []
        for fi in range(len(families)):
            W = jnp.zeros((dims[fi], dims[fi]), dtype=Vs[fi].dtype)
            for key in edges:
                cur = transform(key, xs[key], Vs)
                ph = global_phase(key, cur, rs)
                for _f, P in leg_overlaps(key, [b * ph for b in cur], rs, fi).items():
                    W = W + P
            Ws.append(W)
        return Ws

    # ``V`` is a function of the new tensors and of the reference.  Its
    # derivative is the implicit one of the refinement's stationarity
    # condition (#1275): at the converged ``V`` every family's overlap ``W``
    # (the one ``one_round`` builds) is Hermitian on each charge sector, so
    # ``skew(W) = 0``.  Holding ``V`` constant instead differentiates the
    # projector SVD's in-pair rotation without the rotation that undoes it.
    xs = {key: [b for _bk, b, _pos in blocks[key]] for key in touched}
    rs = refs_live
    # Families that a final tensor sees: only their ``V`` solves the
    # stationarity condition.  Any other family keeps its Stage 1 polar
    # factor, differentiated as a constant.
    seen = sorted({fi for key in edges for fi, _ax, _o in geo[key]})
    is_complex = jnp.iscomplexobj(xs[touched[0]][0])
    if is_complex or not seen:
        # The complex case needs anti-Hermitian generators; not done yet.
        Vs = solve_Vs(jax.lax.stop_gradient(xs), jax.lax.stop_gradient(rs))
        Vs = [jax.lax.stop_gradient(V) for V in Vs]
    else:
        Vs = _implicit_aligned_Vs(solve_Vs, stationarity_W, sectors, seen, xs, rs)

    out = {c: envs_new[c] for c in coords}
    for key in touched:
        c, f = key
        rotated = transform(key, [b for _bk, b, _pos in blocks[key]], Vs)
        new_t = _phase_fix_normalize_tensor(_bond_rebuild(tensors[key], rotated))
        out[c] = out[c]._replace(**{f: new_t})
    return out


#: The implicit derivative of ``V`` is used only where the refinement reached
#: its stationary point: ``max |skew(W)|`` below this fraction of ``max |W|``.
#: Elsewhere ``V`` is differentiated as a constant (the pre-#1275 behaviour).
_STATIONARY_TOL = 1e-8
# A singular value of ``J_theta`` at or below this fraction of the largest
# spans its null space (#1275; measured 2e-17 against a next value of 0.10).
_NULL_RTOL = 1e-10


def _range_adjoint(J, theta_bar):
    """``-(J^T)^+ theta_bar = -(J J^T)^+ J theta_bar``, through ``eigh``.

    The adjoint carries no SVD (see test_linearize_once_adjoint).  The
    squared condition is harmless: off its null space ``J`` is well
    conditioned (singular values 0.1 to 3, #1275).  The null space of the
    Gram matrix is cut at its roundoff floor, ``n * eps`` times its largest
    eigenvalue (times 100), not at ``_NULL_RTOL**2``: forming ``J J^T``
    rounds a null eigenvalue to about ``eps * max(ev)``, and the old cutoff
    ``1e-20 * max(ev)`` inverted it.  Codex on #1308: a rotated spectrum
    ``(0, 0.1, 0.2, 0.5, 1, 3)`` gave an adjoint up to 19 times the
    pseudoinverse one; with this cutoff, 1.6e-13.
    """
    n = J.shape[0]
    ev, Q = jnp.linalg.eigh(J @ J.T)
    rtol = max(_NULL_RTOL**2, 100.0 * n * float(jnp.finfo(ev.dtype).eps))
    null = ev <= rtol * jnp.max(ev)
    ev_inv = jnp.where(null, 0.0, 1.0 / jnp.where(null, 1.0, ev))
    return -(Q * ev_inv[None, :]) @ (Q.T @ (J @ theta_bar))


def _implicit_aligned_Vs(solve, overlaps, sectors, seen, xs, rs):
    """``solve(xs, rs)`` with the implicit derivative of its stationarity.

    ``solve`` returns one orthogonal ``V`` per bond family (real case).  At
    its output, ``overlaps(V, xs, rs)[f]`` is symmetric on every charge
    sector of each family ``f`` in ``seen``.  Write ``V_f(theta) = V_f (rows +
    omega_f(theta))`` with ``omega_f`` skew on each sector, and ``rho`` for
    the skew parts of the overlaps; ``rho(theta, xs, rs) = 0`` at ``theta =
    0`` defines ``V`` as a function of ``xs`` and ``rs``, and

        d theta = -J_theta^{-1} (J_xs d xs + J_rs d rs).

    ``J_theta`` is small (one entry per skew generator, ``chi (chi - 1) / 2``
    per family and sector) and is built densely with ``jacfwd``.  Families
    outside ``seen`` and a ``V`` that is not stationary (see
    ``_STATIONARY_TOL``) are differentiated as constants.

    **A singular ``J_theta`` (#1275).**  The first direction of a sweep has no
    final corner, and its stationarity can leave a joint rotation of its
    families free: ``J_theta`` then has a null space ``N`` (measured: one
    direction, singular value 2e-17, next 0.10).  The output does not depend
    on ``V`` along ``N``, so the cotangent ``theta_bar`` has no part there
    (measured: 0 to 2e-9 of 7), and the adjoint is solved on the range of
    ``J_theta`` only.  A plain solve there returned ``|lam|`` = 3e15 along the
    left null space and an error of 10 in ``u^T J v`` (measured before
    the quarter roots of #1275 D3; it still fails the sweep-Jacobian test).
    """
    gens = []
    for fi in seen:
        rows, cols = [], []
        for sel in sectors[fi]:
            a, b = np.triu_indices(len(sel), k=1)
            rows.extend(np.asarray(sel)[a].tolist())
            cols.extend(np.asarray(sel)[b].tolist())
        gens.append((fi, np.asarray(rows, np.int64), np.asarray(cols, np.int64)))
    n_theta = sum(len(rows) for _fi, rows, _J in gens)
    if n_theta == 0:
        # Every sector of every family seen has dimension one (``chi = 1``, or
        # a symmetric env with one state per sector): ``V`` is a sign per
        # sector, with no continuous rotation to differentiate.  It is a
        # constant, as on main; the solve below would reduce an empty array.
        Vs = solve(jax.lax.stop_gradient(xs), jax.lax.stop_gradient(rs))
        return [jax.lax.stop_gradient(V) for V in Vs]

    def rho(theta, Vs, xs, rs):
        Vth, k = list(Vs), 0
        for fi, rows, cols in gens:
            th = theta[k : k + len(rows)]
            k += len(rows)
            om = jnp.zeros_like(Vs[fi]).at[rows, cols].set(th).at[cols, rows].set(-th)
            Vth[fi] = Vs[fi] + Vs[fi] @ om
        Ws = overlaps(Vth, xs, rs)
        return jnp.concatenate(
            [Ws[fi][rows, cols] - Ws[fi][cols, rows] for fi, rows, cols in gens]
        )

    @jax.custom_vjp
    def aligned(xs, rs):
        return solve(xs, rs)

    def fwd(xs, rs):
        Vs = solve(xs, rs)
        return Vs, (Vs, xs, rs)

    def bwd(res, Vbar):
        Vs, xs, rs = res
        dtype = Vs[0].dtype
        theta0 = jnp.zeros((n_theta,), dtype)
        theta_bar = jnp.concatenate(
            [
                (Vs[fi].T @ Vbar[fi])[rows, cols] - (Vs[fi].T @ Vbar[fi])[cols, rows]
                for fi, rows, cols in gens
            ]
        )
        J_theta = jax.jacfwd(rho)(theta0, Vs, xs, rs)
        lam = _range_adjoint(J_theta, theta_bar)
        r0, vjp = jax.vjp(lambda x, r: rho(theta0, Vs, x, r), xs, rs)
        scale = jnp.max(jnp.stack([jnp.max(jnp.abs(W)) for W in overlaps(Vs, xs, rs)]))
        ok = (jnp.max(jnp.abs(r0)) <= _STATIONARY_TOL * scale) & jnp.all(
            jnp.isfinite(lam)
        )
        lam = jnp.where(ok, lam, 0.0)
        xs_bar, rs_bar = vjp(lam)
        return xs_bar, rs_bar

    aligned.defvjp(fwd, bwd)
    return aligned(xs, rs)
