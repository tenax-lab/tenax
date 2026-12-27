"""Standard CTM with Tensor protocol — sweep loop, convergence, and main entry points."""

from __future__ import annotations

import math
import numbers

__all__ = [
    "CHECKERBOARD_NEIGHBORS",
    "Coord",
    "SINGLE_SITE_NEIGHBORS",
    "_DIRECTION_MOVES",
    "_DIRECTION_MOVES_2X2",
    "_corner_singular_values",
    "_ctm_sv_diff",
    "_ctm_tensor_multisite",
    "_ctm_tensor_sweep",
    "_ctm_tensor_sweep_multisite",
    "_ctm_tensor_sweep_paired",
    "_normalize_tensor",
    "_renormalize_tensor_env",
    "ctm_multisite",
    "make_neighbors",
    "ctm_tensor",
    "ctm_tensor_2site",
    "ctm_hold_test",
    "CTMConvergenceInfo",
]

import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms import _ctm_eager_jit as _ej
from tenax.algorithms._ctm_c4v_charges import _dual, _is_charged_c4v, _pairs
from tenax.algorithms._ctm_hold import (
    DEFAULT_HOLD_DIRECTIONS,
    DEFAULT_HOLD_EXTENSION,
    DEFAULT_HOLD_NOISE_FLOOR,
    DEFAULT_HOLD_PERTURBATION,
    DEFAULT_HOLD_SWEEPS,
    HoldResult,
    hold_test,
)
from tenax.algorithms._ctm_projector_align import (
    _PAIR_GAP,
    SWEEP_ORDER,
    align_direction,
    bosonic_envs,
    has_exact_pair,
)
from tenax.algorithms._ctm_tensor_init import (
    CTMTensorEnv,
    _build_double_layer_tensor,
    initialize_ctm_tensor_env,
)
from tenax.algorithms._ctm_tensor_moves import (
    _compute_plaquette_projector_pair,
    _ctm_tensor_absorb_bottom_2plaq,
    _ctm_tensor_absorb_left_2plaq,
    _ctm_tensor_absorb_right_2plaq,
    _ctm_tensor_absorb_top_2plaq,
    _ctm_tensor_move_bottom,
    _ctm_tensor_move_bottom_2x2,
    _ctm_tensor_move_left,
    _ctm_tensor_move_left_2x2,
    _ctm_tensor_move_right,
    _ctm_tensor_move_right_2x2,
    _ctm_tensor_move_top,
    _ctm_tensor_move_top_2x2,
    _normalize_by_max_abs,
)
from tenax.algorithms._ctm_tensor_paired_moves import (
    _ctm_tensor_move_horizontal,
    _ctm_tensor_move_vertical,
)
from tenax.core.lattice import Lattice
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor
from tenax.linalg import _dense_svd

# ------------------------------------------------------------------ #
# Sweep + renormalize                                                  #
# ------------------------------------------------------------------ #


def _normalize_tensor(T: Tensor) -> Tensor:
    """Normalize tensor by max abs value, matching dense CTM convention.

    Uses polymorphic ``max_abs()`` and scalar division so that
    SymmetricTensor stays block-sparse without a dense round-trip.  The
    gradient is that of a smooth norm, not of ``max``; see
    :func:`tenax.algorithms._ctm_tensor_moves._max_abs_scale`.
    """
    return _normalize_by_max_abs(T)


def _renormalize_tensor_env(env: CTMTensorEnv) -> CTMTensorEnv:
    """Normalize all environment tensors to prevent exponential growth."""
    return CTMTensorEnv(
        C1=_normalize_tensor(env.C1),
        C2=_normalize_tensor(env.C2),
        C3=_normalize_tensor(env.C3),
        C4=_normalize_tensor(env.C4),
        T1=_normalize_tensor(env.T1),
        T2=_normalize_tensor(env.T2),
        T3=_normalize_tensor(env.T3),
        T4=_normalize_tensor(env.T4),
    )


def _refuse_fermionic_1x1(a: Tensor, where: str) -> None:
    """The ``"1x1"`` recipe and the paired moves fuse chi and D² legs
    sign-free and are not on the graded path (#1035, design §5 step 4); a
    fermionic double layer would get hard-core-boson signs there."""
    from tenax.algorithms._ctm_graded import is_fermionic

    if is_fermionic(a):
        raise NotImplementedError(
            f"{where}: fermionic tensors need recipe='2x2' (the graded Tensor "
            "CTM); the 1x1 recipe and the paired moves are sign-free"
        )


def _ctm_tensor_sweep(
    env: CTMTensorEnv,
    a: Tensor,
    chi: int,
    renormalize: bool,
    projector_method: str = "svd",
    projector_backward: str = "auto",
) -> tuple[CTMTensorEnv, float]:
    """One full CTM sweep: left, top, right, bottom (variPEPS order) + optional renormalize.

    For SymmetricTensor inputs, derives ``base_charges`` from the double-layer
    ``a`` and threads them into each projector via the move functions.  This
    matches the multisite path (``_ctm_tensor_sweep_multisite``) and ensures
    the ε_T measurement reflects the same per-sector allocation the auto-χ
    bump will apply when padding the env (PR #433 codex review on
    ``ipeps_optimize.py:1007``).

    Returns:
        ``(env, max_eps)`` where ``max_eps`` is the maximum per-move truncation
        error across the four directional moves in this sweep.
    """
    _refuse_fermionic_1x1(a, "_ctm_tensor_sweep")
    base_charges = _get_base_charges(a)
    env, eps_left = _ctm_tensor_move_left(
        env,
        env,
        a,
        chi,
        projector_method,
        base_charges=base_charges,
        projector_backward=projector_backward,
    )
    env, eps_top = _ctm_tensor_move_top(
        env,
        env,
        a,
        chi,
        projector_method,
        base_charges=base_charges,
        projector_backward=projector_backward,
    )
    env, eps_right = _ctm_tensor_move_right(
        env,
        env,
        a,
        chi,
        projector_method,
        base_charges=base_charges,
        projector_backward=projector_backward,
    )
    env, eps_bottom = _ctm_tensor_move_bottom(
        env,
        env,
        a,
        chi,
        projector_method,
        base_charges=base_charges,
        projector_backward=projector_backward,
    )
    if renormalize:
        env = _renormalize_tensor_env(env)
    # Moves return eps as a (traced) array so the jitted multisite path stays
    # jit-safe; this eager single-site sweep converts to a Python float here.
    max_eps = max(float(eps_left), float(eps_top), float(eps_right), float(eps_bottom))
    return env, max_eps


def _ctm_tensor_sweep_paired(
    env: CTMTensorEnv,
    a: Tensor,
    chi: int,
    renormalize: bool,
    projector_method: str = "svd",
    projector_backward: str = "auto",
) -> tuple[CTMTensorEnv, float]:
    """One full CTM sweep using paired moves: horizontal then vertical.

    Uses 2x2 enlarged corners for projector computation, ensuring
    consistent charge-sector distributions across sweeps for
    SymmetricTensor inputs.

    Returns:
        ``(env, max_eps)`` where ``max_eps`` is the maximum per-move truncation
        error across the two paired moves in this sweep.
    """
    _refuse_fermionic_1x1(a, "_ctm_tensor_sweep_paired")
    env, eps_horiz = _ctm_tensor_move_horizontal(
        env, env, a, chi, projector_method, projector_backward=projector_backward
    )
    env, eps_vert = _ctm_tensor_move_vertical(
        env, env, a, chi, projector_method, projector_backward=projector_backward
    )
    if renormalize:
        env = _renormalize_tensor_env(env)
    max_eps = max(eps_horiz, eps_vert)
    return env, max_eps


# ------------------------------------------------------------------ #
# Neighbor maps for unit cell topologies                              #
# ------------------------------------------------------------------ #

Coord = tuple[int, int]

SINGLE_SITE_NEIGHBORS: dict[Coord, dict[str, Coord]] = {
    (0, 0): {"left": (0, 0), "right": (0, 0), "top": (0, 0), "bottom": (0, 0)},
}

CHECKERBOARD_NEIGHBORS: dict[Coord, dict[str, Coord]] = {
    (0, 0): {"left": (1, 0), "right": (1, 0), "top": (1, 0), "bottom": (1, 0)},
    (1, 0): {"left": (0, 0), "right": (0, 0), "top": (0, 0), "bottom": (0, 0)},
}


def make_neighbors(nx: int, ny: int) -> dict[Coord, dict[str, Coord]]:
    """Build periodic neighbor map for an nx * ny unit cell.

    Coordinates are (x, y) with periodic boundary conditions.
    """
    neighbors: dict[Coord, dict[str, Coord]] = {}
    for x in range(nx):
        for y in range(ny):
            neighbors[(x, y)] = {
                "left": ((x - 1) % nx, y),
                "right": ((x + 1) % nx, y),
                "top": (x, (y - 1) % ny),
                "bottom": (x, (y + 1) % ny),
            }
    return neighbors


_DIRECTION_MOVES = [
    ("left", _ctm_tensor_move_left),
    ("top", _ctm_tensor_move_top),
    ("right", _ctm_tensor_move_right),
    ("bottom", _ctm_tensor_move_bottom),
]


# 2x2 plaquette moves take the same plaquette layout in every direction:
# (TL=s, TR=s.right, BL=s.bottom, BR=s.right.bottom).  The "direction" is
# encoded inside the move via :func:`_compute_2x2_projector`, which selects
# which seam (left/right/top/bottom) the projector pair compresses.  This
# matches variPEPS's ``do_*_absorption`` workhorses, where each direction's
# plaquette is anchored at the cell whose env is being updated and uses the
# 4 sites at offsets {(0,0), (1,0), (0,1), (1,1)} relative to that anchor.
_DIRECTION_MOVES_2X2 = [
    ("left", _ctm_tensor_move_left_2x2),
    ("top", _ctm_tensor_move_top_2x2),
    ("right", _ctm_tensor_move_right_2x2),
    ("bottom", _ctm_tensor_move_bottom_2x2),
]


def _get_base_charges(a: Tensor):
    """Extract base charges from a double-layer tensor for projector stabilization."""
    if not isinstance(a, SymmetricTensor):
        return None
    import numpy as _np

    u2_pos = a.labels().index("u2")
    charges = _np.asarray(a.indices[u2_pos].charges, dtype=_np.int32)
    if _np.all(charges == 0):
        return None
    return charges


def _seam_chi_charges(
    envs: dict[Coord, CTMTensorEnv],
    neighbors: dict[Coord, dict[str, Coord]],
    anchor: Coord,
    direction: str,
    chi: int,
) -> np.ndarray | None:
    """Charges of the env leg that the projector anchored at ``anchor`` rewrites.

    The 2x2 sweep writes each projector's ``chi_new`` into the env of the cell
    on the far side of the absorbed column/row (phase 2 of
    :func:`_ctm_tensor_sweep_multisite` and the ``_ctm_tensor_absorb_*_2plaq``
    helpers): its ``"curr"`` use lands on

    * left:   ``T4[anchor.right].t4_u``
    * right:  ``T2[anchor].t2_d``
    * top:    ``T1[anchor.bottom].t1_r``
    * bottom: ``T3[anchor].t3_l``

    The traced SVD inherits its per-sector counts from this leg (#929).  The
    enlarged corners only carry the *absorbed* cell's leg, which on a
    checkerboard is the other sublattice's bond (#1035 Task 3).  Returns
    ``None`` for a dense env or a leg that is not ``chi`` wide.
    """
    cell, field, label = {
        "left": (neighbors[anchor]["right"], "T4", "t4_u"),
        "right": (anchor, "T2", "t2_d"),
        "top": (neighbors[anchor]["bottom"], "T1", "t1_r"),
        "bottom": (anchor, "T3", "t3_l"),
    }[direction]
    t = getattr(envs[cell], field)
    if not isinstance(t, SymmetricTensor):
        return None
    labels = t.labels()
    if label not in labels:
        return None
    idx = t.indices[labels.index(label)]
    if idx.dim != chi:
        return None
    return np.asarray(idx.charges, dtype=np.int32)


def _sort_coords_for_direction(coords: list[Coord], direction: str) -> list[Coord]:
    """Sort coordinates for correct cascading order in a CTM direction move.

    Following Corboz et al. PRB 84, 041108(R) (2011):
    - Left move absorbs from the left, so process columns left-to-right
      (increasing x) so updated environments cascade rightward.
    - Right move: process right-to-left (decreasing x).
    - Top move: process top-to-bottom (increasing y).
    - Bottom move: process bottom-to-top (decreasing y).

    Within each column/row, the perpendicular coordinate is sorted in
    natural order.
    """
    if direction == "left":
        return sorted(coords, key=lambda c: (c[0], c[1]))
    elif direction == "right":
        return sorted(coords, key=lambda c: (-c[0], c[1]))
    elif direction == "top":
        return sorted(coords, key=lambda c: (c[1], c[0]))
    elif direction == "bottom":
        return sorted(coords, key=lambda c: (-c[1], c[0]))
    return sorted(coords)


def _ctm_tensor_sweep_multisite(
    envs: dict[Coord, CTMTensorEnv],
    double_layers: dict[Coord, Tensor],
    neighbors: dict[Coord, dict[str, Coord]],
    chi: int,
    renormalize: bool,
    projector_method: str = "svd",
    projector_backward: str = "auto",
    recipe: str = "2x2",
    device_mesh=None,
    chunk_size: int | None = None,
    align_projectors: bool = False,
    pair_gap: float | None = None,
) -> tuple[dict[Coord, CTMTensorEnv], jax.Array, jax.Array]:
    """One full multisite CTM sweep over all sites and directions.

    Args:
        envs:           Per-coord environments to update.
        double_layers:  Per-coord double-layer tensors.
        neighbors:      Per-coord direction → neighbor coord map.
        chi:            Target environment bond dimension.
        renormalize:    Renormalize env tensors after each sweep.
        projector_method:  ``"svd"`` (Fishman, default), ``"eigh"``, or ``"qr"``.
                        Only consulted on the 1x1 path; the 2x2 path always
                        uses Fishman SVD via :func:`_compute_2x2_projector`.
        projector_backward:  ``"flow"`` lets the 2x2 plaquette projectors'
                        ``dP/dA`` reach the gradient; every other value
                        (including the ``"auto"`` default) freezes them as
                        ``stop_gradient`` constants, which is the pre-#983
                        behaviour.  On the 1x1 path it selects the eigh
                        backward as before.
        recipe:         ``"2x2"`` (default) — use the 2x2 plaquette projector
                        of :func:`_ctm_tensor_move_*_2x2` (matches variPEPS's
                        ``do_*_absorption`` workhorses).
                        ``"1x1"`` — use the legacy 1x1 (single-site enlarged
                        corner) projector pair.  Available for backward
                        compatibility / regression bisection.
        align_projectors:  ``recipe="2x2"`` only.  After each direction,
                        rotate the bonds it created onto ``envs`` (one
                        polar factor per bond family; see
                        :mod:`tenax.algorithms._ctm_projector_align`), so a
                        state with degenerate corner values has an
                        element-wise fixed point (#1136).  A gauge choice:
                        the energy and every RDM are unchanged.  Acts only
                        on a dense env whose input corners hold an exact
                        pair of kept values; any other sweep is the plain
                        one, bit for bit.
        pair_gap:       Relative gap below which two corner values are an
                        exact pair; the forward passes
                        ``pair_gap_for(conv_tol)`` (#1275).  ``None`` means
                        the fixed ``_PAIR_GAP``.

    Returns:
        ``(envs, max_eps, max_smallest_S)`` — updated per-coord env dict,
        the max truncation error across all moves (drives end-of-outer-step
        ``chi_auto_bump``; Issue #474), and the max ``norm_smallest_S``
        across all projector SVDs (drives in-CTM χ-bump; Issue #492).
        ``max_smallest_S`` is 0.0 on the 1x1 path (not yet tracked there).
    """
    # Extract base charges from any double-layer tensor for projector stabilization
    base_charges = None
    for a in double_layers.values():
        base_charges = _get_base_charges(a)
        if base_charges is not None:
            break

    # Shallow-copy so callers that saved a reference to the input dict
    # (e.g. ``envs_old = envs`` for sigma gauge) still see the pre-sweep
    # environments.  Only the dict is copied; env objects are not cloned.
    envs = dict(envs)

    all_coords = list(envs.keys())
    max_eps = jnp.asarray(0.0)
    max_smallest_S = jnp.asarray(0.0)

    # GSPMD: when a device mesh is supplied, re-shard the absorbed double-layer
    # ``a`` onto its surviving-leg layout for the move's direction so the
    # dominant χ²·D⁶ absorption intermediate stays at ≈1/N per device.
    # ``with_sharding_constraint`` is a pure layout hint (never changes
    # numerics), so the flag-off path below is a literal no-op identical to
    # the single-device code.  Hoisted here so it is available to both the
    # 1x1 and 2x2 branches.
    if device_mesh is not None:
        from tenax.algorithms.ctm_sharding import (
            constrain_double_layer_for_move,
        )

        def _shard_a(a, direction):
            return constrain_double_layer_for_move(a, direction, device_mesh)
    else:

        def _shard_a(a, direction):
            return a

    if recipe == "1x1":
        for a in double_layers.values():
            _refuse_fermionic_1x1(a, "_ctm_tensor_sweep_multisite(recipe='1x1')")
        for direction, move_fn in _DIRECTION_MOVES:
            for coord in _sort_coords_for_direction(all_coords, direction):
                nb = neighbors[coord][direction]
                envs[coord], eps_t = move_fn(
                    envs[coord],
                    envs[nb],
                    _shard_a(double_layers[nb], direction),
                    chi,
                    projector_method,
                    base_charges=base_charges,
                    projector_backward=projector_backward,
                    chunk_size=chunk_size,
                )
                max_eps = jnp.maximum(max_eps, jnp.asarray(eps_t))
    elif recipe == "2x2":
        # (The _shard_a closure is now defined above, shared with 1x1.)

        # variPEPS-style 2-plaquette absorption: for each direction, two
        # phases.
        #
        # Phase 1: compute projector pair (P_top, P_bot) per cell, anchored
        # at that cell, with direction-specific seam.  Each plaquette is
        # ``s_anchor, neighbors[s_anchor]["right"],
        # neighbors[s_anchor]["bottom"],
        # neighbors[neighbors[s_anchor]["right"]]["bottom"]``.
        #
        # Phase 2: for each cell ``s_dst`` whose env is being updated, the
        # absorption uses TWO plaquettes:
        #
        #   - LEFT:  s_src = neighbors[s_dst]["left"];
        #            "above" plaquette anchored at neighbors[s_src]["top"];
        #            "current" plaquette anchored at s_src.
        #   - RIGHT: s_src = neighbors[s_dst]["right"];
        #            "above" anchored at neighbors[s_above_TL]["top"]
        #            where the plaquette geometry covers s_src on the
        #            right column — see _ctm_tensor_absorb_right_2plaq.
        #   - TOP:   s_src = neighbors[s_dst]["top"];
        #            "left" plaquette anchored at neighbors[s_src]["left"];
        #            "current" plaquette anchored at s_src.
        #   - BOTTOM:s_src = neighbors[s_dst]["bottom"];
        #            "left" anchored at neighbors[s_src]["left"];
        #            "current" anchored at s_src.
        #
        # Each direction draws projectors from the cell whose env tensors
        # are being absorbed, so projectors and env tensors come from the
        # same snapshot of ``envs`` taken at the start of the direction's
        # phase 1.  Without this snapshot, cells processed later in the
        # direction would see partially-updated env tensors used to build
        # the plaquette (a stale-projector vs fresh-absorbed inconsistency
        # known to destabilise multisite CTM convergence).
        # The alignment reference is the sweep's input: a corner is final
        # only after its second move, and must match the input then.
        envs_start = dict(envs)
        # Only a bosonic env (dense or symmetric, #1274) with an exact corner
        # pair is aligned; every other state runs the plain sweep.  "Exact" is
        # relative to the forward's tolerance (``pair_gap_for(conv_tol)``).
        # One decision per sweep, from its input.
        align_now = align_projectors and bosonic_envs(envs)
        # The covariant projector (D1/D3) exists for dense envs only: a
        # SymmetricTensor plaquette dispatches to the block-sparse projector,
        # which takes no ``covariant_pairs``.  There both branches of the
        # ``lax.cond`` below would be the plain projector, and the #1098
        # layout probe, which records the symmetric cut from inside the
        # projector, would leak its record out of the cond's trace.  So a
        # symmetric env is aligned (D2 differentiates its V) with the plain
        # projector, as on main.
        covariant_now = align_now and not any(
            isinstance(getattr(e, f), SymmetricTensor)
            for e in envs.values()
            for f in ("C1", "C2", "C3", "C4", "T1", "T2", "T3", "T4")
        )
        if align_now:
            pair = has_exact_pair(
                envs_start, _PAIR_GAP if pair_gap is None else pair_gap
            )
        # ``SWEEP_ORDER`` is the order ``align_direction`` relies on.
        for direction in SWEEP_ORDER:
            envs_old = dict(envs)
            # Phase 1: precompute projector pairs anchored at every cell.
            # ``_compute_plaquette_projector_pair`` returns
            # ``(P_top, P_bot, eps_T, smallest_S)`` (Issues #474 / #492).
            # Strip the scalars here and track running aggregates across
            # all (direction × cell) computations.  ``max_eps`` drives the
            # end-of-outer-step ``chi_auto_bump``; ``max_smallest_S``
            # drives the in-CTM χ-bump (bump when ANY direction's normalized
            # smallest kept SV exceeds the threshold — variPEPS semantics).
            projectors: dict[Coord, tuple] = {}
            for s_anchor in all_coords:
                s_TR = neighbors[s_anchor]["right"]
                s_BL = neighbors[s_anchor]["bottom"]
                s_BR = neighbors[s_TR]["bottom"]
                plaq_args = (
                    envs_old[s_anchor],
                    envs_old[s_TR],
                    envs_old[s_BL],
                    envs_old[s_BR],
                    double_layers[s_anchor],
                    double_layers[s_TR],
                    double_layers[s_BL],
                    double_layers[s_BR],
                    chi,
                    direction,
                )
                plaq_kw = dict(
                    base_charges=base_charges,
                    projector_backward=projector_backward,
                    incoming_chi_charges=_seam_chi_charges(
                        envs_old, neighbors, s_anchor, direction, chi
                    ),
                )

                def _plaq(covariant, args=plaq_args, kw=plaq_kw):
                    return _compute_plaquette_projector_pair(
                        *args, covariant_pairs=covariant, **kw
                    )

                if covariant_now:
                    # An aligned sweep differentiates the alignment, so its
                    # projector reads the halves through the roots and
                    # drops the new bond's rotation from the backward
                    # (#1275).  The branch sits around the whole call: a
                    # sweep without pairs must stay bit-identical to the
                    # plain one (#1136), and a branch inside the projector
                    # moved it by 2.6e-14.
                    P_top, P_bot, eps_T_plaq, smallest_S_plaq = jax.lax.cond(
                        pair,
                        lambda: _plaq(True),
                        lambda: _plaq(None),
                    )
                else:
                    P_top, P_bot, eps_T_plaq, smallest_S_plaq = _plaq(None)
                projectors[s_anchor] = (P_top, P_bot)
                max_eps = jnp.maximum(max_eps, jnp.asarray(eps_T_plaq))
                max_smallest_S = jnp.maximum(
                    max_smallest_S, jnp.asarray(smallest_S_plaq)
                )

            # Phase 2: absorb per cell using TWO plaquettes' projectors.
            new_envs: dict[Coord, CTMTensorEnv] = {}
            for s_dst in _sort_coords_for_direction(all_coords, direction):
                if direction == "left":
                    # Source cell whose column is absorbed and projectors
                    # are sourced from.  variPEPS writes (new C1, T4, C4)
                    # of cell ``(x, y+1)`` from the absorbed column at
                    # ``(x, y)``.  In Tenax terms, env at ``s_dst`` has a
                    # left edge that bounds against ``s_src`` on its left,
                    # and the pre-projection column is at ``s_src``.
                    s_src = neighbors[s_dst]["left"]
                    s_above_anchor = neighbors[s_src]["top"]
                    P_top_above, P_bot_above = projectors[s_above_anchor]
                    P_top_curr, P_bot_curr = projectors[s_src]
                    C1_new, T4_new, C4_new = _ej.call(
                        _ctm_tensor_absorb_left_2plaq,
                        envs_old[s_src],
                        _shard_a(double_layers[s_src], "left"),
                        P_top_above,
                        P_bot_above,
                        P_top_curr,
                        P_bot_curr,
                    )
                    new_envs[s_dst] = envs_old[s_dst]._replace(
                        C1=C1_new, T4=T4_new, C4=C4_new
                    )
                elif direction == "right":
                    # Mirror of LEFT: source cell is to the RIGHT of dst.
                    # Plaquettes that compress the seam between ``s_src``
                    # and ``s_dst`` are anchored at the cell whose
                    # plaquette includes both as the LEFT and RIGHT
                    # columns.  For the RIGHT direction with the same
                    # plaquette geometry as LEFT (TL=anchor,
                    # TR=anchor.right, BL=anchor.bottom, BR=TR.bottom),
                    # the plaquette anchored at ``neighbors[s_dst]["top"]``
                    # has TR = neighbors[s_dst]["top"].right = s_src.top
                    # (and we want the RIGHT-column seam of that plaquette,
                    # which compresses the seam between TR and BR =
                    # between s_src.top and s_src).  The "current"
                    # plaquette anchored at ``s_dst`` similarly compresses
                    # the seam between TR=s_src and BR=s_src.bottom.
                    s_src = neighbors[s_dst]["right"]
                    s_above_anchor = neighbors[s_dst]["top"]
                    P_top_above, P_bot_above = projectors[s_above_anchor]
                    P_top_curr, P_bot_curr = projectors[s_dst]
                    C2_new, T2_new, C3_new = _ej.call(
                        _ctm_tensor_absorb_right_2plaq,
                        envs_old[s_src],
                        _shard_a(double_layers[s_src], "right"),
                        P_top_above,
                        P_bot_above,
                        P_top_curr,
                        P_bot_curr,
                    )
                    new_envs[s_dst] = envs_old[s_dst]._replace(
                        C2=C2_new, T2=T2_new, C3=C3_new
                    )
                elif direction == "top":
                    s_src = neighbors[s_dst]["top"]
                    s_left_anchor = neighbors[s_src]["left"]
                    P_top_left, P_bot_left = projectors[s_left_anchor]
                    P_top_curr, P_bot_curr = projectors[s_src]
                    C1_new, T1_new, C2_new = _ej.call(
                        _ctm_tensor_absorb_top_2plaq,
                        envs_old[s_src],
                        _shard_a(double_layers[s_src], "top"),
                        P_top_left,
                        P_bot_left,
                        P_top_curr,
                        P_bot_curr,
                    )
                    new_envs[s_dst] = envs_old[s_dst]._replace(
                        C1=C1_new, T1=T1_new, C2=C2_new
                    )
                else:  # direction == "bottom"
                    # Mirror of TOP: same geometry as TOP, but the seam
                    # being compressed is the BOTTOM row of the plaquette.
                    # Plaquette anchored at neighbors[s_dst]["left"] has
                    # BL = s_dst.left.bottom and BR = s_dst.bottom = s_src;
                    # cutting the BOTTOM row gives the seam between BL and
                    # BR.  The "current" plaquette anchored at s_dst has
                    # BL = s_src and BR = s_src.right; cutting BOTTOM row
                    # gives the seam between s_src and s_src.right.
                    s_src = neighbors[s_dst]["bottom"]
                    s_left_anchor = neighbors[s_dst]["left"]
                    P_top_left, P_bot_left = projectors[s_left_anchor]
                    P_top_curr, P_bot_curr = projectors[s_dst]
                    C4_new, T3_new, C3_new = _ej.call(
                        _ctm_tensor_absorb_bottom_2plaq,
                        envs_old[s_src],
                        _shard_a(double_layers[s_src], "bottom"),
                        P_top_left,
                        P_bot_left,
                        P_top_curr,
                        P_bot_curr,
                    )
                    new_envs[s_dst] = envs_old[s_dst]._replace(
                        C4=C4_new, T3=T3_new, C3=C3_new
                    )
            if align_now:
                new_envs = jax.lax.cond(
                    pair,
                    lambda ne, d=direction: align_direction(
                        ne, envs_start, neighbors, d
                    ),
                    lambda ne: ne,
                    new_envs,
                )
            envs = new_envs
    else:
        raise ValueError(f"Unknown CTM recipe {recipe!r}: expected '1x1' or '2x2'.")
    if renormalize:
        envs = {c: _renormalize_tensor_env(e) for c, e in envs.items()}
    return envs, max_eps, max_smallest_S


# ------------------------------------------------------------------ #
# Main entry: convergence loop                                         #
# ------------------------------------------------------------------ #


def _ctm_sv_diff(
    sv_new: jax.Array, sv_old: jax.Array, max_rank: int | None = None
) -> jax.Array:
    """Compute max absolute difference between normalized singular value vectors.

    On direction-dependent (asymmetric-bond) states the corner block
    structure fills out empty charge sectors during CTM warmup, so the
    concatenated per-sector SV vector can have a different length from one
    iteration to the next (#670).  Zero-pad the shorter vector to the common
    length: newly-appearing singular values then register as a nonzero diff,
    which correctly reports the env as *not yet converged* while it is still
    changing shape.  Once the block structure stabilises the lengths match
    and the diff reduces to the usual element-wise comparison.

    **Returns ``inf`` when the comparison cannot mean anything (#898).**
    Normalising by the sum is what makes this comparable across sweeps under
    ``renormalize`` -- the absolute corner scale is meaningless by design --
    but it also means a **rank-1** spectrum normalises to ``[1, 0, ..., 0]``
    *whatever* the environment is doing.  Two completely different
    environments then compare equal to within an ulp, so every loop that tests
    this against ``conv_tol`` certifies a collapsed environment as converged:
    measured, the returned energy was bit-identical at ``max_iter``
    60/120/300/400/800, ``conv_tol`` 1e-9/1e-12/1e-14 and ``chi`` 8/12/24/48,
    while sitting 8.8e-3 above the fixed point the same loop reaches by sweep
    41.

    ``inf`` is the honest value rather than a sentinel: on a rank-1 corner the
    true difference between the two environments is *unbounded*, because the
    spectrum carries no information about them.  Reporting it here rather than
    at the nine separate call sites is deliberate -- every one of them already
    compares against ``conv_tol``, so they all fail closed with no change, and
    a future tenth loop inherits the guard instead of re-acquiring the bug.
    """
    # ``jnp.where``, not a Python ``if``, so the criterion stays traceable:
    # until 0.9.3 ``ctm`` and ``ctm_2site`` ran it inside ``jax.lax.while_loop``
    # (``ipeps_ctm_convergence``), where the predicate is a tracer and
    # branching on it raises TracerBoolConversionError.  Both arms are cheap,
    # so evaluating them unconditionally costs nothing.
    blind = _spectrum_is_uninformative(
        sv_new, max_rank=max_rank
    ) | _spectrum_is_uninformative(sv_old, max_rank=max_rank)
    n = max(sv_new.shape[0], sv_old.shape[0])
    if n == 0:
        # Both empty: a ``SymmetricTensor`` corner with no populated blocks
        # returns an empty spectrum, and if that persists across sweeps the
        # reduction below raises on an empty array *before* the ``jnp.where``
        # can return the fail-closed value (#903 review).  Shapes are static,
        # so this branch is safe under tracing.
        return jnp.asarray(jnp.inf)
    sv_new = jnp.pad(sv_new, (0, n - sv_new.shape[0]))
    sv_old = jnp.pad(sv_old, (0, n - sv_old.shape[0]))
    sv1 = sv_new / (jnp.sum(sv_new) + 1e-15)
    sv2 = sv_old / (jnp.sum(sv_old) + 1e-15)
    diff = jnp.max(jnp.abs(sv1 - sv2))
    return jnp.where(blind, jnp.inf, diff)


#: Relative singular-value cutoff for the rank test, matching
#: ``_ctm_diagnostics.ctm_corner_rank`` so the convergence detector and the
#: collapse detector cannot disagree about the same corner.
_RANK_TOL = 1e-10


def _max_virtual_bond_dim(t) -> int:
    """Largest virtual bond dimension, over **all** virtual legs.

    Reading ``indices[0]`` alone -- which this did until #903's review caught it
    -- is wrong for anisotropic states.  A chain embedding with
    ``(u, d, l, r) = (1, 1, 4, 4)`` reports ``1`` purely because the first leg
    is trivial, the call sites then pass ``max_rank=1``, and every positive
    rank-one corner is accepted as informative while the horizontal bonds still
    carry correlations.  That silently restores the premature-convergence defect
    this whole change exists to remove -- a *wrong* bound is worse than a
    missing one, because a missing one fails closed.

    The rank-one exemption belongs only to states whose virtual dimensions are
    **all** one, so the maximum is the quantity to take: it is 1 exactly when
    every virtual leg is 1.

    Physical legs are excluded by label, so this is correct for a site tensor
    ``(u, d, l, r, phys)`` and for a double layer, which has no physical leg.
    """
    idx = getattr(t, "indices", None)
    if idx is None:
        shape = tuple(t.shape)
        dims = list(shape[:4]) if len(shape) >= 4 else list(shape)
        return max(int(d) for d in dims) if dims else 1
    labels = tuple(t.labels()) if hasattr(t, "labels") else ()
    dims = [
        int(ix.dim)
        for k, ix in enumerate(idx)
        if not (k < len(labels) and str(labels[k]).startswith("phys"))
    ]
    return max(dims) if dims else 1


def _forced_corner_rank(bond_dim: int) -> int:
    """The rank the *state* holds a corner to, as opposed to a collapse.

    **``chi`` is deliberately not an argument.**  The first version of this took
    ``min(chi, bond_dim)``, reasoning that rank 1 says nothing about collapse
    whenever rank 1 was all that was on offer.  The first half of that is true
    for ``chi == 1`` as well as ``D == 1``; the second half is not, and the
    difference is the whole point (#903 review, P1 round 2).

    At ``chi = 1`` with ``D > 1`` the corner is 1x1, so its sum-normalised
    spectrum is ``[1]`` *however the environment moves* -- which is #898's
    blindness exactly, not a fixed point.  Certifying there would report
    success on the first eligible comparison of an environment still in
    motion.  Only ``D == 1`` makes the environment exact by construction,
    because only then has the state nothing further to express.

    A small ``chi`` makes the comparison *less* able to see, which is a reason
    to stay fail-closed and never a licence to certify.  Do not reintroduce it
    here; ``test_the_rank_ceiling_comes_from_the_state_not_from_chi`` pins that.

    **This is not a tight bound on corner rank and does not claim to be.**  A
    healthy ``D=2`` corner at ``chi=12`` reaches rank 12, far above
    ``D**2 = 4``.  It only has to be tight at ``D == 1``.  For ``D >= 2`` it is
    at least 4, so a rank-1 corner is still read as collapsed and #898's guard
    is untouched -- the property this whole change puts at risk.

    Args:
        bond_dim: Double-layer bond dimension (``D**2`` for a PEPS of bond
                  dimension ``D``).

    Returns:
        ``max(1, bond_dim)``.
    """
    return max(1, int(bond_dim))


def _spectrum_is_healthy(sv: jax.Array) -> jax.Array:
    """Whether ``sv`` is a spectrum at all: non-empty, finite, top value > 0.

    ``sv`` is sorted in descending order, so ``sv[0] > 0`` excludes the zero
    corner.  A corner that fails this is *broken*, which is a different fault
    from a low rank: it has no normalised spectrum to compare.

    EVERY element, not just the leading one (#903 review, P1).  A block-sparse
    corner can go non-finite in one block while others stay healthy, giving
    e.g. ``[1, 0.5, nan]``.  Checking ``sv[0]`` alone calls that informative,
    ``_ctm_sv_diff`` then returns NaN, and the Python loops compare
    ``diff >= conv_tol`` -- which is **False** for NaN -- so the corrupted
    environment is silently certified.  Failing closed requires the whole
    spectrum to be finite.

    Written in ``jnp``, like :func:`_spectrum_is_uninformative`, which calls it.
    """
    if sv.shape[0] == 0:
        return jnp.asarray(False)
    return jnp.all(jnp.isfinite(sv)) & (sv[0] > 0.0)


def _spectrum_is_broken(sv: jax.Array) -> bool:
    """Eager ``bool``: ``sv`` is empty, zero or non-finite (#903).

    The negation of :func:`_spectrum_is_healthy`, for the loop that names the
    cause in its warning.  :func:`_spectrum_is_uninformative` refuses such a
    spectrum too, but the rank texts of :func:`_blind_corner_message` do not
    fit it: it has no rank to speak of.
    """
    return not bool(_spectrum_is_healthy(sv))


def _spectrum_is_uninformative(
    sv: jax.Array, tol: float = _RANK_TOL, max_rank: int | None = None
) -> jax.Array:
    """Whether a sum-normalised comparison of ``sv`` is forced (#898).

    True when the corner has numerical rank <= 1 -- one non-zero singular value
    normalises to ``1.0`` and the rest to ``0.0`` regardless of the environment
    -- or when the spectrum is empty, zero or non-finite
    (:func:`_spectrum_is_healthy`).  This is deliberately
    ``env_is_collapsed``'s predicate: a corner the collapse detector calls dead
    is exactly one the convergence detector cannot see.

    **Unless rank 1 was all the corner could carry** (#903 review, P1).  A
    ``D=1`` PEPS is an exact product state, and this project supports and tests
    one (``TestProductStateEnergy``).  Every corner there is rank 1 *at the
    exact fixed point*, so equating rank 1 with collapse made those states
    unable to converge at all: measured, ``ctm(D=1, chi=4, max_iter=20)``
    returned ``converged=False`` with ``diff=inf`` after burning the whole
    budget, ``ipeps()`` warned that a state which had converged exactly had
    not, and ``_ctm_sv_diff(sv, sv)`` -- a spectrum against *itself* --
    returned ``inf``.

    Rank is therefore not the discriminator; **reachable** rank is.  Pass
    ``max_rank = _forced_corner_rank(D_doublelayer)`` and a corner sitting at
    its ceiling is read as informative, because there is nothing further for
    it to show.  ``chi`` is not part of the ceiling (#903 review, P1 round 2):
    at ``chi=1`` with ``D > 1`` every corner is 1x1, so it reads ``[1]``
    however the environment moves, and the comparison stays blind.  Omitting
    ``max_rank`` keeps the conservative reading -- a caller that has not said
    what was reachable gets the fail-closed answer.

    Written in ``jnp`` and returning an array so it survives tracing; until
    0.9.3 ``ctm`` and ``ctm_2site`` ran it inside ``jax.lax.while_loop``.
    ``max_rank`` comes from tensor shapes, so it is static and safe to branch
    on in Python.
    """
    if sv.shape[0] == 0:
        return jnp.asarray(True)
    top = sv[0]
    healthy = _spectrum_is_healthy(sv)
    rank = jnp.sum(sv > tol * top)
    informative = healthy & (rank > 1)
    if max_rank is not None:
        # At the ceiling: no higher rank was available, so a low rank is not
        # evidence of collapse.  ``healthy`` still gates it -- a zero or
        # non-finite corner is not a fixed point at any ceiling.
        informative = informative | (healthy & (rank >= max_rank))
    return jnp.logical_not(informative)


def _blind_corner_message(
    blind: set[Coord],
    collapsed: set[Coord],
    *,
    chi: int,
    broken: set[Coord] | frozenset[Coord] = frozenset(),
) -> str:
    """Text for the uncertified-environment warning (#898).

    Pure, and separate from the loop, because the interesting cases are
    combinations of coordinate sets and driving a real CTM into each of them
    is far harder than the message logic deserves.  The tests call it
    directly with chosen sets.

    Which claim is licensed is decided **per coordinate**, and there are four:

    * A corner that is zero or non-finite is broken.  It has no normalised
      spectrum, so neither rank text below fits it.
    * At ``chi=1`` every corner is a 1x1 matrix, so rank 1 is forced
      (:func:`_forced_corner_rank`) and no number of sweeps can certify it:
      only a larger ``chi`` can give a corner that shows change.  The edge
      tensors still move with ``max_iter``, so the text asks for a second
      budget as well.
    * Above ``chi=1``, a corner *still* rank <= 1 is exact when no correlation
      crosses it -- a product state, a dimer state, decoupled chains -- and it
      is also what the rank-1 collapse of #726/#747 leaves.  One spectrum
      cannot tell the two apart, so the text gives both.  Neither reading
      says the environment converged: the criterion cannot see the edge
      tensors, and for decoupled chains the energy still moves by 8e-3
      between 2 and 10 sweeps
      (``test_a_rank_1_corner_does_not_mean_a_converged_energy``).  So the
      text asks for the energy at two budgets and two ``chi``.
    * A corner that was rank <= 1 on an earlier sweep and has since recovered
      licenses only the weak claim: the comparison could not be certified, but
      the environment returned has a full-rank corner and is **not** known to
      be bad.

    A text stronger than the coordinate licenses invites the caller to
    discard a healthy environment, or to raise ``max_iter`` where only ``chi``
    can make the corner readable, which is the opposite of this warning's
    purpose -- so a mixed sweep must name each group separately rather than
    picking one diagnosis for all of them.

    Args:
        blind:     Coordinates whose comparison had an uninformative spectrum
                   on either side.  Non-empty whenever this is called.
        collapsed: The subset of ``blind`` still uninformative on the final
                   sweep.
        chi:       The loop's ``chi``.
        broken:    The subset of ``collapsed`` whose final spectrum is zero or
                   non-finite (:func:`_spectrum_is_broken`).

    Returns:
        The warning text.
    """
    parts = [
        "CTM convergence could not be certified: the corner-spectrum "
        "criterion compares spectra normalised by their sum, and a rank-1 "
        "corner normalises to [1, 0, ..., 0] however the environment moves, "
        "while a zero or non-finite corner does not normalise at all. The "
        "full max_iter budget was run instead of exiting early."
    ]
    if broken:
        where = ", ".join(str(c) for c in sorted(broken))
        parts.append(
            f" The corner at {where} is zero or non-finite: that environment "
            "is broken, and nothing computed from it is meaningful."
        )
    low_rank = collapsed - broken
    if low_rank and chi == 1:
        where = ", ".join(str(c) for c in sorted(low_rank))
        parts.append(
            f" The corner at {where} is a 1x1 matrix, as every corner is at "
            "chi=1, so its normalised spectrum is [1] however the environment "
            "moves, and no number of sweeps can certify it. Raise chi: only a "
            "corner of rank 2 or more can show change. More sweeps can still "
            "change the energy, so compare it at two values of max_iter as "
            "well."
        )
    elif low_rank:
        where = ", ".join(str(c) for c in sorted(low_rank))
        parts.append(
            f" The corner at {where} is STILL rank <= 1, so the criterion "
            "cannot see whether this environment converged. Rank 1 is exact "
            "when no correlation crosses that corner, as in a product state, a "
            "dimer state or decoupled chains. It is also what the rank-1 "
            "collapse of #726/#747 leaves: a mean-field boundary whose energy "
            "does not respond to chi. The edge tensors can still be changing "
            "in either case, so compare the energy at two values of max_iter "
            "and of chi."
        )
    recovered = blind - collapsed
    if recovered:
        where = ", ".join(str(c) for c in sorted(recovered))
        parts.append(
            f" The corner at {where} was rank <= 1 on an earlier sweep and has "
            "since recovered to rank > 1: that environment is NOT known to be "
            "bad, only uncertified. Re-run with a larger max_iter to get a "
            "comparison the criterion can read."
        )
    parts.append(" (#898, #723/#726/#747)")
    return "".join(parts)


def _spectrum_can_show_change(
    sv: jax.Array, tol: float = _RANK_TOL, max_rank: int | None = None
) -> bool:
    """Eager ``bool`` form of :func:`_spectrum_is_uninformative`, negated.

    For the loops that want to *report* the blindness rather than merely fail
    closed on it.  ``max_rank`` must match whatever the loop passes to
    :func:`_ctm_sv_diff`, or the warning will name coordinates the criterion
    did not actually refuse.
    """
    return not bool(_spectrum_is_uninformative(sv, tol, max_rank))


def _tensor_leaf_data(leaf):
    """Return numeric buffer for a CTM pytree leaf.

    For ``DenseTensor`` and ``SymmetricTensor``, uses the internal ``_data``
    buffer to avoid dense materialization in elementwise convergence checks.
    """
    if isinstance(leaf, (DenseTensor, SymmetricTensor)):
        return leaf._data
    return leaf.todense() if hasattr(leaf, "todense") else leaf


def _nan_safe_max(current: float, candidate: float) -> float:
    """``max`` that propagates non-finite values instead of swallowing them.

    ``max(0.0, float("nan"))`` is ``0.0``: every comparison against NaN is
    False, so Python's ``max`` returns its *first* argument, and the sibling
    idiom ``if diff > worst`` never fires either.  A NaN leaf difference
    therefore vanished from the aggregate and the CTM loop certified an
    environment whose every tensor was NaN, reporting ``converged=True`` with
    residual ``0.0`` (#974).

    The trap is order-dependent, which is how it survived review: ``max(nan,
    0.0)`` *is* ``nan``, so only an accumulator seeded from ``0.0`` -- which is
    what every reducer here does -- loses it.

    Any non-finite input collapses the aggregate to ``inf``, the fail-closed
    value on both downstream tests: ``inf < conv_tol`` is False, so the sweep
    cannot certify, and ``math.isfinite(inf)`` is False, so the plateau guard
    in ``_ctm_loop_core`` also refuses to count it as an improvement.  ``inf``
    rather than NaN keeps one sentinel for "unusable residual", matching what
    ``_ctm_sv_diff`` already returns for a rank-blind spectrum.
    """
    if not math.isfinite(candidate) or not math.isfinite(current):
        return math.inf
    return candidate if candidate > current else current


def _max_env_leaf_diff(env_old: CTMTensorEnv, env_new: CTMTensorEnv) -> float:
    """Maximum absolute element-wise difference across environment leaves."""
    max_diff = 0.0
    for told, tnew in zip(jax.tree.leaves(env_old), jax.tree.leaves(env_new)):
        a = _tensor_leaf_data(told)
        b = _tensor_leaf_data(tnew)
        diff = float(jnp.max(jnp.abs(b - a)))
        max_diff = _nan_safe_max(max_diff, diff)
    return max_diff


_RECIPE_1X1_DEPRECATION = (
    "recipe='1x1' is deprecated and will be removed in a future release: for "
    "any state with virtual bond dimension D > 1 it reaches no fixed point in "
    "any configuration reachable from the public API (#911). "
    "(D=1 is the one exception and it is not a reprieve: a product state has "
    "rank 1 as its *maximum* reachable corner rank, so the collapse is vacuous "
    "there and 1x1 agrees with 2x2 exactly. The removal still applies.) "
    "Three separate mechanisms, measured on a D=2 Heisenberg state at "
    "chi=16 over 240 sweeps, none of which crossed conv_tol=1e-10: "
    "projector_method='svd' (the default) collapses the corner to rank 1, "
    "because M = C1g^H C4g is chi x chi and the chi*D**2 seam is summed away, "
    "so the energy is bit-identical across a 4x change in chi; "
    "'eigh'/'qr' hold full rank but limit-cycle, with the energy ranging over "
    "3.4e-3 to 4.9e-3 across the last 40 sweeps; and on a non-uniform cell one "
    "bond is truncated by two inequivalent projectors on alternating sweeps, "
    "so no environment is stationary under both. "
    "Migration: use recipe='2x2', which is the default and converges to 1e-13 "
    "on the same states. If you specifically need projector_method='qr' or "
    "'eigh' -- which '2x2' ignores, since it hardcodes Fishman SVD -- and your "
    "state is C4v-symmetric, use ctm_tensor_c4v(), a different function that "
    "runs all three methods at full rank; on some D=3 states it converges to a "
    "different fixed point than '2x2' (#833). "
    "Note C4v symmetrization of the *state* does not rescue this recipe; only "
    "changing the recipe or the engine does."
)


def _warn_recipe_1x1_deprecated(entry_point: str, stacklevel: int = 3) -> None:
    """Emit the ``recipe="1x1"`` deprecation for one entry point (#911).

    Deliberately raised at the *entry points* rather than inside the sweep, so
    it fires once per call instead of once per sweep, and so ``stacklevel``
    lands on the caller's own line.

    Not raised by :func:`ctm_tensor_c4v`, which is a different function despite
    also being "single site": it passes ``(Qf, Qf)`` -- a Gram matrix of a
    corner that has already absorbed the double layer -- into the same
    projector, so it has neither the rank collapse nor the limit cycle.  The
    name collision between the two things called "1x1" is the reason this note
    exists.
    """
    warnings.warn(
        f"{entry_point}: {_RECIPE_1X1_DEPRECATION}",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _corner_singular_values(C):  # noqa: N802
    """Extract sorted singular values from a 2-leg corner tensor.

    For SymmetricTensor: per-sector SVD, concatenate, sort descending.
    This avoids allocating a full dense chi x chi matrix.
    For DenseTensor / dense array: standard dense SVD.
    """
    if isinstance(C, SymmetricTensor):
        svs = []
        for key in C._block_keys:
            block = C.blocks[key]
            s = _dense_svd(block, compute_uv=False)
            svs.append(s)
        if svs:
            all_svs = jnp.concatenate(svs)
            return jnp.sort(all_svs)[::-1]
        return jnp.zeros(0)
    # DenseTensor or raw array
    data = _tensor_leaf_data(C)
    return _dense_svd(data, compute_uv=False)


class CTMConvergenceInfo(NamedTuple):
    """Whether a dense CTM sweep converged, and what it did (#839).

    These entry points used to compute ``converged`` and the iteration count
    inside their loop and then discard both, so a caller could not tell a
    converged environment from one that silently exhausted ``max_iter`` --
    the forward-side twin of #801/#824.  ``ipeps()`` in particular returned an
    energy with no channel to report the environment's status.

    Obtained by passing ``return_meta=True`` to :func:`ctm`, :func:`ctm_2site`
    or :func:`ctm_split`.  Opt-in because all three are public API and their
    return arity cannot change.

    Every producer runs a Python loop and fills the fields with Python
    scalars: :func:`ctm_tensor`, :func:`ctm_split`, and, since 0.9.3,
    :func:`ctm` and :func:`ctm_2site`, which run the 2x2 recipe.  Before 0.9.3
    those two filled them with JAX arrays out of a ``lax.while_loop`` carry, so
    code that calls ``bool(...)`` / ``int(...)`` at the point of use works with
    both.

    Attributes:
        converged: True when the sweep met ``conv_tol`` and stopped early.
                   False means it ran out of iterations -- the value is
                   whatever the last sweep produced.
        n_iter:    Sweeps actually performed, **including any QR warm-up
                   sweeps**.  Equal to ``max_iter`` exactly when ``converged``
                   is False.  Every producer -- :func:`ctm_tensor` (#920),
                   :func:`ctm`, :func:`ctm_2site` and :func:`ctm_split` (#925)
                   -- counts the warm-up, so the invariant holds regardless of
                   which one built the info.  All four also gate convergence
                   on ``min(min_iter, max_iter)`` -- the warm-up counts toward
                   it and the cap keeps a small ``max_iter`` convergeable, so
                   ``n_iter >= min(min_iter, max_iter)`` whenever
                   ``converged`` is True (#976).  The three ``CTMConfig``-based
                   entry points (:func:`ctm`, :func:`ctm_2site`,
                   :func:`ctm_split`) read ``CTMConfig.min_iter`` (default
                   10); :func:`ctm_tensor` takes a keyword-only ``min_iter``
                   whose default, 1, keeps its plain early exit.
        diff:      Final value of the convergence criterion -- the max
                   absolute difference between successive normalized corner
                   singular-value vectors.  ``inf`` if no comparison was ever
                   made (fewer than two sweeps).  Note this watches the corner
                   spectrum, not the energy.
    """

    converged: jax.Array | bool
    n_iter: jax.Array | int
    diff: jax.Array | float


def _check_min_iter(min_iter) -> None:
    """Refuse a ``min_iter`` that is not a non-negative integer.

    Called first by both loops: ``min(min_iter, max_iter)`` runs only after the
    double layer and the environment are built, so a string or ``None`` raised a
    late ``TypeError`` there, and a float or a negative count ran with no error.
    ``0`` is valid and sets no minimum.  ``CTMConfig`` calls it too, when it is
    built, because more loops read ``CTMConfig.min_iter`` than these two.
    """
    if not isinstance(min_iter, numbers.Integral) or isinstance(min_iter, bool):
        raise TypeError(
            f"min_iter must be an int; got {type(min_iter).__name__} "
            f"({min_iter!r}).  It counts CTM sweeps."
        )
    if min_iter < 0:
        raise ValueError(f"min_iter must be non-negative; got {min_iter}.")


# The two bonds of a 1-site cell.  A bond joins a leg to the opposite face of
# the neighbour, which on a 1-site cell is the same tensor.
_CELL_BONDS = (("horizontal", "r", "l"), ("vertical", "d", "u"))


def _check_cell_bonds(A: Tensor) -> None:
    """Refuse a 1-site ``SymmetricTensor`` cell with a bond that does not contract.

    The block-sparse contraction pairs blocks by charge value, so the two legs
    of a bond need opposite flows and identical charges (#834).  On bonds whose
    legs carry negated charges, the CTM returned an energy above the physical
    bound, or an env that the energy could not contract (#1210).  A
    ``DenseTensor`` pairs legs by position and is not checked.  Index metadata
    only.

    Raises:
        ValueError: a bond does not contract.  When every bond pairs negated
            charges, the message points to the 2-sublattice state
            ``(A, negate(A))``.
    """
    if not isinstance(A, SymmetricTensor):
        return
    legs = {idx.label: idx for idx in A.indices}
    if not {"u", "d", "l", "r"} <= set(legs):
        return
    sym = A.indices[0].symmetry
    for name, x, y in _CELL_BONDS:
        if _pairs(legs[x], legs[y]):
            continue
        msg = (
            f"ctm_tensor: the {name} bond ({x} of one site, {y} of the next) "
            f"does not contract: {x} is {legs[x].flow.name} with charges "
            f"{legs[x].charges.tolist()}, and {y} is {legs[y].flow.name} with "
            f"charges {legs[y].charges.tolist()}.  The two legs of a bond need "
            "opposite flows and identical charges (#1210)."
        )
        negated = not sym.is_fermionic and all(
            legs[p].flow != legs[q].flow
            and np.array_equal(legs[p].charges, _dual(sym, legs[q].charges))
            for _, p, q in _CELL_BONDS
        )
        if negated:
            c4v = (
                ", or, for a C4v-symmetric A, ctm_tensor_c4v(A)"
                if _is_charged_c4v(A)
                else ""
            )
            msg += (
                "  Every bond pairs negated charges, so A describes the "
                "2-sublattice state (A, negate(A)): negate(A) replaces every "
                "charge q of A with sym.dual(q) and keeps the data "
                "(_negate_charges in tenax.algorithms._ctm_c4v_charges).  Run "
                f"it with ctm_tensor_2site(A, negate(A)){c4v}."
            )
        raise ValueError(msg)


def ctm_tensor(
    A: Tensor,
    chi: int,
    max_iter: int = 100,
    conv_tol: float = 1e-8,
    renormalize: bool = True,
    projector_method: str = "svd",
    qr_warmup_steps: int = 3,
    projector_backward: str = "auto",
    recipe: str = "2x2",
    *,
    min_iter: int = 1,
    return_meta: bool = False,
) -> tuple[CTMTensorEnv, float] | tuple[CTMTensorEnv, float, CTMConvergenceInfo]:
    """Run standard CTM to convergence using the Tensor protocol.

    Builds the full double-layer tensor via ``bar()`` + ``contract()`` +
    ``fuse_indices()``, then iterates CTM moves until the corner singular
    values converge.

    Args:
        A:                 iPEPS site tensor (DenseTensor or SymmetricTensor)
                           with 5 legs ``(u, d, l, r, phys)``.  The bonds of a
                           ``SymmetricTensor`` cell must contract: ``r`` with
                           ``l`` and ``d`` with ``u``, each with opposite flows
                           and identical charges.  Otherwise ``ValueError``,
                           which names the bond (#1210).  Charged C4v input
                           fails this check; run it with :func:`ctm_tensor_c4v`.
        chi:               Environment bond dimension.
        max_iter:          Maximum CTM iterations.
        conv_tol:          Convergence tolerance on corner singular values.
        renormalize:       Renormalize environment at each step.
        projector_method:  ``"svd"`` (Fishman, default), ``"eigh"``, or ``"qr"``.
                           Consulted only on the ``"1x1"`` recipe; the ``"2x2"``
                           recipe always uses Fishman SVD via
                           ``_compute_2x2_projector``.
        qr_warmup_steps:   Number of eigh warm-up sweeps before QR kicks in.
        recipe:            ``"2x2"`` (default) — the variPEPS-style 2x2
                           plaquette projector, run on a 1-site neighbour map.
                           ``"1x1"`` — the legacy single-site corner-pair
                           projector, kept only for regression bisection.

                           **``"1x1"`` is deprecated and emits a
                           ``DeprecationWarning`` (#911).**  For any state with
                           ``D > 1`` it reaches no fixed point in any
                           configuration reachable from the public API
                           (at ``D=1`` rank 1 is the *maximum* reachable corner
                           rank, so the collapse is vacuous and ``1x1`` matches
                           ``2x2`` exactly -- the removal still applies): ``svd`` collapses to rank 1, ``eigh``/``qr``
                           limit-cycle at full rank, and a non-uniform cell
                           truncates one bond with two inequivalent projectors
                           on alternating sweeps.  Migrate to ``"2x2"``, or to
                           :func:`ctm_tensor_c4v` if you need
                           ``projector_method`` to be honoured (``"2x2"``
                           hardcodes Fishman SVD and ignores it).

                           **``"1x1"`` collapses the environment to rank-1
                           corners and must not be used for physics** (#723,
                           #726, #747).  Its projector comes from
                           ``M = C1g^H C4g``, which is ``chi x chi`` — the
                           ``chi * D**2`` seam is summed away, so
                           ``rank(P) <= rank(C1g)``, and the cold ``chi_init=1``
                           seed makes rank-1 an absorbing state.  The symptom is
                           an energy that is bit-identical across a 4x change in
                           chi.  Switching ``projector_method`` does not help:
                           ``eigh``/``qr`` escape the rank collapse but are
                           wildly non-convergent on the same recipe.
        min_iter:          Minimum sweeps before ``converged`` can be set,
                           capped at ``max_iter`` so that a small budget stays
                           convergeable (#976).  QR warm-up sweeps count toward
                           it.  The default, 1, keeps the plain early exit on
                           ``conv_tol``, and 0 sets no minimum.  The
                           ``CTMConfig``-based entry points apply the same rule
                           with ``CTMConfig.min_iter``.  A value that is not an
                           integer, or is a bool, raises ``TypeError``, and a
                           negative one ``ValueError``, before any work;
                           :func:`ctm` passes its value here and so gets the
                           same check.  ``CTMConfig`` refuses a bad value when
                           it is built; :func:`ctm_split` does not check a
                           value set on the config after that.
        return_meta:       When ``True``, return a third element, a
                           :class:`CTMConvergenceInfo`,
                           saying whether the loop converged or exhausted
                           ``max_iter`` (#839).  Keyword-only and off by
                           default so the return arity of this public entry
                           point is unchanged.  This is the same type and the
                           same flag :func:`ctm`, :func:`ctm_2site` and
                           :func:`ctm_split` already take.

                           **Whether the returned environment is a fixed point
                           is not otherwise observable here.**  Unlike
                           ``_ctm_tensor_multisite``, this function does not
                           warn: a budget-exhausted CTM and a converged one
                           return the same shape of result, and the tensors do
                           not distinguish them.  Any caller that reads a
                           physical observable off ``env`` should pass this and
                           check ``info.converged`` -- an energy taken from a
                           limit cycle moves with ``max_iter`` without ever
                           settling (#901).

                           ``info`` reports the *criterion*, not the rank.  A
                           rank-collapsed corner reports ``converged=False``
                           with ``diff=inf`` (#898), which is correct but does
                           not say *why*; for that, pass the returned ``env``
                           to :func:`~tenax.algorithms._ctm_diagnostics.env_is_collapsed`.
                           The distinction matters because the two failures
                           have opposite fixes -- more sweeps will never
                           un-collapse a corner.

    Returns:
        ``(env, max_truncation_error)``, or ``(env, max_truncation_error, info)``
        when ``return_meta=True``.  ``env`` is the converged CTMTensorEnv and
        ``max_truncation_error`` is the maximum per-move truncation error ε_T
        from the **last** sweep before convergence (or the last sweep if
        ``max_iter`` was reached without convergence).  This is a Python
        ``float`` suitable for use in the optimizer loop (variPEPS §2.8.2
        auto-χ trigger).

        **Scope (#727, measured).**  ε_T is genuine on some configurations
        and structurally ``0.0`` on others, and a ``0.0`` from the second
        group is indistinguishable from a lossless truncation.  Anything
        reading this to decide whether to grow ``chi`` -- the variPEPS
        §2.8.2 auto-bump -- is dead on the blind rows:

        =============  ====================  ==========================
        ``recipe``     ``projector_method``  ε_T
        =============  ====================  ==========================
        ``"2x2"``      *(ignored)*           genuine
        ``"1x1"``      ``"svd"``             **structurally 0**
        ``"1x1"``      ``"eigh"``            genuine
        ``"1x1"``      ``"qr"``              **0, never computed**
        =============  ====================  ==========================

        The ``"1x1"``/``"svd"`` zero is a *shape* artifact, not a
        measurement: ``_ctm_projector.py`` forms ``M = C1g^H C4g``, which is
        chi x chi because the chi*D**2 ``fused`` seam is contracted away, so
        ``S_full`` has exactly ``chi`` entries and the discarded tail
        ``S_full[chi:]`` is empty.  The truncation is real (``fused`` ->
        ``chi``); none of it is visible.  ``"eigh"`` escapes this because it
        diagonalises ``rho = C1g C1g^H + C4g C4g^H`` on the ``fused`` index,
        so its spectrum is (chi*D**2)-long and the discarded weight is
        there to be measured.  ``"qr"`` returns a literal ``0.0``: the
        reduced-corner isometry never computes an ε_T at all.

        Also ``0.0``, for an unrelated reason: any path running inside a JAX
        tracer (AD backward), where the SVD branch short-circuits ε_T rather
        than tracing it.

        **``SymmetricTensor`` input is not a blind row**, contrary to what
        this docstring said before (and said for a long time -- the claim
        predates the table).  ``_svd_projector_symmetric`` and
        ``_eigh_projector_symmetric`` both compute ε_T from the *merged
        per-sector* spectrum, so it is genuine whenever that merged spectrum
        is longer than ``chi``; ``tests/test_ctm_truncation_error.py``
        requires ``0.0 < eps_T <= 1.0`` from both.  Only the symmetric
        ``"qr"`` branch returns a hardcoded ``0.0``, mirroring its dense
        counterpart.

        The useful generalisation, which is what the ``"1x1"``/``"svd"`` row
        above is really an instance of: **ε_T can only see weight that
        survives into the spectrum the projector actually diagonalises.**  It
        is 0 exactly when that spectrum has no more than ``chi`` entries --
        which the dense ``1x1`` cross-product guarantees by construction
        (``M`` is ``chi x chi``), and which a block-sparse truncation merely
        may or may not do depending on its sector dims.  Dense-vs-symmetric
        is the wrong axis; matrix shape is the right one.

        **The auto-χ bump is not necessarily dead on the blind rows.**  It
        would be, if it read this value -- but the fused single-site
        optimizer does not.  ``ipeps_optimize.py:1279-1292`` re-measures ε_T
        with a non-JIT ``_ctm_tensor_sweep(..., "eigh")`` whenever
        ``chi_auto_bump`` is on and the CG path is not in use, specifically
        so the bump decision gets a genuine number whatever
        ``projector_method`` says.  That measurement drives the bump only and
        never the gradient.  So "ε_T is blind here" and "the bump cannot
        fire here" are different claims, and the second does not follow from
        the first -- it depends on which optimizer path runs, which is not
        knowable from the config.  #727 asserts the second; it holds only
        where no such re-measurement happens.

        Note this table corrects a previous version of this docstring that
        claimed ε_T was meaningful "only on the dense, non-tracer SVD path"
        and ``0.0`` for ``"eigh"``/``"qr"``.  Both halves were wrong: SVD is
        blind on ``"1x1"`` and ``"eigh"`` is the method that works there.
        ``test_eps_t_blindness_727.py`` pins the table.
    """
    _check_min_iter(min_iter)
    # Before the densify fallback below, which would hide a bond that does
    # not contract (#1210).
    _check_cell_bonds(A)
    # Determine sweep function: use paired moves for SymmetricTensors
    # with non-trivial virtual charges (fixes charge-sector mismatch
    # from independent projectors in standard 4-move CTM).  When virtual
    # charges are asymmetric (e.g. after simple update truncation),
    # fall back to DenseTensor since the D^2 leg charges change per
    # direction -- for bosons only.  A fermionic site must stay symmetric:
    # densified, it takes the sign-free double layer and the CTM silently
    # returns hard-core-boson observables (Codex P1 on #1044).  The 2x2
    # recipe needs no uniform layout, and the 1x1 recipe refuses fermions.
    use_paired = False
    if isinstance(A, SymmetricTensor):
        import numpy as _np

        from tenax.algorithms._ctm_graded import is_fermionic

        virtual_indices = [A.indices[i] for i in range(4)]
        has_nontrivial = any(
            not (_np.array_equal(vi.sectors, [0]) and vi.n_sectors == 1)
            for vi in virtual_indices
        )
        idx0 = virtual_indices[0]
        all_same = all(
            _np.array_equal(idx0.sectors, virtual_indices[i].sectors)
            and _np.array_equal(idx0.multiplicities, virtual_indices[i].multiplicities)
            for i in range(1, 4)
        )
        if has_nontrivial and all_same:
            use_paired = True
        elif has_nontrivial and not all_same and not is_fermionic(A):
            # Asymmetric virtual charges: densify for compatibility
            A = DenseTensor(A.todense(), A.indices)

    if recipe not in ("2x2", "1x1"):
        raise ValueError(f"Unknown recipe={recipe!r}; expected '2x2' or '1x1'.")
    # Validated here rather than inside the projector: the 2x2 recipe never
    # consults projector_method, so an unknown value would otherwise be
    # silently accepted on the default path.
    if projector_method not in ("eigh", "qr", "svd"):
        raise ValueError(
            f"Unknown projector_method={projector_method!r}; "
            f"expected 'eigh', 'qr', or 'svd'."
        )
    if recipe == "1x1":
        _warn_recipe_1x1_deprecated("ctm_tensor")

    if recipe == "2x2":
        # A uniform 1-site lattice is just the multisite path with a
        # self-referential neighbour map, so the 2x2 plaquette projector
        # applies verbatim.  Wrapped to keep the single-site convergence loop,
        # normalisation and ``(env, eps)`` return contract below unchanged.
        def sweep_fn(
            env, a, chi, renormalize, projector_method, *, projector_backward="auto"
        ):
            envs, eps, _smallest_s = _ctm_tensor_sweep_multisite(
                {(0, 0): env},
                {(0, 0): a},
                SINGLE_SITE_NEIGHBORS,
                chi,
                renormalize,
                projector_method,
                projector_backward=projector_backward,
                recipe="2x2",
            )
            return envs[(0, 0)], float(eps)
    else:
        sweep_fn = _ctm_tensor_sweep_paired if use_paired else _ctm_tensor_sweep

    a = _build_double_layer_tensor(A)
    env = initialize_ctm_tensor_env(A, chi)

    last_max_eps: float = 0.0
    prev_sv = None
    max_rank = _forced_corner_rank(_max_virtual_bond_dim(a))
    # Assigned before either loop, not inside them: a zero-iteration budget
    # (``max_iter=0``, or a warm-up that consumes the whole budget) must still
    # be able to report, rather than raise ``UnboundLocalError`` from the
    # reporting path (#901).
    converged = False
    # ``inf``, not ``0.0``.  The criterion compares a *pair* of spectra, so it
    # does not exist until two sweeps have run; a ``0.0`` initialiser would make
    # a one-sweep budget report the most perfectly converged number available in
    # the same breath as ``converged=False``.  Matches :func:`ctm` (#839).
    diff = float("inf")
    n_iter = 0
    # ``converged`` needs ``min(min_iter, max_iter)`` sweeps, warm-up included,
    # as in the ``CTMConfig`` entry points (#976).  The cap uses the caller's
    # ``max_iter``, before the warm-up below shortens the loop's budget.  The
    # warm-up's own ``converged`` needs no gate: it survives only when the
    # warm-up spends the whole budget, and then ``n_iter == max_iter``.
    min_sweeps = min(min_iter, max_iter)

    # QR warm-up: run a few eigh iterations before switching to QR.
    #
    # Counted **and measured** (#920 review P2, both rounds).  These are real
    # sweeps that really moved the environment being returned, so they count
    # toward ``n_iter`` -- the field's invariant (``n_iter == max_iter`` exactly
    # when ``converged`` is False) is only true against the caller's
    # ``max_iter`` if they are included.  But counting them while discarding
    # their corner spectra made the report contradict itself: ``n_iter=30``
    # alongside ``diff=inf`` says thirty sweeps ran and nothing was measured.
    #
    # Sharpest on the default ``recipe="2x2"``, whose sweep wrapper ignores
    # ``projector_method``: a long warm-up there runs the *same* sweeps that
    # otherwise converge.  Measured, ``qr_warmup_steps=30, max_iter=30`` gave
    # ``converged=False, diff=inf`` on an environment that had reached 2.6e-16.
    if projector_method == "qr" and qr_warmup_steps > 0:
        warmup = min(qr_warmup_steps, max_iter)
        for _ in range(warmup):
            env, _ = sweep_fn(
                env, a, chi, renormalize, "eigh", projector_backward=projector_backward
            )
            n_iter += 1
            current_sv = _corner_singular_values(env.C1)
            if prev_sv is not None:
                diff = float(_ctm_sv_diff(current_sv, prev_sv, max_rank=max_rank))
                converged = diff < conv_tol
            prev_sv = current_sv
        max_iter = max_iter - warmup

    # ``prev_sv`` carries across deliberately: the first measured sweep compares
    # against the last warm-up spectrum, and those are consecutive sweeps of the
    # same environment.  The projector changes at that boundary, so that one
    # comparison can read high -- which fails closed (it cannot certify), the
    # safe direction.
    #
    # The warm-up does **not** break early on ``conv_tol``.  Converging under
    # eigh is not converging under the projector the caller asked for, and
    # stopping there would silently skip QR altogether.  It only reports.
    if max_iter > 0:
        # Defence in depth, and NOT covered by a test -- see the commit message.
        # The mechanism is real (a warm-up that satisfied conv_tol would leave
        # ``converged`` True while the measured sweeps then move the environment
        # away), but a 192-config scan over conv_tol, warm-up length, budget,
        # chi and recipe produced no state that reaches it, with or without this
        # line.  Kept because it is free and the alternative is a stale True.
        converged = False
    for _ in range(max_iter):
        env, last_max_eps = sweep_fn(
            env,
            a,
            chi,
            renormalize,
            projector_method,
            projector_backward=projector_backward,
        )
        n_iter += 1

        current_sv = _corner_singular_values(env.C1)
        if prev_sv is not None:
            diff = float(_ctm_sv_diff(current_sv, prev_sv, max_rank=max_rank))
            # ``_ctm_sv_diff`` returns ``inf`` on a rank-collapsed spectrum
            # (#898), so this fails closed: a collapsed corner cannot certify.
            if diff < conv_tol and n_iter >= min_sweeps:
                converged = True
                break
        prev_sv = current_sv

    if return_meta:
        # Python scalars, like ``ctm_split``: this loop is a Python loop, not a
        # ``lax.while_loop`` carry.
        return env, last_max_eps, CTMConvergenceInfo(converged, n_iter, diff)
    return env, last_max_eps


def _ctm_tensor_multisite(
    site_tensors: dict[Coord, Tensor],
    neighbors: dict[Coord, dict[str, Coord]],
    chi: int,
    max_iter: int = 100,
    conv_tol: float = 1e-8,
    renormalize: bool = True,
    projector_method: str = "svd",
    qr_warmup_steps: int = 3,
    projector_backward: str = "auto",
    recipe: str = "2x2",
    _deprecation_stacklevel: int = 3,
    hold_sweeps: int = 0,
    hold_perturbation: float = DEFAULT_HOLD_PERTURBATION,
    *,
    min_iter: int = 1,
    _return_status: bool = False,
    _warn_unconverged: bool = True,
) -> dict[Coord, CTMTensorEnv]:
    """Run multisite CTM to convergence using the Tensor protocol.

    Args:
        site_tensors: Map from coordinate to iPEPS site tensor.
        neighbors:    Map from coordinate to direction→neighbor coordinate.
        chi:          Environment bond dimension.
        max_iter:     Maximum CTM iterations.
        conv_tol:     Convergence tolerance on corner singular values.
        renormalize:  Renormalize environment at each step.
        projector_method: ``"svd"`` (Fishman, default), ``"eigh"``, or ``"qr"``.
        qr_warmup_steps:  Number of eigh warm-up sweeps before QR kicks in.
        recipe:       ``"2x2"`` (default) uses the variPEPS-style 2x2
                      plaquette projector at every site/direction.  ``"1x1"``
                      falls back to the legacy single-site projector pair, and
                      is **deprecated** (#911) — on a non-uniform cell it
                      truncates each bond with two inequivalent projectors on
                      alternating sweeps, so no environment is stationary under
                      both and there is no fixed point to converge to.
        hold_sweeps:  See :func:`ctm_tensor_2site`.  Default ``0`` (off).
        hold_perturbation: See :func:`ctm_tensor_2site`.
        min_iter:     Minimum sweeps before ``converged`` can be set, capped at
                      ``max_iter`` so that a small budget stays convergeable
                      (#976).  QR warm-up sweeps count toward it.  The default,
                      1, keeps the plain early exit; ``ctm_2site`` and
                      ``ipeps`` pass ``CTMConfig.min_iter``.  Checked as in
                      :func:`ctm_tensor`.
        _return_status: Private.  When true, return ``(envs, info, detail)``
                      with ``info`` a :class:`CTMConvergeInfo` (``iterations``
                      is the number of sweeps that ran, QR warm-up included,
                      converged or not) and ``detail`` the not-converged diagnostic
                      text (``None`` when converged), so a wrapper can act on
                      the verdict (#1059 site 5).
        _warn_unconverged: Private.  ``False`` suppresses the not-converged
                      warning, for a wrapper that raises instead (#1059).

    Returns:
        Dict mapping coordinates to converged CTMTensorEnv.
    """
    _check_min_iter(min_iter)
    # Raised here rather than in ``ctm_tensor_2site`` / ``ctm_multisite``, which
    # both delegate to this function: one warning per call, from the one place
    # every multisite caller passes through.
    #
    # ``_deprecation_stacklevel`` exists because those wrappers add a frame.
    # Left at the default the warning resolves to the delegating line *inside
    # this module*, which is both an unhelpful location and a dedup hazard --
    # the default warning registry keys on (message, module, lineno), so two
    # unrelated user call sites would collapse into one report and the second
    # caller would never be told.  The wrappers pass 4.
    if recipe == "1x1":
        _warn_recipe_1x1_deprecated(
            "ctm_tensor_multisite", stacklevel=_deprecation_stacklevel
        )

    double_layers = {c: _build_double_layer_tensor(A) for c, A in site_tensors.items()}
    envs = {c: initialize_ctm_tensor_env(A, chi) for c, A in site_tensors.items()}

    # #910 review: capture the caller's budget *here*, above the QR warm-up.
    # The warm-up rewrites ``max_iter`` to the remainder
    # (``max_iter = max_iter - warmup``), so reading it after the loop quoted a
    # number the caller never passed -- with ``qr_warmup_steps=6``, a caller
    # passing ``max_iter=40`` was told it "ran the full max_iter=34 sweeps".
    # That matters because the message's own advice is "Raise max_iter", which
    # is unactionable against a value that is not the parameter.  The warm-up
    # sweeps do run, so the caller's total is also the honest sweep count.
    budget = max_iter
    # ``converged`` needs ``min(min_iter, max_iter)`` sweeps, warm-up included,
    # as in ``ctm_tensor`` (#976).  The cap uses the caller's budget, before the
    # warm-up below shortens ``max_iter``.
    min_sweeps = min(min_iter, budget)

    # QR warm-up: run a few eigh iterations before switching to QR
    if projector_method == "qr" and qr_warmup_steps > 0:
        warmup = min(qr_warmup_steps, max_iter)
        for _ in range(warmup):
            envs, _, _ = _ctm_tensor_sweep_multisite(
                envs,
                double_layers,
                neighbors,
                chi,
                renormalize,
                "eigh",
                projector_backward=projector_backward,
                recipe=recipe,
            )
        max_iter = max_iter - warmup

    prev_svs: dict[Coord, jax.Array] = {}
    blind_coords: set[Coord] = set()

    # Keyed to every site that can CONTRIBUTE to a corner, not to the
    # coordinate the corner is stored under (#903 review, P1).  In the 2x2
    # recipe `_ctm_tensor_sweep_multisite` builds a destination's C1 from a
    # *neighbour's* double layer (`s_src = neighbors[s_dst]["top"]`), so
    # `envs[c].C1` is not necessarily produced by the site at `c`.  Keying on
    # `c` alone gives a D=1 destination fed by a rich source `max_rank=1` --
    # accepting a collapsed corner -- and the reverse mismatch leaves a
    # legitimate comparison blind forever.
    #
    # ONE bound for the whole cell: the max over every site (#898, #916).
    #
    # Six successive derivations of a per-corner bound were each a correct fix
    # to the previous one and each still under-covered: `indices[0]`, then
    # `min` across sites, then `max` across sites, then per coordinate, then
    # `{c} | neighbours(c)` -- which still misses the DIAGONAL sites of the
    # four-site plaquettes the 2x2 projectors are built from.  Every miss
    # failed OPEN: too small a bound certifies a collapsed corner, and nothing
    # downstream can tell.
    #
    # A global max cannot under-cover, by construction, in any recipe.  The
    # price is that a legitimate D=1 coordinate in a heterogeneous cell is no
    # longer exempt and will spend its budget -- the safe direction, and the
    # exemption only ever mattered for uniformly trivial states, where the
    # global max still equals 1.
    max_rank = _forced_corner_rank(
        max(_max_virtual_bond_dim(dl) for dl in double_layers.values())
    )

    # #901: assigned before the loop, not inside it.  Everything below the
    # loop reads them, and a zero-iteration budget would otherwise raise
    # ``UnboundLocalError`` from the reporting path rather than return.
    converged = False
    final_diff = float("inf")
    # #910 review P2: the criterion is a property of a *pair* of spectra, so it
    # does not exist until two sweeps have been compared.  ``sweep_diff`` starts
    # at 0.0 and is only raised by an actual comparison, so on a budget with one
    # measured sweep every ``prev`` is None, nothing is computed, and assigning
    # it anyway made the warning report "final criterion 0" -- a perfectly
    # converged number -- in the same breath as saying conv_tol was not reached.
    # Reachable two ways: ``max_iter=1``, and any QR warm-up that leaves exactly
    # one measured sweep (``max_iter=7, qr_warmup_steps=6``).
    ever_measured = False
    if hold_sweeps and hold_sweeps < 4:
        raise ValueError(
            f"hold_sweeps must be 0 (off) or >= 4, got {hold_sweeps}: the hold "
            f"fits a growth rate over the second half of its sweeps"
        )

    def _step(e):
        out, _, _ = _ctm_tensor_sweep_multisite(
            e,
            double_layers,
            neighbors,
            chi,
            renormalize,
            projector_method,
            projector_backward=projector_backward,
            recipe=recipe,
        )
        return out

    # The hold (#1035): the criterion below compares SUCCESSIVE sweeps, which
    # cannot tell an attractor from a saddle.  Once it passes, ``hold_test``
    # perturbs the claimed point and asks whether the step pulls it back.
    # ``hold_log`` records every hold for the warning; ``hold_key`` advances so
    # a second hold at a revisited point does not replay the same perturbation.
    hold_log: list = []
    hold_key = jax.random.PRNGKey(0)
    used = 0
    while used < max_iter:
        envs = _step(envs)
        used += 1
        converged = True
        sweep_diff = 0.0
        # Rebuilt each sweep rather than accumulated, and keyed on the whole
        # comparison rather than on the current spectrum alone.
        #
        # Accumulating was wrong because a corner can be blind while the
        # environment is warming up and informative by the time the loop exits;
        # an append-only set keeps naming it, and the warning below would then
        # assert -- in its own text -- that the budget ran out when the loop had
        # in fact exited early.
        #
        # But rebuilding from ``sv`` alone is wrong in the mirror case, and it
        # fails in the direction that matters.  ``_ctm_sv_diff`` reads **both**
        # spectra: a corner blind on sweep ``N-1`` and healthy on sweep ``N``
        # still forces ``inf`` on sweep ``N``, so the loop spends its whole
        # budget uncertified -- while a set built from the current spectrum is
        # empty exactly then, and the caller is told nothing. What must be
        # recorded is whether the comparison the loop actually made was blind,
        # which is a property of the pair.
        blind_coords = set()
        collapsed_coords = set()
        broken_coords = set()
        for c in sorted(envs):
            sv = _corner_singular_values(envs[c].C1)
            prev = prev_svs.get(c)
            # ``_ctm_sv_diff`` returns ``inf`` when *either* spectrum has rank
            # <= 1 (#898), so the comparison below already fails closed and no
            # special case is needed for *correctness*.  What is recorded here
            # is only which coordinate's comparison went blind, so the warning
            # after the loop can name it -- the loop is the only place that
            # knows the budget ran out rather than the criterion being
            # satisfied.  Mirror the ``or`` in the criterion exactly: reading
            # one side would leave the other silently uncertified.
            _mr_c = max_rank
            sv_blind = not _spectrum_can_show_change(sv, max_rank=_mr_c)
            if sv_blind:
                # Still blind *now*: the environment being returned has this
                # corner, so a diagnosis of the returned corner applies --
                # broken if it is zero or non-finite, else a rank-1 one.
                collapsed_coords.add(c)
                if _spectrum_is_broken(sv):
                    broken_coords.add(c)
            if sv_blind or (
                prev is not None and not _spectrum_can_show_change(prev, max_rank=_mr_c)
            ):
                blind_coords.add(c)
            if prev is not None:
                d = float(_ctm_sv_diff(sv, prev, max_rank=_mr_c))
                sweep_diff = max(sweep_diff, d)
                ever_measured = True
                if d >= conv_tol:
                    converged = False
            else:
                converged = False
            prev_svs[c] = sv
        # Only overwrite the reported criterion once a comparison has actually
        # produced one; otherwise ``final_diff`` keeps its ``inf``, which is what
        # the zero-measured-sweep case already reports.
        if ever_measured:
            final_diff = sweep_diff
        # ``budget - max_iter`` is the QR warm-up.  The last sweep of the budget
        # always passes this gate, because ``min_sweeps <= budget``.
        if converged and budget - max_iter + used < min_sweeps:
            converged = False
        if converged and hold_sweeps:
            per = 1 + DEFAULT_HOLD_DIRECTIONS  # CTM steps per hold sweep
            if used + per * hold_sweeps > max_iter:
                # Not enough budget left to certify: fail closed, and stop
                # here (Codex P2 on #1058, ruling): a hold cut below
                # ``hold_sweeps`` has no measured window to fit -- K=40 is the
                # smallest that separated the #1035 saddle from its attractor
                # -- and plain sweeps past the criterion cannot certify
                # anything either.  The warning below reports the sweeps that
                # actually ran and says the point is unverified.
                hold_log.append(("budget", used, max_iter - used, per * hold_sweeps))
                converged = False
                break
            hold_key, sub = jax.random.split(hold_key)
            # A still-growing fit is re-tested up to 3 * hold_sweeps (a
            # transient can outlast the first window), but never past the
            # caller's budget.
            cap = min(DEFAULT_HOLD_EXTENSION * hold_sweeps, (max_iter - used) // per)
            held = hold_test(
                _step,
                envs,
                sweeps=hold_sweeps,
                perturbation=hold_perturbation,
                key=sub,
                max_sweeps=cap,
            )
            used += held.sweeps
            capped = cap < DEFAULT_HOLD_EXTENSION * hold_sweeps
            # Codex P2 on #1058: a contracting verdict vetoed by the
            # reference's own drift (a stable moving orbit) is not a saddle.
            if held.passed:
                status, stat = "pass", held.rate
            elif held.rate < 1.0 and math.isfinite(held.drift):
                status, stat = "drift", held.drift
            elif not math.isfinite(held.rate):
                status, stat = "nonfinite", held.rate
            else:
                status, stat = "fail", held.rate
            hold_log.append((status, used, stat, capped, held.floor))
            if status == "nonfinite":
                # Codex P2 on #1058: the perturbed copy blew up; resuming from
                # it would feed NaN/inf into the next projector SVD.  Keep the
                # finite claimed point and stop, reported UNVERIFIED below.
                converged = False
                break
            if not held.passed:
                # A saddle.  Continue from the perturbed trajectory: it has
                # already been pushed off the saddle along the unstable
                # direction, so the loop walks on to the attractor instead of
                # re-certifying the saddle from its 1e-10 residual.
                envs = held.envs
                prev_svs = {}
                converged = False
                continue
        if converged:
            break

    # #1059 (Codex P2 on #1070): the verdict is built first and emitted at
    # the end, so ``ctm_tensor_2site(strict=True)`` can raise its typed
    # error *instead of* warning -- under ``-W error`` the warning would
    # otherwise abort the call before the documented exception.
    unconv = None
    if blind_coords:
        # Not silent, and not fatal.  The sweeps still ran, so the environment
        # returned here is the best this budget reached.  What the caller must
        # not do is read it as converged.
        unconv = (
            _blind_corner_message(
                blind_coords, collapsed_coords, chi=chi, broken=broken_coords
            ),
            RuntimeWarning,
        )
    elif hold_log and hold_log[-1][0] == "nonfinite":
        unconv = (
            f"CTM not verified in ctm_tensor_multisite(): the successive-sweep "
            f"criterion reached conv_tol={conv_tol:g} at chi={chi}, but a "
            f"hold-test perturbation diverged to non-finite values, so the "
            f"point could not be told apart from a saddle.  The returned "
            f"environment is the finite claimed point, UNVERIFIED (#1035).  "
            f"Try a smaller hold_perturbation, or hold_sweeps=0.",
            UserWarning,
        )
    elif hold_log and hold_log[-1][0] == "budget":
        # Codex P2 on #1058: this exit is early, so "ran the full max_iter"
        # would be false.  Report the sweeps that ran, and why they stopped.
        _, at, left, need = hold_log[-1]
        swept = budget - max_iter + at  # + any QR warm-up
        unconv = (
            f"CTM not verified in ctm_tensor_multisite(): stopped after "
            f"{swept} of max_iter={budget} sweeps at chi={chi}.  The "
            f"successive-sweep criterion reached conv_tol={conv_tol:g} at "
            f"sweep {swept}, but the hold test that tells an attractor from a "
            f"saddle needs at least {need} more CTM steps (hold_sweeps="
            f"{hold_sweeps} x {1 + DEFAULT_HOLD_DIRECTIONS} trajectories) and "
            f"only {left} were left, so it did not run.  The returned "
            f"environment is UNVERIFIED -- it may be a saddle that more "
            f"sweeps would leave (#1035)"
            f"{_hold_failure_note(hold_log[:-1])}.  Raise max_iter by at "
            f"least {need - left}, or pass hold_sweeps=0 to accept "
            f"successive-sweep agreement alone.",
            UserWarning,
        )
    elif not converged:
        # #901.  The blind branch above covers a criterion that could not
        # *see*; this covers one that saw fine and never settled -- full-rank
        # corners on a genuine limit cycle.  That case returned **silently**,
        # which is how a 2-site ``recipe="1x1"`` cycle of ~6e-3 amplitude sat
        # underneath a passing ``|E_qr - E_eigh| < 1e-3`` assertion for weeks:
        # nothing in the call chain said the number was not a fixed point.
        # ``ipeps()`` already warns in exactly this situation, and the wording
        # deliberately mirrors it -- same category, so a caller filtering one
        # filters both.
        hold_note = _hold_failure_note(hold_log)
        criterion = (
            f"final criterion {final_diff:.3g}"
            if ever_measured
            else (
                "the criterion was never evaluated -- fewer than two corner "
                "spectra were compared, so no measurement of it exists"
            )
        )
        # Codex P2 on #1058: after a hold rejection the criterion may sit
        # below conv_tol; saying "without reaching conv_tol" then points the
        # caller at the wrong setting.
        met = ever_measured and final_diff <= conv_tol
        if hold_note and met:
            outcome = (
                f"reaching conv_tol={conv_tol:g} ({criterion}) only at points "
                f"the hold test rejected"
            )
        elif hold_note:
            outcome = (
                f"ending away from conv_tol={conv_tol:g} ({criterion}) after "
                f"the hold rejected the point where it was met"
            )
        else:
            outcome = f"without reaching conv_tol={conv_tol:g} ({criterion})"
        unconv = (
            f"CTM did not converge in ctm_tensor_multisite(): ran the full "
            f"max_iter={budget} sweeps at chi={chi} {outcome}{hold_note}. The "
            f"returned environment is not a fixed point and any observable "
            f"read from it can move with max_iter -- on a limit cycle it will "
            f"move without ever settling, so raising max_iter is not always a "
            f"fix. Raise max_iter, or switch recipe: the 1x1 recipe does not "
            f"converge on a non-C4v multisite cell (#425/#426/#901).",
            UserWarning,
        )

    if unconv is not None and (_warn_unconverged or converged):
        warnings.warn(unconv[0], unconv[1], stacklevel=2)

    if _return_status:
        from tenax.algorithms._ctm_convergence_policy import CTMConvergeInfo

        # Codex P2 on #1070: count the sweeps that ran, not the budget -- the
        # hold's budget and non-finite exits stop early.  ``budget - max_iter``
        # is the QR warm-up.  A converged run reports its count too:
        # ``ctm_2site(return_meta=True)`` reads it as ``n_iter``.
        info = CTMConvergeInfo(
            converged=bool(converged),
            iterations=budget - max_iter + used,
            sv_diff=float(final_diff),
        )
        return envs, info, (unconv[0] if unconv is not None else None)
    return envs


def _hold_failure_note(hold_log: list) -> str:
    """The hold's part of the not-converged warning (empty if no hold ran)."""
    if not hold_log:
        return ""
    fails = [h for h in hold_log if h[0] == "fail"]
    parts = []
    if fails:
        rates = ", ".join(f"{h[2]:.4f}" for h in fails[-3:])
        cut = " (the last hold was cut short by max_iter)" if fails[-1][3] else ""
        # #1063: a displacement that sinks into the reference's own jitter
        # counts as contracted, so a rejection was fitted above that floor.
        floors = [h[4] for h in fails[-3:] if len(h) > 4 and math.isfinite(h[4])]
        floor = (
            f", fitted above the reference's own noise floor "
            f"{', '.join(f'{f:.2g}' for f in floors)} (a displacement that sinks "
            f"to {DEFAULT_HOLD_NOISE_FLOOR:g}x that floor counts as contracted)"
            if floors
            else ""
        )
        parts.append(
            f"; the successive-sweep criterion passed {len(fails)} time(s) at a "
            f"point the hold test rejected as a saddle, not an attractor -- a "
            f"perturbation did not contract (fitted growth rate/sweep {rates} "
            f">= 1{floor}){cut}; the loop walked on from the perturbed point, "
            f"and the budget ran out before it reached an attractor"
        )
    drifts = [h for h in hold_log if h[0] == "drift"]
    if drifts:
        ds = ", ".join(f"{h[2]:.3g}" for h in drifts[-3:])
        parts.append(
            f"; the successive-sweep criterion passed {len(drifts)} time(s) at "
            f"a point that is not fixed -- every perturbation contracted, but "
            f"the unperturbed reference itself moved away from it during the "
            f"hold (invariant drift {ds}), as on a stable limit cycle whose "
            f"corner spectra do not change"
        )
    return "".join(parts)


def ctm_tensor_2site(
    A: Tensor,
    B: Tensor,
    chi: int,
    max_iter: int = 100,
    conv_tol: float = 1e-8,
    renormalize: bool = True,
    projector_method: str = "svd",
    qr_warmup_steps: int = 3,
    projector_backward: str = "auto",
    recipe: str = "2x2",
    hold_sweeps: int = 0,
    hold_perturbation: float = DEFAULT_HOLD_PERTURBATION,
    strict: bool = False,
) -> tuple[CTMTensorEnv, CTMTensorEnv]:
    """Run 2-site checkerboard CTM to convergence using the Tensor protocol.

    Args:
        A:   Site tensor for sublattice A (DenseTensor or SymmetricTensor)
             with 5 legs ``(u, d, l, r, phys)``.
        B:   Site tensor for sublattice B.
        chi: Environment bond dimension.
        max_iter:     Maximum CTM iterations.
        conv_tol:     Convergence tolerance on corner singular values.
        renormalize:  Renormalize environment at each step.
        projector_method: ``"svd"`` (Fishman, default), ``"eigh"``, or ``"qr"``.
        qr_warmup_steps:  Number of eigh warm-up sweeps before QR kicks in.
        recipe:       ``"2x2"`` (default) or ``"1x1"`` projector recipe;
                      see :func:`_ctm_tensor_sweep_multisite`.
        hold_sweeps:  Hold test (#1035), opt-in: default ``0`` (off); pass
                      e.g. ``DEFAULT_HOLD_SWEEPS`` (40) to turn it on.
                      ``conv_tol`` compares SUCCESSIVE sweeps, which cannot
                      tell an attractor from a saddle: at a saddle successive
                      sweeps agree to 1e-10 while a displacement grows every
                      sweep.  Once the criterion passes, two copies perturbed
                      by ``hold_perturbation`` (independent deterministic
                      directions) and the point itself are stepped side by
                      side; each displacement is measured in a gauge-invariant
                      metric (per-leg, per-sector singular values of every
                      environment tensor; blind to chi-bond order and signs)
                      and renormalised whenever it shrinks 1e-3 (a power
                      iteration, so a weakly excited unstable direction still
                      surfaces).  The point is accepted only if every
                      direction's fitted growth rate over the last
                      ``hold_sweeps // 2`` sweeps is < 1 -- never on early
                      contraction alone.  A fit that still grows is re-tested
                      every ``hold_sweeps // 2`` sweeps up to ``3 *
                      hold_sweeps`` before the point is rejected.  On a
                      saddle the loop continues from the perturbed point and
                      walks on to the attractor; if ``max_iter`` runs out
                      first (hold steps count toward it, three per hold
                      sweep) it warns NOT converged, and if the criterion
                      passes with fewer than ``3 * hold_sweeps`` steps left it
                      stops and warns that the point is UNVERIFIED -- the
                      saddle is never returned as converged.  Cost: ``3 *
                      hold_sweeps`` steps to accept, up to ``9 *
                      hold_sweeps`` to reject; see
                      :func:`tenax.algorithms._ctm_hold.hold_test`.
        hold_perturbation: Relative size of the hold's perturbation (default
                      1e-6).  Keep it well above the point's residual
                      (``~conv_tol``) or the displacement sits on the
                      residual floor.
        strict:       If true, raise
                      :class:`~tenax.CTMNotConvergedError` (``site=
                      "ctm_tensor_2site"``) when the CTM does not converge
                      within ``max_iter`` -- including a criterion that was
                      blind, or a point the hold test could not verify --
                      instead of warning and returning the unconverged
                      environment.  Default ``False`` keeps the legacy
                      warn-and-return behaviour (#1059).

    Returns:
        ``(env_A, env_B)`` — converged CTMTensorEnv for each sublattice.

    Raises:
        CTMNotConvergedError: if ``strict`` and the CTM did not converge.
    """
    envs, info, detail = _ctm_tensor_multisite(
        {(0, 0): A, (1, 0): B},
        CHECKERBOARD_NEIGHBORS,
        chi,
        max_iter,
        conv_tol,
        renormalize,
        projector_method,
        qr_warmup_steps,
        projector_backward=projector_backward,
        recipe=recipe,
        # One extra frame: this wrapper sits between the helper and the
        # user, so the default 3 would name this line, not the caller's.
        _deprecation_stacklevel=4,
        hold_sweeps=hold_sweeps,
        hold_perturbation=hold_perturbation,
        _return_status=True,
        _warn_unconverged=not strict,
    )
    if strict and not info.converged:
        from tenax.algorithms._ctm_convergence_policy import CTMNotConvergedError

        raise CTMNotConvergedError(
            info, "ctm_tensor_2site", conv_tol=conv_tol, chi=chi, detail=detail
        )
    return envs[(0, 0)], envs[(1, 0)]


def ctm_hold_test(
    site_tensors: dict[Coord, Tensor],
    envs: dict[Coord, CTMTensorEnv],
    chi: int,
    *,
    neighbors: dict[Coord, dict[str, Coord]] | None = None,
    sweeps: int = DEFAULT_HOLD_SWEEPS,
    perturbation: float = DEFAULT_HOLD_PERTURBATION,
    key: jax.Array | None = None,
    renormalize: bool = True,
    projector_method: str = "svd",
    projector_backward: str = "auto",
    recipe: str = "2x2",
) -> HoldResult:
    """Diagnostic: is a converged CTM environment an attractor or a saddle?

    Runs the hold test that :func:`ctm_tensor_2site` applies when
    ``hold_sweeps > 0`` on an environment from anywhere -- a seed you are about
    to pass as ``optimize_gs_ad(envs_init=...)``, or the environment the
    implicit-AD forward returned.  The environment is perturbed by
    ``perturbation`` (relative), stepped ``sweeps`` times with the eager
    multisite sweep, and accepted only if the gauge-invariant motion
    contracts; see :func:`tenax.algorithms._ctm_hold.hold_test`.

    Args:
        site_tensors: ``{coord: site tensor}``, e.g. ``{(0, 0): A, (1, 0): B}``.
        envs:         ``{coord: CTMTensorEnv}`` to test.
        chi:          Environment bond dimension.
        neighbors:    Neighbour map.  Default: ``SINGLE_SITE_NEIGHBORS`` for
                      ``{(0, 0)}``, ``CHECKERBOARD_NEIGHBORS`` for
                      ``{(0, 0), (1, 0)}``; any other cell must pass it.
        sweeps:       Hold budget (default 40).
        perturbation: Relative perturbation (default 1e-6).
        key:          PRNG key for the perturbation (default ``PRNGKey(0)``).
        renormalize, projector_method, projector_backward, recipe: as for
                      :func:`ctm_tensor_2site`; use the values the
                      environment was converged with.

    Returns:
        :class:`~tenax.algorithms._ctm_hold.HoldResult` -- ``passed``,
        ``rate`` (fitted per-sweep growth of the perturbed motion), the
        per-sweep statistics and the sweeps spent.
    """
    if recipe == "1x1":
        _warn_recipe_1x1_deprecated("ctm_hold_test")
    if neighbors is not None:
        nbrs = neighbors
    elif set(envs) == {(0, 0)}:
        nbrs = SINGLE_SITE_NEIGHBORS
    elif set(envs) == {(0, 0), (1, 0)}:
        nbrs = CHECKERBOARD_NEIGHBORS
    else:
        # Codex P2 on #1058: guessing a topology for any other cell sends
        # neighbour lookups to coordinates the envs do not have.
        raise ValueError(
            f"ctm_hold_test: cannot infer neighbors for coordinates "
            f"{sorted(envs)}; pass neighbors= explicitly"
        )
    double_layers = {c: _build_double_layer_tensor(A) for c, A in site_tensors.items()}

    def _step(e):
        out, _, _ = _ctm_tensor_sweep_multisite(
            e,
            double_layers,
            nbrs,
            chi,
            renormalize,
            projector_method,
            projector_backward=projector_backward,
            recipe=recipe,
        )
        return out

    return hold_test(_step, envs, sweeps=sweeps, perturbation=perturbation, key=key)


def ctm_multisite(
    site_tensors: dict[str, Tensor],
    lattice: Lattice,
    chi: int,
    max_iter: int = 100,
    conv_tol: float = 1e-8,
    renormalize: bool = True,
    projector_method: str = "svd",
    qr_warmup_steps: int = 3,
    projector_backward: str = "auto",
    recipe: str = "2x2",
    hold_sweeps: int = 0,
    hold_perturbation: float = DEFAULT_HOLD_PERTURBATION,
) -> dict[str, CTMTensorEnv]:
    """Run multisite CTM to convergence for an arbitrary lattice.

    Translates the string-keyed ``Lattice.neighbor_map`` to the
    coordinate-based format expected by ``_ctm_tensor_multisite()``,
    then maps the results back to site names.

    Use this for unit cells with 3+ sites.  For 1- or 2-site cells,
    prefer ``ctm_tensor()`` or ``ctm_tensor_2site()`` which are
    optimized for those cases.

    Args:
        site_tensors:      ``{site_name: Tensor}`` for each site in
                           ``lattice.sites``.
        lattice:           A :class:`~tenax.core.lattice.Lattice` describing
                           the unit cell geometry.
        chi:               Environment bond dimension.
        max_iter:          Maximum CTM iterations.
        conv_tol:          Convergence tolerance on corner singular values.
        renormalize:       Renormalize environment at each step.
        projector_method:  ``"svd"`` (Fishman, default), ``"eigh"``, or ``"qr"``.
        qr_warmup_steps:   Number of eigh warm-up sweeps before QR kicks in.
        recipe:            ``"2x2"`` (default) — variPEPS-style 2x2 plaquette
                           projector; ``"1x1"`` — legacy single-site projector
                           pair (for backward-compat / regression bisection).
        hold_sweeps:       Hold test; see :func:`ctm_tensor_2site`.
        hold_perturbation: See :func:`ctm_tensor_2site`.

    Returns:
        ``{site_name: CTMTensorEnv}`` — converged environments.
    """
    # Validate: every lattice site must have a corresponding tensor
    missing = set(lattice.sites) - set(site_tensors.keys())
    if missing:
        raise ValueError(
            f"site_tensors is missing sites defined in lattice: {sorted(missing)}"
        )
    extra = set(site_tensors.keys()) - set(lattice.sites)
    if extra:
        raise ValueError(f"site_tensors contains sites not in lattice: {sorted(extra)}")

    # Validate lattice neighbor map topology
    required_dirs = {"left", "right", "top", "bottom"}
    map_missing = set(lattice.sites) - set(lattice.neighbor_map.keys())
    if map_missing:
        raise ValueError(
            f"lattice.neighbor_map is missing sites: {sorted(map_missing)}"
        )
    map_extra = set(lattice.neighbor_map.keys()) - set(lattice.sites)
    if map_extra:
        raise ValueError(
            f"lattice.neighbor_map contains unknown sites: {sorted(map_extra)}"
        )
    for site in lattice.sites:
        neighbors = lattice.neighbor_map[site]
        dirs = set(neighbors.keys())
        missing_dirs = required_dirs - dirs
        extra_dirs = dirs - required_dirs
        if missing_dirs or extra_dirs:
            raise ValueError(
                f"lattice.neighbor_map[{site!r}] has invalid directions: "
                f"missing={sorted(missing_dirs)}, extra={sorted(extra_dirs)}"
            )
        bad_neighbors = {
            direction: nb
            for direction, nb in neighbors.items()
            if nb not in lattice.sites
        }
        if bad_neighbors:
            raise ValueError(
                f"lattice.neighbor_map[{site!r}] has neighbors not in lattice.sites: "
                f"{bad_neighbors}"
            )

    # Map site names to coordinates: site_i -> (i, 0)
    name_to_coord: dict[str, Coord] = {
        name: (i, 0) for i, name in enumerate(lattice.sites)
    }
    coord_to_name: dict[Coord, str] = {v: k for k, v in name_to_coord.items()}

    # Translate site_tensors to coordinate keys
    coord_tensors: dict[Coord, Tensor] = {
        name_to_coord[name]: t for name, t in site_tensors.items()
    }

    # Translate neighbor_map to coordinate keys
    coord_neighbors: dict[Coord, dict[str, Coord]] = {
        name_to_coord[name]: {
            direction: name_to_coord[nb_name]
            for direction, nb_name in neighbors.items()
        }
        for name, neighbors in lattice.neighbor_map.items()
    }

    # Delegate to existing multisite CTM
    coord_envs = _ctm_tensor_multisite(
        coord_tensors,
        coord_neighbors,
        chi,
        max_iter,
        conv_tol,
        renormalize,
        projector_method,
        qr_warmup_steps,
        projector_backward=projector_backward,
        recipe=recipe,
        # One extra frame: this wrapper sits between the helper and the
        # user, so the default 3 would name this line, not the caller's.
        _deprecation_stacklevel=4,
        hold_sweeps=hold_sweeps,
        hold_perturbation=hold_perturbation,
    )

    # Map results back to site names
    return {coord_to_name[c]: env for c, env in coord_envs.items()}
