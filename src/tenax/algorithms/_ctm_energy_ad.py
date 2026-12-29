"""CTM-to-energy AD wrappers: Python-loop forward with configurable backward."""

from __future__ import annotations

__all__ = [
    "ctm_energy_explicit",
    "ctm_energy_implicit",
    "get_last_implicit_ad_diagnostics",
    "set_implicit_ad_norm_diagnostics",
]

import collections
import contextlib
import itertools
import logging
import math
import warnings
from functools import partial

import jax
import jax.numpy as jnp

from tenax.algorithms._arnoldi import arnoldi_spectral_radius_pytree
from tenax.algorithms._block_sparse_jit import _wants_no_fusion, block_sparse_jit
from tenax.algorithms._cache_fingerprint import callback_key_parts, lru_get, lru_put
from tenax.algorithms._ctm_loop_core import (
    _run_ctm_loop_with_bump,
    _validate_chi_bump_args,
)
from tenax.algorithms._ctm_projector_align import align_kwargs
from tenax.algorithms._ctm_python_loop import (
    _PROBE_TIE_RTOL,
    Coord,
    _converge_with_layout,
    _cycle_margin_fn,
    _make_jit_ctm_step,
    python_loop_ctm_converge,
)
from tenax.algorithms._ctm_tensor_convergence import (
    _corner_singular_values,
    _ctm_sv_diff,
    _forced_corner_rank,
    _max_env_leaf_diff,
    _max_virtual_bond_dim,
    _nan_safe_max,
    _warn_recipe_1x1_deprecated,
)
from tenax.algorithms._ctm_tensor_energy import (
    compute_energy_ctm_tensor,
    compute_energy_ctm_tensor_multisite,
    discard_traced_rdm_checks,
    recording_traced_rdms,
    replay_traced_rdm_checks,
)
from tenax.algorithms._ctm_tensor_init import (
    CTMTensorEnv,
    initialize_ctm_tensor_env,
)
from tenax.algorithms._gmres_lax import (
    gmres_pytree,
    gmres_single_matvec,
    neumann_then_gmres,
)
from tenax.algorithms.ad_utils import (
    CTMRGGradientError,
    _bond_gauge_families,
    _bond_phase_fix_envs,
    _bond_phase_fix_envs_jit,
    _phase_fix_ctm_tensor,
    _sigma_gauge_fix_env,
)
from tenax.algorithms.ipeps_config import resolve_forward_gauge

# Every ``forward_gauge`` value the implicit-AD path accepts.
_IMPLICIT_FORWARD_GAUGES = ("phase", "bond_phase", "sigma", "none")

_GMRES_LOGGER = logging.getLogger("tenax.ctm.gmres")


def _adjoint_converged(residual: float, b_norm: float, tol: float) -> bool:
    """Whether an adjoint solve met **the solver's own** criterion.  Fails closed.

    Two things this must get right.

    *The criterion.*  The eager adjoint solver ``gmres_single_matvec`` stops at
    ``‖r‖ <= max(tol·‖b‖, tol)`` (the same rule JAX GMRES gets from
    ``tol=tol, atol=tol``).  Gating on the relative residual alone
    (``‖r‖/‖b‖ <= tol``) is a *stricter* test, so whenever ``‖b‖ < 1`` the
    solver can legitimately stop above the gate and be reported as a failure.
    ``‖b‖`` is O(1) on this path (measured 1.285 on the D=2 chi=8 fixture), so
    that is one state away, not hypothetical — and a guard that cries wolf
    gets ignored, which would undo the point of #801.  The comparison
    therefore mirrors the solver exactly.

    *Failing closed.*  Written as ``residual <= threshold`` rather than
    ``not (residual > threshold)`` so a non-finite residual is reported as
    *not* converged.  ``nan > x`` is ``False``, so the naive spelling takes the
    silent branch exactly when the solve has blown up — the #796 failure shape,
    and the reason this is a named function with its own test rather than an
    inline comparison.

    Scaling by ``‖b‖`` reintroduces that hazard on the *threshold* side: if the
    RHS norm overflows, ``max(tol·inf, tol)`` is ``inf`` and every residual —
    ``inf`` included — passes ``r <= inf``, so a blown-up solve reads as
    converged.  Both inputs are therefore screened for finiteness up front.  An
    infinite or NaN ``‖b‖`` means the RHS is garbage, so no residual measured
    against it is meaningful, however small.
    """
    if not math.isfinite(residual) or not math.isfinite(b_norm):
        return False
    threshold = tol if not b_norm > 0 else max(tol * b_norm, tol)
    return bool(residual <= threshold)


def _adjoint_residual_and_rhs_norm(matvec, lam, rhs) -> tuple[float, float]:
    """``(‖(I - Jᵀ)λ - b‖, ‖b‖)`` for the adjoint system, as host floats.

    Both are needed: the gate compares against the solver's combined
    ``max(tol·‖b‖, atol)`` threshold, and the warning quotes the *relative*
    residual because that is the number a caller can interpret.

    Costs one extra matvec per backward.  That is one VJP through a CTM sweep
    against the ``gmres_maxiter`` (default 200) the solve itself is budgeted,
    so it is well under a percent of the backward — cheap enough to run
    unconditionally, which is the point: a diagnostic that has to be switched
    on does not catch the run that needed it.
    """

    def _norm(tree) -> float:
        return float(
            jax.device_get(
                jnp.sqrt(sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(tree)))
            )
        )

    resid = jax.tree.map(lambda a, b: a - b, matvec(lam), rhs)
    return _norm(resid), _norm(rhs)


def _best_adjoint_seed(matvec, rhs, candidates):
    """The candidate ``x0`` with the smallest residual, zero always included.

    GMRES minimises ``‖b - A x‖`` over ``x0 + Krylov``, so its final residual
    is bounded by its *starting* residual ``‖b - A x0‖`` — **not** by ``‖b‖``.
    Those coincide only at ``x0 = 0``.  Seed it anywhere else and the solver
    can hand back a ``λ`` worse than the trivial one, and be unable to recover
    if it stagnates.

    That is #858.  Every adjoint site here passed ``x0 = rhs`` — the first
    Neumann term of ``(I - Jᵀ)^-1 b``, which is a good seed while ``‖Jᵀb‖ <
    ‖b‖`` and a bad one otherwise.  On the C4v D=2 state with ``recipe="1x1"``
    (rank-1 corners at every χ, #723/#726) it is the latter, and the measured
    relative residuals were 9.0e-02, **1.581** and **2.103** — a ``λ`` that
    solves the adjoint equation worse than ``λ = 0``.  It read as the solver
    diverging, which GMRES cannot do.

    So the seed is *measured* rather than assumed.  Zero is always in the
    running, which makes "worse than λ = 0" structurally impossible rather
    than merely unlikely, and the warm start (#514/F3) and the Neumann term
    keep their benefit wherever they actually have one.

    Costs one matvec per candidate — two or three against the
    ``gmres_maxiter`` (default 200) the solve itself is budgeted, i.e. ~1.5%
    of the backward.  Same argument as :func:`_adjoint_residual_and_rhs_norm`,
    which already pays one unconditionally: a diagnostic or a safeguard that
    has to be switched on does not catch the run that needed it.

    Selection is done in **traced** arithmetic — norms compared with
    ``jnp.where`` rather than Python ``<`` — because one of the two call sites
    is inside ``_jit_gmres_solve``, which is ``jax.jit``-compiled.  Pulling the
    residuals to the host there would raise ``ConcretizationTypeError``, and a
    host-side variant that worked only on the eager path would leave the
    compiled path carrying the bug.

    Args:
        matvec:     The adjoint operator ``v -> (I - Jᵀ)v``.
        rhs:        ``b``.
        candidates: Seeds to consider, best-guess first.  ``None`` entries are
                    skipped, so a caller with no warm start can pass it
                    straight through.  Zero is the incumbent.

    Returns:
        The pytree among ``candidates + [0]`` minimising ``‖b - A x‖``.  A
        candidate must *strictly* beat the incumbent, so zero wins ties and
        an earlier candidate beats a later equal one.
    """

    def _l2(tree):
        return jnp.sqrt(sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(tree)))

    # ``x = 0`` is the incumbent and its residual is ``‖b - A·0‖ = ‖b‖``,
    # available without a matvec.
    best = jax.tree.map(jnp.zeros_like, rhs)
    best_resid = _l2(rhs)
    for cand in candidates:
        if cand is None:
            continue
        resid = _l2(jax.tree.map(lambda a, b: a - b, matvec(cand), rhs))
        # Strict ``<``, so a NaN residual never wins: every comparison against
        # NaN is False, which here means "keep the incumbent" — the fail-closed
        # direction.  ``>=`` would invert that.
        take = resid < best_resid
        best = jax.tree.map(lambda c, b: jnp.where(take, c, b), cand, best)
        best_resid = jnp.where(take, resid, best_resid)
    return best


@partial(
    block_sparse_jit,
    by_bond_dim=False,
    static_argnames=("apply_Jt", "chi", "pb", "tol", "maxiter", "restart"),
)
def _jit_gmres_one_matvec_solve(
    params_data_tuple,
    env_leaves,
    rhs,
    candidates,
    *,
    apply_Jt,
    chi,
    pb,
    tol,
    maxiter,
    restart,
):
    """The eager-GMRES adjoint solve: one compiled program, one J^T matvec.

    Replaces JAX's GMRES here, whose program inlined the matvec at three call
    sites, plus the standalone ``_jit_apply_Jt`` compile that chose the seed
    and measured the residual: four compiled copies of the CTM-sweep VJP,
    2,458 s + 435 s at D=2 chi=8 on CPU against 611 s for the fused Neumann
    module.  :func:`gmres_single_matvec` chooses the seed among
    ``candidates`` and zero by measured residual (#858) and returns the
    measured true residual, all with one matvec call site.

    ``apply_Jt`` is static and stable for the life of the dispatch entry, so a
    later backward with new values reuses the compiled loop (#1087).
    ``candidates`` must keep the same pytree structure from call to call --
    pass zeros, never ``None``, for a missing warm start -- or it recompiles.
    Returns ``(lam, abs_resid, b_norm)``.
    """

    def matvec(v):
        return apply_Jt(params_data_tuple, env_leaves, v, chi=chi, pb=pb)

    return gmres_single_matvec(
        matvec, rhs, list(candidates), tol=tol, maxiter=maxiter, restart=restart
    )


@partial(block_sparse_jit, static_argnames=("tol", "maxiter", "restart", "neumann"))
def _jit_joint_adjoint_solve(
    vjp_joint, rhs, init_lam, use_init, *, tol, maxiter, restart, neumann
):
    """The joint adjoint solve on the saved linearisation: one program, one J^T.

    ``vjp_joint`` is the gauge-fixed sweep's pullback over ``(params, env)``
    from ``_jit_linearize_joint``: ``vjp_joint(v) == (J_params^T v,
    J_env^T v)``.  :func:`neumann_then_gmres` runs the Neumann loop (with
    ``neumann``, the fixed-point method) and then GMRES on
    ``(I - J_env^T) lam = rhs`` at one matvec call site, and carries
    ``J_params^T`` of its best iterate, so the chain rule's indirect term comes
    out of the solve and ``_jit_chain_rule`` never compiles (#1123).  Before,
    the Neumann loop and the joint GMRES solve were two programs, each with its
    own copy of the transpose (spec
    2026-10-25-single-transpose-adjoint-design.md).  Call it through
    :func:`_fusion_variant` with ``by_bond_dim=True``: it holds the params VJP
    and its arguments carry no ``SymmetricTensor``.  ``init_lam`` must keep
    ``rhs``'s pytree structure from call to call or it recompiles (#1087).
    Returns :func:`neumann_then_gmres`'s 9-tuple.
    """

    def jt_aux(v):
        params_ct, env_ct = vjp_joint(tuple(v))
        return env_ct, params_ct

    return neumann_then_gmres(
        jt_aux,
        rhs,
        init_lam,
        use_init,
        tol=tol,
        maxiter=maxiter,
        restart=restart,
        neumann=neumann,
    )


def _neumann_loop(apply_Jt, dE_denv, init_lam, use_init, *, tol, maxiter):
    """The adjoint fixed point ``λ_{k+1} = b + Jᵀλ_k``, ``b = dE_denv``, as one
    ``lax.while_loop``.

    Used by ``_jit_fused_fixed_point_bwd`` (``"separate"``).  The ``"joint"``
    chain rule runs the same arithmetic as the first phase of
    :func:`neumann_then_gmres`.
    ``apply_Jt`` returns ``Jᵀ v`` (not ``(I - Jᵀ) v``).  Cold start
    (``use_init`` false) seeds from ``dE_denv``; ``use_init`` is traced, so warm
    and cold calls share one compiled program.  Returns
    ``(diverged, converged, n_iter, lam_final, abs_resid, b_norm)``; see
    ``_jit_fused_fixed_point_bwd`` for what each one means.
    """
    # --- 3. Adjoint fixed-point inside lax.while_loop ---
    # ``init_lam`` is the caller-supplied warm-start seed (cold-start
    # uses ``dE_denv``; warm-start uses the previous ``lam_final``).
    # The RHS ``b = dE_denv`` of the Neumann step ``λ_{k+1} = b + J^T λ_k``
    # is unchanged — only the initial guess is seeded from cache.
    real_dtype = jnp.real(dE_denv[0]).dtype if dE_denv else jnp.float64
    # Cold start seeds from this program's own dE_denv: passing it in
    # from the standalone _jit_dE_denv compiled a second copy of the
    # energy VJP just to make the seed.  ``use_init`` is traced, so warm
    # and cold calls share this compiled program.
    init_lam_local = tuple(jnp.where(use_init, w, d) for w, d in zip(init_lam, dE_denv))
    init_diff = jnp.array(jnp.inf, dtype=real_dtype)
    init_k = jnp.array(0, dtype=jnp.int32)
    init_diverged = jnp.array(False)
    # Fails closed: if the body never runs (gmres_maxiter=0) this stays inf
    # and ``_adjoint_converged`` reports not-converged rather than nothing.
    init_resid = jnp.array(jnp.inf, dtype=real_dtype)

    tol_arr = jnp.array(tol, dtype=real_dtype)
    maxiter_arr = jnp.array(maxiter, dtype=jnp.int32)

    def cond_fn(carry):
        _lam, prev_diff, k, diverged, _resid = carry
        return (k < maxiter_arr) & (~diverged) & (prev_diff > tol_arr)

    def body_fn(carry):
        lam, prev_diff, k, _diverged, _resid = carry
        jt_lam = apply_Jt(lam)
        new_lam = tuple(b + j for b, j in zip(dE_denv, jt_lam))
        delta = tuple(n - p for n, p in zip(new_lam, lam))
        diff = sum(jnp.linalg.norm(d) for d in delta).astype(real_dtype)
        # ‖(I - Jᵀ)λ_k - b‖ for free: the Neumann step *is* the residual,
        #   λ_{k+1} - λ_k = b + Jᵀλ_k - λ_k = b - (I - Jᵀ)λ_k
        # so this is one L2 over an array already formed, not a second Jᵀ
        # application.  Kept separate from ``diff``, which is an ℓ1-of-ℓ2
        # sum over leaves and drives the stopping criterion — the two are
        # different norms and only this one is what the GMRES branch gates
        # and reports (#824).
        resid = jnp.sqrt(sum(jnp.sum(jnp.abs(d) ** 2) for d in delta)).astype(
            real_dtype
        )
        # Divergence guard: same trigger as F2 Python loop.
        new_diverged = (diff > prev_diff) & (k > jnp.array(5, jnp.int32))
        return (new_lam, diff, k + jnp.array(1, jnp.int32), new_diverged, resid)

    lam_final, final_diff, n_iter, diverged, abs_resid = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (init_lam_local, init_diff, init_k, init_diverged, init_resid),
    )
    converged = final_diff <= tol_arr
    b_norm = jnp.sqrt(sum(jnp.sum(jnp.abs(b) ** 2) for b in dE_denv)).astype(real_dtype)
    return diverged, converged, n_iter, lam_final, abs_resid, b_norm


def _fusion_variant(prog, params_data_tuple, *, by_bond_dim):
    """``prog.block_sparse`` when the site tensors call for it, else ``prog.dense``.

    A program that takes the sweep's pullback (a ``jax.tree_util.Partial`` of
    plain arrays) has no ``SymmetricTensor`` argument, so ``block_sparse_jit``'s
    own dispatch would always pick the fused CPU variant.  The site tensors
    decide instead, by the rule the program would have used on
    ``(params, env)``: ``by_bond_dim=True`` for a joint program, ``False`` for
    one that is the sweep VJP only.
    """
    if _wants_no_fusion((params_data_tuple,), {}, None, by_bond_dim):
        return prog.block_sparse
    return prog.dense


# #1028: the flowing projector backward, and the frozen value its backward
# falls back to when the flowing adjoint is not solvable (see ``f_bwd``).
# "auto" is the frozen default every non-flow caller already runs.
_PROJECTOR_BACKWARD_FLOW = "flow"
_PROJECTOR_BACKWARD_FROZEN = "auto"

# #1111: a flowing-projector gradient on a non-stationary forward is checked
# against one extra forward energy evaluation along its own descent
# direction.  r = (E(x - h G/|G|) - E(x)) / (-h |G|) must lie in
# [MIN, MAX].  Measured on 15 fixtures (h = 1e-4, CPU): garbage flow
# gradients (1497x / 7128x / 86x off finite differences, the last at D=3
# chi=12) gave r = 0.000 / 0.001 / 0.002; good flow 0.97-1.24; frozen
# 1.00-1.54.  The upper bound catches a gradient that is too small, the
# symmetric failure.
_FLOW_SLOPE_RATIO_MIN = 0.5
_FLOW_SLOPE_RATIO_MAX = 2.0
_FLOW_SLOPE_STEP = 1e-4  # h = _FLOW_SLOPE_STEP * ||x||

# #1275: a flowing adjoint that misses ``gmres_tol`` but ends at or below this
# relative residual is not discarded at once: its gradient must pass the slope
# check above (on any forward, stationary or not).  On a state with exactly
# degenerate corner values the flowing residual stops falling, whatever the
# Krylov budget: measured on the #1136 D=3 SU state, 1.2e-8 at chi=8 and
# 1.14e-4 at chi=16.  That part of dE/denv lies in a near-null space of the
# flowing (I - J^T) (8 singular values 1e-11..4e-9 at chi=8, b's projection
# on them ~2e-9), which the gradient does not see: kept at the plateau, the
# flowing gradient agreed with finite differences to 1e-8 (chi=8) and 2.6e-6
# (chi=16), where the frozen fallback was 3.7% and 5.0% off.
_FLOW_PLATEAU_RESIDUAL_MAX = 1e-3


# #1116 item 2: the probe below runs inside a custom_vjp backward, and JAX
# runs each backward equation under the context recorded at trace time
# (``with eqn.ctx.manager:`` in jax/_src/interpreters/ad.py).  That context
# sets the abstract-mesh config to ``get_abstract_mesh()``, which normalises
# the top-level value to the empty ``AbstractMesh(())``; the jit and eager
# dispatch caches key on the raw value, so every jit (``_step``,
# ``_bond_phase_fix_envs``, ``_jit_forward_energy``) and eager primitive the
# forward had already compiled at top level compiled again inside the probe.
# Measured on CPU (forward pre-warmed, one-time per process per signature):
# the D=2 chi=4 1-site limit cycle 115 compiles / 3.69 s in the probe ->
# 0 / 0.08 s, its whole grad 9.68 s -> 5.90 s;
# the D=2 chi=4 2-site pair 99 compiles / 4.4 s -> 0 / 0.15 s, its cold grad
# 21.7 s -> 17.1 s.  The probe therefore runs with the key put back to the
# top-level value.  Numerically nothing changes (the empty mesh is what the
# top-level value means); only the cache key does.
#
# The top-level value is the thread-local ``config_ext.unset`` sentinel,
# which reads as ``None`` only through the global default.  A literal
# ``None`` is NOT equivalent: ``use_abstract_mesh.__enter__``
# (jax/_src/mesh.py:619) accepts ``unset`` but calls ``prev.empty`` on
# anything else, so a ``jax.debug.callback`` in the energy (it enters
# ``use_abstract_mesh``) crashed with AttributeError whenever the CPU
# callback ran on the calling thread -- measured 2 of 6 runs, each turning
# the check inconclusive and the gradient frozen.  The swap and restore use
# ``swap_local`` / ``set_local`` exactly as JAX's own ``JaxprEqnContext``
# does (jax/_src/core.py:352/362).
#
# PRIVATE JAX API (``jax._src.config.abstract_mesh_context_manager`` with
# ``value`` / ``swap_local`` / ``set_local``, and ``config_ext.unset``, on
# JAX 0.10.2).  Guarded: if any of it is missing (older JAX such as the
# 0.4.35 floor, or a future rename) the helper is a no-op, never an error.
# It swaps only when BOTH (a) the forward of this backward ran with no mesh
# set (the thread-local value was ``unset``; recorded in ``f_fwd``, because
# inside the backward a caller's explicit ``use_abstract_mesh(AbstractMesh((),
# ()))`` is the very same interned object as the normalised sentinel) and
# (b) the current value is JAX's canonical ``empty_abstract_mesh`` with no
# ``abstract_device``.  A caller's mesh -- with axes, with an abstract device
# for cross-platform lowering, or an explicit empty one -- is left alone
# (Codex on #1121).  Delete this once JAX normalises the key upstream (worth an
# upstream issue: the unset key and the empty AbstractMesh should hit the
# same cache entry).
try:
    from jax._src import config as _jax_src_config
except ImportError:  # pragma: no cover - private module moved
    _jax_src_config = None

try:
    from jax._src.mesh import empty_abstract_mesh as _CANONICAL_EMPTY_MESH
except ImportError:  # pragma: no cover - private name moved
    _CANONICAL_EMPTY_MESH = None

_MISSING = object()


def _abstract_mesh_manager():
    """``(manager, top-level value)`` of the private abstract-mesh config, or
    ``None`` if this JAX lacks any part of it."""
    mgr = getattr(_jax_src_config, "abstract_mesh_context_manager", None)
    unset = getattr(getattr(_jax_src_config, "config_ext", None), "unset", _MISSING)
    if (
        mgr is None
        or unset is _MISSING
        or not all(
            hasattr(mgr, a) for a in ("value", "get_local", "swap_local", "set_local")
        )
    ):
        return None
    return mgr, unset


def _mesh_at_top_level() -> bool:
    """True iff no abstract mesh is set on this thread (the value is ``unset``).

    Called in the forward; ``False`` whenever the private API is missing or a
    caller set any mesh, so the backward's probe then never swaps."""
    found = _abstract_mesh_manager()
    if found is None:
        return False
    try:
        return found[0].get_local() is found[1]
    except Exception:  # noqa: BLE001 -- private API; never fail the forward
        return False


def _is_canonical_empty_mesh(value) -> bool:
    """True only for JAX's normalised no-mesh value: the canonical
    ``empty_abstract_mesh`` with no ``abstract_device``."""
    return (
        _CANONICAL_EMPTY_MESH is not None
        and (value is _CANONICAL_EMPTY_MESH or value == _CANONICAL_EMPTY_MESH)
        and getattr(value, "abstract_device", None) is None
    )


@contextlib.contextmanager
def _top_level_mesh_context(forward_at_top_level: bool):
    """Run the body under the top-level abstract-mesh key; see above.

    ``forward_at_top_level`` is ``_mesh_at_top_level()`` recorded by the
    forward this backward belongs to."""
    found = _abstract_mesh_manager()
    swap = False
    if forward_at_top_level and found is not None:
        try:
            swap = _is_canonical_empty_mesh(found[0].value)
        except Exception:  # noqa: BLE001 -- private API; never fail the backward
            swap = False
    if not swap:
        yield
        return
    mgr, top_level = found
    try:
        prev = mgr.swap_local(top_level)
    except Exception:  # noqa: BLE001 -- private API; never fail the backward
        swap = False
    if not swap:
        yield
        return
    try:
        yield
    finally:
        mgr.set_local(prev)


def _slope_probe_energy(run_forward, compute_energy, site_tensors):
    """``(real energy, chi_post)`` of the implicit-AD forward at ``site_tensors``.

    The #1111 slope check's one extra forward.  Module level so tests can
    replace it; it is the same ``_run_forward`` + ``_compute_energy`` pair the
    forward itself uses, so the check evaluates exactly the differentiated
    function.
    """
    envs, chi_post = run_forward(site_tensors)
    return float(jnp.real(compute_energy(site_tensors, envs))), int(chi_post)


def _warn_if_adjoint_unconverged(
    matvec, lam, rhs, *, tol: float, maxiter: int, restart: int
) -> float:
    """Measure the adjoint residual and warn when the solve did not converge.

    The solver's own status flag cannot do this job:
    ``jax.scipy.sparse.linalg.gmres`` returns ``info = 0`` whether or not it
    converged (measured: ``maxiter=1, restart=1`` on a 2x2 system returns
    ``info = 0`` at residual 0.54).  Both call sites here previously bound that
    flag and discarded it, so reading it would have looked like a fix and
    changed nothing.  The residual is therefore measured directly.

    Reports rather than raises: ``λ`` is still the best available solution, and
    an iPEPS optimization that aborts mid-run on one bad backward is usually
    worse for the caller than one that continues with a warned-about gradient.
    The C4v sibling (#716) makes the same choice.

    The fused fixed-point branch does not come through here.  It cannot: this
    *measures* the residual with an extra matvec, and that branch already has
    the residual for free (its Neumann step is the residual) while an extra
    matvec would cost it +18% of the backward.  It also does not need the
    warning — see ``_jit_fused_fixed_point_bwd``, where reaching the caller at
    all implies the residual already cleared ``tol``.
    """
    return _measure_adjoint(
        matvec, lam, rhs, tol=tol, maxiter=maxiter, restart=restart, warn=True
    )[0]


def _report_adjoint(
    abs_resid: float,
    b_norm: float,
    *,
    tol: float,
    maxiter: int,
    restart: int,
    warn: bool,
    stacklevel: int = 3,
) -> tuple[float, bool]:
    """``(relative residual, converged)`` from a residual already measured.

    The threshold and the warning of :func:`_measure_adjoint`, for a solver
    that returns its own true residual (:func:`gmres_single_matvec`) and so
    needs no extra matvec.  Fails closed on NaN via ``_adjoint_converged``.
    """
    rel = abs_resid / b_norm if b_norm > 0 else abs_resid
    converged = _adjoint_converged(abs_resid, b_norm, tol)
    if warn and not converged:
        warnings.warn(
            f"Implicit-AD CTM: adjoint solve did not converge (relative "
            f"residual {rel:.3e} > gmres_tol {tol:.1e} after gmres_maxiter="
            f"{maxiter} iterations of a {restart}-dimensional Krylov space). "
            "The gradient contracts a λ that does not solve "
            "(I - Jᵀ)λ = dE/denv, so it is wrong by roughly that relative "
            "amount and nothing downstream can tell. Raise gmres_maxiter/"
            "gmres_restart, or loosen gmres_tol if this residual is "
            "acceptable for your use.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    return rel, converged


def _measure_adjoint(
    matvec, lam, rhs, *, tol: float, maxiter: int, restart: int, warn: bool
) -> tuple[float, bool]:
    """``(relative residual, converged)`` of an adjoint solve; warn if asked.

    The body of :func:`_warn_if_adjoint_unconverged`, with the warning made
    optional: the flowing-projector attempt (#1028) measures silently, because
    a failed solve there is retried with frozen projectors rather than
    consumed.
    """
    abs_resid, b_norm = _adjoint_residual_and_rhs_norm(matvec, lam, rhs)
    return _report_adjoint(
        abs_resid,
        b_norm,
        tol=tol,
        maxiter=maxiter,
        restart=restart,
        warn=warn,
        stacklevel=4,
    )


def _default_energy(site_tensors, envs, gate, coords, neighbors):
    """Compute default energy: single-site or multisite depending on unit cell."""
    if len(coords) == 1:
        coord0 = coords[0]
        return compute_energy_ctm_tensor(site_tensors[coord0], envs[coord0], gate)
    else:
        return compute_energy_ctm_tensor_multisite(site_tensors, envs, neighbors, gate)


def _record_explicit_forward_verdict(
    site_tensors, envs_prev, envs, *, conv_tol: float, iterations: int
) -> None:
    """Write the explicit forward's verdict under the implicit path's keys (#1084).

    The residual is the CTM loop's ``"sv"`` metric on the last differentiated
    sweep, measured on stop-gradient copies so the gradient is unchanged.  A
    NaN residual is not below ``conv_tol``, so it reads as unconverged.
    """
    reset_forward_diagnostics()
    max_rank = _forced_corner_rank(
        max(_max_virtual_bond_dim(A) ** 2 for A in site_tensors.values())
    )
    residual = 0.0
    for c in sorted(envs):
        sv = _corner_singular_values(jax.lax.stop_gradient(envs[c].C1))
        sv_prev = _corner_singular_values(jax.lax.stop_gradient(envs_prev[c].C1))
        residual = _nan_safe_max(
            residual, float(_ctm_sv_diff(sv, sv_prev, max_rank=max_rank))
        )
    _F3_LAST_DIAGNOSTICS["forward_converged"] = bool(residual < conv_tol)
    _F3_LAST_DIAGNOSTICS["forward_iterations"] = int(iterations)
    _F3_LAST_DIAGNOSTICS["forward_sv_diff"] = residual
    _F3_LAST_DIAGNOSTICS["forward_best_iteration"] = int(iterations)


def ctm_energy_explicit(
    site_tensors: dict[Coord, object],
    neighbors: dict[Coord, dict[str, Coord]],
    gate,
    *,
    chi: int = 20,
    warmup_steps: int = 3,
    backprop_steps: int = 20,
    backward_steps: int | None = None,
    projector_method: str = "svd",
    renormalize: bool = True,
    projector_backward: str = "auto",
    env_init: dict[Coord, CTMTensorEnv] | None = None,
    energy_fn=None,
    # NEW (#514) — in-CTM χ-bump knobs.  Defaults preserve existing
    # bump-off contract.  When ``ctmrg_heuristic_increase_chi=True``,
    # the warmup phase honors the bump; the backprop phase always uses
    # a fixed chi (post-warmup value) for tape integrity.
    ctmrg_heuristic_increase_chi: bool = False,
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6,
    ctmrg_heuristic_increase_chi_step_size: int = 2,
    chi_max: int | None = None,
    conv_tol: float | None = None,
    max_iter: int = 100,
) -> jnp.ndarray:
    """Compute iPEPS energy with explicit-differentiation backward.

    Forward: warmup (no grad, optionally bump-aware) + checkpointed CTM
    sweeps at fixed chi.
    Backward: standard JAX autodiff through checkpointed sweeps.

    When ``ctmrg_heuristic_increase_chi=True`` is passed, the warmup phase
    grows chi reactively (variPEPS-style; Issue #492) up to ``chi_max``.
    The backprop phase uses the final post-warmup chi as a Python int so
    JAX traces the checkpointed sweep once and reuses across all backprop
    iterations — bump cannot fire during backprop.

    When ``backward_steps=K`` is set (TBPTT; #506), only the last ``K`` of
    the ``backprop_steps`` sweeps are differentiated; the leading
    ``backprop_steps - K`` sweeps run under ``jax.lax.stop_gradient`` so
    JAX skips their backward.  CTM converges geometrically, so the early
    backward contribution is bounded by ``ρ^K × (full contribution)`` —
    negligible for ρ≲0.5 and K≳10.  ``None`` (default) preserves the
    full backward.

    With ``conv_tol`` set (#1084), the warmup runs until the corner
    singular values settle below ``conv_tol``: at least ``warmup_steps``
    sweeps, at most ``max(max_iter, warmup_steps)``.  The differentiated
    sweeps then start at a CTM fixed point, as a warm-started call already
    does.  The forward verdict goes to ``get_last_implicit_ad_diagnostics()``
    under the implicit path's keys: ``forward_converged`` is True when the
    last differentiated sweep moved the corner singular values by less
    than ``conv_tol``.  The ``"sv"`` metric is the only one available here,
    since this path applies no gauge fix.  ``None`` (default) keeps the
    fixed ``warmup_steps`` and writes no verdict.
    """
    if backward_steps is not None:
        if backward_steps < 1:
            raise ValueError(
                "backward_steps must be >= 1 (or None to disable TBPTT), "
                f"got {backward_steps}"
            )
        if backward_steps > backprop_steps:
            raise ValueError(
                f"backward_steps ({backward_steps}) cannot exceed "
                f"backprop_steps ({backprop_steps}); set to None to "
                "backprop through all sweeps."
            )
    # ---- validation (mirror ctm_energy_implicit / _sigma_gauged_ctm_converge) ----
    chi_current = _validate_chi_bump_args(
        chi=chi,
        chi_max=chi_max,
        env_init=env_init,
        bump_enabled=ctmrg_heuristic_increase_chi,
        bump_step_size=ctmrg_heuristic_increase_chi_step_size,
    )

    jit_step = _make_jit_ctm_step(neighbors)
    envs = (
        env_init
        if env_init is not None
        else {
            c: initialize_ctm_tensor_env(A, chi_current)
            for c, A in site_tensors.items()
        }
    )

    # ---- WARMUP — bump-aware, no-grad ----
    if conv_tol is not None:
        # #1084: converge the warmup, so the unrolled sweeps start at a
        # fixed point even from a cold start (3 + 20 cold sweeps leave a
        # corner-SV residual of 1e-5 to 1e-4 at D=3).  Its output is
        # stop-gradient anyway; stop-gradient inputs keep its convergence
        # test's ``float`` off the AD tracers.
        warmup_result = _run_ctm_loop_with_bump(
            jit_step,
            jax.lax.stop_gradient(site_tensors),
            jax.lax.stop_gradient(envs),
            chi_current=chi_current,
            chi_max=chi_max,
            bump_enabled=ctmrg_heuristic_increase_chi,
            bump_threshold=ctmrg_heuristic_increase_chi_threshold,
            bump_step_size=ctmrg_heuristic_increase_chi_step_size,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
            gauge_fix_fn=None,
            max_iter=max(max_iter, warmup_steps),
            min_iter=warmup_steps,
            conv_tol=conv_tol,
            conv_method="sv",
            plateau_patience=None,
        )
        envs = jax.tree.map(jax.lax.stop_gradient, warmup_result.envs)
        chi_post_warmup = warmup_result.final_chi
        warmup_sweeps = warmup_result.iterations
    elif warmup_steps > 0:
        warmup_result = _run_ctm_loop_with_bump(
            jit_step,
            site_tensors,
            envs,
            chi_current=chi_current,
            chi_max=chi_max,
            bump_enabled=ctmrg_heuristic_increase_chi,
            bump_threshold=ctmrg_heuristic_increase_chi_threshold,
            bump_step_size=ctmrg_heuristic_increase_chi_step_size,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
            gauge_fix_fn=None,  # warmup historically no gauge-fix
            max_iter=warmup_steps,
            min_iter=warmup_steps + 1,  # disables early-exit
            conv_tol=1e30,  # never satisfies
            conv_method="sv",
            plateau_patience=None,
        )
        envs = jax.tree.map(jax.lax.stop_gradient, warmup_result.envs)
        chi_post_warmup = warmup_result.final_chi
    else:
        chi_post_warmup = chi_current

    # ---- BACKPROP — fixed chi (tape integrity) ----
    def _step_envs_only(st, e):
        envs_out, _eps, _smin = jit_step(
            st,
            e,
            chi=chi_post_warmup,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
        )
        return envs_out

    # TBPTT split (#506): leading ``truncated`` sweeps stop-gradient, last
    # ``backward_steps`` sweeps remain differentiated.  When backward_steps
    # is None we backprop through everything (preserves pre-#506 contract).
    truncated = 0 if backward_steps is None else max(0, backprop_steps - backward_steps)
    for _ in range(truncated):
        envs = jax.lax.stop_gradient(_step_envs_only(site_tensors, envs))
    envs_before_last = envs
    for _ in range(backprop_steps - truncated):
        envs_before_last = envs
        envs = jax.checkpoint(_step_envs_only)(site_tensors, envs)
    if conv_tol is not None:
        _record_explicit_forward_verdict(
            site_tensors,
            envs_before_last,
            envs,
            conv_tol=conv_tol,
            iterations=warmup_sweeps + backprop_steps,
        )

    if energy_fn is not None:
        return energy_fn(site_tensors, envs, gate)
    coords = sorted(site_tensors.keys())
    return _default_energy(site_tensors, envs, gate, coords, neighbors)


# ---------------------------------------------------------------------------
# Implicit differentiation path: Python-loop forward + GMRES backward
# ---------------------------------------------------------------------------


def ctm_energy_implicit(
    site_tensors: dict[Coord, object],
    neighbors: dict[Coord, dict[str, Coord]],
    gate,
    *,
    chi: int = 20,
    max_iter: int = 100,
    conv_tol: float = 1e-8,
    projector_method: str = "svd",
    renormalize: bool = True,
    projector_backward: str = "auto",
    qr_warmup_steps: int = 3,
    chi_ramp=None,
    env_init=None,
    forward_gauge: str = "auto",
    conv_method: str = "sv",
    min_iter: int = 4,
    gmres_tol: float = 1e-6,
    gmres_maxiter: int = 200,
    gmres_restart: int = 30,
    energy_fn=None,
    arnoldi_precheck: bool = False,
    adjoint_method: str = "fixed_point",
    plateau_patience: int | None = None,
    ctmrg_heuristic_increase_chi: bool = False,
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6,
    ctmrg_heuristic_increase_chi_step_size: int = 2,
    chi_max: int | None = None,
    recipe: str = "2x2",
    device_mesh=None,
    ctm_chunk_size: int | None = None,
    mixing: float = 0.0,
    anderson_depth: int = 0,
    adjoint_chain_rule: str = "auto",
) -> jnp.ndarray:
    """Compute iPEPS energy with implicit-differentiation backward (GMRES).

    Forward: Python-loop CTM convergence with sigma gauge fixing.
    Backward: JIT-fused GMRES solve of ``(I - J_env^T) lam = dE/denv``,
    then chain rule to site tensor gradients.

    The forward applies gauge fixing (``forward_gauge``) at each CTM step,
    *intended* to make the converged environment an element-wise fixed
    point.  Measured (#841), no available gauge achieves that on the 2x2
    recipe — see the ``forward_gauge`` argument below and the stationarity
    warning the forward now emits.  The backward VJP is taken through the
    gauge-fixed step function.

    Uses SVD projectors with Lorentzian-regularized backward by default.
    SVD projectors achieve element-wise CTM convergence (no eigh sign
    ambiguity), and Lorentzian regularization provides correct truncation
    gradients through the fixed point (Francuz et al., PRR 7, 013237).

    Args:
        site_tensors:      Map from coordinate to iPEPS site tensor (Tensor).
        neighbors:         Map from coordinate to direction->neighbor coordinate.
        gate:              2-site Hamiltonian gate.
        chi:               Environment bond dimension.
        max_iter:          Maximum CTM iterations.
        conv_tol:          Convergence tolerance on corner singular values.
        projector_method:  ``"svd"`` (default), ``"eigh"``, or ``"qr"``.
        recipe:            CTM sweep recipe for BOTH the forward and the
                           fixed-point adjoint: ``"2x2"`` (Fishman plaquette,
                           default) or ``"1x1"`` (1-site moves that honor
                           ``projector_method``, incl. reduced-corner "qr").
                           Both passes use the same recipe so the adjoint
                           differentiates the sweep the forward converged.
        renormalize:       Renormalize environments after each sweep.
        projector_backward: ``"auto"`` (default) resolves as in
                           ``CTMConfig.effective_projector_backward``:
                           ``"flow"`` (the 2x2 projectors' dP/dA reach the
                           gradient, #1028) where ``forward_gauge`` resolves
                           to ``"bond_phase"`` on the ``"2x2"`` recipe, else
                           ``"lorentzian"``.  Before #841 the default was
                           ``"lorentzian"``, which freezes the 2x2 projectors:
                           on a near-optimal D=3 state that gradient had the
                           wrong sign.  Explicit values: ``"flow"``,
                           ``"lorentzian"`` or ``"standard"``.
        qr_warmup_steps:   Number of eigh warm-up sweeps before QR kicks in.
        chi_ramp:          Optional chi-ramp schedule.
        env_init:          Optional initial environments.
        gmres_tol:         GMRES relative tolerance.
        gmres_maxiter:     GMRES maximum iterations.
        gmres_restart:     GMRES restart parameter.
        forward_gauge:     Gauge fixing in forward/backward: ``"auto"``
                           (default, as in ``CTMConfig``) -- resolved here to
                           ``"bond_phase"`` (``"phase"`` when ``chi_ramp`` is
                           set) by ``ipeps_config.resolve_forward_gauge`` --
                           or explicitly ``"phase"``, ``"bond_phase"`` (see
                           below), ``"sigma"`` (transfer-matrix eigenvector
                           alignment) or ``"none"`` (no gauge fixing).

                           Measured on the 2x2 recipe (#841/#798, near-optimal
                           D=3 state, chi=27): all three converge to the same
                           energy (sigma-vs-phase parity 3e-15 post-#798), but
                           NONE reaches an element-wise fixed point — the
                           stationarity residual plateaus at O(0.4-0.6) for
                           every gauge, because the residual freedom lives in
                           per-bond-index Z2 signs (and near-degenerate
                           multiplet rotations) that none of these constructions
                           pin: the transfer-matrix eigenvector behind
                           ``"sigma"`` has no weight on precisely those weak
                           directions.  The implicit gradient there measured
                           slope_fd/|g| = 0.131 for ``"phase"`` and -0.008 for
                           ``"sigma"`` (direction inverted), so ``"sigma"`` is
                           NOT a repair for #841; prefer the default
                           ``"phase"`` and heed the stationarity warning.

                           ``"bond_phase"`` (#841; what the ``CTMConfig``
                           default ``"auto"`` selects on this path): ``"phase"`` plus
                           one unit-modulus factor per chi index of every
                           bond family, aligned to the previous environment
                           (``ad_utils._bond_phase_fix_envs``).  An exact
                           gauge transform that pins exactly those
                           per-bond-index Z2 signs; on the D=3 chi=12
                           fermionic t-V state it removes the period-2 sign
                           cycle that holds ``"phase"`` at a stationarity
                           residual of 0.805.  Not supported with
                           ``chi_ramp``.
        conv_method:       Convergence criterion: ``"sv"`` (corner singular
                           values, default) or ``"elementwise"`` (max element-wise
                           difference across all env tensors).
        min_iter:          Minimum iterations before checking convergence.
        energy_fn:         Optional custom energy function ``(A, env, gate) -> scalar``.
        arnoldi_precheck:  If True, run 20-step Arnoldi to estimate rho(J^T)
                           before GMRES. Raises ``CTMRGGradientError`` if
                           rho >= 1. Enable when the caller has recovery logic.
        adjoint_method:    ``"fixed_point"`` (default) runs a Python-loop
                           Neumann iteration ``λ_{k+1} = b + J^T λ_k``
                           that mirrors variPEPS's ``_ctmrg_rev_workhorse``
                           and converges geometrically when ρ(J^T) < 1.
                           ``"gmres"`` retains the eager Krylov solve as
                           an opt-out for divergent edge cases.  Both
                           paths reuse ``gmres_tol`` / ``gmres_maxiter``.
        ctmrg_heuristic_increase_chi:
                           If True, run variPEPS-style in-CTM chi bumping
                           toward ``chi_max`` when the smallest retained
                           singular value drops below
                           ``ctmrg_heuristic_increase_chi_threshold``.
                           Requires ``chi_max`` to be set and is mutex
                           with ``chi_ramp``.  Defaults to False
                           (existing behaviour).

                           The backward pass is chi-locked to the
                           post-bump chi via JAX JIT static_argnames
                           (see docs/plans/2026-05-20-chi-lock-design.md):
                           the four backward JIT helpers re-trace one
                           compiled binary per distinct chi value
                           visited.  At defaults (chi 9 -> chi_max 24,
                           step 2) this is ~8 traces per helper,
                           amortised across the optimizer run.
        ctmrg_heuristic_increase_chi_threshold:
                           Smallest-S threshold that triggers an in-CTM
                           chi bump.  Default ``1e-6``.
        ctmrg_heuristic_increase_chi_step_size:
                           Number of additional chi units added per bump.
                           Default ``2``.
        chi_max:           Optional ceiling for in-CTM chi bumping.
                           Required when ``ctmrg_heuristic_increase_chi``
                           is True.
        mixing:            Linear mixing of the forward CTM iterate (#1060),
                           see ``python_loop_ctm_converge``.  The fixed point,
                           and so the adjoint's linearization point, is the
                           same as without mixing.
        anderson_depth:    Anderson acceleration of the same iterate
                           (#1264), see ``python_loop_ctm_converge``; the
                           fixed point is again the plain iteration's.
        adjoint_chain_rule: ``"auto"`` (default, runs ``"joint"``),
                           ``"joint"`` or ``"separate"``; see
                           ``CTMConfig.adjoint_chain_rule``.

    Returns:
        Scalar energy per site.
    """
    # Reject ``ctmrg_heuristic_increase_chi`` + ``chi_ramp`` at the
    # ctm_energy_implicit boundary.  Without this guard, the chi_ramp
    # branch inside ``_run_forward`` silently drops the bump kwargs
    # (``_python_loop_chi_ramp`` doesn't accept them), so a caller
    # passing both would get a bump-off run with no error.  Mirrors
    # ``python_loop_ctm_converge``'s identical check (#514 Task 5
    # review follow-up).
    if recipe == "1x1":
        # #911 review P1.  This entry point dispatches the recipe straight into
        # the AD convergence machinery: callers reach it without constructing an
        # ``iPEPSConfig`` and without passing through ``ctm_tensor`` or
        # ``_ctm_tensor_multisite``, so none of the other three warn sites see
        # them.  That is the *supported* way to run the QR projector under AD
        # (``tests/test_reduced_corner_qr.py``,
        # ``examples/spike_chunk_backward_gate.py``), i.e. exactly the
        # experiments most likely to be steered wrong.
        #
        # Here rather than in ``_sigma_gauged_ctm_converge``: this runs once per
        # energy evaluation, that runs once per sweep.
        _warn_recipe_1x1_deprecated("ctm_energy_implicit")

    if ctmrg_heuristic_increase_chi and chi_ramp is not None:
        raise ValueError(
            "ctmrg_heuristic_increase_chi and chi_ramp are mutually "
            "exclusive: chi_ramp is a deterministic schedule applied "
            "across stages, while ctmrg_heuristic_increase_chi is reactive "
            "inside a single CTM convergence call."
        )

    # Mirror the bump-kwarg validation from ``_sigma_gauged_ctm_converge`` at
    # the public boundary so kwarg-validation tests (chi_max=None,
    # step_size<=0, env_init above chi_max) surface their specific
    # ValueError at the entry point, before dispatch hands off to the
    # custom_vjp factory.  Chi-lock (#516) lifted the prior
    # NotImplementedError raise that this block historically preceded.
    _validate_chi_bump_args(
        chi=chi,
        chi_max=chi_max,
        env_init=env_init,
        bump_enabled=ctmrg_heuristic_increase_chi,
        bump_step_size=ctmrg_heuristic_increase_chi_step_size,
    )

    # ``"auto"`` is this function's default and ``CTMConfig.forward_gauge``'s,
    # which config-driven callers (e.g. ``pess_optimize``) hand straight through.
    # Resolve it here, before ``forward_gauge`` enters the VJP cache key:
    # ``chi_ramp`` is a per-call mutable, not part of that key, so the
    # resolution must see it now.  An explicit value is returned unchanged.
    forward_gauge = resolve_forward_gauge(
        forward_gauge, implicit_ad=True, chi_ramp=chi_ramp
    )
    # #841: as the optimizer resolves it (#1028), and before the cache key too.
    if projector_backward == "auto":
        projector_backward = (
            _PROJECTOR_BACKWARD_FLOW
            if forward_gauge == "bond_phase" and recipe == "2x2"
            else "lorentzian"
        )
    if (mixing > 0.0 or anderson_depth > 0) and forward_gauge != "bond_phase":
        # The phase gauge leaves the per-chi-index bond signs free, so mixing
        # would average iterates in unrelated gauges.  Config-driven callers
        # that skip ``build_ad_ctm_config`` (the PESS losses) reach here with
        # a raw ``CTMConfig``; this is the last place to stop them.
        _knob = "mixing > 0" if mixing > 0.0 else "anderson_depth > 0"
        raise ValueError(
            f"{_knob} requires forward_gauge='bond_phase' (resolved "
            f"{forward_gauge!r}; 'auto' resolves to 'phase' with chi_ramp)"
        )

    coords = sorted(site_tensors.keys())
    # Pass Tensor objects directly through custom_vjp boundary.
    # Both DenseTensor and SymmetricTensor are registered JAX pytrees,
    # so JAX can differentiate through them without densifying.
    params_data = tuple(site_tensors[c] for c in coords)

    # "auto" is "joint" here: every backward this dispatch builds supports
    # it (#1123).  Resolved before the cache key so "auto" and "joint" share
    # compiled programs.  The split CTM never reaches this function.
    if adjoint_chain_rule == "auto":
        adjoint_chain_rule = "joint"
    return _ctm_energy_implicit_dispatch(
        params_data,
        coords,
        neighbors,
        gate,
        chi,
        max_iter,
        conv_tol,
        projector_method,
        renormalize,
        projector_backward,
        qr_warmup_steps,
        chi_ramp,
        env_init,
        forward_gauge,
        conv_method,
        min_iter,
        gmres_tol,
        gmres_maxiter,
        gmres_restart,
        energy_fn,
        arnoldi_precheck,
        adjoint_method,
        plateau_patience,
        ctmrg_heuristic_increase_chi,
        ctmrg_heuristic_increase_chi_threshold,
        ctmrg_heuristic_increase_chi_step_size,
        chi_max,
        recipe,
        device_mesh,
        ctm_chunk_size,
        mixing,
        adjoint_chain_rule,
        anderson_depth,
    )


def _sigma_gauged_ctm_converge(
    site_tensors,
    neighbors,
    *,
    chi,
    max_iter,
    conv_tol,
    projector_method,
    renormalize,
    projector_backward,
    qr_warmup_steps,
    env_init,
    forward_gauge="phase",
    conv_method="sv",
    min_iter=4,
    plateau_patience: int | None = None,
    # NEW kwargs (#514) — defaults preserve existing callsite contract
    ctmrg_heuristic_increase_chi: bool = False,
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6,
    ctmrg_heuristic_increase_chi_step_size: int = 2,
    chi_max: int | None = None,
    recipe: str = "2x2",
    device_mesh=None,
    ctm_chunk_size: int | None = None,
    return_info: bool = False,
    mixing: float = 0.0,
    anderson_depth: int = 0,
    eager_layout_sweeps: int = 20,
    layout_tie_rtol: float = _PROBE_TIE_RTOL,
):
    """CTM convergence with sigma gauge fixing for element-wise fixed point.

    Runs CTM sweeps with sigma gauge alignment at each step, ensuring
    the converged environment is a literal fixed point of the gauged step.

    The bump-aware loop body is shared with python_loop_ctm_converge via
    _run_ctm_loop_with_bump.  Validation mirrors that function so direct
    callers get consistent error messages.  When
    ``ctmrg_heuristic_increase_chi=True`` the loop performs variPEPS-style
    in-CTM chi bumping toward ``chi_max`` (see #492/#514); defaults keep
    bump-off behaviour for existing implicit-AD callers.

    Returns ``(envs, final_chi, converged)``: the post-bump chi routes into
    custom_vjp residuals for the chi-lock backward (#516), and ``converged``
    is the loop's own verdict (#841 — previously discarded here, so a
    max_iter-starved forward was indistinguishable from a converged one).
    With ``return_info=True`` the third element is instead the loop's full
    ``CTMConvergeInfo`` (sweeps incl. warmup, the loop's own ``sv_diff``,
    ``best_iteration``), so the #1059 site-1 error can report them.

    **Chi layout (#1306).**  On a cold start (``env_init=None``) of a
    symmetric state that the layout probe can read, the #1098 layout phase
    runs first (at most ``eager_layout_sweeps`` eager sweeps) and the
    end-of-call check after the loop, as in ``python_loop_ctm_converge``
    (shared helper ``_converge_with_layout``).  Before #1306 this forward
    kept the cold-init tiling: on the #1098 fixture its energy was 8.3e-5
    (Z2, chi=8) and 6.6e-6 (U(1), chi=6) above the dense one.  A warm start
    keeps its layout: within one optimizer step the layout is frozen (#1098
    rulings R21/R23), and the step-boundary recheck moves it.  Dense input
    and states the probe cannot read run as before.
    """
    # ---- validation (mirror python_loop_ctm_converge) ----
    chi_current = _validate_chi_bump_args(
        chi=chi,
        chi_max=chi_max,
        env_init=env_init,
        bump_enabled=ctmrg_heuristic_increase_chi,
        bump_step_size=ctmrg_heuristic_increase_chi_step_size,
    )

    jit_step_raw = _make_jit_ctm_step(
        neighbors, recipe, device_mesh=device_mesh, ctm_chunk_size=ctm_chunk_size
    )
    # Bind chunk_size so the bump helper and warmup loop pass it transparently.
    jit_step = partial(
        jit_step_raw,
        chunk_size=ctm_chunk_size,
        **align_kwargs(forward_gauge, recipe, conv_tol),
    )
    envs = (
        env_init
        if env_init is not None
        else {
            c: initialize_ctm_tensor_env(A, chi_current)
            for c, A in site_tensors.items()
        }
    )
    # Rung-2 gate: commit the initial envs to their D²-sharded layout so the
    # forward (and the residuals it saves for the implicit-AD backward) stay
    # sharded; GSPMD then propagates through the jitted step.  No-op when
    # ``device_mesh is None`` (default → today's single-device path).
    if device_mesh is not None:
        from tenax.algorithms.ctm_sharding import commit_env

        envs = {c: commit_env(e, device_mesh) for c, e in envs.items()}

    # ---- QR warmup (unchanged) ----
    warmup = (
        min(qr_warmup_steps, max_iter)
        if projector_method == "qr" and qr_warmup_steps > 0
        else 0
    )
    for _ in range(warmup):
        envs, _eps, _smin = jit_step(
            site_tensors,
            envs,
            chi=chi_current,
            projector_method="eigh",
            renormalize=renormalize,
            projector_backward=projector_backward,
        )

    # ---- gauge_fix_fn pair adapter ----
    if forward_gauge == "phase":

        def _gauge_pair(envs_new, _envs_old):
            return {c: _phase_fix_ctm_tensor(envs_new[c]) for c in envs_new}
    elif forward_gauge == "bond_phase":
        _bond_families = _bond_gauge_families(tuple(site_tensors), neighbors)

        def _gauge_pair(envs_new, envs_old):
            return _bond_phase_fix_envs_jit(envs_new, envs_old, _bond_families)
    elif forward_gauge == "sigma":

        def _gauge_pair(envs_new, envs_old):
            return {c: _sigma_gauge_fix_env(envs_new[c], envs_old[c]) for c in envs_new}
    elif forward_gauge == "none":
        _gauge_pair = None
    else:
        raise ValueError(
            f"Unknown forward_gauge={forward_gauge!r}; use one of "
            f"{_IMPLICIT_FORWARD_GAUGES}"
        )

    # ---- delegate to shared helper ----
    def _run_loop(envs_start, chi_start, loop_max_iter, loop_min_iter):
        return _run_ctm_loop_with_bump(
            jit_step,
            site_tensors,
            envs_start,
            chi_current=chi_start,
            chi_max=chi_max,
            bump_enabled=ctmrg_heuristic_increase_chi,
            bump_threshold=ctmrg_heuristic_increase_chi_threshold,
            bump_step_size=ctmrg_heuristic_increase_chi_step_size,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
            gauge_fix_fn=_gauge_pair,
            max_iter=loop_max_iter,
            min_iter=loop_min_iter,
            conv_tol=conv_tol,
            conv_method=conv_method,
            plateau_patience=plateau_patience,
            mixing=mixing,
            anderson_depth=anderson_depth,
            cycle_margin_fn=_cycle_margin_fn(
                site_tensors,
                jit_step=jit_step,
                recipe=recipe,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=projector_backward,
            ),
        )

    # #1306: the #1098 layout phase on a cold start only (see docstring).
    result, total, layout_certified = _converge_with_layout(
        site_tensors,
        envs,
        env_init=env_init,
        jit_step=jit_step,
        gauge_pair=_gauge_pair,
        run_loop=_run_loop,
        neighbors=neighbors,
        recipe=recipe,
        device_mesh=device_mesh,
        projector_method=projector_method,
        renormalize=renormalize,
        projector_backward=projector_backward,
        ctm_chunk_size=ctm_chunk_size,
        chi=chi_current,
        max_iter=max_iter,
        min_iter=min_iter,
        warmup=warmup,
        qr_warmup_steps=qr_warmup_steps,
        eager_layout_sweeps=eager_layout_sweeps if env_init is None else 0,
        layout_tie_rtol=layout_tie_rtol,
        require_probe=True,
        caller="_sigma_gauged_ctm_converge",
    )
    # #841: return the loop's convergence verdict instead of discarding it.
    # Callers on the implicit-AD path linearize the gauged step around
    # ``result.envs``; swallowing ``converged`` here is how a max_iter-starved
    # (or coincidentally-dipped) forward used to reach the backward with no
    # diagnostic at all.
    if return_info:
        from tenax.algorithms._ctm_convergence_policy import CTMConvergeInfo

        return (
            result.envs,
            result.final_chi,
            CTMConvergeInfo(
                converged=result.converged,
                iterations=total,
                sv_diff=result.sv_diff,
                max_truncation_error=result.max_truncation_error,
                max_smallest_S=result.max_smallest_S,
                final_chi=result.final_chi,
                best_iteration=total - (result.iterations - result.best_iteration),
                step_multiplier=result.step_multiplier,
                layout_certified=layout_certified,
                stop_reason=result.stop_reason,
            ),
        )
    return result.envs, result.final_chi, result.converged


# LRU-bounded (``VJP_CACHE_MAXSIZE``) and keyed by value, not object identity
# (#1049): see ``_cache_fingerprint``.
_VJP_CACHE: collections.OrderedDict = collections.OrderedDict()

# Per-call ids for the forward energy's RDM-check replay (see
# ``_ctm_tensor_energy.recording_traced_rdms``).  ``next`` on a count is
# atomic under the GIL, so concurrent calls never share an id.
_RDM_CALL_TOKENS = itertools.count(1)

# Per-run state of a cached implicit-AD function (#1049).  The compiled
# backward is shared by every call with an equal configuration, but the
# adjoint seed and the once-per-run warning latches belong to one run: one
# (energy callback, gate, neighbors) triple by identity, which is what the
# cache key was before #1049.  Each entry keeps its runs in a small LRU; the
# record holds the three objects, so a recycled ``id`` cannot match it.
_RUN_TOKENS = itertools.count(1)
_RUNS_PER_ENTRY = 8

# #1111 slope check: each forward's per-call inputs, kept under a serial that
# travels with the residuals, so a pullback called after another forward on
# the same cache entry probes with its own ``env_init``/``chi_ramp``/gate/
# callback rather than the later call's.  A small per-entry LRU (read at
# insert time, so tests can shrink it); an evicted entry is inconclusive.
_FORWARD_SERIALS = itertools.count(1)
_PROBE_INPUTS_PER_ENTRY = 8
# The ``mutables`` keys ``_run_forward`` and ``_compute_energy`` read.
_PROBE_INPUT_KEYS = ("env_init", "chi_ramp", "gate", "energy_fn")
# #1116: stored next to a forward's probe inputs (not a ``mutables`` key).
_PROBE_MESH_KEY = "_forward_mesh_at_top_level"


def _fresh_run_state() -> dict:
    return {
        "prev_lam_leaves": None,
        "stationarity_warned": False,
        "flow_fallback_warned": False,
    }


def _select_run(mutables: dict, energy_fn, gate, neighbors) -> None:
    """Make the run of ``(energy_fn, gate, neighbors)`` the entry's current one."""
    runs = mutables["_runs"]
    key = (id(energy_fn), id(gate), id(neighbors))
    record = lru_get(runs, key)
    if record is None:
        record = (next(_RUN_TOKENS), _fresh_run_state(), (energy_fn, gate, neighbors))
        runs[key] = record
        while len(runs) > _RUNS_PER_ENTRY:
            runs.popitem(last=False)
    mutables["run_token"] = record[0]


def _seed_matches(prev_lam, env_leaves) -> bool:
    """Whether a cached adjoint ``prev_lam`` can seed a solve over ``env_leaves``.

    Leaf count, shapes AND dtypes must match.  The run state that holds the
    seed is keyed on the energy_fn/gate/neighbors identities, not on the
    tensors, so a D sweep, a representation switch or a real <-> complex switch
    reuses the run; feeding it a seed of another shape or dtype makes the VJP
    raise (#1113: complex lambda into a float64 backward).
    """
    return len(prev_lam) == len(env_leaves) and all(
        a.shape == b.shape and a.dtype == b.dtype for a, b in zip(prev_lam, env_leaves)
    )


def _run_state(mutables: dict, token: int) -> dict:
    """The state of run ``token``; a fresh one if it was evicted."""
    for record_token, state, _objects in mutables["_runs"].values():
        if record_token == token:
            return state
    return _fresh_run_state()


def invalidate_implicit_ad_warm_start(*, run_start: bool = False) -> int:
    """Clear cached Neumann warm-start seeds across the implicit-AD VJP cache.

    The implicit-AD backward (``adjoint_method="fixed_point"`` and the
    eager-GMRES fallback) caches the final adjoint vector ``λ`` and feeds
    it back as the initial guess for the next gradient evaluation, which
    converges in ~3-10 iterations instead of ~20-40 in smooth basins
    (issue #501).  After events that decouple consecutive iterates --
    stall recovery rolling ``params`` back to ``best_params``, a scheduled
    χ-stage advance, or a reactive ``chi_auto_bump`` -- the cached ``λ``
    is no longer a good seed and the optimizer should drop it.

    Shape mismatches between ``prev_lam`` and the current ``env_leaves``
    are already auto-invalidated inside ``f_bwd``; this hook covers the
    parameter-jump case where shapes still line up but the iterate has
    moved far enough that the cached seed costs more than it saves.

    Since #973 this is also called at the entry of every optimizer run
    whose gradients go through the cached implicit backward (the three
    ``_optimize_gs_ad_*`` implementations and both PESS optimizers).
    ``_VJP_CACHE`` is module-level, so without entry invalidation a run's
    first adjoint solve starts from the *previous* run's seed: back-to-back
    ``optimize_gs_ad`` calls with bit-identical configs returned energies
    differing at ~1e-4 after three steps, breaking every in-process A/B
    comparison.  Entry invalidation makes runs independent; within-run
    seed reuse is untouched because each run passes its entry exactly
    once, before its first gradient.  Only the λ seed is cleared -- the
    compiled VJP functions stay cached, so the cost is one cold adjoint
    solve per run, not a recompile.

    ``run_start=True`` (the run-entry calls only) also re-arms the entry's
    once-per-run warning latches (the #841 stationarity warning and the #1028
    flow-fallback warning).  Since #1049 an entry is shared by equal
    configurations, and the latches live per run (``_select_run``), so a new
    callback or gate already starts with them armed; this also re-arms a run
    whose objects are reused.  The mid-run calls (stall reset, chi change)
    leave the latches alone, so a run still warns once.

    Returns
    -------
    int
        Number of cache entries whose seed was cleared (one per distinct
        static-config key currently held in ``_VJP_CACHE``).
    """
    n = 0
    for _f, mutables in _VJP_CACHE.values():
        cb = mutables.get("_invalidate_warm_start")
        if cb is not None:
            cb()
            n += 1
        # Re-arm the once-per-run warning latches when a run starts -- not on
        # a mid-run reset, which would re-warn.
        reset = mutables.get("_reset_run_latches") if run_start else None
        if reset is not None:
            reset()
    return n


# F3 diagnostic: written by f_bwd after each fused-JIT call. Tests can
# read this to assert the fused fixed-point iteration converged without
# falling back to eager GMRES. Not part of the public API.
_F3_LAST_DIAGNOSTICS: dict = {}

# Toggle for the per-leaf ``device_get`` norm extraction in ``f_bwd``.
# Default False so a production implicit-AD run pays zero extra
# host-sync cost per backward (codex PR #524 P2).  The 2-site Tensor AD
# path flips this on at loop entry when both ``gs_implicit_ad`` and
# ``gs_verbose`` are set, then restores the previous value on exit.
_F3_DIAG_COMPUTE_NORMS: bool = False


def set_implicit_ad_norm_diagnostics(enabled: bool) -> bool:
    """Enable or disable per-backward ``||lam||`` / ``||init_lam||``
    extraction in the implicit-AD fused fixed-point backward.

    When disabled (default), ``_F3_LAST_DIAGNOSTICS`` still receives
    ``converged`` / ``diverged`` / ``n_iter`` (single scalars, one
    ``device_get`` each), but the per-env-leaf norm reductions are
    skipped.  Enabling adds one ``device_get`` per env leaf per
    backward (~ms-scale on GPU at chi~24).

    Returns the previous toggle value so callers can restore it.
    """
    global _F3_DIAG_COMPUTE_NORMS
    prev = _F3_DIAG_COMPUTE_NORMS
    _F3_DIAG_COMPUTE_NORMS = bool(enabled)
    return prev


def get_last_implicit_ad_diagnostics() -> dict:
    """Snapshot of the most recent implicit-AD adjoint solve diagnostics.

    Populated by the backward after every gradient call, under either
    ``adjoint_method``.  Keys:

    * ``adjoint_residual`` -- ``||(I - J^T) lam - b|| / ||b||``, the relative
      residual of the adjoint solve, on both ``adjoint_method`` values and in
      the same norm, so the two are comparable.  Roughly how wrong the
      gradient is.  On the fused fixed-point path it is the residual of the
      penultimate Neumann iterate (see ``_jit_fused_fixed_point_bwd``) and is
      always at most ``gmres_tol`` -- read it as the tolerance actually
      achieved, not as a certificate for the returned ``lam``.  Cleared at
      the start of each backward, so a missing key means the last solve did
      not measure one rather than that it was healthy.
    * ``converged`` -- True if the fixed-point iteration crossed
      ``gmres_tol`` within ``gmres_maxiter``.
    * ``diverged`` -- True if the in-loop divergence guard fired
      (``||lam_{k+1} - lam_k||`` grew past k>5).
    * ``n_iter`` -- Number of fixed-point iterations consumed.
    * ``warm_start_invalidated`` -- True if the cached ``prev_lam_leaves``
      was dropped due to a shape mismatch.
    * ``lam_norm`` -- ``||lam_final||`` in the env-leaf L2 norm.
    * ``init_lam_norm`` -- ``||init_lam||`` (warm-start seed or
      ``dE/dEnv`` on cold start).
    * ``amplification`` -- ``||lam_final|| / ||init_lam||``.  A large
      ratio indicates the linear adjoint operator ``(I - J^T)`` is
      near-singular (e.g. chi-ceiling with degenerate retained SVs in
      the frozen projectors).
    * ``forward_stationarity_residual`` -- #841 guard: the literal
      ``||gauge_fix(step(env*)) - env*||`` sup-norm residual measured with
      one extra gauged sweep after the forward converged (or ran out of
      budget).  This is the premise of the implicit backward; O(0.1+) here
      means the gradient magnitude is untrustworthy even when
      ``forward_converged`` is True.  Written by every forward (energy or
      gradient), not cleared by the backward.
    * ``forward_converged`` -- the forward CTM loop's own verdict under its
      configured ``conv_method``.  Independent of the residual above: 'sv'
      certifies spectra only, and the element-wise criterion can exit on a
      coincidental dip of a bond-sign limit cycle.
    * ``forward_iterations`` / ``forward_sv_diff`` / ``forward_best_iteration``
      -- the same loop's sweep count, its own convergence metric (the number
      it compared with ``conv_tol``) and the sweep whose env it returned
      (trails ``forward_iterations`` on the ``plateau_patience`` bail).
    * ``forward_step_multiplier`` -- the loop's signed step multiplier
      (#1060; NaN when not measurable).
    * ``forward_stationarity_threshold`` -- the #841 threshold the residual
      above is compared with, ``max(100 * conv_tol, 1e-8)``.
    * ``flow_slope_ratio`` -- #1111: measured/predicted energy change along
      the flowing gradient's descent direction; present only when the slope
      check ran (non-stationary forward, flow accepted by the other tests)
      and gave a finite value.
    * ``projector_backward_used`` -- the projector backward that produced
      this gradient: the configured value, or ``"frozen_fallback"`` when a
      ``"flow"`` backward's adjoint was not solvable and the step was redone
      with frozen projectors (#1028).  ``flow_adjoint_residual`` then holds
      the discarded flowing solve's relative residual and
      ``flow_fallback_reason`` says which safeguard fired (unsolved adjoint,
      spectral precheck, or non-finite gradient).
    * ``flow_plateau_residual`` -- #1275: present when a flowing adjoint that
      missed ``gmres_tol`` but stopped at a relative residual at most
      ``_FLOW_PLATEAU_RESIDUAL_MAX`` (1e-3) was kept because its gradient
      passed the slope check; holds that residual.

    Returns a shallow copy so the caller cannot mutate internal state.
    Empty dict if no backward has run yet.
    """
    return dict(_F3_LAST_DIAGNOSTICS)


# True while a caller that acts on the forward's convergence verdict (#1059
# site 1 and the HZ dphi probe) is running it; see
# ``policy_owns_unconverged_forward``.
_F3_POLICY_OWNS_UNCONVERGED = False
# The caller's ``CTMConfig.stationarity_tol`` while it owns the verdict
# (#1080): a converged forward that fails this gate is the policy's too.
_F3_POLICY_STATIONARITY_TOL: float | None = None


def _policy_rejects_forward(converged: bool, residual) -> bool:
    """True when the owning caller's #1059 policy will reject this forward.

    That is an unconverged loop, or (#1080) a converged one whose measured
    stationarity residual is above the caller's ``stationarity_tol``.  The
    gate fails closed, as ``apply_stationarity_gate`` does: a NaN residual
    is not ``<= tol``.  A residual of None (not measured) is never gated.
    """
    if not _F3_POLICY_OWNS_UNCONVERGED:
        return False
    if not converged:
        return True
    tol = _F3_POLICY_STATIONARITY_TOL
    return tol is not None and residual is not None and not (residual <= tol)


@contextlib.contextmanager
def policy_owns_unconverged_forward(stationarity_tol: float | None = None):
    """Defer the forward-caused warnings for an unconverged forward.

    These are the #841 stationarity warning, and in the backward the #1028
    flowing-projector fallback warning and the unsolved-adjoint warning (see
    ``_policy_defers_backward_warnings``).  The once-only latches stay
    unspent, so a caller outside the scope still gets them.

    A caller that applies ``CTMConfig.on_unconverged`` to the forward
    verdict right after ``value_and_grad`` wraps the call in this, so an
    unconverged loop is reported once, by the policy (``CTMNotConvergedError``
    or ``CTMNotConvergedWarning``, both carrying the stationarity residual),
    instead of first as a ``RuntimeWarning`` that a warnings-as-errors filter
    would raise ahead of the typed exception (Codex P2 on #1070).

    ``stationarity_tol`` is the caller's ``CTMConfig.stationarity_tol``
    (#1080).  With it set, a converged forward whose residual is above it
    is deferred too: the policy rejects it.  Other converged but
    non-stationary forwards still warn: the policy does not see those.
    """
    global _F3_POLICY_OWNS_UNCONVERGED, _F3_POLICY_STATIONARITY_TOL
    prev = _F3_POLICY_OWNS_UNCONVERGED
    prev_tol = _F3_POLICY_STATIONARITY_TOL
    _F3_POLICY_OWNS_UNCONVERGED = True
    _F3_POLICY_STATIONARITY_TOL = stationarity_tol
    try:
        yield
    finally:
        _F3_POLICY_OWNS_UNCONVERGED = prev
        _F3_POLICY_STATIONARITY_TOL = prev_tol


def _policy_defers_backward_warnings() -> bool:
    """True when a caller's #1059 policy owns this call's unconverged forward.

    The backward then keeps its forward-caused warnings (the #1028 flow
    fallback and an unsolved adjoint) quiet: the policy reports the
    unconverged forward once, as a typed error or warning, and a
    warnings-as-errors filter must not raise a ``RuntimeWarning`` ahead of it
    (Codex P2s on #1070).  The diagnostics still record both.  A missing
    forward verdict fails closed: warn.  A forward that fails the caller's
    stationarity gate (#1080) is deferred as an unconverged one is.
    """
    return _policy_rejects_forward(
        bool(_F3_LAST_DIAGNOSTICS.get("forward_converged", True)),
        _F3_LAST_DIAGNOSTICS.get("forward_stationarity_residual"),
    )


# Keys written per forward by ``_check_forward_stationarity``.
_FORWARD_DIAGNOSTIC_KEYS = (
    "forward_converged",
    "forward_stationarity_residual",
    "forward_stationarity_threshold",
    "forward_iterations",
    "forward_sv_diff",
    "forward_best_iteration",
    "forward_step_multiplier",
)


def reset_forward_diagnostics() -> None:
    """Drop the forward-verdict keys so a later read cannot see a stale
    value from a previous call (the optimizer calls this before each
    value_and_grad; a missing key afterwards means no forward ran)."""
    for key in _FORWARD_DIAGNOSTIC_KEYS:
        _F3_LAST_DIAGNOSTICS.pop(key, None)


def _ctm_energy_implicit_dispatch(
    params_data_tuple,
    coords,
    neighbors,
    gate,
    chi,
    max_iter,
    conv_tol,
    projector_method,
    renormalize,
    projector_backward,
    qr_warmup_steps,
    chi_ramp,
    env_init,
    forward_gauge,
    conv_method,
    min_iter,
    gmres_tol,
    gmres_maxiter,
    gmres_restart,
    energy_fn,
    arnoldi_precheck,
    adjoint_method,
    plateau_patience,
    ctmrg_heuristic_increase_chi,
    ctmrg_heuristic_increase_chi_threshold,
    ctmrg_heuristic_increase_chi_step_size,
    chi_max,
    recipe="2x2",
    device_mesh=None,
    ctm_chunk_size=None,
    mixing=0.0,
    adjoint_chain_rule="joint",
    anderson_depth=0,
):
    """Dispatch to custom_vjp-decorated function with caching.

    The ``custom_vjp`` + ``@jax.jit`` backward is expensive to rebuild.
    We cache it on a key derived from the static configuration so that
    optimizer loops reuse the compiled backward across steps.
    """
    # Build a hashable key from the static configuration.
    # Gate and energy_fn must be in the key because the JIT backward
    # captures them at trace time as compile-time constants.  Value keys for
    # the default and declared callbacks; a user callback keeps identity keys
    # for itself and its inputs (#1049, ``callback_key_parts``).
    energy_fn_fp, (neighbors_fp, gate_fp), keepalive = callback_key_parts(
        energy_fn, neighbors, gate
    )
    cache_key = (
        tuple(coords),
        chi,
        max_iter,
        conv_tol,
        projector_method,
        renormalize,
        projector_backward,
        qr_warmup_steps,
        forward_gauge,
        conv_method,
        min_iter,
        gmres_tol,
        gmres_maxiter,
        gmres_restart,
        # Value fingerprints, not ids (#1049): the backward bakes the gate
        # and energy callback in at trace time, so equal fingerprints trace
        # the same program.  ``optimize_gs_ad`` builds its energy callback as
        # a fresh closure per call, so an ``id`` key recompiled every call.
        neighbors_fp,
        gate_fp,
        energy_fn_fp,
        arnoldi_precheck,
        adjoint_method,
        plateau_patience,
        ctmrg_heuristic_increase_chi,
        ctmrg_heuristic_increase_chi_threshold,
        ctmrg_heuristic_increase_chi_step_size,
        chi_max,
        recipe,  # distinct sweep recipe → distinct cached forward+backward
        device_mesh,  # sharded vs single → distinct cached forward+backward
        ctm_chunk_size,  # distinct chunk size → distinct forward lax.map shape
        mixing,  # the forward closure reads it (#1060)
        anderson_depth,  # and this one (#1264)
        adjoint_chain_rule,  # selects the backward's chain-rule programs
    )

    entry = lru_get(_VJP_CACHE, cache_key)
    if entry is not None:
        f, mutables = entry
        # Update per-call mutable state
        mutables["gate"] = gate
        mutables["chi_ramp"] = chi_ramp
        mutables["env_init"] = env_init
        mutables["energy_fn"] = energy_fn
        _select_run(mutables, energy_fn, gate, neighbors)
        return f(params_data_tuple)

    # First call with this config — build and cache
    mutables = {
        "gate": gate,
        "chi_ramp": chi_ramp,
        "env_init": env_init,
        "energy_fn": energy_fn,
    }
    f = _make_implicit_vjp_fn(
        coords=coords,
        mutables=mutables,
        neighbors=neighbors,
        chi=chi,
        max_iter=max_iter,
        conv_tol=conv_tol,
        projector_method=projector_method,
        renormalize=renormalize,
        projector_backward=projector_backward,
        qr_warmup_steps=qr_warmup_steps,
        forward_gauge=forward_gauge,
        conv_method=conv_method,
        min_iter=min_iter,
        gmres_tol=gmres_tol,
        gmres_maxiter=gmres_maxiter,
        gmres_restart=gmres_restart,
        arnoldi_precheck=arnoldi_precheck,
        adjoint_method=adjoint_method,
        plateau_patience=plateau_patience,
        ctmrg_heuristic_increase_chi=ctmrg_heuristic_increase_chi,
        ctmrg_heuristic_increase_chi_threshold=ctmrg_heuristic_increase_chi_threshold,
        ctmrg_heuristic_increase_chi_step_size=ctmrg_heuristic_increase_chi_step_size,
        chi_max=chi_max,
        recipe=recipe,
        device_mesh=device_mesh,
        ctm_chunk_size=ctm_chunk_size,
        mixing=mixing,
        anderson_depth=anderson_depth,
        adjoint_chain_rule=adjoint_chain_rule,
    )
    # Objects the key holds only by id must outlive the entry, or a recycled
    # id could match it (see ``fingerprint``).
    mutables["_cache_keepalive"] = keepalive
    mutables["_runs"] = collections.OrderedDict()
    _select_run(mutables, energy_fn, gate, neighbors)
    lru_put(_VJP_CACHE, cache_key, (f, mutables))
    return f(params_data_tuple)


def _make_implicit_vjp_fn(
    coords,
    mutables,
    neighbors,
    chi,
    max_iter,
    conv_tol,
    projector_method,
    renormalize,
    projector_backward,
    qr_warmup_steps,
    forward_gauge,
    conv_method,
    min_iter,
    gmres_tol,
    gmres_maxiter,
    gmres_restart,
    arnoldi_precheck=False,
    adjoint_method="fixed_point",
    plateau_patience: int | None = None,
    ctmrg_heuristic_increase_chi: bool = False,
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6,
    ctmrg_heuristic_increase_chi_step_size: int = 2,
    chi_max: int | None = None,
    recipe: str = "2x2",
    device_mesh=None,
    ctm_chunk_size: int | None = None,
    mixing: float = 0.0,
    anderson_depth: int = 0,
    adjoint_chain_rule: str = "joint",
):
    """Build a custom_vjp-decorated function closed over static config.

    Per-call mutable state (gate, chi_ramp, env_init, energy_fn)
    is read from the ``mutables`` dict, which is updated by the dispatch
    function before each call. This allows the compiled ``@jax.jit``
    backward to be reused across optimizer steps.
    """

    # Select gauge-fix function based on forward_gauge parameter.
    if forward_gauge == "phase":
        _gauge_fix_fn = _phase_fix_ctm_tensor
    elif forward_gauge == "sigma":
        _gauge_fix_fn = None  # sigma gauge handled by _sigma_gauge_fix_env (pair)
    elif forward_gauge == "bond_phase":
        # Reference-based pair gauge: the chi_ramp forward's single-argument
        # gauge hook cannot carry it (refused in _run_forward below).
        _gauge_fix_fn = None
        _bond_families = _bond_gauge_families(tuple(coords), neighbors)
    elif forward_gauge == "none":
        _gauge_fix_fn = None
    else:
        raise ValueError(
            f"Unknown forward_gauge={forward_gauge!r}; use one of "
            f"{_IMPLICIT_FORWARD_GAUGES}"
        )

    # The forward's env treedef, read by the backward's helpers at trace time.
    # The per-run adjoint seed and warning latches live in ``mutables["_runs"]``
    # (``_select_run``): ``prev_lam_leaves`` caches the adjoint solution across
    # consecutive backwards of one run, so the Neumann iteration starts close
    # to the answer (#501).  Cleared on divergence/non-convergence.
    _cached: dict = {}
    # Forward serial -> that forward's ``_PROBE_INPUT_KEYS`` values (#1111).
    _probe_inputs: collections.OrderedDict = collections.OrderedDict()

    def _invalidate_warm_start() -> None:
        """Drop the cached ``prev_lam_leaves`` warm-start seed.

        Called by ``invalidate_implicit_ad_warm_start`` when the optimizer
        triggers a stall reset (params roll back to ``best_params``), a
        scheduled chi advance, or a reactive ``chi_auto_bump``.  Without
        this hook the next backward would seed the Neumann iteration from
        a λ computed at a now-stale parameter point; correctness is still
        preserved by the in-loop divergence guard, but convergence costs
        extra iterations (see issue #501).
        """
        for _token, state, _objects in mutables["_runs"].values():
            state["prev_lam_leaves"] = None

    mutables["_invalidate_warm_start"] = _invalidate_warm_start

    def _reset_run_latches() -> None:
        """Re-arm the once-per-run warnings (#1049): called at run start only."""
        for _token, state, _objects in mutables["_runs"].values():
            state["stationarity_warned"] = False
            state["flow_fallback_warned"] = False

    mutables["_reset_run_latches"] = _reset_run_latches

    # Step function for the #841 stationarity check below: the exact step the
    # forward loop runs (same recipe, mesh, and chunking — memoised, so this
    # is the same compiled function, not a second JIT cache entry).
    _stationarity_step = partial(
        _make_jit_ctm_step(
            neighbors, recipe, device_mesh=device_mesh, ctm_chunk_size=ctm_chunk_size
        ),
        chunk_size=ctm_chunk_size,
        **align_kwargs(forward_gauge, recipe, conv_tol),
    )

    def _run_forward(site_tensors):
        """Run CTM convergence (shared by f and f_fwd).

        Returns ``(envs, chi_post)`` where ``chi_post`` is the post-bump
        chi (== ``chi`` when no bump fires).  ``chi_post`` threads into
        the custom_vjp residuals so the backward (#516 chi-lock) can
        dispatch JIT helpers at the actual post-forward chi.
        """
        chi_ramp = mutables["chi_ramp"]
        env_init = mutables["env_init"]
        if chi_ramp is not None and forward_gauge == "bond_phase":
            raise NotImplementedError(
                "forward_gauge='bond_phase' is not supported with chi_ramp: "
                "the chi-ramp forward (python_loop_ctm_converge) applies a "
                "single-argument per-site gauge and has no reference env to "
                "align to. Use ctmrg_heuristic_increase_chi, or "
                "forward_gauge='phase'."
            )
        if chi_ramp is not None:
            envs, _loop_info = python_loop_ctm_converge(
                site_tensors,
                neighbors,
                chi=chi,
                max_iter=max_iter,
                min_iter=min_iter,
                conv_tol=conv_tol,
                conv_method=conv_method,
                renormalize=renormalize,
                projector_method=projector_method,
                qr_warmup_steps=qr_warmup_steps,
                projector_backward=projector_backward,
                chi_ramp=chi_ramp,
                env_init=env_init,
                gauge_fix_fn=_gauge_fix_fn,
                plateau_patience=plateau_patience,
                recipe=recipe,
                device_mesh=device_mesh,
                ctm_chunk_size=ctm_chunk_size,
                mixing=mixing,
                anderson_depth=anderson_depth,
            )
            # chi_ramp doesn't trigger in-CTM bump (mutex enforced in dispatch);
            # chi_post is the final ramp stage's chi, which equals ``chi`` for
            # the implicit-AD entry point that uses ramp only.
            chi_post = chi
        else:
            envs, chi_post, _loop_info = _sigma_gauged_ctm_converge(
                site_tensors,
                neighbors,
                chi=chi,
                max_iter=max_iter,
                conv_tol=conv_tol,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=projector_backward,
                qr_warmup_steps=qr_warmup_steps,
                env_init=env_init,
                forward_gauge=forward_gauge,
                conv_method=conv_method,
                min_iter=min_iter,
                plateau_patience=plateau_patience,
                ctmrg_heuristic_increase_chi=ctmrg_heuristic_increase_chi,
                ctmrg_heuristic_increase_chi_threshold=ctmrg_heuristic_increase_chi_threshold,
                ctmrg_heuristic_increase_chi_step_size=ctmrg_heuristic_increase_chi_step_size,
                chi_max=chi_max,
                recipe=recipe,
                device_mesh=device_mesh,
                ctm_chunk_size=ctm_chunk_size,
                return_info=True,
                mixing=mixing,
                anderson_depth=anderson_depth,
            )
        _check_forward_stationarity(site_tensors, envs, chi_post, _loop_info)
        return envs, chi_post

    def _check_forward_stationarity(site_tensors, envs, chi_post, loop_info):
        """#841 honesty guard: measure ``||gauge_fix(step(env*)) - env*||``.

        The implicit backward linearizes the gauged CTM step around ``envs``
        under the premise that it is a literal (element-wise) fixed point.
        Neither convergence criterion certifies that premise: ``"sv"``
        certifies singular-value spectra only, and ``"elementwise"`` can exit
        on a coincidental dip of a residual-gauge limit cycle — the phase
        gauge pins each tensor's global phase but not the Z2^chi bond signs
        the projector SVD re-draws every sweep, so consecutive-sweep diffs
        touch 1e-13 on sweeps where the sign pattern happens to realign and
        jump back to O(0.3) on the next (measured: dips at sweeps 3, 5, 9, 17
        of a flat 3.3e-01 plateau on a D=2 SU state at chi=4).  So this check
        applies the loop's own step + gauge fix once more and measures the
        literal sup-norm residual — the one quantity the premise is about.

        Threshold ``max(100 * conv_tol, 1e-8)``: a genuinely stationary
        forward reproduces itself to roughly the loop's own convergence
        metric, so ``conv_tol`` sets the scale; the 100x headroom absorbs
        one sweep's noise amplification through the projector SVD, and the
        1e-8 floor keeps a very tight ``conv_tol`` (1e-12 and below) from
        turning float-level churn into warnings.  The #841 failure signature
        sits at O(0.5) — seven orders above the floor — so the gap between
        "healthy" and "warn" is wide, not tuned.

        Warns rather than raises (#839 policy, same as ``ipeps()``): the
        energy from a non-stationary environment is still gauge-invariant
        and fine; it is the *gradient* whose magnitude becomes untrustworthy
        (issue #841 measured slope_fd/|g| = 0.13), and callers evaluating
        only the energy should not be aborted.

        Cost: one extra jitted sweep + gauge fix per forward, ~1/max_iter of
        the forward's own cost.

        Warns ONCE per run (one energy callback, gate and neighbors, by
        identity; see ``_select_run``): ``optimize_gs_ad`` reuses one run
        across every optimizer iteration, and the residual embedded in the message drifts, so
        Python's default warning dedup never collapses repeats -- a
        per-call warning floods stderr for hundreds of iterations, buries
        the genuinely discriminative "adjoint solve did not converge"
        warning, and trains users to blanket-ignore RuntimeWarning (which
        silences the #841 signal entirely).  The residual is still
        measured and written to ``get_last_implicit_ad_diagnostics()``
        on every call.
        """
        step_out, _eps, _smin = _stationarity_step(
            site_tensors,
            envs,
            chi=chi_post,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
        )
        gauged = _apply_gauge_fix(step_out, envs)
        residual = 0.0
        for c in coords:
            residual = max(residual, _max_env_leaf_diff(envs[c], gauged[c]))
        threshold = max(100.0 * conv_tol, 1e-8)
        forward_converged = bool(loop_info.converged)
        _F3_LAST_DIAGNOSTICS["forward_stationarity_residual"] = residual
        _F3_LAST_DIAGNOSTICS["forward_stationarity_threshold"] = threshold
        _F3_LAST_DIAGNOSTICS["forward_converged"] = forward_converged
        _F3_LAST_DIAGNOSTICS["forward_iterations"] = int(loop_info.iterations)
        _F3_LAST_DIAGNOSTICS["forward_sv_diff"] = float(loop_info.sv_diff)
        _F3_LAST_DIAGNOSTICS["forward_best_iteration"] = int(loop_info.best_iteration)
        _F3_LAST_DIAGNOSTICS["forward_step_multiplier"] = float(
            getattr(loop_info, "step_multiplier", float("nan"))
        )
        # Fails closed: a NaN residual is not <= threshold, so it warns.  An
        # unconverged loop is left to the caller's #1059 policy when one owns
        # it (``policy_owns_unconverged_forward``); the latch stays unspent.
        # So is a converged one that fails the caller's stationarity gate
        # (#1080): the policy reports it as a typed error or warning.
        deferred = _policy_rejects_forward(forward_converged, residual)
        run = _run_state(mutables, mutables["run_token"])
        if (
            not (residual <= threshold)
            and not deferred
            and not run["stationarity_warned"]
        ):
            run["stationarity_warned"] = True
            warnings.warn(
                f"Implicit-AD CTM: the forward environment is not an "
                f"element-wise fixed point of the gauged CTM step: one more "
                f"gauge_fix(step(env)) sweep moved it by {residual:.1e} "
                f"(sup-norm stationarity residual; threshold {threshold:.1e} "
                f"= max(100*conv_tol, 1e-8); the convergence loop reported "
                f"converged={forward_converged}, conv_method={conv_method!r}, "
                f"forward_gauge={forward_gauge!r}). The implicit fixed-point "
                f"backward linearizes the step around this environment, so "
                f"the gradient's DIRECTION may remain a descent direction "
                f"while its MAGNITUDE is wrong (issue #841 measured "
                f"slope_fd/|g| = 0.13 at such a point) — line searches then "
                f"fail silently. A converged=True loop verdict does not imply "
                f"stationarity: 'sv' certifies spectra only, and the "
                f"element-wise criterion can exit on a coincidental dip of a "
                f"bond-sign limit cycle, so raising max_iter alone may not "
                f"help. The residual is also readable from "
                f"get_last_implicit_ad_diagnostics()"
                f"['forward_stationarity_residual'] -- it stays updated on "
                f"every call, while this warning is emitted once per run "
                f"(further occurrences are suppressed to keep optimizer "
                f"loops readable).",
                RuntimeWarning,
                stacklevel=4,
            )

    def _energy_value(site_tensors, envs):
        gate = mutables["gate"]
        energy_fn = mutables["energy_fn"]
        if energy_fn is not None:
            return energy_fn(site_tensors, envs, gate)
        return _default_energy(site_tensors, envs, gate, coords, neighbors)

    @jax.jit
    def _jit_forward_energy(params_data_tuple, envs, rdm_token):
        """The forward's energy, compiled.

        Eager, this contraction ran op by op and was most of a warm gradient:
        7.1 s of an 8.3 s gradient at D=2 chi=8 (fermionic 2-site), against
        0.13 s for the 20 CTM sweeps before it.  The backward already
        evaluates the same ``energy_fn`` under ``jax.jit`` (``_jit_dE_denv``),
        so any callback that works there traces here.  The gate and callback
        are read from ``mutables`` at trace time, like the backward's helpers.
        ``rdm_token`` is a per-call id for the RDM-check replay.
        """
        with recording_traced_rdms(rdm_token):
            return _energy_value(dict(zip(coords, params_data_tuple)), envs)

    def _compute_energy(site_tensors, envs):
        """Compute energy using energy_fn or default (jitted, checks replayed)."""
        if any(
            isinstance(x, jax.core.Tracer)
            for x in jax.tree.leaves((site_tensors, envs))
        ):
            # Called inside someone else's trace: nothing concrete to check
            # or wait for, so keep the plain call.
            return _energy_value(site_tensors, envs)
        params = tuple(site_tensors[c] for c in coords)
        token = next(_RDM_CALL_TOKENS) % (2**31 - 1)
        try:
            energy = _jit_forward_energy(
                params, envs, jnp.asarray(token, dtype=jnp.int32)
            )
            jax.block_until_ready(energy)
            jax.effects_barrier()
        except BaseException:
            discard_traced_rdm_checks(token)
            raise
        # The eager path ran check_rdm on each bond's RDM (#845/#854); the
        # jitted one sent this call's RDMs to the host, so run the same checks
        # here, in the same order.
        replay_traced_rdm_checks(token)
        return energy

    @jax.custom_vjp
    def f(params_data_tuple):
        site_tensors = dict(zip(coords, params_data_tuple))
        envs, _chi_post = _run_forward(site_tensors)  # chi_post unused outside grad
        return _compute_energy(site_tensors, envs)

    def f_fwd(params_data_tuple):
        site_tensors = dict(zip(coords, params_data_tuple))
        envs, chi_post = _run_forward(site_tensors)
        energy = _compute_energy(site_tensors, envs)

        _cached["env_treedef"] = jax.tree.structure(envs)
        env_leaves = tuple(jax.tree.leaves(envs))
        # #1111: the slope check needs this forward's energy and whether it was
        # stationary.  Read now, right after _run_forward wrote them, and carry
        # them in the residuals -- another forward can overwrite the
        # module-global diagnostics before this backward runs.  Written as
        # ``not (r <= t)`` so a NaN residual counts as non-stationary.
        nonstationary = not (
            _F3_LAST_DIAGNOSTICS.get("forward_stationarity_residual", float("nan"))
            <= _F3_LAST_DIAGNOSTICS.get("forward_stationarity_threshold", 0.0)
        )
        # The run token travels with the residuals, so a backward finds its
        # own run even if another forward ran in between.  So does a serial
        # naming this forward's per-call inputs, for the slope check's probe.
        serial = next(_FORWARD_SERIALS)
        _probe_inputs[serial] = {k: mutables[k] for k in _PROBE_INPUT_KEYS}
        # #1116: whether this forward ran with no abstract mesh set, so the
        # probe only swaps the backward's key back when that is what it was.
        _probe_inputs[serial][_PROBE_MESH_KEY] = _mesh_at_top_level()
        while len(_probe_inputs) > _PROBE_INPUTS_PER_ENTRY:
            _probe_inputs.popitem(last=False)
        residuals = (
            params_data_tuple,
            env_leaves,
            chi_post,
            mutables["run_token"],
            energy,
            nonstationary,
            serial,
        )
        return energy, residuals

    # Build JIT'd sweep step for backward (same recipe as forward, so the
    # fixed-point adjoint differentiates the sweep the forward converged).
    # ``ctm_chunk_size`` is deliberately NOT threaded here: the #632 Increment-2
    # gate measured that chunking the adjoint's J^T matvec (VJP through the
    # chunked lax.map absorb) *increases* peak memory — it defeats XLA's existing
    # rematerialization of the chi^2*D^6 intermediate and adds stacked-residual /
    # VJP-transpose overhead (D=10 chi=16: monolith 28 GB fits, chunked OOMs).
    # The backward stays monolith (XLA remat handles it better); large-D backward
    # memory relief comes from GSPMD sharding (rung-2), not chunking. See
    # docs/superpowers/handoffs/2026-07-01-chunk-ctm-absorb-increment2-backward-gate.md.
    jit_step_bwd = partial(
        _make_jit_ctm_step(neighbors, recipe),
        **align_kwargs(forward_gauge, recipe, conv_tol),
    )

    # --- JIT'd building blocks for the backward ---
    # dE/denv and chain_rule are small JIT programs. The GMRES solve is
    # fully JIT-fused: the while_loop + all matvec VJPs compile into one
    # XLA program, eliminating Python-loop overhead.

    def _apply_gauge_fix(e_out, e_in):
        """Apply the same gauge fix used in the forward pass."""
        if forward_gauge == "phase":
            return {c: _phase_fix_ctm_tensor(e_out[c]) for c in coords}
        elif forward_gauge == "bond_phase":
            return _bond_phase_fix_envs(e_out, e_in, _bond_families)
        elif forward_gauge == "sigma":
            return {c: _sigma_gauge_fix_env(e_out[c], e_in[c]) for c in coords}
        else:
            return e_out

    @block_sparse_jit
    def _jit_dE_denv(params_data_tuple, env_leaves):
        """Step 1: compute dE/denv (GMRES RHS)."""
        gate_ = mutables["gate"]
        energy_fn_ = mutables["energy_fn"]
        site_tensors = dict(zip(coords, params_data_tuple))
        env_treedef = _cached["env_treedef"]

        def energy_from_env(env_leaves_flat):
            e = jax.tree.unflatten(env_treedef, env_leaves_flat)
            if energy_fn_ is not None:
                return energy_fn_(site_tensors, e, gate_)
            return _default_energy(site_tensors, e, gate_, coords, neighbors)

        _, vjp_fn = jax.vjp(energy_from_env, env_leaves)
        return vjp_fn(jnp.ones(()))[0]

    @partial(block_sparse_jit, by_bond_dim=False, static_argnames=("chi", "pb"))
    def _jit_apply_Jt(params_data_tuple, env_leaves, v, *, chi, pb):
        """Apply the GMRES matvec ``(I - J^T) v`` (NOT just ``J^T v``).

        The wrapping makes this the matvec for the linear system
        ``(I - J^T) λ = b`` that the eager-GMRES adjoint solves.
        Callers wanting the raw ``J^T v`` should subtract from ``v``,
        or use ``vjp_env_fn`` directly inside a JIT'd context.
        """
        site_tensors = dict(zip(coords, params_data_tuple))
        env_treedef = _cached["env_treedef"]

        def gauge_fixed_sweep_from_env(env_leaves_flat):
            e = jax.tree.unflatten(env_treedef, env_leaves_flat)
            # stop_gradient on the reference ensures gradients flow only
            # through the forward map, not through the alignment target.
            # Without this, the sigma gauge Jacobian includes reference-path
            # derivatives that push eigenvalues toward 1, making (I - J^T)
            # near-singular and GMRES returns near-zero lambda.
            # Cf. ad_utils.py step_fn_sigma (line ~1232).
            e_ref = jax.tree.map(jax.lax.stop_gradient, e)
            e_out, _eps, _smin = jit_step_bwd(
                site_tensors,
                e,
                chi=chi,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=pb,
            )
            e_fixed = _apply_gauge_fix(e_out, e_ref)
            return tuple(jax.tree.leaves(e_fixed))

        _, vjp_fn = jax.vjp(gauge_fixed_sweep_from_env, env_leaves)
        jt_v = vjp_fn(v)[0]
        return tuple(vi - ji for vi, ji in zip(v, jt_v))

    @partial(block_sparse_jit, static_argnames=("chi", "pb"))
    def _jit_chain_rule(params_data_tuple, env_leaves, lam, g_scalar, *, chi, pb):
        """Steps 3-4: direct gradient + indirect (J_params^T @ lam).

        Shared by the fused fixed-point path and the eager-GMRES fallback,
        so it compiles once per ``(chi, pb)`` whichever solver produced
        ``lam`` -- see ``_jit_fused_fixed_point_bwd``.
        """
        gate_ = mutables["gate"]
        energy_fn_ = mutables["energy_fn"]
        env_treedef = _cached["env_treedef"]
        envs = jax.tree.unflatten(env_treedef, env_leaves)

        # Direct: dE/dparams at fixed env
        def energy_from_params(p_tuple):
            st = dict(zip(coords, p_tuple))
            if energy_fn_ is not None:
                return energy_fn_(st, envs, gate_)
            return _default_energy(st, envs, gate_, coords, neighbors)

        _, vjp_energy_params = jax.vjp(energy_from_params, params_data_tuple)
        direct = vjp_energy_params(jnp.ones(()))[0]

        # Indirect: J_params^T @ lam
        def gauge_fixed_sweep_from_params(p_tuple):
            st = dict(zip(coords, p_tuple))
            e_out, _eps, _smin = jit_step_bwd(
                st,
                envs,
                chi=chi,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=pb,
            )
            e_fixed = _apply_gauge_fix(e_out, envs)
            return tuple(jax.tree.leaves(e_fixed))

        _, vjp_sweep_params = jax.vjp(gauge_fixed_sweep_from_params, params_data_tuple)
        indirect = vjp_sweep_params(lam)[0]

        total = jax.tree.map(lambda d, ind: g_scalar * (d + ind), direct, indirect)
        return (total,)

    def _gauge_fixed_sweep_joint(p_tuple, env_leaves_flat, *, chi, pb):
        """The gauge-fixed sweep as a function of (params, env).

        The gauge reference is ``stop_gradient(env)``, as in ``_jit_apply_Jt``;
        ``_jit_chain_rule`` uses the constant ``envs``, which has no params
        dependence, so both cotangents equal today's programs'.
        """
        st = dict(zip(coords, p_tuple))
        e = jax.tree.unflatten(_cached["env_treedef"], env_leaves_flat)
        e_ref = jax.tree.map(jax.lax.stop_gradient, e)
        e_out, _eps, _smin = jit_step_bwd(
            st,
            e,
            chi=chi,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=pb,
        )
        return tuple(jax.tree.leaves(_apply_gauge_fix(e_out, e_ref)))

    @partial(block_sparse_jit, by_bond_dim=False, static_argnames=("chi", "pb"))
    def _jit_linearize_joint(params_data_tuple, env_leaves, *, chi, pb):
        """The gauge-fixed sweep's pullback over ``(params, env)``, once per
        backward.

        Returns :func:`jax.vjp`'s pullback, a ``jax.tree_util.Partial`` whose
        leaves are the residuals.  ``_jit_joint_adjoint_solve`` takes it as an
        argument and compiles only the transpose.  A cached call returns the same pullback function object,
        so they hit their caches too; a new ``chi``/``pb``/layout recompiles
        all three, as it recompiled their predecessors.
        """
        _, vjp_fn = jax.vjp(
            partial(_gauge_fixed_sweep_joint, chi=chi, pb=pb),
            params_data_tuple,
            env_leaves,
        )
        return vjp_fn

    @block_sparse_jit
    def _jit_direct(params_data_tuple, env_leaves):
        """dE/dparams at fixed env -- the chain rule's direct term, unscaled."""
        gate_ = mutables["gate"]
        energy_fn_ = mutables["energy_fn"]
        envs = jax.tree.unflatten(_cached["env_treedef"], env_leaves)

        def energy_from_params(p_tuple):
            st = dict(zip(coords, p_tuple))
            if energy_fn_ is not None:
                return energy_fn_(st, envs, gate_)
            return _default_energy(st, envs, gate_, coords, neighbors)

        _, vjp_fn = jax.vjp(energy_from_params, params_data_tuple)
        return vjp_fn(jnp.ones(()))[0]

    def _combine(g, direct, indirect):
        """``(g * (direct + indirect),)`` -- ``_jit_chain_rule``'s return form."""
        return (jax.tree.map(lambda d, i: g * (d + i), direct, indirect),)

    @partial(block_sparse_jit, static_argnames=("chi", "pb"))
    def _jit_fused_fixed_point_bwd(
        params_data_tuple,
        env_leaves,
        init_lam,
        use_init,
        *,
        chi,
        pb,
    ):
        """F3: fused dE/denv + adjoint fixed-point.  The chain rule is separate.

        One @jax.jit boundary in place of the F2 pair (_jit_dE_denv,
        _jit_apply_Jt) + Python adjoint loop.  The adjoint runs as
        lax.while_loop so the loop body and the J^T VJP closure trace once
        and reuse on every iter.

        The chain rule is deliberately NOT in this program.  The caller
        applies ``_jit_chain_rule`` to the returned ``lam_final`` after the
        convergence check -- the same compiled function the eager-GMRES
        fallback uses.  It is the params-VJP of the CTM sweep and most of the
        backward's compile: at D=3 chi=12 on CPU the standalone chain rule
        compiled for 2 h 56 min (a 111 MB artifact, against 120 MB for the
        whole fused program that used to contain it).  When it lived in here,
        the first fallback compiled a second copy, so a run paid the D=3
        backward compile twice; and a fused attempt that then fell back had
        evaluated a chain rule it threw away.

        ``init_lam`` is the warm-start seed for the Neumann iteration
        (shape-matched to ``dE_denv``).  On a cold start the caller passes
        zeros with ``use_init=False`` and the program seeds the iteration
        from its own ``dE_denv``; subsequent calls pass the previous
        ``lam_final`` with ``use_init=True`` so the loop converges in fewer
        iterations (#501).  ``use_init`` is a traced bool, so warm and cold
        calls share one compiled program.

        Returns
        -------
        diverged : bool scalar
            Set when the in-loop check (diff > prev_diff after step 5)
            fires. Caller falls back to eager GMRES when True.
        converged : bool scalar
            Set when ``diff < gmres_tol``. Diagnostic only.
        n_iter : int32 scalar
            Diagnostic only.
        lam_final : tuple of leaves
            Final adjoint vector, shaped like ``dE_denv``.  Caller caches
            this and passes it back as ``init_lam`` on the next call to
            warm-start the Neumann iteration.
        abs_resid, b_norm : real scalars
            ``‖(I - Jᵀ)λ_{k-1} - b‖`` and ``‖b‖`` — the loop's own convergence
            measure, in the plain ℓ2 the GMRES branch reports, so the two
            solvers' ``adjoint_residual`` diagnostics are comparable.  The
            loop's ``diff`` is the *same step vector* in an ℓ1-of-ℓ2 sum over
            leaves; reporting that instead would not be comparable to
            anything.
            Free because the Neumann step *is* the residual,

                λ_{k+1} - λ_k = b + Jᵀλ_k - λ_k = b - (I - Jᵀ)λ_k

            so this is one ℓ2 over an array the loop already forms.  It is
            therefore the residual of ``λ_{k-1}``, one step behind the
            returned ``λ_final``, whose residual is ``‖Jᵀ(λ_k - λ_{k-1})‖``.
            **That is not bounded by this one**: ρ(Jᵀ) < 1 gives asymptotic
            decay, not a monotone norm, and Jᵀ here is non-normal, so a
            transient-growth step can make the returned iterate's residual
            larger than the reported one.  Measuring at ``λ_final`` would need
            a second Jᵀ application, benchmarked at +18% of the whole backward
            (92.6 -> 109.0 ms median, D=2 χ=8, n_iter=19) against +0.04% for
            this form.

            Read it as "the tolerance the loop actually achieved", not as a
            certificate for ``λ_final``.  It is not load-bearing for
            correctness: nothing gates on it, and the branch that returns it
            has already met ``diff <= gmres_tol`` (see the caller).
        dE_denv : tuple of leaves
            The RHS, returned so the GMRES fallback does not recompute it.
        """
        gate_ = mutables["gate"]
        energy_fn_ = mutables["energy_fn"]
        site_tensors = dict(zip(coords, params_data_tuple))
        env_treedef = _cached["env_treedef"]

        # --- 1. dE/denv via VJP through the energy function ---
        def energy_from_env(env_leaves_flat):
            e = jax.tree.unflatten(env_treedef, env_leaves_flat)
            if energy_fn_ is not None:
                return energy_fn_(site_tensors, e, gate_)
            return _default_energy(site_tensors, e, gate_, coords, neighbors)

        _, vjp_energy_env = jax.vjp(energy_from_env, env_leaves)
        dE_denv = vjp_energy_env(jnp.ones(()))[0]

        # --- 2. Build the J^T matvec closure ONCE inside this JIT ---
        def gauge_fixed_sweep_from_env(env_leaves_flat):
            e = jax.tree.unflatten(env_treedef, env_leaves_flat)
            e_ref = jax.tree.map(jax.lax.stop_gradient, e)
            e_out, _eps, _smin = jit_step_bwd(
                site_tensors,
                e,
                chi=chi,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=pb,
            )
            e_fixed = _apply_gauge_fix(e_out, e_ref)
            return tuple(jax.tree.leaves(e_fixed))

        _, vjp_env_fn = jax.vjp(gauge_fixed_sweep_from_env, env_leaves)

        def apply_Jt(v):
            # vjp_env_fn(v)[0] is the raw VJP through gauge_fixed_sweep_from_env,
            # which equals J^T v. Note this differs from the surviving F2
            # helper _jit_apply_Jt — that one wraps the VJP as (I - J^T) v
            # because GMRES needs the matvec for (I - J^T)·λ = b. The Neumann
            # iteration here uses J^T directly: λ_{k+1} = b + J^T λ_k.
            return vjp_env_fn(v)[0]

        # --- 3. Adjoint fixed-point inside lax.while_loop ---
        diverged, converged, n_iter, lam_final, abs_resid, b_norm = _neumann_loop(
            apply_Jt, dE_denv, init_lam, use_init, tol=gmres_tol, maxiter=gmres_maxiter
        )

        return diverged, converged, n_iter, lam_final, abs_resid, b_norm, dE_denv

    @partial(block_sparse_jit, by_bond_dim=False, static_argnames=("chi",))
    def _jit_gmres_solve(params_data_tuple, env_leaves, rhs, *, chi):
        """GMRES solve compiled into a single XLA program.

        Fuses the entire (I - J^T) solve into one XLA computation.
        All GMRES iterations run on-device with zero Python overhead.
        """
        site_tensors = dict(zip(coords, params_data_tuple))
        env_treedef = _cached["env_treedef"]

        def apply_I_minus_Jt(v):
            """(I - J^T) matvec — inlined for JIT fusion."""

            def gauge_fixed_sweep_from_env(env_leaves_flat):
                e = jax.tree.unflatten(env_treedef, env_leaves_flat)
                e_ref = jax.tree.map(jax.lax.stop_gradient, e)
                e_out, _eps, _smin = jit_step_bwd(
                    site_tensors,
                    e,
                    chi=chi,
                    projector_method=projector_method,
                    renormalize=renormalize,
                    projector_backward=projector_backward,
                )
                e_fixed = _apply_gauge_fix(e_out, e_ref)
                return tuple(jax.tree.leaves(e_fixed))

            _, vjp_fn = jax.vjp(gauge_fixed_sweep_from_env, env_leaves)
            jt_v = vjp_fn(v)[0]
            return tuple(vi - ji for vi, ji in zip(v, jt_v))

        lam, info = gmres_pytree(
            apply_I_minus_Jt,
            rhs,
            _best_adjoint_seed(apply_I_minus_Jt, rhs, [rhs]),
            tol=gmres_tol,
            maxiter=gmres_maxiter,
            restart=gmres_restart,
        )
        return tuple(jax.tree.leaves(lam)), info

    def _bwd_core(residuals, g, pb, warn):
        """Backward: adjoint solve (fixed-point or GMRES) + JIT'd chain rule.

        Runs with projector backward ``pb`` and returns ``(grads, solved)``,
        ``solved`` meaning the adjoint system was solved to ``gmres_tol``.
        ``warn=False`` keeps an unsolved eager solve quiet (the #1028
        flowing attempt, which :func:`f_bwd` retries frozen instead).

        ``chi_post`` (from residuals) is the post-bump chi reported by the
        forward CTM.  It is passed to the four JIT'd backward helpers as a
        ``static_argnames`` parameter so JAX traces one compiled binary
        per distinct chi value visited (#516 chi-lock).
        """
        params_data_tuple, env_leaves, chi_post, run_token = residuals[:4]
        run = _run_state(mutables, int(run_token))

        def pick_variant(prog, by_bond_dim):
            # Looked up at call time, so tests can spy on _fusion_variant.
            return _fusion_variant(prog, params_data_tuple, by_bond_dim=by_bond_dim)

        # Drop the previous backward's residual before any branch can return.
        # ``_F3_LAST_DIAGNOSTICS`` is module-global, so a path that fails to
        # publish one would otherwise hand the caller a stale value from an
        # unrelated solve and read as a healthy adjoint (#824).  Absent beats
        # wrong: every branch below sets it, and if a future one forgets, the
        # consumer sees a missing key rather than someone else's number.
        _F3_LAST_DIAGNOSTICS.pop("adjoint_residual", None)

        # ``adjoint_residual`` is written only where an eager solve actually
        # runs.  Clear it first so a fused fixed-point backward that never
        # reaches one cannot leave the *previous* call's residual sitting in
        # the diagnostics next to this call's ``converged=True`` -- a consumer
        # reading them together would attribute a failed solve to a healthy
        # one.  Absent means "no eager solve this backward", which is the
        # honest report.
        _F3_LAST_DIAGNOSTICS.pop("adjoint_residual", None)

        # Defense-in-depth: a malformed final_chi from a future
        # _run_ctm_loop_with_bump regression would silently corrupt the
        # backward.  Bounds-check at the boundary.
        chi_max_eff = chi_max if chi_max is not None else chi
        assert chi <= chi_post <= chi_max_eff, (
            f"chi_post={chi_post} out of bounds "
            f"[chi_initial={chi}, chi_max={chi_max_eff}]"
        )
        if chi_post != chi:
            _GMRES_LOGGER.debug(
                "chi-lock: backward at chi_post=%d (chi_initial=%d)",
                chi_post,
                chi,
            )

        # dE/denv is the RHS for the (I - J^T)·λ = b solve. F3's fused JIT
        # recomputes it internally, so the eager call is only needed by:
        # (a) the Arnoldi precheck (uses it as the Krylov seed), or
        # (b) adjoint_method='gmres'.
        # Compute lazily so the normal F3 success path doesn't pay an
        # extra _jit_dE_denv trace/dispatch on every backward call.
        _dE_denv_cached: tuple | None = None

        def _eager_dE_denv() -> tuple:
            nonlocal _dE_denv_cached
            if _dE_denv_cached is None:
                _dE_denv_cached = _jit_dE_denv(params_data_tuple, env_leaves)
            return _dE_denv_cached

        # Arnoldi precheck (optional, uses eager matvec). Load-bearing for
        # the fixed-point path: ρ(J^T) < 1 is what makes the Neumann
        # iteration converge.
        if arnoldi_precheck:

            def apply_Jt_only(v):
                """Apply J^T (not I - J^T)."""
                i_minus_jt_v = _jit_apply_Jt(
                    params_data_tuple, env_leaves, v, chi=chi_post, pb=pb
                )
                return tuple(vi - ri for vi, ri in zip(v, i_minus_jt_v))

            rho = arnoldi_spectral_radius_pytree(
                apply_Jt_only, _eager_dE_denv(), n_iter=20
            )
            if rho >= 1.0:
                raise CTMRGGradientError(rho)

        if adjoint_method == "fixed_point":
            # F3 fused JIT: dE/denv + adjoint fixed-point + chain rule
            # in one trace. Returns final grads directly; if the fused
            # loop did not solve the system (diverged or hit
            # gmres_maxiter without reaching gmres_tol) we fall back
            # to eager GMRES below (same path as adjoint_method=="gmres").
            #
            # Warm-start (#501): the cached ``prev_lam_leaves`` from the
            # previous successful backward is fed back as the Neumann
            # initial guess.  Cold start (first call, or after a
            # divergence reset) seeds from ``dE_denv`` itself —
            # equivalent to the previous behaviour.
            prev_lam = run.get("prev_lam_leaves")
            invalidated_by_shape = False
            if prev_lam is not None:
                # Validate shapes and dtypes match current env_leaves.  Without
                # this, a D-sweep, a tensor-representation switch or a real <->
                # complex switch (with cache hit on coords/gate/neighbors) would
                # feed a stale init_lam into the JIT and raise a VJP mismatch
                # (#1113).  Cache structure: prev_lam is a flat tuple of leaves
                # shaped like env_leaves.
                if not _seed_matches(prev_lam, env_leaves):
                    run["prev_lam_leaves"] = None
                    invalidated_by_shape = True
                    prev_lam = None
            if prev_lam is None:
                init_lam = tuple(jnp.zeros_like(leaf) for leaf in env_leaves)
                use_init = jnp.array(False)
            else:
                init_lam = prev_lam
                use_init = jnp.array(True)

            if adjoint_chain_rule == "joint":
                # Linearise once (spec 2026-10-25), then ONE joint solve: the
                # Neumann loop and GMRES are phases of one program, so the
                # transpose compiles once (spec 2026-10-25-single-transpose).
                vjp_joint = pick_variant(_jit_linearize_joint, False)(
                    params_data_tuple, env_leaves, chi=chi_post, pb=pb
                )
                fused_rhs = _eager_dE_denv()
                (
                    diverged,
                    _converged,
                    _n_iter,
                    lam_final,
                    _abs_resid,
                    joint_lam,
                    joint_abs,
                    _b_norm,
                    joint_indirect,
                ) = pick_variant(_jit_joint_adjoint_solve, True)(
                    vjp_joint,
                    fused_rhs,
                    init_lam,
                    use_init,
                    tol=gmres_tol,
                    maxiter=gmres_maxiter,
                    restart=gmres_restart,
                    neumann=True,
                )
            else:
                (
                    diverged,
                    _converged,
                    _n_iter,
                    lam_final,
                    _abs_resid,
                    _b_norm,
                    fused_rhs,
                ) = _jit_fused_fixed_point_bwd(
                    params_data_tuple,
                    env_leaves,
                    init_lam,
                    use_init,
                    chi=chi_post,
                    pb=pb,
                )
            _F3_LAST_DIAGNOSTICS["diverged"] = bool(jax.device_get(diverged))
            _F3_LAST_DIAGNOSTICS["converged"] = bool(jax.device_get(_converged))
            _F3_LAST_DIAGNOSTICS["n_iter"] = int(jax.device_get(_n_iter))
            _F3_LAST_DIAGNOSTICS["warm_start_invalidated"] = invalidated_by_shape
            _abs_resid = float(jax.device_get(_abs_resid))
            _b_norm = float(jax.device_get(_b_norm))
            _F3_LAST_DIAGNOSTICS["adjoint_residual"] = (
                _abs_resid / _b_norm if _b_norm > 0 else _abs_resid
            )
            # Adjoint-amplification diagnostic: ||lam_final|| vs ||init_lam||.
            # Large ratios point to (I - J^T) being near-singular (typical at
            # chi-ceiling with degenerate retained SVs in the frozen
            # projectors).  Gated on ``_F3_DIAG_COMPUTE_NORMS`` so production
            # implicit-AD runs pay no per-backward host-sync cost when the
            # diagnostic isn't consumed (codex PR #524 P2).
            if _F3_DIAG_COMPUTE_NORMS:
                _lam_norm_sq = sum(
                    float(jax.device_get(jnp.sum(jnp.abs(_l) ** 2))) for _l in lam_final
                )
                _init_lam_norm_sq = sum(
                    float(jax.device_get(jnp.sum(jnp.abs(_l) ** 2)))
                    for _l in (init_lam if prev_lam is not None else fused_rhs)
                )
                _F3_LAST_DIAGNOSTICS["lam_norm"] = _lam_norm_sq**0.5
                _F3_LAST_DIAGNOSTICS["init_lam_norm"] = _init_lam_norm_sq**0.5
                _F3_LAST_DIAGNOSTICS["amplification"] = (
                    (_lam_norm_sq / _init_lam_norm_sq) ** 0.5
                    if _init_lam_norm_sq > 0
                    else float("nan")
                )
                _GMRES_LOGGER.debug(
                    "F3 adjoint: n_iter=%d converged=%s diverged=%s tol=%g "
                    "||lam||=%.3e amp=%.3e",
                    _F3_LAST_DIAGNOSTICS["n_iter"],
                    _F3_LAST_DIAGNOSTICS["converged"],
                    _F3_LAST_DIAGNOSTICS["diverged"],
                    gmres_tol,
                    _F3_LAST_DIAGNOSTICS["lam_norm"],
                    _F3_LAST_DIAGNOSTICS["amplification"],
                )
            else:
                # Clear stale values so the consumer can detect that
                # the diagnostic wasn't computed on this backward.
                _F3_LAST_DIAGNOSTICS.pop("lam_norm", None)
                _F3_LAST_DIAGNOSTICS.pop("init_lam_norm", None)
                _F3_LAST_DIAGNOSTICS.pop("amplification", None)
                _GMRES_LOGGER.debug(
                    "F3 adjoint: n_iter=%d converged=%s diverged=%s tol=%g",
                    _F3_LAST_DIAGNOSTICS["n_iter"],
                    _F3_LAST_DIAGNOSTICS["converged"],
                    _F3_LAST_DIAGNOSTICS["diverged"],
                    gmres_tol,
                )
            fused_solved = not (
                _F3_LAST_DIAGNOSTICS["diverged"]
                or not _F3_LAST_DIAGNOSTICS["converged"]
            )
            if adjoint_chain_rule == "joint":
                # #1123: the fused loop stays env-only -- the same program as
                # "separate" -- and GMRES ALWAYS follows, in the same program,
                # seeded with the loop's lambda when the loop solved the
                # system (usually accepted at the seed, one joint matvec) and
                # from rhs otherwise (zero ties the incumbent and loses; it
                # keeps the candidates' structure, so one compiled solve).  Its best iterate's J_params^T lambda is
                # the indirect term, so the gradient equals "separate" to
                # round-off.  Carrying J_params^T lambda through the fused loop
                # instead doubled that program's compile (an energy VJP over
                # (params, env) in it; on GPU the carry alone cost +1,355 s at
                # D=3 chi=16) and certified only lambda_{K-1}.
                if not fused_solved:
                    _F3_LAST_DIAGNOSTICS["warm_start_invalidated"] = True
                    # The joint solve below is the eager fallback here; log it
                    # as the "separate" branch does (#499).  Lost when "auto"
                    # made this branch the default (#1125).
                    _GMRES_LOGGER.debug(
                        "Eager GMRES: maxiter=%d tol=%g restart=%d",
                        gmres_maxiter,
                        gmres_tol,
                        gmres_restart,
                    )
                # The joint solve above already ran GMRES from these seeds:
                # [lam_final if fused_solved else 0, rhs].
                lam, _abs, _bn, indirect = (
                    joint_lam,
                    joint_abs,
                    _b_norm,
                    joint_indirect,
                )
                _rel, _solved = _report_adjoint(
                    float(jax.device_get(_abs)),
                    float(jax.device_get(_bn)),
                    tol=gmres_tol,
                    maxiter=gmres_maxiter,
                    restart=gmres_restart,
                    warn=warn,
                )
                _F3_LAST_DIAGNOSTICS["adjoint_residual"] = _rel
                run["prev_lam_leaves"] = tuple(jax.tree.leaves(lam))
                direct = _jit_direct(params_data_tuple, env_leaves)
                return _combine(g, direct, indirect), _solved
            if not fused_solved:
                # Either the in-loop divergence guard fired (diff
                # increasing past k>5) or the loop ran out of
                # gmres_maxiter without diff crossing gmres_tol. The
                # latter is the contractive-but-slow regime — the
                # in-loop guard cannot detect it because diff stays
                # monotonically decreasing. Without this branch the
                # truncated Neumann iterate would be silently consumed
                # by _jit_chain_rule as if (I - J^T) λ = b had been
                # solved, biasing the gradient (issue #420).
                #
                # Invalidate the stale warm-start cache before the
                # eager fallback fires; the eager GMRES result then
                # becomes the new seed for the next call.
                run["prev_lam_leaves"] = None
                _F3_LAST_DIAGNOSTICS["warm_start_invalidated"] = True
                rhs = fused_rhs
                _GMRES_LOGGER.debug(
                    "Eager GMRES: maxiter=%d tol=%g restart=%d",
                    gmres_maxiter,
                    gmres_tol,
                    gmres_restart,
                )
                # Seed among [rhs] and zero by measured residual (#858), solve,
                # and measure the true residual -- one compiled program, one
                # matvec call site (gmres_single_matvec).
                lam, _abs, _bn = _jit_gmres_one_matvec_solve(
                    params_data_tuple,
                    env_leaves,
                    rhs,
                    [rhs],
                    apply_Jt=_jit_apply_Jt,
                    chi=chi_post,
                    pb=pb,
                    tol=gmres_tol,
                    maxiter=gmres_maxiter,
                    restart=gmres_restart,
                )
                _rel, _solved = _report_adjoint(
                    float(jax.device_get(_abs)),
                    float(jax.device_get(_bn)),
                    tol=gmres_tol,
                    maxiter=gmres_maxiter,
                    restart=gmres_restart,
                    warn=warn,
                )
                _F3_LAST_DIAGNOSTICS["adjoint_residual"] = _rel
                lam_leaves = tuple(jax.tree.leaves(lam))
                run["prev_lam_leaves"] = lam_leaves
                return (
                    _jit_chain_rule(
                        params_data_tuple,
                        env_leaves,
                        lam_leaves,
                        g,
                        chi=chi_post,
                        pb=pb,
                    ),
                    _solved,
                )
            # No convergence warning here, and it would be dead code if there
            # were one.  Reaching this line means the loop set ``converged``,
            # i.e. ``diff <= gmres_tol``; ``diff`` is the ell1-of-ell2 sum over
            # leaves of the same step vector whose plain ell2 is ``_abs_resid``,
            # and ||v||_2 <= ||v||_1, so ``_abs_resid <= gmres_tol`` always.
            # The gate's threshold is ``max(tol*||b||, tol) >= tol``, so it can
            # never fire on this branch.  The fused loop's stopping criterion
            # *is* a residual criterion -- what it lacked was reporting, not a
            # guard.  Pinned by
            # test_the_fused_happy_path_is_residual_gated_by_construction.
            run["prev_lam_leaves"] = tuple(jax.tree.leaves(lam_final))
            # The same compiled chain rule as the fallback above: the fused
            # program returns lam only, so the D=3-sized params-VJP compiles
            # once per (chi, pb) whichever solver produced lam.
            grads_tuple = _jit_chain_rule(
                params_data_tuple, env_leaves, lam_final, g, chi=chi_post, pb=pb
            )
            return grads_tuple, True
        else:
            # adjoint_method == "gmres": eager Krylov solve through
            # ``gmres_single_matvec`` (one J^T matvec call site, compiled
            # once); under adjoint_chain_rule="joint" the matvec is the joint
            # (params, env) VJP and the solve also returns J_params^T lambda.
            # Retained as an opt-out for divergent edge cases.
            # Warm-start from the cached ``prev_lam_leaves`` when shape- and
            # dtype-compatible (issues #501, #1113); fall back to ``rhs`` as
            # the cold x0 otherwise.  Same check as the fixed-point branch.
            rhs = _eager_dE_denv()
            prev_lam = run.get("prev_lam_leaves")
            if prev_lam is not None and not _seed_matches(prev_lam, env_leaves):
                run["prev_lam_leaves"] = None
                prev_lam = None
            # Warm start first, then the Neumann term, then zero -- chosen by
            # measured residual inside the solve (#858).  A missing warm start
            # is passed as zeros, not None: zero ties the incumbent and loses,
            # and the candidates' pytree structure stays fixed so the compiled
            # solve is reused between cold and warm backwards (#1087).
            if prev_lam is not None:
                warm = jax.tree.unflatten(jax.tree.structure(rhs), prev_lam)
            else:
                warm = jax.tree.map(jnp.zeros_like, rhs)
            _GMRES_LOGGER.debug(
                "Eager GMRES: maxiter=%d tol=%g restart=%d warm=%s",
                gmres_maxiter,
                gmres_tol,
                gmres_restart,
                prev_lam is not None,
            )
            if adjoint_chain_rule == "joint":
                vjp_joint = pick_variant(_jit_linearize_joint, False)(
                    params_data_tuple, env_leaves, chi=chi_post, pb=pb
                )
                *_neumann, lam, _abs, _bn, indirect = pick_variant(
                    _jit_joint_adjoint_solve, True
                )(
                    vjp_joint,
                    rhs,
                    warm,
                    jnp.array(True),
                    tol=gmres_tol,
                    maxiter=gmres_maxiter,
                    restart=gmres_restart,
                    neumann=False,
                )
            else:
                lam, _abs, _bn = _jit_gmres_one_matvec_solve(
                    params_data_tuple,
                    env_leaves,
                    rhs,
                    [warm, rhs],
                    apply_Jt=_jit_apply_Jt,
                    chi=chi_post,
                    pb=pb,
                    tol=gmres_tol,
                    maxiter=gmres_maxiter,
                    restart=gmres_restart,
                )
                indirect = None
            _rel, _solved = _report_adjoint(
                float(jax.device_get(_abs)),
                float(jax.device_get(_bn)),
                tol=gmres_tol,
                maxiter=gmres_maxiter,
                restart=gmres_restart,
                warn=warn,
            )
            _F3_LAST_DIAGNOSTICS["adjoint_residual"] = _rel
            lam_leaves = tuple(jax.tree.leaves(lam))
            run["prev_lam_leaves"] = lam_leaves
            if indirect is not None:
                direct = _jit_direct(params_data_tuple, env_leaves)
                return _combine(g, direct, indirect), _solved
            return (
                _jit_chain_rule(
                    params_data_tuple, env_leaves, lam_leaves, g, chi=chi_post, pb=pb
                ),
                _solved,
            )

    def _flow_slope_check(residuals, g, grads, run, *, force=False):
        """#1111: ``None`` to keep the flowing gradient, else why to discard it.

        Runs only on a non-stationary forward, or with ``force=True`` (#1275:
        a flowing adjoint kept at its residual plateau).  One extra forward energy
        evaluation along the gradient's own descent direction must change the
        energy by what the gradient predicts: r = dE_measured / dE_predicted
        in [_FLOW_SLOPE_RATIO_MIN, _FLOW_SLOPE_RATIO_MAX].  An inconclusive
        check (the probe raised, a non-finite value, a chi bump) discards flow
        too -- frozen is biased (#1028) but bounded.  The probe evaluates with
        this forward's own per-call inputs (``env_init``, ``chi_ramp``, gate,
        energy callback) and run, even when the pullback is called after
        another forward on the same cache entry; if those inputs were evicted
        from the per-entry LRU (``_PROBE_INPUTS_PER_ENTRY``) the check is
        inconclusive.  The probe leaves the diagnostics, the warnings, the
        current per-call state and the once-per-run latches (of this forward's
        run and of the run current when the backward started) as it found them.
        """
        (
            params_data_tuple,
            _env_leaves,
            chi_post,
            token,
            energy0,
            nonstationary,
            serial,
        ) = residuals
        if not (nonstationary or force):
            return None
        inputs = lru_get(_probe_inputs, int(serial))
        if inputs is None:
            return (
                "the slope check could not evaluate (its forward inputs were evicted)"
            )
        inputs = dict(inputs)
        forward_at_top_level = bool(inputs.pop(_PROBE_MESH_KEY, False))
        g_arr = jnp.asarray(g)
        if float(jax.device_get(jnp.abs(g_arr))) == 0.0:
            return None

        def _norm(tree):
            return float(
                jax.device_get(
                    jnp.sqrt(
                        sum(
                            jnp.sum(jnp.abs(leaf) ** 2)
                            for leaf in jax.tree.leaves(tree)
                        )
                    )
                )
            )

        G = jax.tree.map(lambda leaf: leaf / g_arr, grads[0])
        g_norm = _norm(G)
        if not g_norm > 0.0:
            return "the slope check could not evaluate (the energy gradient is zero)"
        h = _FLOW_SLOPE_STEP * _norm(params_data_tuple)
        # JAX convention: grad of a real function of complex z is the conjugate
        # of the steepest-ascent direction (grad |z|^2 at 1+1j is 2-2j), so the
        # descent step is along conj(G).  jnp.conj is a no-op for real leaves;
        # |G|^2 = sum |G_a|^2 is unchanged, so the predicted dE stays -h|G|.
        x_h = jax.tree.map(
            lambda a, b: a - (h / g_norm) * jnp.conj(b), params_data_tuple, G
        )

        diag_snapshot = dict(_F3_LAST_DIAGNOSTICS)
        # ``run`` is this forward's; the probe's _run_forward is pointed at it
        # below, but the run current at backward start may be a different one
        # (another forward ran in between), so both runs' latches are kept.
        current_run = _run_state(mutables, mutables["run_token"])
        latch_snapshots = [
            (state, {k: v for k, v in state.items() if k.endswith("_warned")})
            for state in (run, current_run)
        ]
        state_snapshot = {k: mutables[k] for k in (*_PROBE_INPUT_KEYS, "run_token")}
        try:
            mutables.update(inputs)
            mutables["run_token"] = int(token)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with _top_level_mesh_context(forward_at_top_level):  # #1116
                    e_h, chi_h = _slope_probe_energy(
                        _run_forward, _compute_energy, dict(zip(coords, x_h))
                    )
        except Exception as exc:  # noqa: BLE001 -- any failure is inconclusive
            return (
                "the slope check could not evaluate (its forward raised "
                f"{type(exc).__name__}: {exc})"
            )
        finally:
            _F3_LAST_DIAGNOSTICS.clear()
            _F3_LAST_DIAGNOSTICS.update(diag_snapshot)
            mutables.update(state_snapshot)
            for state, snapshot in latch_snapshots:
                state.update(snapshot)

        if chi_h != int(chi_post):
            return (
                "the slope check could not evaluate (its forward changed chi "
                f"{int(chi_post)} -> {chi_h})"
            )
        e0 = float(jax.device_get(jnp.real(energy0)))
        r = (e_h - e0) / (-h * g_norm)
        if not math.isfinite(r):
            return f"the slope check could not evaluate (non-finite ratio {r})"
        _F3_LAST_DIAGNOSTICS["flow_slope_ratio"] = r
        if _FLOW_SLOPE_RATIO_MIN <= r <= _FLOW_SLOPE_RATIO_MAX:
            return None
        return (
            f"its gradient failed the slope check (measured/predicted dE = "
            f"{r:.3g}, accepted range [{_FLOW_SLOPE_RATIO_MIN:g}, "
            f"{_FLOW_SLOPE_RATIO_MAX:g}])"
        )

    def f_bwd(residuals, g):
        """Backward with the #1028 frozen-projector fallback.

        ``"flow"`` differentiates the projectors, which is exact where the
        forward is a fixed point and the adjoint is solvable -- and garbage
        where it is not: on a 2-site U(1) start whose CTM never converges
        (stationarity residual 0.25 at max_iter=20, 0.6 at 300), the flowing
        gradient was 121x off finite differences at max_iter=20 and NaN at
        300, while the frozen one was 3% / 34% off.  So a flowing backward
        whose adjoint is not solved to ``gmres_tol``, whose spectral precheck
        fails, or whose gradient is non-finite is discarded and the step is
        redone with frozen projectors.  ``get_last_implicit_ad_diagnostics()``
        reports which one produced the gradient under
        ``"projector_backward_used"``.

        Deliberately NOT gated on the forward stationarity residual.  A
        non-stationary forward whose flowing adjoint IS solvable gives an
        unreliable gradient either way, and measured there flow is the less
        wrong one: on the D=2 chi=4 limit-cycle fixture of
        ``test_adjoint_convergence_gate.py`` (stationarity 0.15-0.16 at
        max_iter 20/80/300, both adjoints solved to ~1e-11) AD/FD relative
        error was 0.38 / 0.38 / 0.66 flowing against 2.7 / 2.7 / 4.1 frozen
        (wrong sign) on one direction and 1.3% / 1.3% / 0.4% against 5.1% /
        5.1% / 2.7% on another; on a chi=8 forward starved at max_iter=5
        (stationarity 7.4e-4) flow was 3.5e-5 / 1.2e-3 and frozen 2.6e-4 /
        1.6e-4.  A stationarity gate would trade flow for frozen exactly
        where frozen is no better.  The fallback targets the failure that is
        specific to flowing: an adjoint that cannot be solved at all.

        A *solved* flowing adjoint is still not enough on a non-stationary
        forward (#1111): the single-matvec GMRES solves adjoints JAX's GMRES
        stalled on, and on the #1028 fixture the solved flowing gradient was
        1497x off finite differences (86x at D=3 chi=12, already on main).
        Neither stationarity nor the adjoint amplification separates those
        from good flowing gradients; one extra forward evaluation along the
        gradient's own descent direction does.  ``_flow_slope_check`` keeps
        flow only if measured/predicted dE lies in [0.5, 2] (garbage
        <= 0.002, good 0.97-1.24, frozen 1.00-1.54), and only spends that
        forward when the forward was not stationary.

        An unsolved flowing adjoint is not always unsolvable (#1275): on a
        state with exactly degenerate corner values its residual stops
        falling (1.2e-8 at chi=8, 1.14e-4 at chi=16 on the #1136 D=3 state)
        while the gradient agrees with finite differences to 1e-8 / 2.6e-6,
        and the frozen fallback is 3.7% / 5.0% off.  So an unsolved flowing
        adjoint whose residual is at most ``_FLOW_PLATEAU_RESIDUAL_MAX`` is
        kept when its gradient passes the slope check, which then runs on
        any forward; above that residual, or if the check fails, the step
        falls back to frozen as before.
        """
        _F3_LAST_DIAGNOSTICS.pop("flow_adjoint_residual", None)
        _F3_LAST_DIAGNOSTICS.pop("flow_fallback_reason", None)
        _F3_LAST_DIAGNOSTICS.pop("flow_slope_ratio", None)
        _F3_LAST_DIAGNOSTICS.pop("flow_plateau_residual", None)
        run = _run_state(mutables, int(residuals[3]))
        deferred = _policy_defers_backward_warnings()
        if projector_backward != _PROJECTOR_BACKWARD_FLOW:
            grads, _ = _bwd_core(residuals, g, projector_backward, warn=not deferred)
            _F3_LAST_DIAGNOSTICS["projector_backward_used"] = projector_backward
            return grads
        reason = None
        try:
            grads, solved = _bwd_core(
                residuals, g, _PROJECTOR_BACKWARD_FLOW, warn=False
            )
        except CTMRGGradientError as exc:
            grads, solved = None, False
            reason = f"the adjoint spectral precheck rejected it ({exc})"
        flow_residual = _F3_LAST_DIAGNOSTICS.get("adjoint_residual")
        # #1275: an unsolved adjoint whose residual plateaued low is kept if
        # its gradient passes the slope check below.
        plateau = (
            reason is None
            and not solved
            and flow_residual is not None
            and math.isfinite(flow_residual)
            and flow_residual <= _FLOW_PLATEAU_RESIDUAL_MAX
        )
        if reason is None and not solved and not plateau:
            reason = (
                f"its adjoint solve did not reach gmres_tol={gmres_tol:.1e} "
                f"(relative residual {flow_residual}) -- either the Krylov "
                "budget (gmres_maxiter / gmres_restart) is too small, or the "
                "forward CTM is not a fixed point (see "
                "'forward_stationarity_residual' in the diagnostics)"
            )
        if reason is None and not all(
            bool(jax.device_get(jnp.all(jnp.isfinite(leaf))))
            for leaf in jax.tree.leaves(grads)
        ):
            reason = "its gradient was non-finite"
        if reason is None:
            reason = _flow_slope_check(residuals, g, grads, run, force=plateau)
            if reason is not None and plateau:
                reason = (
                    f"its adjoint solve stopped at relative residual "
                    f"{flow_residual:.3g} (above gmres_tol={gmres_tol:.1e}) and "
                    f"{reason}"
                )
        if reason is None:
            _F3_LAST_DIAGNOSTICS["projector_backward_used"] = _PROJECTOR_BACKWARD_FLOW
            if plateau:
                _F3_LAST_DIAGNOSTICS["flow_plateau_residual"] = flow_residual
            return grads
        # The cached lambda solves the flowing system (or is garbage); the
        # frozen solve must not be seeded from it.
        run["prev_lam_leaves"] = None
        # Deferred to the caller's policy, the latch stays unspent.
        if not deferred and not run["flow_fallback_warned"]:
            run["flow_fallback_warned"] = True
            warnings.warn(
                "Implicit-AD CTM: the flowing-projector backward "
                '(projector_backward="flow", the default under '
                'forward_gauge="bond_phase") was discarded because '
                f"{reason}; this gradient uses frozen projectors instead, "
                "which are biased (#1028) but bounded.  Warned once per "
                "run; the diagnostics report "
                "'projector_backward_used' on every call.",
                RuntimeWarning,
                stacklevel=3,
            )
        grads, _ = _bwd_core(
            residuals, g, _PROJECTOR_BACKWARD_FROZEN, warn=not deferred
        )
        # That solve cached the FROZEN system's lambda; the next call tries
        # flowing again, a different linear system, so it must start cold.
        run["prev_lam_leaves"] = None
        _F3_LAST_DIAGNOSTICS["projector_backward_used"] = "frozen_fallback"
        _F3_LAST_DIAGNOSTICS["flow_adjoint_residual"] = flow_residual
        _F3_LAST_DIAGNOSTICS["flow_fallback_reason"] = reason
        return grads

    f.defvjp(f_fwd, f_bwd)
    return f
