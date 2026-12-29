"""Python-loop CTM convergence — JIT single sweeps, Python convergence loop.

Instead of JIT-tracing the entire CTM convergence loop (which takes 20-90+
minutes to compile), we JIT only single CTM sweeps and run the convergence
loop in Python.  This gives the same converged environment with seconds of
compile time.
"""

from __future__ import annotations

__all__ = [
    "CTMConvergeInfo",
    "_make_jit_ctm_step",
    "python_loop_ctm_converge",
]

import warnings
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import jax
import numpy as np

if TYPE_CHECKING:
    from jax.sharding import Mesh

# Defined in the leaf policy module so ``_ctm_tensor_convergence`` can build
# one without importing this module (which imports it: an import cycle).
from tenax.algorithms import _ctm_eager_jit as _ej
from tenax.algorithms._ctm_convergence_policy import CTMConvergeInfo
from tenax.algorithms._ctm_loop_core import (
    _run_ctm_loop_with_bump,
    _validate_chi_bump_args,
)
from tenax.algorithms._ctm_projector_align import align_kwargs
from tenax.algorithms._ctm_tensor_convergence import (
    Coord,
    _ctm_tensor_sweep_multisite,
    _warn_recipe_1x1_deprecated,
)
from tenax.algorithms._ctm_tensor_init import (
    CTMTensorEnv,
    _build_double_layer_tensor,
    initialize_ctm_tensor_env,
)
from tenax.core.index import TensorIndex
from tenax.core.tensor import SymmetricTensor, Tensor

# Process-lifetime cache so repeat calls with the same neighbors dict reuse
# the same compiled @jit'd ``_step`` function.  Without this, every callsite
# (forward CTM convergence, implicit-AD f_bwd, line search, etc.) creates a
# fresh ``_step`` closure with its own JIT cache and pays redundant compile
# cost.  Diagnosed in docs/plans/2026-05-09-ipeps-ad-jit-cost-diagnosis.md.
# Keyed by id(neighbors) — safe because neighbors dicts are constructed once
# per optimizer invocation and stay alive throughout.
# Key is (id(neighbors), recipe, device_mesh, ctm_chunk_size): a 4-tuple of an
# int, a str, a ``jax.sharding.Mesh | None`` and an ``int | None`` (Mesh
# imported only under TYPE_CHECKING; the annotation is a string here thanks to
# ``from __future__ import annotations``).
_JIT_STEP_CACHE: dict[tuple[int, str, Mesh | None, int | None], Callable] = {}


def _make_jit_ctm_step(
    neighbors: dict[Coord, dict[str, Coord]],
    recipe: str = "2x2",
    device_mesh=None,
    ctm_chunk_size: int | None = None,
):
    """Create a JIT-compiled CTM step function for a given neighbor topology.

    The ``neighbors`` dict is captured in the closure so it is not traced
    by JAX (it contains only Python-level coordinate tuples, not arrays).

    Memoised by ``id(neighbors)`` so all callsites in a single optimizer
    invocation share one ``_step`` function and its JIT cache.

    Returns:
        A JIT-compiled function with signature::

            step(site_tensors, envs, *, chi, projector_method,
                 renormalize, projector_backward, chunk_size)
                 -> tuple[dict[Coord, CTMTensorEnv], jax.Array]

        The returned tuple is ``(new_envs, max_truncation_error)`` where
        ``max_truncation_error`` is the largest singular-value truncation
        error (ε_T) observed across all projector computations in the sweep.
    """
    # Include ``recipe`` in the cache key so the "1x1" and "2x2" sweeps get
    # distinct compiled ``_step`` closures even when they share the same
    # ``neighbors`` dict (which is reused across optimizer steps).
    # ``device_mesh`` is captured (static, non-traced) in the closure, so it
    # must participate in the cache key: the sharded and single-device steps
    # are different compiled functions.
    # ``ctm_chunk_size`` is static: different chunk sizes yield differently
    # shaped lax.map computations that must not share a JIT cache entry.
    # Asymmetric keying: ``neighbors`` is an unhashable dict so we fall back to
    # ``id()``; ``device_mesh`` is a hashable ``jax.sharding.Mesh`` (or None)
    # with a value ``__eq__``, so it is used directly — equal meshes share a
    # cache entry and we avoid id-reuse hazards after GC.
    cache_key = (id(neighbors), recipe, device_mesh, ctm_chunk_size)
    cached = _JIT_STEP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    @partial(
        jax.jit,
        static_argnames=(
            "chi",
            "projector_method",
            "renormalize",
            "projector_backward",
            "chunk_size",
            "probe",
            "align_projectors",
            "pair_gap",
        ),
    )
    def _step(
        site_tensors: dict[Coord, Tensor],
        envs: dict[Coord, CTMTensorEnv],
        *,
        chi: int,
        projector_method: str = "svd",
        renormalize: bool = False,
        projector_backward: str = "auto",
        chunk_size: int | None = None,
        probe: bool = False,
        align_projectors: bool = False,
        pair_gap: float | None = None,
    ):
        sweep = partial(
            _ctm_sweep,
            site_tensors,
            envs,
            neighbors=neighbors,
            recipe=recipe,
            device_mesh=device_mesh,
            chi=chi,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
            chunk_size=chunk_size,
            align_projectors=align_projectors,
            pair_gap=pair_gap,
        )
        if not probe:
            return sweep()
        # #1098 layout probe: also return, per traced symmetric chi cut, the
        # per-sector spectra and allocation (see ``_layout_probe_record``).
        # A separate trace (``probe`` is static), so ``probe=False`` -- every
        # existing caller -- compiles exactly what it did before.
        from tenax.algorithms import _ctm_tensor_projector_2x2 as _p2x2

        outer = _p2x2._LAYOUT_PROBE
        _p2x2._LAYOUT_PROBE = []
        try:
            envs_new, max_eps, max_s = sweep()
            records = tuple(_p2x2._LAYOUT_PROBE)
        finally:
            _p2x2._LAYOUT_PROBE = outer
        return envs_new, max_eps, max_s, records

    _JIT_STEP_CACHE[cache_key] = _step
    return _step


def _ctm_sweep(
    site_tensors: dict[Coord, Tensor],
    envs: dict[Coord, CTMTensorEnv],
    *,
    neighbors: dict[Coord, dict[str, Coord]],
    recipe: str,
    device_mesh,
    chi: int,
    projector_method: str,
    renormalize: bool,
    projector_backward: str,
    chunk_size: int | None,
    align_projectors: bool = False,
    pair_gap: float | None = None,
) -> tuple[dict[Coord, CTMTensorEnv], jax.Array, jax.Array]:
    """One CTM sweep: the body that ``_make_jit_ctm_step`` jits.

    Called directly (not jitted) by the #1098 eager layout phase.
    """
    double_layers = {
        c: _ej.call(_build_double_layer_tensor, A) for c, A in site_tensors.items()
    }
    return _ctm_tensor_sweep_multisite(
        envs,
        double_layers,
        neighbors,
        chi,
        renormalize,
        projector_method,
        projector_backward=projector_backward,
        recipe=recipe,
        device_mesh=device_mesh,
        chunk_size=chunk_size,
        align_projectors=align_projectors,
        pair_gap=pair_gap,
    )


# Labels of the D² legs of the edge tensors (``CTMTensorEnv``).  Every other
# env leg is a chi leg.
_D2_LEG_LABELS = frozenset({"u2", "r2", "d2", "l2"})


def _chi_layout(envs: dict[Coord, CTMTensorEnv]) -> tuple:
    """Per-sector ``(charge, size)`` of every chi leg of every env tensor (#1098).

    The layout of a ``SymmetricTensor`` chi leg is what the traced projector
    can never change (it reuses the leg's sector sizes, #929).  Dense tensors
    have no layout and contribute nothing.  Keyed by leg label and sorted, so
    a sweep that only reorders a tensor's legs (the cold-init corners come
    back with their two legs swapped) is not a layout change.
    """
    out = []
    for c in sorted(envs):
        for field, t in zip(envs[c]._fields, envs[c]):
            if not isinstance(t, SymmetricTensor):
                continue
            for ix in t.indices:
                if ix.label in _D2_LEG_LABELS:
                    continue
                pairs = zip(
                    np.asarray(ix.sectors).tolist(),
                    np.asarray(ix.multiplicities).tolist(),
                )
                out.append((c, field, ix.label, tuple(sorted(pairs))))
    return tuple(sorted(out))


def _charge_sorted_chi_legs(t: SymmetricTensor) -> SymmetricTensor:
    """``t`` with every chi leg's basis in ascending-charge order (#1098).

    The eager projector orders a new chi bond by singular value, so the charge
    *sequence* along the leg depends on the values: two eager runs with the
    same layout give different ``TensorIndex`` aux data, and every jitted
    consumer (``_step``, the bond-phase gauge) recompiles.  The jitted
    projector and the cold init emit the bond in ascending-charge order.

    A stable sort by charge keeps the order inside each sector, and blocks
    are stored per sector, so only the index metadata changes: this is a
    faithful relabelling of the dense basis (the same one on both ends of a
    bond, which carry the same charge list, #905), and the block data is
    reused as is.
    """
    new_indices = []
    changed = False
    for ix in t.indices:
        if ix.label in _D2_LEG_LABELS or getattr(ix, "fuse_info", None) is not None:
            new_indices.append(ix)
            continue
        q = np.asarray(ix.charges)
        q_sorted = np.sort(q, kind="stable")
        if np.array_equal(q, q_sorted):
            new_indices.append(ix)
            continue
        changed = True
        new_indices.append(
            TensorIndex.from_charges(ix.symmetry, q_sorted, ix.flow, label=ix.label)
        )
    if not changed:
        return t
    return SymmetricTensor._raw(
        indices=tuple(new_indices),
        data=t._data,
        block_keys=t._block_keys,
        block_shapes=t._block_shapes,
        block_offsets=t._block_offsets,
    )


def _charge_sorted_envs(envs: dict[Coord, CTMTensorEnv]) -> dict[Coord, CTMTensorEnv]:
    """Apply :func:`_charge_sorted_chi_legs` to every symmetric env tensor."""
    return {
        c: type(env)(
            *(
                _charge_sorted_chi_legs(t) if isinstance(t, SymmetricTensor) else t
                for t in env
            )
        )
        for c, env in envs.items()
    }


# Layout of the cold init, per (site index metadata, chi); the init's chi
# charges are a function of the site legs and chi alone.
_COLD_LAYOUT_CACHE: dict = {}


def _cold_init_layout(site_tensors: dict[Coord, Tensor], chi: int) -> tuple:
    """``_chi_layout`` of ``initialize_ctm_tensor_env`` for these sites."""
    key = (
        chi,
        tuple((c, tuple(site_tensors[c].indices)) for c in sorted(site_tensors)),
    )
    cached = _COLD_LAYOUT_CACHE.get(key)
    if cached is None:
        cached = _chi_layout(
            {c: initialize_ctm_tensor_env(A, chi) for c, A in site_tensors.items()}
        )
        _COLD_LAYOUT_CACHE[key] = cached
    return cached


# Whether the layout probe can certify a cut, per (recipe, site index
# metadata): the double layer's charges depend on the site legs alone.
_PROBE_CAPABLE_CACHE: dict = {}


def _probe_can_certify(site_tensors: dict[Coord, Tensor], recipe: str) -> bool:
    """True when the jitted probe step will record every chi cut (#1098).

    The probe records only the traced 2x2 projector's ``base_charges``
    branch: ``recipe="1x1"`` never reaches it, and the sweep passes
    ``base_charges=None`` when no double layer carries a non-trivial ``u2``
    charge (``_get_base_charges``).  In those cases a probe sweep returns no
    records, cannot certify anything, and would only add a jitted sweep in
    front of the eager ones -- so it is skipped.
    """
    if recipe != "2x2":
        return False
    # The type is part of the key: a ``DenseTensor`` copy of a symmetric
    # state has the same indices but no charged ``u2`` leg (#1306).
    key = tuple(
        (c, type(site_tensors[c]), tuple(site_tensors[c].indices))
        for c in sorted(site_tensors)
    )
    cached = _PROBE_CAPABLE_CACHE.get(key)
    if cached is None:
        from tenax.algorithms._ctm_tensor_convergence import _get_base_charges

        cached = any(
            _get_base_charges(_build_double_layer_tensor(A)) is not None
            for A in site_tensors.values()
        )
        _PROBE_CAPABLE_CACHE[key] = cached
    return cached


def _needs_eager_layout_phase(site_tensors, env_init) -> bool:
    """True for concrete symmetric input: the only case the traced cut freezes.

    Dense input has no chi-leg layout, so it never enters the eager phase and
    runs the same compiled step as before (#1098).  Under an enclosing trace
    the sweep cannot run eagerly, so the phase is skipped there too.
    """
    leaves = jax.tree.leaves(
        (site_tensors, env_init),
        is_leaf=lambda x: isinstance(x, Tensor),
    )
    if not any(isinstance(x, SymmetricTensor) for x in leaves):
        return False
    arrays = jax.tree.leaves((site_tensors, env_init))
    return not any(isinstance(a, jax.core.Tracer) for a in arrays)


def _eager_ctm_sweep(site_tensors, envs, **kwargs):
    """One un-jitted CTM sweep (#1098).

    Outside ``jax.jit`` the projector sees concrete blocks and takes its eager
    branch (global top-chi, may add or drop charge sectors).  Module-level so
    tests can count eager sweeps.
    """
    return _ctm_sweep(site_tensors, envs, **kwargs)


# Relative tolerance of the probe's tie test (#1098): a traced cut whose
# smallest freely kept value and largest dropped value differ by less than
# this times the cut's largest value counts as the eager cut.
_PROBE_TIE_RTOL = 1e-10


def _probe_says_layout_is_eager(records, rtol: float = _PROBE_TIE_RTOL) -> bool:
    """True when every traced cut kept a global top-``chi`` (#1098).

    For each record of the jitted probe step: the traced allocation ``alloc``
    is accepted when it honours the eager floor (one slot per charge in the
    projector's ``base_charges``, where the sector has one) and no dropped
    value exceeds a freely kept one by more than ``rtol * s_max``.  That is
    the eager rule (:func:`_ctm_utils._select_chi_slots`) up to ties: at an
    exactly or nearly degenerate cut the eager rule's choice depends on
    tie-breaking, and any choice among tied values is accepted, so noise at
    the cut does not send every call down the eager path.

    No records (no traced symmetric cut was seen) is not a certificate.
    """
    if not records:
        return False
    for rec in records:
        cut = _record_cut(rec)
        if cut is None:
            return False
        s_max, kept_min, dropped_max = cut
        if dropped_max > kept_min + rtol * s_max:
            return False
    return True


def _record_cut(rec):
    """``(s_max, kept_min, dropped_max)`` of one probe record, or ``None``.

    ``kept_min`` is the smallest freely kept value (slots above the eager
    floor; ``inf`` if there are none) and ``dropped_max`` the largest dropped
    one (``-inf`` if none).  ``None`` when the record cannot be read as a cut:
    a non-finite or zero spectrum, or an allocation outside ``[floor, n]``.
    """
    alloc = np.asarray(rec["alloc"])
    floor = np.asarray(rec["floor"])
    spectra = [np.asarray(s) for s in rec["s"]]
    s_max = max((float(sp[0]) for sp in spectra if sp.size), default=0.0)
    if not np.isfinite(s_max) or s_max <= 0.0:
        return None
    kept_min = np.inf
    dropped_max = -np.inf
    for k, f, sp in zip(alloc, floor, spectra):
        n = sp.size
        f_eff = min(int(f), n)
        if k > n or k < f_eff:
            return None
        if k > f_eff:
            kept_min = min(kept_min, float(sp[k - 1]))
        if k < n:
            dropped_max = max(dropped_max, float(sp[k]))
    return s_max, kept_min, dropped_max


def _probe_cut_margin(records) -> float | None:
    """Smallest ``(kept_min - dropped_max) / s_max`` over the probe records.

    The margin of the chi cut (#1306): negative when a dropped value exceeds
    a kept one.  ``None`` when no record can be read as a cut, or no record
    both keeps and drops a value.
    """
    margins = []
    for rec in records or ():
        cut = _record_cut(rec)
        if cut is None:
            continue
        s_max, kept_min, dropped_max = cut
        if np.isfinite(kept_min) and np.isfinite(dropped_max):
            margins.append((kept_min - dropped_max) / s_max)
    return min(margins) if margins else None


def _cycle_margin_fn(
    site_tensors,
    *,
    jit_step,
    recipe: str,
    projector_method: str,
    renormalize: bool,
    projector_backward: str,
):
    """The ``cycle_margin_fn`` of :func:`_run_ctm_loop_with_bump` (#1306).

    One jitted probe sweep on the cycling environment, where the probe can
    read the cut (:func:`_probe_can_certify`); ``None`` elsewhere.
    """
    if not _probe_can_certify(site_tensors, recipe):
        return None

    def margin(envs, chi):
        *_, records = jit_step(
            site_tensors,
            envs,
            chi=chi,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
            probe=True,
        )
        return _probe_cut_margin(records)

    return margin


def _adapt_symmetric_layout(
    site_tensors,
    envs,
    *,
    max_sweeps: int,
    gauge_pair,
    compare_input: bool,
    avoid_layout: tuple | None = None,
    **sweep_kwargs,
):
    """Eager sweeps until the chi-leg layout stops changing (#1098).

    Every sweep of the jitted ``step`` sizes each sector from the leg it
    overwrites (``_seam_chi_charges``, #929), so a jitted symmetric CTM keeps
    whatever layout it starts with -- for a cold start, the tiling of
    ``_tile_fused_to_chi``.  This phase lets the eager projector choose the
    layout; the jitted sweeps that follow inherit it.

    Stop rule:

    * ``compare_input=True`` (a warm start whose layout is not the cold-init
      tiling): stable as soon as an eager sweep returns the input's layout, so
      a settled warm start costs one eager sweep.
    * ``compare_input=False`` (a cold start, or any env with the cold-init
      layout): stable when two consecutive eager *outputs* agree; the input
      does not count.  From the rank-1 cold init the first sweep can return
      the initial tiling unchanged and only move it on the second (measured,
      Z2 D=2 chi=8: (0:6, 1:2) -> (0:6, 1:2) -> (0:4, 1:4)).

    Each eager output's chi legs are put in ascending-charge order
    (:func:`_charge_sorted_envs`), so equal layouts give equal pytree
    structures and the jitted consumers do not recompile per call.  The gauge
    is applied only on the stable sweep (it pairs legs index by index, which
    needs one layout); mixing is not applied here.

    Cycle: if output ``o_n``'s layout equals an earlier output's but not
    ``o_{n-1}``'s (``A, B, A`` or, since #1101, ``A, B, C, A``), the eager cut
    is going round a set of layouts and more sweeps will not settle it.
    Observed: a two-cycle on a fermionic Z2 D=2 chi=8 input (``{0:3,1:5}`` /
    ``{0:4,1:4}`` on one C1 leg, 20 sweeps to the cap), and a period-3 cycle
    in the re-entered phase of a U(1) XXZ D=3 chi=12 call (#1101; it ran to
    the cap, because only two-cycles were detected then).  Under ``compare_input=True`` the input counts as ``o_0``.
    Under ``compare_input=False`` the first output does not take part: it
    can echo the cold-init tiling (see above), so it is not evidence of a
    cycle, and a cold two-cycle needs ``n - 2 >= 2`` (the earliest is at
    sweep 4).  Measured (U(1) XXZ Delta=0.3 D=3 chi=9, every sweep eager):
    ``T, X, T, T, ...`` with ``T`` the tiling, settling on ``T``; the old
    rule called sweep 3 a cycle, kept ``X`` and lost ~6e-4 in energy.  Now
    sweep 4 is stable on ``T``.  On a cycle the phase stops and keeps the
    current output, whose layout is the *earlier* of the detected pair
    (``o_n = o_{n-2}``) -- unless that layout is ``avoid_layout`` (the
    caller passes the cold-init tiling, the restricted layout #1098 exists
    to leave) and ``o_{n-1}``'s is not: then it keeps the previous output.
    So a cold ``X, T, X, T`` stops at sweep 4 and keeps ``X``; a cold
    ``T, X, T, X`` stops at sweep 4 on the pair ``(X, T)`` and keeps ``X``
    by the first rule.  The gauge is not applied: the two outputs have
    different layouts.

    Returns ``(envs, n_sweeps, outcome)`` with ``outcome`` one of
    ``"stable"``, ``"cycle"`` (any period, see above) or ``"cap"`` (still
    changing after ``max_sweeps``).
    """
    from tenax.algorithms import _ctm_utils

    ties: list = []
    saved = _ctm_utils._TIE_SPLITS
    _ctm_utils._TIE_SPLITS = ties
    try:
        out = _adapt_symmetric_layout_loop(
            site_tensors,
            envs,
            max_sweeps=max_sweeps,
            gauge_pair=gauge_pair,
            compare_input=compare_input,
            avoid_layout=avoid_layout,
            **sweep_kwargs,
        )
    finally:
        _ctm_utils._TIE_SPLITS = saved
    if ties:
        _warn_tie_split(ties)
    return out


def _warn_tie_split(ties) -> None:
    """Warn once that an eager chi cut split tied values across sectors (#1101)."""
    first = ties[0]
    warnings.warn(
        f"The symmetric CTM chi cut split a group of tied singular values "
        f"across charge sectors on {len(ties)} cut(s) of the layout phase "
        f"(e.g. charge {first['kept_charge']} kept and charge "
        f"{first['dropped_charge']} dropped at {first['value']:.3g} x s_max). "
        f"On a model with a +q/-q symmetry (e.g. XXZ) such a layout breaks "
        f"the symmetry, and the CTM often does not converge. Choose a chi that "
        f"keeps tied groups whole (#1101).",
        UserWarning,
        stacklevel=4,
    )


def _adapt_symmetric_layout_loop(
    site_tensors,
    envs,
    *,
    max_sweeps: int,
    gauge_pair,
    compare_input: bool,
    avoid_layout: tuple | None,
    **sweep_kwargs,
):
    """The sweep loop of :func:`_adapt_symmetric_layout`."""
    prev = _chi_layout(envs) if compare_input else None
    # Every earlier output layout that may count as a cycle partner (the
    # input counts only under ``compare_input``; the first cold output
    # never does).  A layout that returns after any number of sweeps is a
    # cycle (#1101: the re-entered phase of a U(1) D=3 chi=12 call cycled
    # with period 3 and ran to the cap); the previous output itself is the
    # stable case.
    seen: list = []
    for n in range(1, max_sweeps + 1):
        start = envs
        envs, _, _ = _eager_ctm_sweep(site_tensors, start, **sweep_kwargs)
        envs = _charge_sorted_envs(envs)
        layout = _chi_layout(envs)
        if layout == prev:
            if gauge_pair is not None:
                envs = gauge_pair(envs, start)
            return envs, n, "stable"
        if layout in seen:
            if layout == avoid_layout and prev != avoid_layout:
                return start, n, "cycle"
            return envs, n, "cycle"
        # Cold: the first output may echo the tiling, so it never joins
        # ``seen``; o_{n-1} joins only if n - 1 >= 2 (warm: the input is o_0
        # and always counts).
        if prev is not None and (compare_input or n >= 3):
            seen.append(prev)
        prev = layout
    return envs, max_sweeps, "cap"


# How many times the end-of-call check may send ``python_loop_ctm_converge``
# back into the layout phase (#1098).  A layout that the check still rejects
# after two more rounds of "eager sweeps, then jitted sweeps" is not settling
# (for example a near-degenerate cut the eager rule flips across); more
# rounds would spend the budget without a better answer, so the call warns.
_LAYOUT_RECHECK_REENTRIES = 2


def _end_of_call_layout_check(
    site_tensors,
    envs,
    *,
    jit_step,
    chi: int,
    recipe: str,
    projector_method: str,
    renormalize: bool,
    projector_backward: str,
    budget: int | None = None,
    tie_rtol: float = _PROBE_TIE_RTOL,
    **sweep_kwargs,
) -> tuple[bool, int]:
    """True when ``envs``'s chi layout is still a global top-``chi`` cut (#1098).

    Returns ``(certified, n_sweeps)``.  Runs one sweep from ``envs`` (two
    if the probe recorded nothing, and only if ``budget`` allows two; else
    the layout is not certified) and discards its output:

    * where the probe can certify (:func:`_probe_can_certify`): one jitted
      probe sweep, certified iff :func:`_probe_says_layout_is_eager`;
    * otherwise (``recipe="1x1"``, a double layer without a charged ``u2``
      leg), or if the probe recorded no cut: one eager sweep, certified iff
      its output has the same :func:`_chi_layout` as ``envs``.

    Module-level so tests can count the checks.
    """
    n = 0
    if _probe_can_certify(site_tensors, recipe):
        n += 1
        _, _, _, records = jit_step(
            site_tensors,
            envs,
            chi=chi,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
            probe=True,
        )
        if records:
            return _probe_says_layout_is_eager(records, rtol=tie_rtol), n
        if budget is not None and budget < 2:
            # No sweep left for the eager fallback: never run past
            # ``max_iter``.  Nothing certified the layout.
            return False, n
    n += 1
    out, _, _ = _eager_ctm_sweep(
        site_tensors,
        envs,
        chi=chi,
        recipe=recipe,
        projector_method=projector_method,
        renormalize=renormalize,
        projector_backward=projector_backward,
        **sweep_kwargs,
    )
    same = _chi_layout(_charge_sorted_envs(out)) == _chi_layout(
        _charge_sorted_envs(envs)
    )
    return same, n


def _converge_with_layout(
    site_tensors,
    envs,
    *,
    env_init,
    jit_step,
    gauge_pair,
    run_loop,
    neighbors,
    recipe: str,
    device_mesh,
    projector_method: str,
    renormalize: bool,
    projector_backward: str,
    ctm_chunk_size,
    chi: int,
    max_iter: int,
    min_iter: int,
    warmup: int,
    qr_warmup_steps: int,
    eager_layout_sweeps: int,
    layout_tie_rtol: float,
    end_of_call_check: bool = True,
    require_probe: bool = False,
    caller: str = "python_loop_ctm_converge",
):
    """The #1098 layout phase, the jitted loop and the end-of-call check.

    Shared by :func:`python_loop_ctm_converge` and the implicit-AD forward
    ``_sigma_gauged_ctm_converge`` (#1306: that forward kept the cold-init
    chi layout, and its own probe rejected it).  ``run_loop(envs, chi,
    max_iter, min_iter)`` runs :func:`_run_ctm_loop_with_bump` with the
    caller's settings.  ``warmup`` sweeps are already spent.
    ``require_probe``: run the layout phase only where the jitted probe can
    certify the layout (:func:`_probe_can_certify`), so that a warm start
    whose layout has settled costs one probe sweep and no eager sweep.

    Returns ``(result, total_sweeps, layout_certified)``.
    """
    # #1098: the jitted sweeps keep the chi layout they are handed (#929), so
    # choose it first.  A warm start already off the cold-init tiling is
    # checked by one jitted probe sweep; only if the probe finds a traced cut
    # that is not the eager top-chi cut (or for a cold or cold-shaped env)
    # do eager sweeps run.  At the end the converged env's layout is checked
    # again (``_end_of_call_layout_check``), and the phase re-entered from it
    # if the check fails.
    sweep_kwargs = dict(
        neighbors=neighbors,
        recipe=recipe,
        device_mesh=device_mesh,
        projector_method=projector_method,
        renormalize=renormalize,
        projector_backward=projector_backward,
        chunk_size=ctm_chunk_size,
    )
    pre = warmup
    eager_budget = min(eager_layout_sweeps, max_iter - warmup)
    layout_phase = (
        eager_budget > 0
        and _needs_eager_layout_phase(site_tensors, envs)
        and (not require_probe or _probe_can_certify(site_tensors, recipe))
    )
    if (
        warmup > 0
        and eager_budget <= 0
        and _needs_eager_layout_phase(site_tensors, envs)
    ):
        # The jitted warm-up keeps the layout it is handed, so with no sweep
        # left there is no layout phase and no end-of-call check either.
        warnings.warn(
            f"{caller}: the QR warm-up "
            f"(qr_warmup_steps={qr_warmup_steps}) used the whole iteration "
            f"budget (max_iter={max_iter}), so the symmetric chi-leg layout "
            "was not adapted (#1098).  The result may be the energy of the "
            "cold-init layout; raise max_iter.",
            stacklevel=3,
        )
    outcome = "stable"
    # #1098: False on every branch below that warns the layout is uncertified.
    layout_certified = True
    if layout_phase:
        compare_input = env_init is not None and _chi_layout(envs) != _cold_init_layout(
            site_tensors, chi
        )
        probed = False
        if compare_input and _probe_can_certify(site_tensors, recipe):
            envs_p, _, _, records = jit_step(
                site_tensors,
                envs,
                chi=chi,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=projector_backward,
                probe=True,
            )
            # The probe sweep counts whether or not it certifies.
            pre += 1
            if _probe_says_layout_is_eager(records, rtol=layout_tie_rtol):
                envs = envs_p if gauge_pair is None else gauge_pair(envs_p, envs)
                probed = True
        eager_budget = min(eager_layout_sweeps, max_iter - pre)
        if not probed and eager_budget > 0:
            envs, eager, outcome = _adapt_symmetric_layout(
                site_tensors,
                envs,
                max_sweeps=eager_budget,
                gauge_pair=gauge_pair,
                compare_input=compare_input,
                avoid_layout=_cold_init_layout(site_tensors, chi),
                chi=chi,
                **sweep_kwargs,
            )
            pre += eager
            if outcome != "stable":
                layout_certified = False
            if outcome == "cycle":
                warnings.warn(
                    f"{caller}: the symmetric chi-leg layout "
                    f"alternated between two layouts in the eager phase after "
                    f"{eager} sweeps (#1098).  The jitted sweeps continue from "
                    "the earlier of the two (the other one if the earlier is "
                    "the cold-init tiling) and keep it, so the result may be "
                    "the energy of a restricted layout.",
                    stacklevel=3,
                )
            elif outcome == "cap":
                cause = (
                    f"eager_layout_sweeps={eager_layout_sweeps}"
                    if eager == eager_layout_sweeps
                    else f"the iteration budget (max_iter={max_iter})"
                )
                warnings.warn(
                    f"{caller}: the symmetric chi-leg layout was "
                    f"still changing when {cause} ended the eager phase after "
                    f"{eager} sweeps (#1098).  Any jitted sweeps continue from "
                    "the last eager environment and keep its layout, so the "
                    "result may be the energy of a restricted layout; raise "
                    "eager_layout_sweeps or max_iter.",
                    stacklevel=3,
                )
        elif not probed:
            # The rejected probe used up the budget; nothing certified it.
            outcome = "cap"
            layout_certified = False
            warnings.warn(
                f"{caller}: the iteration budget "
                f"(max_iter={max_iter}) ended the layout phase after a probe "
                "sweep that rejected the layout (#1098); raise max_iter.",
                stacklevel=3,
            )
    # The end-of-call check runs only where the layout phase certified the
    # layout: re-checking a phase that ended unstable or in a two-cycle
    # cannot certify it (re-entry starts from the same cycle) and would warn
    # twice.  Non-final ``chi_ramp`` stages skip it (``_end_of_call_check``):
    # the next stage refines or re-initialises their env anyway.
    check_on = layout_phase and outcome == "stable" and end_of_call_check

    def _loop(envs_start, chi_start, done):
        # ``done`` sweeps are spent.  With the check on, one sweep of the
        # budget is held back for it -- unless only one is left, which the
        # loop then uses (a check after zero jitted sweeps is skipped).
        reserve = 1 if check_on and max_iter - done >= 2 else 0
        return run_loop(
            envs_start,
            chi_start,
            max(0, max_iter - done - reserve),
            max(0, min_iter - done),
        )

    # Run the bump-aware loop via shared helper.
    result = _loop(envs, chi, pre)
    total = pre + result.iterations

    if check_on:
        # #1098 end-of-call check: the layout chosen before the loop may not
        # be a top-chi cut of the env the loop converged to (the spectrum can
        # move after the choice).  Check the returned env; if it fails, run
        # the layout phase again from it and then the loop, up to
        # ``_LAYOUT_RECHECK_REENTRIES`` times and within ``max_iter``.  The
        # check is skipped when the loop ran no sweep (the env is the layout
        # phase's own, certified output) or no budget is left.
        checked = False
        certified = True
        reentries = 0
        while result.iterations > 0 and total < max_iter:
            certified, n_check = _end_of_call_layout_check(
                site_tensors,
                result.envs,
                jit_step=jit_step,
                chi=result.final_chi,
                budget=max_iter - total,
                tie_rtol=layout_tie_rtol,
                **sweep_kwargs,
            )
            checked = True
            total += n_check
            if certified or reentries >= _LAYOUT_RECHECK_REENTRIES or total >= max_iter:
                break
            reentries += 1
            chi = result.final_chi
            envs, eager, outcome = _adapt_symmetric_layout(
                site_tensors,
                result.envs,
                max_sweeps=min(eager_layout_sweeps, max_iter - total),
                gauge_pair=gauge_pair,
                compare_input=True,
                avoid_layout=_cold_init_layout(site_tensors, chi),
                chi=chi,
                **sweep_kwargs,
            )
            total += eager
            result = _loop(envs, chi, total)
            total += result.iterations
            if outcome != "stable":
                # The re-entered phase did not settle (cap or two-cycle):
                # another round starts from the same place.  Stop; the
                # result is not certified.
                certified = False
                break
            if result.iterations == 0:
                # The re-entered phase settled and used the rest of the
                # budget: no jitted sweep followed, so the returned env is
                # the phase's own output, which the phase certified.
                certified = True
                break
        if not certified and checked:
            layout_certified = False
            warnings.warn(
                f"{caller}: the returned symmetric chi-leg "
                f"layout failed the end-of-call layout check after {reentries} "
                f"re-entries of the layout phase and {total} sweeps (#1098).  "
                "It may not be a global top-chi cut of the returned "
                "environment, so the result may be the energy of a restricted "
                "layout; raise max_iter or eager_layout_sweeps.",
                stacklevel=3,
            )
    return result, total, layout_certified


def python_loop_ctm_converge(
    site_tensors: dict[Coord, Tensor],
    neighbors: dict[Coord, dict[str, Coord]],
    *,
    chi: int,
    max_iter: int = 100,
    min_iter: int = 10,
    conv_tol: float = 1e-8,
    conv_method: str = "sv",
    renormalize: bool = False,
    projector_method: str = "svd",
    qr_warmup_steps: int = 3,
    projector_backward: str = "auto",
    chi_ramp: list[tuple[int, int | None]] | None = None,
    env_init: dict[Coord, CTMTensorEnv] | None = None,
    gauge_fix_fn=None,
    plateau_patience: int | None = 20,
    ctmrg_heuristic_increase_chi: bool = False,
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6,
    ctmrg_heuristic_increase_chi_step_size: int = 2,
    chi_max: int | None = None,
    recipe: str = "2x2",
    device_mesh=None,
    ctm_chunk_size: int | None = None,
    forward_gauge: str | None = None,
    mixing: float = 0.0,
    anderson_depth: int = 0,
    eager_layout_sweeps: int = 20,
    layout_tie_rtol: float = _PROBE_TIE_RTOL,
    _recipe_warning_emitted: bool = False,
    _end_of_call_check: bool = True,
) -> tuple[dict[Coord, CTMTensorEnv], CTMConvergeInfo]:
    """Run CTM to convergence using a Python for-loop over JIT'd sweeps.

    Each sweep is JIT-compiled via ``_make_jit_ctm_step``; convergence
    checking happens in Python so no recompilation is needed when
    tolerances change.

    With ``SymmetricTensor`` input the chi layout is chosen before the jitted
    sweeps (see ``eager_layout_sweeps``): a jitted sweep cannot change the
    charge-sector layout of the chi legs (#929), so a cold start would
    otherwise keep the initial tiling and converge to the energy of that
    restricted layout (#1098).  A warm start is checked by a jitted probe
    sweep and runs eager sweeps only when the probe finds a non-top-chi cut.
    The returned env's layout is checked once more at the end of the call.

    Args:
        site_tensors:      Map from coordinate to iPEPS site tensor.
        neighbors:         Map from coordinate to direction->neighbor coordinate.
        chi:               Final environment bond dimension.
        max_iter:          Maximum CTM iterations (per chi-ramp stage).
        min_iter:          Minimum iterations before checking convergence.
        conv_tol:          Convergence tolerance on corner singular values.
        conv_method:       Convergence method: ``"sv"`` (corner singular
                           values) or ``"elementwise"`` (max element-wise
                           difference across all env tensors).  Prefer
                           ``"sv"``: the environment is defined only up to a
                           gauge on each chi-bond, so ``"elementwise"``
                           measures gauge motion as well as convergence and
                           plateaus far above any usable ``conv_tol`` on a
                           physical state (#780).  Note this default does NOT
                           reach config-driven callers -- ``ctm_converge_kwargs``
                           always emits ``CTMConfig.ctm_conv_method``, which
                           is ``"elementwise"`` for the AD path (#351).
        renormalize:       Renormalize environments after each sweep.
        projector_method:  ``"svd"`` (Fishman, default), ``"eigh"``, or ``"qr"``.
        qr_warmup_steps:   Number of eigh warm-up sweeps before QR kicks in.
        projector_backward: Backward mode for projector.
        chi_ramp:          Optional chi-ramp schedule as list of
                           ``(stage_chi, max_sweeps)`` tuples.  The last
                           stage uses ``max_iter`` if ``max_sweeps is None``.
        env_init:          Optional initial environments.  If ``None``,
                           identity-initialized environments are created.
        plateau_patience:  Early-bail when the running minimum of the
                           convergence metric (``sv_diff`` or elementwise
                           ``max_diff``) has not improved over the last
                           ``plateau_patience`` iterations.  The loop
                           returns the env that achieved the best metric
                           and ``CTMConvergeInfo.converged=False`` — the
                           bail is a stop-loss, not a fixed point.  On that
                           path ``iterations`` counts the sweeps performed
                           (the bail sweep) while ``best_iteration`` locates
                           the returned env, ``plateau_patience`` sweeps
                           earlier; divide elapsed time by ``iterations``
                           for a per-sweep cost (#781).
                           Default ``20`` is a sane stop-loss against the
                           SU/random-init CTM plateau tracked in #425/#426
                           (memory ``project_tenax_ctm_doesnt_converge_random_init``):
                           a healthy converging run never accumulates 20
                           non-improving iterations because each better
                           ``best_diff`` resets the counter, while a true
                           plateau bails an order of magnitude faster than
                           burning the full ``max_iter`` budget.  Set to
                           ``None`` to restore the pre-2026-05-11 "run to
                           ``max_iter``" behavior.

        forward_gauge:     ``None`` (default): only ``gauge_fix_fn`` applies,
                           as before.  ``"bond_phase"``: the paired,
                           reference-aligned per-bond gauge of the
                           implicit-AD loss (``ad_utils._bond_phase_fix_envs``,
                           #841), so optimizer forwards (warm start,
                           line-search probe, final evaluation) converge to
                           the same element-wise fixed point the loss
                           linearizes.  Exclusive with ``gauge_fix_fn`` and
                           with ``chi_ramp``.
        mixing:            Linear mixing ``beta`` in ``[0, 1)`` (#1060).
                           ``0`` (default) is the plain iteration.  ``beta >
                           0`` iterates ``e <- (1-beta) gauge(step(e)) + beta
                           e``: same fixed points, but a two-state cycle around
                           an unstable fixed point can contract.  Convergence
                           is still tested on the undamped residual.  Needs
                           ``conv_method="elementwise"`` and a gauge
                           (``forward_gauge="bond_phase"`` or
                           ``gauge_fix_fn``).  See
                           ``CTMConvergeInfo.step_multiplier`` for when to
                           reach for it.
        anderson_depth:    Anderson acceleration with this history depth
                           (#1264); ``0`` (default) is off.  ``mixing`` is
                           then the damping of the Anderson update.  Same
                           requirements and undamped convergence test as
                           ``mixing``; restarts are counted in
                           ``CTMConvergeInfo.anderson_restarts`` and
                           ``step_multiplier`` is NaN.  Applied, like
                           ``mixing``, to the jitted sweeps only.
        eager_layout_sweeps: Maximum number of eager (un-jitted) sweeps run
                           before the jitted ones when any site or env tensor
                           is a ``SymmetricTensor`` (#1098).  The eager
                           projector keeps the global top-``chi`` singular
                           values and so can move chi slots between charge
                           sectors; the jitted projector keeps each sector's
                           size (#929).  A warm start off the cold-init
                           tiling (``recipe="2x2"`` with a charged double
                           layer) first runs one jitted *probe* sweep that
                           also returns every traced cut's per-sector
                           spectrum; if each cut kept a global top-``chi``
                           (ties within ``1e-10 * s_max`` accepted) the
                           probe sweep is kept and no eager sweep runs.
                           Otherwise -- and always for a cold start or an env
                           with the cold-init layout -- eager sweeps run: a
                           warm start stops at the first one that returns its
                           layout, a cold(-shaped) one when two consecutive
                           eager sweeps agree (so a value of 1 cannot certify
                           it, and warns).  If an eager output repeats an
                           earlier layout (a cycle of any period, #1101; on a
                           cold start the first eager output, which can echo
                           the tiling, does not count), the phase
                           stops there, keeps the earlier of the two layouts
                           (the other one if the earlier is the cold-init
                           tiling) and warns.  If the layout is still changing
                           when this cap or ``max_iter`` ends the phase, a
                           warning is issued and any jitted sweeps continue
                           from there.  Eager outputs are put in
                           ascending-charge order along each chi leg, so the
                           jitted step does not recompile per call.  The probe
                           compiles once per layout.
                           At the end of the call the returned env's layout
                           is checked again, since the spectrum can move after
                           the layout was chosen: one jitted probe sweep where
                           the probe can certify, else (or if the probe
                           records no cut) one eager sweep whose layout must
                           equal the env's.  Its output is discarded.  This
                           costs one extra sweep per symmetric call, and one
                           sweep of ``max_iter`` is held back for it.  The
                           check is skipped when the jitted loop ran no sweep,
                           when no budget is left, when the layout phase
                           already ended unstable or in a two-cycle (it has
                           warned), and on non-final ``chi_ramp`` stages.  If
                           the check fails, the eager phase and the jitted
                           loop run again from the returned env, within the
                           remaining ``max_iter`` and at most twice (stopping
                           early if a re-entered phase does not settle); if
                           the layout still fails the check, a warning is
                           issued and the last env is returned with
                           ``converged`` as the loop reported it.
                           Every probe (accepted or not), eager and check
                           sweep counts toward ``max_iter``, ``min_iter`` and
                           the returned iteration counts.  ``best_iteration``
                           trails ``iterations`` only after a plateau bail,
                           as without the phase.
                           The gauge is applied on the probe sweep and the
                           final (stable) eager sweep only, and ``mixing``
                           only to jitted sweeps.
                           Dense input never enters this phase.  ``0``
                           disables it (the pre-#1098 behaviour).  Applied
                           per stage under ``chi_ramp``.  Not covered: chi
                           slots added by the in-loop chi bump
                           (``ctmrg_heuristic_increase_chi``) are padded
                           inside the jitted loop and keep a frozen layout
                           (follow-up issue to be filed).
        layout_tie_rtol:   Tie tolerance of the probe that certifies a warm
                           start's chi layout and of the end-of-call check,
                           relative to the cut's largest value.  A dropped
                           value at most this much above a kept one counts
                           as a tie, so the layout is kept.  Default
                           ``1e-10``; the optimizer's step-boundary re-check
                           passes ``iPEPSConfig.gs_layout_tie_rtol`` (1e-8)
                           as a hysteresis margin against mirror-layout flips.

    Returns:
        ``(envs, CTMConvergeInfo)`` — converged environments and info.
    """
    if forward_gauge not in (None, "bond_phase"):
        raise ValueError(
            f"python_loop_ctm_converge: forward_gauge={forward_gauge!r}; "
            "only None or 'bond_phase' (other gauges go through gauge_fix_fn)"
        )
    if forward_gauge == "bond_phase" and gauge_fix_fn is not None:
        raise ValueError(
            "python_loop_ctm_converge: forward_gauge='bond_phase' and "
            "gauge_fix_fn are exclusive"
        )
    if forward_gauge == "bond_phase" and chi_ramp is not None:
        raise NotImplementedError(
            "forward_gauge='bond_phase' is not supported with chi_ramp "
            "(the per-stage chi change has no index-by-index reference); "
            "use ctmrg_heuristic_increase_chi, or forward_gauge='phase'."
        )
    # #911: warned here rather than in ``_make_jit_ctm_step`` or
    # ``_python_loop_chi_ramp`` -- this is the once-per-convergence boundary,
    # those are once-per-sweep and once-per-ramp-stage.  Before the chi_ramp
    # early-return below, or a ramped call would never reach it.
    #
    # ``_recipe_warning_emitted`` is private and exists for exactly one
    # caller: ``_python_loop_chi_ramp`` re-enters this function once per ramp
    # stage, so without it a ramped ``recipe="1x1"`` call warns N+1 times --
    # once here and once per stage, with the stage warnings attributed to the
    # internal delegation rather than the user's line.  Placing the warning
    # before the early-return fixed "a ramped call never warns" and created
    # "a ramped call warns per stage"; this closes the second without
    # reopening the first.  (#921 review r4.)
    if recipe == "1x1" and not _recipe_warning_emitted:
        _warn_recipe_1x1_deprecated("python_loop_ctm_converge")
    if eager_layout_sweeps < 0:
        raise ValueError(
            f"eager_layout_sweeps must be >= 0, got {eager_layout_sweeps!r}"
        )
    if not (np.isfinite(layout_tie_rtol) and layout_tie_rtol >= 0.0):
        raise ValueError(
            f"layout_tie_rtol must be finite and >= 0, got {layout_tie_rtol!r}"
        )

    # Reject ``ctmrg_heuristic_increase_chi`` + ``chi_ramp`` BEFORE the
    # chi_ramp early-return, otherwise the bump flag is silently ignored
    # by ``_python_loop_chi_ramp`` (which doesn't accept the new knobs).
    # CTMConfig also enforces this; defense-in-depth for direct callers
    # (codex review on PR #513).
    if ctmrg_heuristic_increase_chi and chi_ramp is not None:
        raise ValueError(
            "ctmrg_heuristic_increase_chi and chi_ramp are mutually "
            "exclusive: chi_ramp is a deterministic schedule applied "
            "across stages, while ctmrg_heuristic_increase_chi is reactive "
            "inside a single CTM convergence call."
        )
    if chi_ramp is not None:
        return _python_loop_chi_ramp(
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
            gauge_fix_fn=gauge_fix_fn,
            plateau_patience=plateau_patience,
            recipe=recipe,
            device_mesh=device_mesh,
            ctm_chunk_size=ctm_chunk_size,
            mixing=mixing,
            anderson_depth=anderson_depth,
            eager_layout_sweeps=eager_layout_sweeps,
            layout_tie_rtol=layout_tie_rtol,
        )

    # Build the JIT'd step function (captures neighbors + device_mesh in closure)
    jit_step = _make_jit_ctm_step(
        neighbors, recipe, device_mesh=device_mesh, ctm_chunk_size=ctm_chunk_size
    )
    # Bind chunk_size so callers that don't know about it (e.g.
    # _run_ctm_loop_with_bump) pass it transparently.
    jit_step = partial(
        jit_step,
        chunk_size=ctm_chunk_size,
        **align_kwargs(forward_gauge, recipe, conv_tol),
    )

    # chi may grow during the loop when ``ctmrg_heuristic_increase_chi``
    # is enabled (variPEPS-style in-CTM bump; Issue #492).  ``chi_current``
    # is the live value used by JIT'd sweeps; the new chi is static_argname,
    # so each distinct chi value will retrace once on first use.
    #
    # Validation (chi_max required, step_size > 0, env_init chi vs chi_max,
    # chi_max >= chi_current) and env_init-driven chi_current promotion are
    # centralised in ``_validate_chi_bump_args`` so all three forward-CTM
    # entry points (this function, _sigma_gauged_ctm_converge, and
    # ctm_energy_explicit) raise identical errors.
    chi_current = _validate_chi_bump_args(
        chi=chi,
        chi_max=chi_max,
        env_init=env_init,
        bump_enabled=ctmrg_heuristic_increase_chi,
        bump_step_size=ctmrg_heuristic_increase_chi_step_size,
    )

    # Build gauge_fix_fn pair adapter
    if forward_gauge == "bond_phase":
        from tenax.algorithms.ad_utils import (
            _bond_gauge_families,
            _bond_phase_fix_envs_jit,
        )

        _bond_families = _bond_gauge_families(tuple(site_tensors), neighbors)

        def _gauge_pair(envs_new, envs_old):
            return _bond_phase_fix_envs_jit(envs_new, envs_old, _bond_families)
    elif gauge_fix_fn is not None:
        _user_gauge = gauge_fix_fn

        def _gauge_pair(envs_new, envs_old):
            return {c: _user_gauge(envs_new[c]) for c in envs_new}
    else:
        _gauge_pair = None

    # Initialize envs
    envs = (
        env_init
        if env_init is not None
        else {
            c: initialize_ctm_tensor_env(A, chi_current)
            for c, A in site_tensors.items()
        }
    )

    # GSPMD: commit the initial envs onto the device mesh (edges D²-sharded,
    # corners replicated) so the JIT'd sweep's inputs already carry the
    # sharding the per-move constraints chain off.  No-op when device_mesh
    # is None (single-device path is byte-for-byte unchanged).
    if device_mesh is not None:
        from tenax.algorithms.ctm_sharding import commit_env

        envs = {coord: commit_env(env, device_mesh) for coord, env in envs.items()}

    # QR warm-up: run a few eigh iterations before switching to QR
    warmup = 0
    if projector_method == "qr" and qr_warmup_steps > 0:
        warmup = min(qr_warmup_steps, max_iter)
        for _ in range(warmup):
            envs, _, _ = jit_step(
                site_tensors,
                envs,
                chi=chi_current,
                projector_method="eigh",
                renormalize=renormalize,
                projector_backward=projector_backward,
            )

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
        eager_layout_sweeps=eager_layout_sweeps,
        layout_tie_rtol=layout_tie_rtol,
        end_of_call_check=_end_of_call_check,
    )

    # ``best_iteration`` keeps the loop's own gap to ``iterations``: equal
    # unless the loop bailed on a plateau (``_plateau_bailed``).  Check
    # sweeps run after the returned env and do not open a gap.
    return result.envs, CTMConvergeInfo(
        converged=result.converged,
        iterations=total,
        sv_diff=result.sv_diff,
        max_truncation_error=result.max_truncation_error,
        max_smallest_S=result.max_smallest_S,
        final_chi=result.final_chi,
        best_iteration=total - (result.iterations - result.best_iteration),
        step_multiplier=result.step_multiplier,
        layout_certified=layout_certified,
        anderson_restarts=result.anderson_restarts,
        anderson_stalled=result.anderson_stalled,
        stop_reason=result.stop_reason,
    )


def _python_loop_chi_ramp(
    site_tensors: dict[Coord, Tensor],
    neighbors: dict[Coord, dict[str, Coord]],
    *,
    chi: int,
    max_iter: int,
    min_iter: int,
    conv_tol: float,
    conv_method: str,
    renormalize: bool,
    projector_method: str,
    qr_warmup_steps: int,
    projector_backward: str,
    chi_ramp: list[tuple[int, int | None]],
    env_init: dict[Coord, CTMTensorEnv] | None,
    gauge_fix_fn=None,
    plateau_patience: int | None = None,
    recipe: str = "2x2",
    device_mesh=None,
    ctm_chunk_size: int | None = None,
    mixing: float = 0.0,
    anderson_depth: int = 0,
    eager_layout_sweeps: int = 20,
    layout_tie_rtol: float = _PROBE_TIE_RTOL,
) -> tuple[dict[Coord, CTMTensorEnv], CTMConvergeInfo]:
    """Run CTM with chi-ramp schedule."""
    envs = env_init
    prev_chi: int | None = None
    info = CTMConvergeInfo(
        converged=False, iterations=0, sv_diff=float("inf"), max_truncation_error=0.0
    )

    for stage_idx, (stage_chi, stage_sweeps) in enumerate(chi_ramp):
        is_last = stage_idx == len(chi_ramp) - 1

        # Determine iteration budget for this stage
        if stage_sweeps is not None:
            stage_max = stage_sweeps
        else:
            stage_max = max_iter

        # Determine convergence tolerance: only converge on last stage
        stage_tol = conv_tol if is_last else 0.0

        # Re-initialize when chi changes
        if prev_chi is not None and stage_chi != prev_chi:
            envs = None

        # Disable plateau early-bail when the user pinned an explicit
        # warm-up budget for a non-final stage: a ramp like
        # ``[(8, 100), (16, None)]`` is a contract to spend exactly 100
        # sweeps at chi=8 before moving on, so the next stage sees a
        # consistent warm-start env regardless of the plateau metric
        # (codex review on PR #439).  The final stage and any stage with
        # ``stage_sweeps=None`` still honor ``plateau_patience``.
        stage_patience = (
            None if (not is_last and stage_sweeps is not None) else plateau_patience
        )

        envs, info = python_loop_ctm_converge(
            site_tensors,
            neighbors,
            chi=stage_chi,
            max_iter=stage_max,
            min_iter=min_iter,
            conv_tol=stage_tol,
            conv_method=conv_method,
            renormalize=renormalize,
            projector_method=projector_method,
            qr_warmup_steps=qr_warmup_steps if stage_idx == 0 else 0,
            projector_backward=projector_backward,
            chi_ramp=None,
            env_init=envs,
            gauge_fix_fn=gauge_fix_fn,
            plateau_patience=stage_patience,
            recipe=recipe,
            # Stage calls re-enter the function that already warned for
            # this convergence; without this a ramped 1x1 run emits N+1
            # deprecations, N of them attributed here (#921 review r4).
            _recipe_warning_emitted=True,
            # #1098: the end-of-call layout check only on the final stage;
            # a non-final stage spends exactly its budget at its chi (#439)
            # and the next stage refines or re-initialises its env.
            _end_of_call_check=is_last,
            device_mesh=device_mesh,
            ctm_chunk_size=ctm_chunk_size,
            mixing=mixing,
            anderson_depth=anderson_depth,
            eager_layout_sweeps=eager_layout_sweeps,
            layout_tie_rtol=layout_tie_rtol,
        )
        prev_chi = stage_chi

    return envs, info
