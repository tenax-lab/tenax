"""Shared bump-aware CTM convergence loop.

Consumed by python_loop_ctm_converge, _sigma_gauged_ctm_converge (implicit-AD
forward), and ctm_energy_explicit warmup.  Centralizing the bump pad+resweep
sequence keeps the variPEPS-style growth contract (#492) in one place across
all three forward CTM paths (#514).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "CTMLoopResult",
    "_run_ctm_loop_with_bump",
    "_validate_chi_bump_args",
]

from typing import NamedTuple

from tenax.algorithms._ctm_env_pad import pad_dense_env_chi
from tenax.algorithms._ctm_tensor_convergence import (
    Coord,
    _corner_singular_values,
    _ctm_sv_diff,
    _forced_corner_rank,
    _get_base_charges,
    _max_env_leaf_diff,
    _max_virtual_bond_dim,
    _nan_safe_max,
    _tensor_leaf_data,
)
from tenax.algorithms._ctm_tensor_init import (
    CTMTensorEnv,
    _build_double_layer_tensor,
)


def _validate_chi_bump_args(
    *,
    chi: int,
    chi_max: int | None,
    env_init,
    bump_enabled: bool,
    bump_step_size: int,
) -> int:
    """Validate bump-related args and return the finalized ``chi_current``.

    Centralises the validation that originally lived in three sibling
    forward-CTM modules (#514 follow-up de-dup).  ``chi_current`` equals
    ``chi`` by default, but when the in-CTM bump is enabled and
    ``env_init`` carries a larger χ, it is promoted to that env's χ so a
    warm-start round-trip does not silently down-truncate the env.

    Raises ``ValueError`` on:

    * ``bump_enabled`` and ``chi_max is None`` — without an explicit
      ceiling the in-CTM bump would silently no-op (``chi_max_eff``
      defaults to ``chi_current`` and the growth guard is always False).
    * ``bump_enabled`` and ``bump_step_size <= 0`` — would either stall
      (``== 0``: bump fires every iter with chi unchanged → infinite
      loop) or attempt an invalid shrink (``< 0``).
    * ``bump_enabled`` and ``env_init`` carrying χ above ``chi_max`` —
      a warm-start env above the configured ceiling is a
      misconfiguration; we surface it rather than silently clamp.
    * ``chi_max < chi_current`` after the env_init finalize — defense in
      depth for direct callers bypassing :class:`CTMConfig`'s constructor.
    """
    if bump_enabled and chi_max is None:
        raise ValueError(
            "ctmrg_heuristic_increase_chi=True requires chi_max to be set; "
            "without an explicit ceiling the in-CTM bump would silently "
            "no-op (chi can never grow above its initial value)."
        )
    if bump_enabled and bump_step_size <= 0:
        raise ValueError(
            "ctmrg_heuristic_increase_chi_step_size must be a positive "
            f"integer, got {bump_step_size}"
        )

    chi_current = chi
    if bump_enabled and env_init:
        try:
            sample_env = next(iter(env_init.values()))
            env_chi = int(sample_env.C1.indices[0].dim)
        except (StopIteration, AttributeError, IndexError):
            env_chi = None  # malformed env_init; let downstream raise
        if env_chi is not None:
            if chi_max is not None and env_chi > chi_max:
                raise ValueError(
                    f"env_init has chi={env_chi} which exceeds the "
                    f"configured chi_max={chi_max}. Either raise chi_max "
                    "or supply a warm-start env that respects the ceiling."
                )
            if env_chi > chi_current:
                chi_current = env_chi
    if chi_max is not None and chi_max < chi_current:
        raise ValueError(
            f"chi_max ({chi_max}) must be >= chi_current ({chi_current}). "
            "chi_current is the max of the input ``chi`` and (when the "
            "in-CTM bump is enabled) env_init's actual chi; chi_max is "
            "the ceiling and must not be smaller."
        )
    # chi_current is promoted by env_init when warm-start env exceeded the
    # requested chi (so warm-start round-trips preserve grown chi).
    return chi_current


class CTMLoopResult(NamedTuple):
    """Outcome of one bump-aware CTM convergence loop run."""

    envs: dict[Coord, CTMTensorEnv]
    converged: bool
    iterations: int
    sv_diff: float
    max_truncation_error: float
    max_smallest_S: float
    final_chi: int
    bump_extra_sweeps: int
    # Sweep index whose environment is the one returned in ``envs``.  Equal
    # to ``iterations`` on the converged and budget-exhausted paths; on the
    # ``plateau_patience`` bail it is the best-metric sweep, which trails
    # ``iterations`` by exactly ``plateau_patience``.  Split out from
    # ``iterations`` in #781, which reported the best-metric index as the
    # sweep count and so inflated every ``total_s / iterations`` per-sweep
    # timing derived from a bailed run.
    best_iteration: int = 0
    # Signed estimate of the dominant multiplier of the gauged CTM step on the
    # last two sweeps, ``Re<d_n, d_{n-1}> / |d_{n-1}|^2`` with
    # ``d_n = gauge(step(e_n)) - e_n`` (#1060).  Near ``+rho`` (0 < rho < 1)
    # for a slow contraction; near ``-1`` for a two-state cycle around an
    # unstable fixed point, which ``mixing`` can stabilize.  NaN when it is
    # not measurable (``conv_method="sv"``, fewer than two measured sweeps,
    # or a block-layout change between sweeps).
    step_multiplier: float = float("nan")
    # Anderson acceleration (#1264): history restarts from the safeguard or
    # an ill-conditioned least-squares problem.  0 without Anderson.
    anderson_restarts: int = 0
    # True when Anderson stalled and the loop finished with plain steps.
    anderson_stalled: bool = False
    # Why the loop stopped: "converged", "max_iter", "plateau" (the
    # ``plateau_patience`` bail) or "cycle" (a period-2 orbit, #1306).
    stop_reason: str = "max_iter"


# Period-2 orbit (#1306).  The element-wise loop stops when, on
# ``_CYCLE_CONFIRM`` consecutive sweeps, the output agrees with the output of
# two sweeps before to ``conv_tol`` while consecutive outputs still differ by
# at least ``conv_tol`` and by more than ``1 / _CYCLE_RATIO`` times that
# agreement.  The orbit then repeats to the convergence tolerance, and more
# sweeps cannot reach a fixed point.  Measured on the #1306 fermionic t-V
# state at chi=8: consecutive outputs differ by 0.42 on every sweep, and
# outputs two sweeps apart reach 1e-10 after 166 sweeps and 3.5e-13 after 295.
# A slowly contracting alternating mode (multiplier -1 + delta) also has
# outputs two sweeps apart close to each other: their ratio to consecutive
# ones is delta, and the residual shrinks by 1 - delta per sweep.  So the loop
# stops only when that contraction could not reach ``conv_tol`` in the sweeps
# left (Codex P2 on #1309: multiplier -0.995 converges at sweep 4274).
_CYCLE_CONFIRM = 3
_CYCLE_RATIO = 1e-2


def _same_leaf_shapes(a: dict, b: dict) -> bool:
    la, lb = _env_leaf_data(a), _env_leaf_data(b)
    return len(la) == len(lb) and all(
        jnp.shape(x) == jnp.shape(y) for x, y in zip(la, lb)
    )


def _warn_cycle(
    *, sweeps: int, d1: float, d2: float, conv_tol: float, multiplier: float, margin
) -> None:
    if margin is None:
        cut = (
            "The cut margin of the projector spectrum was not measured (it is "
            "measured on symmetric environments that the layout probe can read)."
        )
    else:
        cut = (
            "At the chi cut, the smallest kept projector singular value exceeds "
            f"the largest dropped one by {margin:.1e} of the largest value; a "
            "cut inside a near-tied tail of the spectrum gives this cycle."
        )
    warnings.warn(
        "CTM: the element-wise iteration is in a period-2 cycle (#1306).  "
        f"After {sweeps} sweeps, each output equals the output two sweeps "
        f"before to {d2:.1e} (conv_tol={conv_tol:.1e}), while consecutive "
        f"outputs differ by {d1:.1e} (step multiplier {multiplier:.6f}).  The "
        "loop stops (stop_reason='cycle') without a fixed point: the returned "
        f"environment is one of the two states of the cycle.  {cut}  A "
        "different chi can converge.",
        RuntimeWarning,
        stacklevel=3,
    )


def _env_leaf_data(envs: dict) -> list:
    """Numeric buffers of every env leaf, in a fixed coordinate order."""
    return [
        _tensor_leaf_data(leaf)
        for c in sorted(envs)
        for leaf in jax.tree.leaves(envs[c])
    ]


def _step_multiplier(start_n, fixed_n, start_prev, fixed_prev) -> float:
    """Signed multiplier ``Re<d_n, d_{n-1}> / |d_{n-1}|^2`` (#1060).

    ``d_k = fixed_k - start_k`` is the undamped residual of sweep ``k``.  With
    ``d_n = rho d_{n-1}`` this returns ``rho`` exactly; its sign separates a
    two-state cycle (rho near -1) from a slow contraction (0 < rho < 1),
    which the unsigned element-wise residual cannot.  Returns NaN when the
    four environments do not share one leaf layout.
    """
    legs = [_env_leaf_data(e) for e in (fixed_n, start_n, fixed_prev, start_prev)]
    if len({len(x) for x in legs}) != 1 or any(
        len({jnp.shape(a) for a in group}) != 1 for group in zip(*legs)
    ):
        return float("nan")
    # Reduce on device and move only the two scalars to the host: this runs
    # on every loop exit, mixing or not (Codex P2 on #1061).
    num = jnp.zeros(())
    den = jnp.zeros(())
    for fn, sn, fp, sp in zip(*legs):
        cur = fn - sn
        prev = fp - sp
        num = num + jnp.real(jnp.vdot(prev, cur))
        den = den + jnp.real(jnp.vdot(prev, prev))
    num, den = float(num), float(den)
    return num / den if den > 0.0 else float("nan")


def _mix_envs(fixed: dict, start: dict, mixing: float) -> dict:
    """``(1 - mixing) * fixed + mixing * start``, leaf by leaf (#1060)."""
    return {
        c: jax.tree.map(
            lambda a, b: (1.0 - mixing) * a + mixing * b, fixed[c], start[c]
        )
        for c in fixed
    }


# Anderson acceleration (#1264).  Tikhonov weight relative to the mean
# diagonal of the residual-difference Gram matrix, the largest condition
# number of that matrix before the oldest columns are dropped, and the
# factor by which the residual after an accelerated step may exceed the one
# before it before the history restarts.
_ANDERSON_REG = 1e-10
_ANDERSON_COND_MAX = 1e10
_ANDERSON_SAFEGUARD = 10.0
# Accelerated sweeps without a new smallest residual after which Anderson
# stops for the rest of the call and the loop takes plain steps.  Near the
# fixed point the extrapolation amplifies the step's round-off and the
# residual stalls at about 1e-9 (2-norm), where plain iteration still
# converges (#1264: a D=2 chi=8 state stalled at 1e-10 element-wise; plain
# steps from the stalled iterate reached 1e-11).
_ANDERSON_STALL_SWEEPS = 10


def _leaf_signature(leaves) -> tuple:
    return tuple((jnp.shape(a), jnp.result_type(a)) for a in leaves)


def _real_dot(xs, ys):
    """``Re <x, y>`` summed over the leaves, as a device scalar."""
    acc = jnp.zeros(())
    for x, y in zip(xs, ys):
        acc = acc + jnp.real(jnp.vdot(x, y))
    return acc


class _Anderson:
    """Type-II Anderson acceleration of ``e <- gauge(step(e))`` (#1264).

    Walker & Ni, SIAM J. Numer. Anal. 49, 1715 (2011).  With ``x_k`` the
    start of sweep ``k``, ``g_k = gauge(step(x_k))`` and ``f_k = g_k - x_k``,
    the next start is

        x_{k+1} = (1 - beta) (g_k - dG gamma) + beta (x_k - dX gamma),

    where the columns of ``dF`` and ``dG`` are the last ``depth`` differences
    of ``f`` and ``g`` (``dX = dG - dF``), and ``gamma`` minimizes
    ``|f_k - dF gamma|`` over the reals (environments may be complex; the
    step is not holomorphic in them).  ``beta`` is the linear mixing of
    #1060: with an empty history the update is plain mixing.

    The history restarts, and the sweep takes the plain (mixed) step, when the
    layout changes (a cold start, #1239, or a chi bump), when the Gram matrix
    stays ill-conditioned after the oldest columns are dropped, and when the
    residual after an accelerated step grows by more than
    ``_ANDERSON_SAFEGUARD`` (``restarts`` counts the last two).  After
    ``_ANDERSON_STALL_SWEEPS`` accelerated sweeps without a new smallest
    residual, Anderson stops for the rest of the call (``stalled``) and the
    loop takes plain (mixed) steps.
    """

    def __init__(self, depth: int, mixing: float):
        self.depth = depth
        self.mixing = mixing
        self.restarts = 0
        self.stalled = False
        self._best = math.inf
        self._since_best = 0
        # Layout of the problem the stall state belongs to.  Unlike the
        # history it survives ``reset()``, so a chi change after a stall (or
        # after a layout-mismatch sweep) is still seen as a new problem.
        self._problem = None
        self.reset()

    def reset(self) -> None:
        self._f = None
        self._g = None
        self._dF: list = []
        self._dG: list = []
        self._res = None
        self._accelerated = False

    def _plain(self, x, g):
        b = self.mixing
        if b == 0.0:
            return list(g)
        return [(1.0 - b) * gi + b * xi for gi, xi in zip(g, x)]

    def next_iterate(self, start: dict, fixed: dict) -> dict:
        x, tdef = jax.tree.flatten(start)
        g, tdef_g = jax.tree.flatten(fixed)
        sig = (tdef, _leaf_signature(x))
        if tdef_g != tdef or _leaf_signature(g) != sig[1]:
            # No residual between two layouts: a plain step from the output.
            self.reset()
            return fixed
        if sig != self._problem:
            # A new chi (or layout) is a new problem: the stall state goes too.
            self.reset()
            self.stalled = False
            self._best = math.inf
            self._since_best = 0
            self._problem = sig
        f = [gi - xi for gi, xi in zip(g, x)]
        res = float(jnp.sqrt(_real_dot(f, f)))
        if res < self._best:
            self._best, self._since_best = res, 0
        elif self._accelerated:
            self._since_best += 1
            if self._since_best >= _ANDERSON_STALL_SWEEPS:
                self.stalled = True
        if self.stalled:
            self.reset()
            return jax.tree.unflatten(tdef, self._plain(x, g))
        if (
            self._accelerated
            and self._res is not None
            and not res <= _ANDERSON_SAFEGUARD * self._res
        ):
            self.restarts += 1
            self.reset()
        if self._f is not None:
            self._dF.append([a - b for a, b in zip(f, self._f)])
            self._dG.append([a - b for a, b in zip(g, self._g)])
            if len(self._dF) > self.depth:
                self._dF.pop(0)
                self._dG.pop(0)
        self._f, self._g, self._res = f, g, res
        gamma = self._coefficients(f)
        if gamma is None:
            self._accelerated = False
            return jax.tree.unflatten(tdef, self._plain(x, g))
        b = self.mixing
        out = []
        for i, (xi, gi) in enumerate(zip(x, g)):
            dg = sum(c * col[i] for c, col in zip(gamma, self._dG))
            df = sum(c * col[i] for c, col in zip(gamma, self._dF))
            new = gi - dg
            if b != 0.0:
                new = (1.0 - b) * new + b * (xi - (dg - df))
            out.append(new.astype(jnp.result_type(xi)))
        self._accelerated = True
        return jax.tree.unflatten(tdef, out)

    def _coefficients(self, f):
        """Least-squares ``gamma``, or None for a plain step."""
        while self._dF:
            m = len(self._dF)
            gram = np.empty((m, m))
            rhs = np.empty(m)
            for i in range(m):
                rhs[i] = float(_real_dot(self._dF[i], f))
                for j in range(i, m):
                    gram[i, j] = gram[j, i] = float(_real_dot(self._dF[i], self._dF[j]))
            if not (np.all(np.isfinite(gram)) and np.all(np.isfinite(rhs))):
                self.restarts += 1
                self._dF.clear()
                self._dG.clear()
                return None
            scale = np.trace(gram) / m
            if scale <= 0.0:
                return None
            gram = gram + _ANDERSON_REG * scale * np.eye(m)
            if np.linalg.cond(gram) <= _ANDERSON_COND_MAX:
                return [float(c) for c in np.linalg.solve(gram, rhs)]
            self._dF.pop(0)
            self._dG.pop(0)
            if not self._dF:
                self.restarts += 1
        return None


def _run_ctm_loop_with_bump(
    jit_step,
    site_tensors,
    envs_init,
    *,
    chi_current: int,
    chi_max: int | None,
    bump_enabled: bool,
    bump_threshold: float,
    bump_step_size: int,
    projector_method: str,
    renormalize: bool,
    projector_backward: str,
    gauge_fix_fn,
    max_iter: int,
    min_iter: int,
    conv_tol: float,
    conv_method: str,
    plateau_patience: int | None,
    mixing: float = 0.0,
    anderson_depth: int = 0,
    cycle_margin_fn: Callable[[dict, int], float | None] | None = None,
) -> CTMLoopResult:
    """Run CTM sweeps with optional variPEPS-style in-CTM chi-bump.

    Mirrors the loop in python_loop_ctm_converge (lines 299-519 prior to
    extraction).  Caller is responsible for warmup, env_init validation,
    and (chi_max, chi_current) constraints.

    gauge_fix_fn:
        Callable (envs_new, envs_old) -> envs, or None.  Phase gauge wraps a
        single-arg phase fix; sigma gauge uses both args.  None disables.

    mixing:
        Linear mixing ``beta`` in ``[0, 1)`` (#1060).  ``0`` (default) is the
        plain iteration.  ``beta > 0`` iterates
        ``e <- (1 - beta) * gauge(step(e)) + beta * e``, which has the same
        fixed points as the plain map but turns a step multiplier ``lambda``
        into ``(1 - beta) * lambda + beta``: a two-state cycle around an
        unstable fixed point (``lambda < -1``) contracts once ``beta`` is
        large enough.  Convergence is still certified on the *undamped*
        residual ``|gauge(step(e)) - e|``, so a converged result is a fixed
        point of the plain gauged step, the premise of the implicit adjoint.
        Requires ``conv_method="elementwise"`` and a ``gauge_fix_fn``: mixing
        is element-wise, so it is meaningful only between gauge-aligned
        environments.

    anderson_depth:
        Anderson acceleration with this history depth (#1264); ``0``
        (default) disables it.  ``mixing`` is then the damping of the
        Anderson update (see ``_Anderson``).  Same requirements and the same
        undamped convergence test as ``mixing``; ``step_multiplier`` is NaN
        under Anderson, since successive residuals no longer come from one
        linear map.

    cycle_margin_fn:
        ``(envs, chi) -> float | None``, called once when the loop stops on a
        period-2 orbit (#1306, see ``_CYCLE_CONFIRM``): the cut margin of the
        projector spectrum, relative to its largest value, for the warning.
        ``None`` (default) or a ``None`` return says it was not measured.
        The orbit is checked under ``conv_method="elementwise"`` without
        ``mixing`` or Anderson, whose iterates are not the plain step's.
    """
    if not 0.0 <= mixing < 1.0:
        raise ValueError(f"mixing must be in [0, 1), got {mixing!r}")
    if isinstance(anderson_depth, bool) or not isinstance(anderson_depth, int):
        raise TypeError(f"anderson_depth must be an int, got {anderson_depth!r}")
    if anderson_depth < 0:
        raise ValueError(f"anderson_depth must be >= 0, got {anderson_depth!r}")
    if anderson_depth > 0 and conv_method != "elementwise":
        raise ValueError(
            "anderson_depth > 0 requires conv_method='elementwise': the "
            "convergence test must measure the undamped element-wise residual"
        )
    if anderson_depth > 0 and gauge_fix_fn is None:
        raise ValueError(
            "anderson_depth > 0 requires a gauge fix (e.g. "
            "forward_gauge='bond_phase'): combining environments in unrelated "
            "gauges is meaningless"
        )
    anderson = _Anderson(anderson_depth, mixing) if anderson_depth > 0 else None
    # Every branch that differs from the plain iteration keys on this.
    accel = mixing > 0.0 or anderson is not None

    def _advance(fixed, start):
        if anderson is not None:
            return anderson.next_iterate(start, fixed)
        return _mix_envs(fixed, start, mixing)

    def _restarts() -> int:
        return anderson.restarts if anderson is not None else 0

    def _stalled() -> bool:
        return anderson.stalled if anderson is not None else False

    if mixing > 0.0 and conv_method != "elementwise":
        raise ValueError(
            "mixing > 0 requires conv_method='elementwise': the convergence "
            "test must measure the undamped element-wise residual"
        )
    if mixing > 0.0 and gauge_fix_fn is None:
        raise ValueError(
            "mixing > 0 requires a gauge fix (e.g. forward_gauge='bond_phase'): "
            "element-wise mixing of environments in unrelated gauges is "
            "meaningless"
        )
    # Compute base_charges for the symmetric env-pad path; ignored by dense
    # envs.  Cost is one D⁴ contraction per CTM-converge invocation — same
    # total work as before the helper consolidation (was previously done
    # once per direct-caller callsite).
    bump_base_charges = None
    if bump_enabled:
        for A in site_tensors.values():
            bump_base_charges = _get_base_charges(_build_double_layer_tensor(A))
            if bump_base_charges is not None:
                break

    chi_max_eff = chi_max if chi_max is not None else chi_current
    envs = envs_init
    remaining = max_iter

    prev_svs: dict = {}
    prev_envs: dict | None = None
    # The output two sweeps back, and the sweeps in a row that look like a
    # period-2 orbit (#1306).
    prev2_envs: dict | None = None
    cycle_hits = 0
    d2 = float("inf")
    final_diff = float("inf")
    last_max_eps = 0.0
    last_max_smallest_S = 0.0
    best_diff = float("inf")
    best_envs: dict | None = None
    best_iter = 0
    iters_since_best = 0
    bump_extra_sweeps = 0
    # (start, gauge(step(start))) of the last two measured sweeps, for the
    # signed step multiplier (#1060).
    last_pair: tuple[dict, dict] | None = None
    prev_pair: tuple[dict, dict] | None = None
    # Last gauge(step(start)).  With mixing the loop variable ``envs`` holds
    # the mixed iterate, so an exhausted budget returns this instead: a plain
    # CTM output, not a blend no step produced.
    envs_fixed = envs_init

    def _multiplier() -> float:
        if last_pair is None or prev_pair is None or anderson is not None:
            return float("nan")
        mu = _step_multiplier(*last_pair, *prev_pair)
        # Under mixing the residual ratio is the mixed map's multiplier
        # (1 - beta) lam + beta; report the plain step's lam, so the number
        # means the same thing whether or not mixing is on.
        return (mu - mixing) / (1.0 - mixing)

    for i in range(remaining):
        if i + bump_extra_sweeps >= remaining:
            break
        # Capture start-of-iter env: sigma-gauge alignment requires the prior
        # iteration's env as the second arg to gauge_fix_fn (transfer-matrix
        # eigenvector reference).  Phase gauge ignores the second arg.
        envs_at_iter_start = envs
        envs_new, _max_eps, _max_S = jit_step(
            site_tensors,
            envs,
            chi=chi_current,
            projector_method=projector_method,
            renormalize=renormalize,
            projector_backward=projector_backward,
        )
        last_max_eps = float(_max_eps)
        last_max_smallest_S = float(_max_S)

        bump_would_fire = (
            bump_enabled
            and last_max_smallest_S > bump_threshold
            and chi_current < chi_max_eff
        )
        if bump_would_fire and (i + 1 + bump_extra_sweeps < remaining):
            chi_current = min(chi_current + bump_step_size, chi_max_eff)
            envs = {
                c: pad_dense_env_chi(
                    envs_new[c], chi_current, base_charges=bump_base_charges
                )
                for c in envs_new
            }
            envs, _max_eps, _max_S = jit_step(
                site_tensors,
                envs,
                chi=chi_current,
                projector_method=projector_method,
                renormalize=renormalize,
                projector_backward=projector_backward,
            )
            bump_extra_sweeps += 1
            last_max_eps = float(_max_eps)
            last_max_smallest_S = float(_max_S)
            if gauge_fix_fn is not None:
                envs = gauge_fix_fn(envs, envs_at_iter_start)
            prev_svs = {}
            prev_envs = None
            prev2_envs = None
            cycle_hits = 0
            best_diff = float("inf")
            best_envs = None
            iters_since_best = 0
            # The bump changes chi: residuals across it share no layout.
            last_pair = prev_pair = None
            envs_fixed = envs
            if anderson is not None:
                anderson.reset()
            continue

        if gauge_fix_fn is not None:
            envs = gauge_fix_fn(envs_new, envs_at_iter_start)
        else:
            envs = envs_new
        # ``envs`` is now gauge(step(start)); keep the pair for the multiplier.
        envs_fixed = envs
        # A cold start's initial env shares the step output's shapes but not
        # its leg order or flows (#1239), so this sweep's start and output
        # share no layout: they cannot be mixed, and their difference is not
        # a residual (a transposed C1 has the same shape).
        same_layout = jax.tree.structure(envs_fixed) == jax.tree.structure(
            envs_at_iter_start
        )
        if conv_method == "elementwise":
            if same_layout:
                prev_pair, last_pair = last_pair, (envs_at_iter_start, envs_fixed)
            else:
                last_pair = prev_pair = None

        total_iter = i + 1 + bump_extra_sweeps
        if total_iter < min_iter:
            if conv_method == "sv":
                for c in sorted(envs):
                    prev_svs[c] = _corner_singular_values(envs[c].C1)
            else:
                prev_envs = {c: envs[c] for c in envs}
            if accel and same_layout:
                envs = _advance(envs_fixed, envs_at_iter_start)
            elif anderson is not None:
                anderson.reset()
            continue

        plateau_metric_valid = False
        if conv_method == "elementwise":
            if prev_envs is None and not accel:
                prev_envs = {c: envs[c] for c in envs}
                continue
            if accel and not same_layout:
                # A plain step: the next sweep starts in the step's layout.
                prev_envs = {c: envs[c] for c in envs}
                if anderson is not None:
                    anderson.reset()
                continue
            # With mixing the stored iterate is not gauge(step(start)), so the
            # residual is measured directly against this sweep's start: the
            # undamped |gauge(step(e)) - e|.  Without mixing ``prev_envs`` is
            # that same start, so both branches measure one quantity.
            reference = envs_at_iter_start if accel else prev_envs
            max_diff = 0.0
            for c in sorted(envs):
                max_diff = _nan_safe_max(
                    max_diff, _max_env_leaf_diff(reference[c], envs[c])
                )
            converged = max_diff < conv_tol
            final_diff = max_diff
            if not accel and not converged:
                if prev2_envs is not None and _same_leaf_shapes(prev2_envs, envs):
                    d2 = 0.0
                    for c in sorted(envs):
                        d2 = _nan_safe_max(
                            d2, _max_env_leaf_diff(prev2_envs[c], envs[c])
                        )
                    is_cycle = d2 < conv_tol and d2 < _CYCLE_RATIO * max_diff
                    if is_cycle and d2 > 0.0:
                        # A slowly contracting alternating mode looks the
                        # same locally: it shrinks by rho = 1 - d2/d1 per
                        # sweep (Codex P2 on #1309).  Stop only if that
                        # reading could not reach conv_tol in the budget.
                        # log1p: 1 - d2/d1 rounds to 1.0 once d2/d1 is below
                        # eps, and log(1.0) = 0 (Codex P2 on #1309).
                        log_rho = math.log1p(-d2 / max_diff)
                        need = (
                            math.log(conv_tol / max_diff) / log_rho
                            if log_rho < 0.0
                            else math.inf
                        )
                        is_cycle = need > remaining - total_iter
                    cycle_hits = cycle_hits + 1 if is_cycle else 0
                else:
                    cycle_hits = 0
            prev2_envs = prev_envs
            prev_envs = {c: envs[c] for c in envs}
            # Same rule on the elementwise metric: a NaN leaf makes ``max_diff``
            # non-finite, and ``inf < best_diff`` is False just as
            # ``nan < best_diff`` is, so both would silently count as
            # "no improvement" and burn the patience budget.
            plateau_metric_valid = math.isfinite(max_diff)
        else:
            have_prev_svs = bool(prev_svs)
            # #903 P1: rank 1 is a collapse only if more was reachable.
            # Per coordinate, not per cell (#903 review): a cell-wide
            # aggregate fails open with `min` and wrongly closed with `max`.
            # #903 P1: a corner can be built from a NEIGHBOUR's tensor in the
            # 2x2 recipe, so a bound keyed on the storage coordinate can accept
            # a collapsed corner.  `neighbors` is not in scope here, so this
            # takes the max over every site -- a strict superset of any
            # coordinate's contributors, and therefore conservative: a larger
            # bound only makes the exemption harder to obtain.
            _mr_all = _forced_corner_rank(
                max(_max_virtual_bond_dim(A) ** 2 for A in site_tensors.values())
            )
            converged = True
            max_diff = 0.0
            for c in sorted(envs):
                sv = _corner_singular_values(envs[c].C1)
                if c in prev_svs:
                    diff = float(_ctm_sv_diff(sv, prev_svs[c], max_rank=_mr_all))
                    max_diff = _nan_safe_max(max_diff, diff)
                    if diff >= conv_tol:
                        converged = False
                else:
                    converged = False
                prev_svs[c] = sv
            if have_prev_svs:
                final_diff = max_diff
                # #903 review P1: a blind corner makes ``_ctm_sv_diff`` return
                # ``inf``, which is the criterion refusing to certify -- NOT a
                # measurement that the environment stopped improving.  Feeding
                # it to the plateau counter reads "no improvement" every sweep,
                # so ``iters_since_best`` reaches ``plateau_patience`` and the
                # loop bails with the collapsed environment it was supposed to
                # keep sweeping past.  #898's own fixture recovers at sweep 41
                # and the default patience is 20, so the bail fires first and
                # the fix defeats itself.
                #
                # An unmeasurable sweep is ineligible, not unimproved: the
                # budget runs on and ``max_iter`` decides.
                plateau_metric_valid = math.isfinite(max_diff)

        # The residual just measured belongs to this sweep's start.  Without
        # mixing that start is the previous output and ``envs`` is its own
        # contraction, so returning ``envs`` is conventional; with mixing the
        # plain step may expand (|lam| > 1 is what mixing is for), so return
        # the iterate that was actually certified (Codex P2 on #1061).
        certified = envs_at_iter_start if accel else envs
        if converged:
            return CTMLoopResult(
                envs=certified,
                converged=True,
                iterations=total_iter,
                sv_diff=final_diff,
                max_truncation_error=last_max_eps,
                max_smallest_S=last_max_smallest_S,
                final_chi=chi_current,
                bump_extra_sweeps=bump_extra_sweeps,
                best_iteration=total_iter,
                step_multiplier=_multiplier(),
                anderson_restarts=_restarts(),
                anderson_stalled=_stalled(),
                stop_reason="converged",
            )

        if cycle_hits >= _CYCLE_CONFIRM:
            mu = _multiplier()
            margin = (
                cycle_margin_fn(envs, chi_current)
                if cycle_margin_fn is not None
                else None
            )
            _warn_cycle(
                sweeps=total_iter,
                d1=final_diff,
                d2=d2,
                conv_tol=conv_tol,
                multiplier=mu,
                margin=margin,
            )
            return CTMLoopResult(
                envs=envs,
                converged=False,
                iterations=total_iter,
                sv_diff=final_diff,
                max_truncation_error=last_max_eps,
                max_smallest_S=last_max_smallest_S,
                final_chi=chi_current,
                bump_extra_sweeps=bump_extra_sweeps,
                best_iteration=total_iter,
                step_multiplier=mu,
                anderson_restarts=_restarts(),
                anderson_stalled=_stalled(),
                stop_reason="cycle",
            )

        if plateau_patience is not None and plateau_metric_valid:
            if final_diff < best_diff:
                best_diff = final_diff
                best_envs = {c: certified[c] for c in certified}
                best_iter = total_iter
                iters_since_best = 0
            else:
                iters_since_best += 1
                if iters_since_best >= plateau_patience:
                    return CTMLoopResult(
                        envs=best_envs or envs,
                        converged=False,
                        # Sweeps performed, not the best-metric index: the
                        # bail happens ``plateau_patience`` sweeps after the
                        # last improvement and callers divide elapsed time by
                        # this to get a per-sweep cost (#781).
                        iterations=total_iter,
                        sv_diff=best_diff,
                        max_truncation_error=last_max_eps,
                        max_smallest_S=last_max_smallest_S,
                        final_chi=chi_current,
                        bump_extra_sweeps=bump_extra_sweeps,
                        best_iteration=best_iter or total_iter,
                        step_multiplier=_multiplier(),
                        anderson_restarts=_restarts(),
                        anderson_stalled=_stalled(),
                        stop_reason="plateau",
                    )

        if accel:
            envs = _advance(envs_fixed, envs_at_iter_start)

    return CTMLoopResult(
        envs=envs_fixed if accel else envs,
        converged=False,
        iterations=remaining,
        sv_diff=final_diff,
        max_truncation_error=last_max_eps,
        max_smallest_S=last_max_smallest_S,
        final_chi=chi_current,
        bump_extra_sweeps=bump_extra_sweeps,
        best_iteration=remaining,
        step_multiplier=_multiplier(),
        anderson_restarts=_restarts(),
        anderson_stalled=_stalled(),
    )
