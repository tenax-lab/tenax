"""Hager-Zhang line search with approximate Wolfe conditions.

Reference: Hager & Zhang, SIAM J. Optim. 16(1), 170-192, 2005.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable


class LineSearchAborted(Exception):
    """Raised by ``phi`` or ``dphi`` to stop the search at once.

    ``hager_zhang_line_search`` then returns the best ``phi`` point seen so
    far with ``converged=False``, exactly as when ``max_iter`` runs out.  Any
    other exception from a probe is treated as a bad point (``phi`` -> inf,
    ``dphi`` -> NaN) and the search continues.  An exception that is not one
    of the CTM failures in :func:`_expected_probe_errors` (an OOM, a shape or
    type error) also warns, so the real error is not lost.
    """


def _expected_probe_errors() -> tuple[type[BaseException], ...]:
    """The failures a CTM probe raises on purpose at a bad step.

    A probe that raises one of these is a rejected point, with no warning.
    Imported lazily: the CTM modules import this one.
    """
    import numpy as np

    from tenax.algorithms._ad_primitives import CTMRGGradientError, RootResidualError
    from tenax.algorithms._ctm_convergence_policy import CTMNotConvergedError
    from tenax.algorithms._ctm_diagnostics import (
        CollapsedEnvironmentError,
        CollapsedRDMError,
    )

    return (
        CTMNotConvergedError,
        CTMRGGradientError,
        RootResidualError,
        CollapsedEnvironmentError,
        CollapsedRDMError,
        FloatingPointError,
        np.linalg.LinAlgError,
    )


def _warn_unexpected_probe_error(which: str, alpha: float, exc: Exception) -> None:
    warnings.warn(
        f"Line-search {which}({alpha:.3g}) raised {type(exc).__name__}: {exc}. "
        f"The search treats it as a rejected step and goes on, but it is not "
        f"a CTM failure; check for an out-of-memory, shape or type error.",
        RuntimeWarning,
        stacklevel=3,
    )


class _CliffReached(Exception):
    """Internal: the zoom has pressed against a non-finite right end long enough."""


def hager_zhang_line_search(
    phi: Callable[[float], float],
    dphi: Callable[[float], float],
    phi0: float,
    dphi0: float,
    alpha_init: float = 1.0,
    delta: float = 0.1,
    sigma: float = 0.9,
    eps_factor: float = 1e-6,
    theta: float = 0.5,
    gamma: float = 0.66,
    rho: float = 5.0,
    max_iter: int = 40,
    max_step: float | None = None,
    energy_bound: float | None = None,
    bracket_only_phi: bool = False,
    max_cliff_iter: int = 3,
) -> tuple[float, float, bool]:
    """Hager-Zhang line search with approximate Wolfe conditions.

    Args:
        phi: Function alpha -> f(x + alpha*d). Python-level, not JIT-traced.
        dphi: Function alpha -> nabla f(x + alpha*d) . d. Python-level.
        phi0: phi(0) = f(x).
        dphi0: dphi(0) = nabla f(x) . d. Must be < 0 (descent direction).
        alpha_init: Initial step size guess.
        delta: Sufficient decrease parameter (0 < delta < sigma).
        sigma: Curvature parameter (delta < sigma < 1).
        eps_factor: Approximate Wolfe tolerance factor.
        theta: Bisection balance parameter.
        gamma: Interval shrinkage parameter.
        rho: Expansion factor for initial bracketing.
        max_iter: Maximum number of iterations.
        max_step: Maximum allowed step size. If set, alpha is clipped to this.
        energy_bound: Reject trial points where ``|phi(alpha)| > energy_bound``.
        bracket_only_phi: When True, skip ``dphi`` evaluation during the
            bracket-expansion phase.  Bracket detection then relies
            solely on the energy-excess criterion ``phi(c) > phi0 +
            eps``; the slope-sign-change shortcut and the Wolfe-OK
            early exit are unavailable until the zoom phase.  Saves one
            implicit-AD backward (Neumann/GMRES adjoint + chain rule)
            per bracket probe.  Default is ``False`` (legacy behavior):
            monotonically-decreasing ``phi`` (e.g. ``exp(-a) - 1``) can
            satisfy Wolfe at a small ``alpha`` without ever crossing
            ``phi0 + eps``, so opt-in on this flag is reserved for
            callers whose probes are expensive enough to justify the
            extra zoom-phase iterations.  iPEPS HZ call sites pass
            ``True`` explicitly to capture the implicit-AD backward
            savings (issue #504).
        max_cliff_iter: Zoom or bisection passes allowed while the bracket's
            right end is non-finite and its left end already gives a
            decrease.  Past that the search returns the best
            point.  A probe past a cliff (an iPEPS CTM that does not
            converge, rejected as +inf) has no slope, so with the slope
            still steep at the cliff no point meets Wolfe curvature and
            the passes only bisect onto the cliff, each paying a ``dphi``.

    ``phi`` or ``dphi`` may raise :class:`LineSearchAborted` to end the
    search early; the best ``phi`` point seen so far is returned.
    """
    # Not a descent direction
    if dphi0 >= 0:
        return 0.0, phi0, False

    eps = eps_factor * abs(phi0)

    # Track best point seen (lowest phi value) as fallback
    best_alpha = 0.0
    best_phi = phi0
    cliff_iters = 0

    def _is_finite(x: float) -> bool:
        return math.isfinite(x)

    expected = _expected_probe_errors()

    def _safe_phi(alpha: float) -> float:
        try:
            val = float(phi(alpha))
        except LineSearchAborted:
            raise
        except Exception as exc:
            if not isinstance(exc, expected):
                _warn_unexpected_probe_error("phi", alpha, exc)
            return float("inf")
        if not _is_finite(val):
            return float("inf")
        if energy_bound is not None and abs(val) > energy_bound:
            return float("inf")
        return val

    def _safe_dphi(alpha: float) -> float:
        try:
            val = float(dphi(alpha))
        except LineSearchAborted:
            raise
        except Exception as exc:
            if not isinstance(exc, expected):
                _warn_unexpected_probe_error("dphi", alpha, exc)
            return float("nan")
        return val

    def _update_best(alpha: float, f: float) -> None:
        nonlocal best_alpha, best_phi
        if _is_finite(f) and f < best_phi:
            best_alpha = alpha
            best_phi = f

    def _standard_wolfe(alpha: float, f: float, df: float) -> bool:
        """Check standard Wolfe conditions."""
        return f <= phi0 + delta * alpha * dphi0 and df >= sigma * dphi0

    def _approx_wolfe(alpha: float, f: float, df: float) -> bool:
        """Check approximate Wolfe conditions (relaxed decrease).

        Hager-Zhang allow ``f <= phi0 + eps`` here, i.e. a rise of up to
        ``eps``.  Every caller (iPEPS, PESS) rejects a step that does not
        lower the energy, so an accepted rise is a stall: the iPEPS
        optimizer rolls back, retries the identical search, and stops on
        its stall budget (1x1 D=3 Heisenberg stopped at |grad| = 6e-3 on a
        +3.2e-7 rise).  Keep the relaxed curvature test, require a decrease.
        """
        return f < phi0 and sigma * dphi0 <= df <= (2 * delta - 1) * dphi0

    def _wolfe_ok(alpha: float, f: float, df: float) -> bool:
        return _standard_wolfe(alpha, f, df) or _approx_wolfe(alpha, f, df)

    def _check_cliff(a: float, fa: float, fb: float) -> None:
        """Stop the search after ``max_cliff_iter`` passes against a cliff."""
        nonlocal cliff_iters
        # Only once a decrease is in hand: with a = 0 the bisection must go on
        # shrinking b until it finds a finite point below the cliff.
        if _is_finite(fb) or not (a > 0 and fa < phi0):
            return
        cliff_iters += 1
        if cliff_iters > max_cliff_iter:
            raise _CliffReached

    # ------------------------------------------------------------------
    # Secant step between two points with known derivatives
    # ------------------------------------------------------------------
    def _secant_step(a: float, da: float, b: float, db: float) -> float:
        denom = da - db
        if abs(denom) < 1e-30:
            return (a + b) / 2.0
        return b - db * (b - a) / denom

    # ------------------------------------------------------------------
    # "update" procedure: given bracket [a, b] and a trial point c,
    # return a tighter bracket.
    # Precondition: dphi(a) < 0, phi(a) < phi0 (or a = 0),
    #               dphi(b) >= 0 or phi(b) >= phi0.
    # Hager-Zhang put both tests at phi0 + eps.  Acceptance requires a
    # decrease (_approx_wolfe), so a left end inside the band but above
    # phi0 can steer the zoom onto a local minimum that sits above phi0,
    # where nothing is acceptable: the 1x1 D=3 Heisenberg run converged
    # on one 1.8e-7 above phi0 and returned alpha = 0.  With these ends
    # the interior minimum lies below phi0 and passes approximate Wolfe.
    # ------------------------------------------------------------------
    def _update(
        a: float, fa: float, da: float, b: float, fb: float, db: float, c: float
    ) -> tuple[float, float, float, float, float, float]:
        fc = _safe_phi(c)
        _update_best(c, fc)
        if not _is_finite(fc):
            # Treat as too high — shrink right endpoint
            return a, fa, da, c, fc, 0.0

        if fc >= phi0:
            # c does not decrease phi — it becomes the new right endpoint
            return a, fa, da, c, fc, 0.0

        dc = _safe_dphi(c)
        if dc >= 0:
            # c has non-negative slope — it becomes right endpoint
            return a, fa, da, c, fc, dc

        # phi(c) is low and dphi(c) < 0 — c becomes the new left endpoint
        return c, fc, dc, b, fb, db

    # ------------------------------------------------------------------
    # Bisection on the bracket to guarantee sufficient shrinkage.
    # ------------------------------------------------------------------
    wolfe_hit: list[tuple[float, float]] = []

    def _bisect(
        a: float,
        fa: float,
        da: float,
        b: float,
        fb: float,
        db: float,
        max_bisect: int = 50,
    ) -> tuple[float, float, float, float, float, float]:
        for _ in range(max_bisect):
            if abs(b - a) < 1e-15:
                break
            _check_cliff(a, fa, fb)
            mid = (1 - theta) * a + theta * b
            fm = _safe_phi(mid)
            _update_best(mid, fm)
            if fm >= phi0:  # no decrease: right end (see _update)
                b, fb, db = mid, fm, 0.0
            else:
                dm = _safe_dphi(mid)
                if _wolfe_ok(mid, fm, dm):
                    # Accept, as the zoom does; without this a monotone,
                    # flattening phi bisects max_bisect times, one dphi
                    # (an implicit-AD backward on iPEPS) per pass.
                    wolfe_hit.append((mid, fm))
                    return a, fa, da, mid, fm, dm
                if dm >= 0:
                    return a, fa, da, mid, fm, dm
                a, fa, da = mid, fm, dm
        return a, fa, da, b, fb, db

    def _search() -> tuple[float, float, bool]:
        # ==================================================================
        # Phase 1: Bracket — expand from alpha_init
        # ==================================================================
        c_prev = 0.0
        f_prev = phi0
        d_prev = dphi0
        c = alpha_init
        if max_step is not None:
            c = min(c, max_step)

        for it in range(max_iter):
            fc = _safe_phi(c)
            _update_best(c, fc)

            if not _is_finite(fc):
                # NaN/inf — treat as too high, bracket is [c_prev, c]
                a, fa, da = c_prev, f_prev, d_prev
                b, fb, db = c, fc, 0.0
                break

            # Issue #504: phi-only bracket skips the per-probe dphi call.
            # Bracket detection then relies solely on the energy-excess
            # branch (``fc > phi0 + eps``) below; the slope-sign-change
            # shortcut and the Wolfe-OK early exit are unavailable until
            # the zoom phase.  ``d_prev`` is propagated as NaN so the zoom
            # secant degrades gracefully (``da if finite else 0.0``).
            if bracket_only_phi:
                dc = float("nan")
            else:
                dc = _safe_dphi(c)

                # Check Wolfe at this point
                if _wolfe_ok(c, fc, dc):
                    return c, fc, True

                if dc >= 0:
                    # Found bracket: slope changed sign
                    # The bracket is [c_prev, c] but we need dphi(a) < 0
                    a, fa, da = c_prev, f_prev, d_prev
                    b, fb, db = c, fc, dc
                    break

                if fc >= phi0:
                    # No decrease: a right end, as in _update.  Expanding
                    # past it makes it c_prev, and a later sign change
                    # brackets [c_prev, c] to the right of every decrease.
                    a, fa, da = 0.0, phi0, dphi0
                    b, fb, db = c, fc, 0.0
                    a, fa, da, b, fb, db = _bisect(a, fa, da, b, fb, db)
                    break

            if fc > phi0 + eps:
                # phi too high — bracket using bisection from [0, c]
                a, fa, da = 0.0, phi0, dphi0
                b, fb, db = c, fc, 0.0
                a, fa, da, b, fb, db = _bisect(a, fa, da, b, fb, db)
                break

            # Without dphi, the eps band alone cannot see an overshoot whose
            # rise is below eps = eps_factor*|phi0| -- near convergence every
            # probe passes, the bracket grows to max_step and collapses, and
            # the search returns alpha=0.  So a phi-only probe that fails
            # sufficient decrease (which scales with the slope) pays for one
            # dphi and is judged as the derivative bracket would judge it.
            if bracket_only_phi and fc > phi0 + delta * c * dphi0:
                dc = _safe_dphi(c)
                if _wolfe_ok(c, fc, dc):
                    return c, fc, True
                if dc >= 0:
                    a, fa, da = c_prev, f_prev, d_prev
                    b, fb, db = c, fc, dc
                    break
                a, fa, da = 0.0, phi0, dphi0
                b, fb, db = c, fc, 0.0
                a, fa, da, b, fb, db = _bisect(a, fa, da, b, fb, db)
                break

            # Expand
            c_prev, f_prev, d_prev = c, fc, dc
            c = rho * c
            if max_step is not None:
                c = min(c, max_step)
                if c <= c_prev:
                    # Hit max_step — bracket with what we have
                    a, fa, da = c_prev, f_prev, d_prev
                    b, fb, db = c, _safe_phi(c), 0.0
                    _update_best(c, fb)
                    break
        else:
            # Exhausted iterations in bracket phase
            return best_alpha, best_phi, False

        if wolfe_hit:
            return wolfe_hit[0][0], wolfe_hit[0][1], True

        # ==================================================================
        # Phase 2: Zoom — secant-based bisection within the bracket
        # ==================================================================
        for it in range(max_iter):
            if abs(b - a) < 1e-15:
                break
            _check_cliff(a, fa, fb)

            # Secant step using derivatives at bracket endpoints
            da_val = da if _is_finite(da) else 0.0
            db_val = db if _is_finite(db) else 0.0
            c = _secant_step(a, da_val, b, db_val)

            # Safeguard: ensure c is inside (a, b)
            lo, hi = min(a, b), max(a, b)
            margin = 0.01 * (hi - lo)
            if not (lo + margin < c < hi - margin):
                c = (a + b) / 2.0

            fc = _safe_phi(c)
            _update_best(c, fc)

            if not _is_finite(fc):
                b, fb, db = c, fc, 0.0
                continue

            dc = _safe_dphi(c)

            # Check Wolfe
            if _wolfe_ok(c, fc, dc):
                return c, fc, True

            # Update bracket
            a, fa, da, b, fb, db = _update(a, fa, da, b, fb, db, c)

            # Check if bracket is shrinking enough; if not, bisect
            old_width = hi - lo
            new_width = abs(b - a)
            if new_width > gamma * old_width:
                a, fa, da, b, fb, db = _bisect(a, fa, da, b, fb, db)
                if wolfe_hit:
                    return wolfe_hit[0][0], wolfe_hit[0][1], True

        # Return best point found even if Wolfe not satisfied
        return best_alpha, best_phi, False

    try:
        return _search()
    except _CliffReached:
        return best_alpha, best_phi, False
    except LineSearchAborted:
        # A probe refused to give a trustworthy value: stop here and return
        # the best phi point seen, as when the iterations run out.
        return best_alpha, best_phi, False
