"""What to do when a CTM forward reports ``converged=False`` (#1059, #1060).

The implicit-AD gradient is only valid at an element-wise fixed point, and an
unconverged environment can report an energy below the variational bound
(measured: spinless t-V V=2, E+V = -0.3024 vs ED -0.2918).  Two distinct
non-convergence modes exist (a period-2 cycle with step multiplier ~ -1 and a
slow wander), and no cheap pre-check predicts either, so every consumer of a
forward checks the flag.  ``CTMConfig.on_unconverged`` picks the response.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import warnings
from typing import NamedTuple

_VALID_POLICIES = ("raise", "warn")


class CTMConvergeInfo(NamedTuple):
    """Convergence information from python_loop_ctm_converge.

    Lives here, in a module with no tenax imports, so every CTM driver can
    build one without an import cycle; ``_ctm_python_loop`` re-exports it.
    """

    converged: bool
    iterations: int  # CTM sweeps actually performed (#781)
    sv_diff: float
    max_truncation_error: float = 0.0  # variPEPS §2.8.2 indicator (last sweep)
    max_smallest_S: float = 0.0  # variPEPS norm_smallest_S indicator (#492)
    final_chi: int = 0  # final chi after any in-CTM bumps (#492); 0 ⇒ unchanged
    # Sweep index whose environment is returned.  Equals ``iterations``
    # except on the ``plateau_patience`` bail, where the best-metric env is
    # handed back and this trails ``iterations`` by ``plateau_patience``.
    # ``sv_diff`` is the metric of *this* sweep, not of ``iterations``.
    best_iteration: int = 0
    # Signed multiplier of the gauged step on the last two sweeps (#1060):
    # near -1 flags a two-state cycle (retry with ``mixing > 0``), 0 < rho < 1
    # a slow contraction.  NaN when not measurable (``conv_method="sv"``).
    step_multiplier: float = float("nan")
    # False when the symmetric chi-leg layout phase (#1098) ended without
    # certifying the returned layout as a global top-chi cut: the eager phase
    # hit its cap or a two-cycle, or the end-of-call check still failed.
    # ``converged`` is the loop's sv verdict and can be True then.  True when
    # no layout check runs (dense envs, ``eager_layout_sweeps=0``).
    layout_certified: bool = True
    # Anderson acceleration (#1264): history restarts from the safeguard or an
    # ill-conditioned least-squares problem.  0 without Anderson.
    anderson_restarts: int = 0
    # True when Anderson stalled near the fixed point and the loop finished
    # with plain steps (#1264).
    anderson_stalled: bool = False
    # Why the CTM loop stopped (#1306): "converged", "max_iter", "plateau"
    # (the ``plateau_patience`` bail) or "cycle" (a period-2 orbit, which
    # also warns).  "" from a driver that does not report it.
    stop_reason: str = ""


class GradientForwardInfo(NamedTuple):
    """What site 1 (the implicit-AD gradient forward) knows about its forward.

    ``iterations`` / ``sv_diff`` / ``best_iteration`` are the CTM loop's own
    (``sv_diff`` is the number it compared with ``conv_tol``).  The #841
    one-sweep stationarity residual is a different quantity with a different
    threshold, so it travels in its own fields and is printed under its own
    label.
    """

    converged: bool
    iterations: int
    sv_diff: float
    best_iteration: int = 0
    stationarity_residual: float | None = None
    stationarity_threshold: float | None = None
    # Signed step multiplier of the forward loop (#1060); NaN when unknown.
    step_multiplier: float = float("nan")
    # What ``sv_diff`` measures, for the message.  The root-implicit engines
    # compare the largest element-wise change, not corner singular values
    # (#1084).
    metric: str = "sv_diff"
    # Set when the loop reported converged but the residual failed
    # ``CTMConfig.stationarity_tol`` (#1080); ``converged`` is then False.
    stationarity_tol: float | None = None
    stationarity_gated: bool = False


def apply_stationarity_gate(info: GradientForwardInfo, tol: float | None, measured):
    """Mark a converged forward unconverged when its residual fails ``tol``.

    #1080: the CTM loop can report ``converged=True`` with a large #841
    stationarity residual.  With ``tol`` set and the residual ``measured``, a
    residual that is not ``<= tol`` (NaN included: fail closed) turns the
    verdict to unconverged, so ``on_unconverged`` acts on it.  An info that
    is already unconverged, an unmeasured residual, or ``tol=None`` passes
    through unchanged.
    """
    if tol is None or not measured or not info.converged:
        return info
    residual = info.stationarity_residual
    if residual is not None and float(residual) <= tol:
        return info
    return info._replace(converged=False, stationarity_tol=tol, stationarity_gated=True)


def _plateau_bailed(info) -> bool:
    """True when the loop stopped on the ``plateau_patience`` bail: it hands
    back the best-metric env, whose sweep index trails the sweep count.  On
    budget exhaustion the two are equal; 0 means the caller did not say."""
    if bool(getattr(info, "converged", False)):
        return False
    try:
        best = int(getattr(info, "best_iteration", 0) or 0)
        total = int(getattr(info, "iterations", 0) or 0)
    except (TypeError, ValueError):
        return False
    return 0 < best < total


def format_step_multiplier(info) -> str:
    """Signed slow-mode multiplier from #1061, or ``"n/a"``.

    ~ -1: flip (period-2) cycle, damping helps; ~ +1: slow monotone
    convergence, raise max_iter; otherwise a wander.
    """
    m = getattr(info, "step_multiplier", None)
    if m is None:
        return "n/a"
    try:
        m = float(m)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if math.isnan(m) else f"{m:.3g}"


# A step multiplier at or below this is a two-state cycle (#1060): -1 is a
# pure flip, below -1 the cycle grows; above it an oscillation still decays.
_CYCLE_MULTIPLIER = -0.9


def _two_state_cycle(info) -> bool:
    """True when ``info.step_multiplier`` flags a two-state cycle."""
    try:
        m = float(getattr(info, "step_multiplier", None))
    except (TypeError, ValueError):
        return False
    return m <= _CYCLE_MULTIPLIER  # False for NaN


def _fmt(x, spec: str) -> str:
    if x is None:
        return "n/a"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(xf) or (isinstance(x, int) and x < 0):
        return "n/a"
    return format(x, spec)


def _describe(info, site, step, conv_tol, chi) -> str:
    where = f"site={site}" + (f", step {step}" if step is not None else "")
    if getattr(info, "stationarity_gated", False):
        return (
            f"CTM forward failed the stationarity gate ({where}): the loop "
            f"reported converged after "
            f"{_fmt(getattr(info, 'iterations', None), 'd')} sweeps "
            f"({getattr(info, 'metric', 'sv_diff')} "
            f"{_fmt(getattr(info, 'sv_diff', None), '.3g')} vs conv_tol "
            f"{_fmt(conv_tol, 'g')}, chi={_fmt(chi, 'd')}), but one more gauged "
            f"CTM step moved the environment by "
            f"{_fmt(getattr(info, 'stationarity_residual', None), '.3g')} (#841 "
            f"stationarity residual), above CTMConfig.stationarity_tol "
            f"{_fmt(info.stationarity_tol, '.3g')} (#1080). The environment is "
            f"not a fixed point, so the implicit-AD gradient is not valid there. "
            f"Set CTMConfig(on_unconverged='warn') to continue anyway, or "
            f"stationarity_tol=None to turn the gate off."
        )
    msg = (
        f"CTM forward did not converge ({where}): sweeps "
        f"{_fmt(getattr(info, 'iterations', None), 'd')}, "
        f"{getattr(info, 'metric', 'sv_diff')} "
        f"{_fmt(getattr(info, 'sv_diff', None), '.3g')} vs conv_tol "
        f"{_fmt(conv_tol, 'g')}, chi={_fmt(chi, 'd')}, step multiplier "
        f"{format_step_multiplier(info)}"
    )
    residual = getattr(info, "stationarity_residual", None)
    if residual is not None:
        msg += (
            f", stationarity residual {_fmt(residual, '.3g')} (#841 threshold "
            f"{_fmt(getattr(info, 'stationarity_threshold', None), '.3g')})"
        )
    msg += (
        ". An unconverged environment invalidates the implicit-AD gradient and "
        "can report a sub-variational energy."
    )
    if _plateau_bailed(info):
        msg += (
            f" The loop stopped on the plateau bail (no sv_diff improvement for "
            f"plateau_patience sweeps after sweep {info.best_iteration}), not "
            f"on max_iter, so raising max_iter alone will not help: try a "
            f"larger CTMConfig(plateau_patience=...) (None disables the bail) "
            f"or a different chi."
        )
    if _two_state_cycle(info):
        msg += (
            " The step multiplier marks a two-state cycle. Linear mixing "
            "can damp it without moving the fixed point: try "
            "CTMConfig(ctm_mixing=beta) with beta between 0.5 and 0.9 (needs "
            "forward_gauge='bond_phase', the implicit-AD default). Mixing "
            "does not cure every cycle, and it slows a forward that converges "
            "without it."
        )
    return msg + " Set CTMConfig(on_unconverged='warn') to continue anyway."


class CTMNotConvergedError(RuntimeError):
    """A CTM forward feeding a gradient or a reported energy did not converge.

    Raised under ``CTMConfig(on_unconverged="raise")`` (the default) by
    ``optimize_gs_ad`` on the fused-CTM implicit-AD 1x1 and 2-site paths, by
    the root-implicit engines (#1084), and by
    ``ctm_tensor_2site(..., strict=True)`` (#1059).  The fused-CTM optimizer
    first tries to recover by resetting to the best params; it re-raises
    (after writing ``ckpt.last.pkl`` when ``gs_checkpoint_path`` is set) when
    it cannot.  The root-implicit engines have no rollback: the error stops
    the run.

    Attributes:
        info: The forward's convergence info (``converged``, ``iterations``,
            ``sv_diff`` and, when measured, ``step_multiplier`` and the #841
            stationarity residual).
        site: Where the forward was used: ``"gradient"``, ``"final_energy"``
            or ``"ctm_tensor_2site"``.
        step: The optimizer step, or None outside the optimizer loop.

    The message gives the sweep count, ``sv_diff`` against ``conv_tol``, the
    step multiplier (near -1: a two-state cycle that ``ctm_mixing`` cures;
    near +1: slow convergence) and, after a plateau bail, that raising
    ``max_iter`` alone will not help.
    """

    def __init__(
        self,
        info,
        site: str,
        step: int | None = None,
        *,
        conv_tol: float | None = None,
        chi: int | None = None,
        detail: str | None = None,
    ):
        self.info = info
        self.site = site
        self.step = step
        msg = _describe(info, site, step, conv_tol, chi)
        # ``detail``: the diagnostic a strict caller would otherwise have been
        # warned with (blind corners, hold-test verdicts), so raising loses
        # none of it.
        super().__init__(f"{msg}\n{detail}" if detail else msg)


class CTMNotConvergedWarning(UserWarning):
    """Emitted instead of ``CTMNotConvergedError`` under
    ``CTMConfig(on_unconverged="warn")``, which keeps the pre-#1059 control
    flow: the unconverged forward is used anyway, except that a warm-start
    env refresh that did not converge still never replaces a cached env.
    """


class _WarnScope:
    """Run-scoped dedupe state for ``on_unconverged="warn"`` (#1083)."""

    __slots__ = ("step", "seen", "suppressed", "pending")

    def __init__(self) -> None:
        self.step: int | None = None
        self.seen: set = set()
        self.suppressed = 0  # total warnings swallowed over the run
        self.pending = 0  # swallowed since the last emitted warning


_WARN_SCOPE: contextvars.ContextVar[_WarnScope | None] = contextvars.ContextVar(
    "tenax_ctm_warn_scope", default=None
)


@contextlib.contextmanager
def ctm_warning_scope():
    """Scope one optimisation run: under ``warn``, emit only the first
    unconverged-CTM warning per (site, step, key) and count the rest.

    Outside a scope every call still warns.  The state lives in a
    ``ContextVar`` reset in ``finally``, so a failed run cannot leak it and
    nested or concurrent runs each get their own.
    """
    scope = _WarnScope()
    token = _WARN_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _WARN_SCOPE.reset(token)


def set_ctm_warning_step(step: int | None) -> None:
    """Tell the active scope (if any) which optimisation step is running."""
    scope = _WARN_SCOPE.get()
    if scope is not None:
        scope.step = step


def check_ctm_converged(
    info,
    *,
    site: str,
    policy: str,
    step: int | None = None,
    conv_tol: float | None = None,
    chi: int | None = None,
    key: str | None = None,
) -> bool:
    """Return ``info.converged``; raise or warn per ``policy`` when False.

    Inside :func:`ctm_warning_scope` a warning is emitted once per
    (``site``, scope step, ``key``); repeats are counted and reported by the
    next emitted warning.  ``key`` separates calls that evaluate different
    points at the same site and step (e.g. the best point vs the last iterate).
    """
    if policy not in _VALID_POLICIES:
        raise ValueError(
            f"on_unconverged must be one of {_VALID_POLICIES}, got {policy!r}"
        )
    if bool(getattr(info, "converged", False)):
        return True
    if policy == "raise":
        raise CTMNotConvergedError(info, site, step, conv_tol=conv_tol, chi=chi)
    msg = _describe(info, site, step, conv_tol, chi)
    scope = _WARN_SCOPE.get()
    if scope is not None:
        ident = (site, scope.step, key)
        if ident in scope.seen:
            scope.suppressed += 1
            scope.pending += 1
            return False
        scope.seen.add(ident)
        if scope.pending:
            msg += f" ({scope.pending} similar suppressed)"
            scope.pending = 0
    warnings.warn(msg, CTMNotConvergedWarning, stacklevel=2)
    return False
