"""AD-based ground state optimization for iPEPS.

Extracts optimize_gs_ad and related helpers from ipeps.py.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import math
import time as _time
from dataclasses import replace as _replace

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms._cache_fingerprint import declare_cache_key
from tenax.algorithms._ctm_convergence_policy import (
    ctm_warning_scope,
    set_ctm_warning_step,
)
from tenax.algorithms._ctm_energy_ad import invalidate_implicit_ad_warm_start
from tenax.algorithms._ctm_env_pad import pad_dense_env_chi
from tenax.algorithms._ctm_tensor_init import CTMTensorEnv
from tenax.algorithms._ipeps_optimize_shared import (  # noqa: F401
    _STALL_NOISE_FLOOR,
    _backtracking_line_search,
    _build_optimizer,
    _converged_outer,
    _euclidean_grads,
    _grad_l2_norm,
    _is_real_decrease,
    _log_ad_converged,
    _log_ad_step,
    _log_ctm_not_converged_reset,
    _normalize_params,
    _normalize_stall_recovery,
    _resolve_line_search_method,
    _should_accept_best,
    _su_start_guard_armed,
    _tree_add,
    _tree_dot,
    _tree_scale,
    _use_line_search,
    _warn_implicit_ad_variational_caveat,
    _wrap_as_dense_tensor,
)
from tenax.algorithms.ipeps_ad_policy import (
    build_ad_ctm_config,
    resolve_projector_backward,
    use_charged_c4v_path,
    use_reference_c4v_path,
    use_root_implicit_path,
)
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig
from tenax.core.lattice import Lattice
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor

_logger = logging.getLogger(__name__)

Coord = tuple[int, int]


def _restore_env_cache_after_line_search(env_cache: dict, snapshot: tuple) -> None:
    """Revert ``env_cache["envs"]`` to the pre-line-search snapshot.

    ``loss_fn_fwd`` writes its converged env to ``env_cache["envs"]`` to
    enable φ/dφ env sharing (#502).  Those writes are visible to nested
    probes within the line search but must not persist past the block —
    a rejected last probe (or a probe ending at a different α than the
    accepted one) would otherwise leak an under-converged env into the
    next iteration's ``value_and_grad`` warm-start (Codex P1 on PR
    #538).

    ``snapshot`` is the ``(had_envs, envs)`` pair captured before the
    line search via ``("envs" in env_cache, env_cache.get("envs"))``.
    """
    had_envs, envs = snapshot
    if had_envs:
        env_cache["envs"] = envs
    else:
        env_cache.pop("envs", None)


_VERDICT_KEY = "refresh_verdict"


def _cached_env_state(cache: dict) -> str:
    """Convergence of the env currently in ``cache``: none/converged/unconverged/unknown.

    Only :func:`_refresh_env_cache` records a verdict, as
    ``(env, converged, params)`` (``params``: what the env was converged FOR).
    Other writers (line-search probes, checkpoint restore, resets) replace
    ``cache["envs"]`` without touching it, so the verdict only counts while it
    is about the very env object still cached -- it cannot go stale.
    """
    envs = cache.get("envs")
    if envs is None:
        return "none"
    verdict = cache.get(_VERDICT_KEY)
    if verdict is None or verdict[0] is not envs:
        return "unknown"
    return "converged" if verdict[1] else "unconverged"


def _refresh_env_cache(cache: dict, envs, info, ctm_cfg, params=None) -> None:
    """Store a warm-start refresh result in ``cache`` unless it is unconverged.

    An unconverged refresh never replaces an existing env (#1059 site 2); it
    is cached only on a cold start, where readers need *an* env.  Never
    raises: site 1 (the gradient forward) is authoritative.  Under
    ``on_unconverged="warn"`` it also emits :class:`CTMNotConvergedWarning`.
    """
    prev = _cached_env_state(cache)
    if info.converged or prev == "none":
        cache["envs"] = envs
        cache[_VERDICT_KEY] = (envs, bool(info.converged), params)
    if info.converged:
        return
    if prev == "none":
        outcome = "no previous env, so caching it anyway"
    elif prev == "converged":
        outcome = "keeping the previous (converged) env"
    elif prev == "unconverged":
        outcome = "keeping the previous env, which was also unconverged"
    else:
        outcome = "keeping the previous env (its convergence is unknown)"
    _logger.warning(
        "[iPEPS-AD] warm-start CTM refresh did not converge "
        "(sweeps %d, sv_diff %.3g); %s",
        info.iterations,
        info.sv_diff,
        outcome,
    )
    if ctm_cfg.on_unconverged == "warn":
        from tenax.algorithms._ctm_convergence_policy import check_ctm_converged

        check_ctm_converged(
            info,
            site="env_cache",
            policy="warn",
            conv_tol=ctm_cfg.conv_tol,
            chi=ctm_cfg.chi,
        )


def _cache_env_known_converged(cache: dict | None, params=None) -> bool:
    """True only if ``cache`` holds an env certified converged FOR ``params``.

    The verdict must be identity-matched to ``cache["envs"]``, say converged,
    and carry ``params`` (identity).  A missing, stale, unconverged, legacy
    2-tuple (e.g. from a checkpoint), or other-params verdict disqualifies it:
    the final evaluation must not report an env that was not positively
    certified at exactly these params (#1059 site 4, R9/R11).
    """
    if not cache or _cached_env_state(cache) != "converged":
        return False
    verdict = cache[_VERDICT_KEY]
    return len(verdict) == 3 and verdict[2] is params


def _last_iterate_warm_cache(env_cache: dict, best_env_cache: dict, params):
    """The warm-fallback cache for a last iterate that IS ``best_params``.

    ``env_cache`` when it is certified at ``params``; otherwise
    ``best_env_cache``, which always holds ``best_params``' env.  A rollback
    to the best point can drop ``env_cache`` without restoring the best env
    (the multisite and 2-site resets do), and the best point's own
    evaluation is skipped when ``params is best_params``, so without this
    the certified best env was never offered (Codex P2 on #1230).
    ``_final_eval_use_warm`` still checks the verdict and chi of the cache
    returned.
    """
    if _cache_env_known_converged(env_cache, params):
        return env_cache
    return best_env_cache


def _final_eval_use_warm(
    info,
    warm_cache: dict | None,
    ctm_cfg,
    *,
    params=None,
    skippable: bool = False,
    label: str = "last iterate",
) -> str:
    """Site 4 of #1059: decide how to handle an unconverged final evaluation.

    Returns ``"fresh"`` when the fresh forward converged, or when it did not
    but ``on_unconverged="warn"`` (the warning is emitted; legacy result).
    Returns ``"warm"`` (``"raise"`` policy only; under ``"warn"`` the spec
    wants the legacy cold result plus a warning, R12) when the caller should
    recompute the energy from the warm env in ``warm_cache``, certified
    converged at exactly ``params``.  Returns ``"skip"`` when
    unconverged under ``"raise"`` with no warm env but ``skippable`` (the
    caller has another certified candidate and drops this one).  Otherwise
    raises ``CTMNotConvergedError`` under ``"raise"``.
    """
    if info.converged:
        return "fresh"
    if (
        ctm_cfg.on_unconverged == "raise"
        and warm_cache is not None
        and _cache_env_known_converged(warm_cache, params)
        and _should_restore_best_env(
            warm_cache["envs"], ctm_cfg.chi, **_restore_chi_kwargs(ctm_cfg)
        )
    ):
        _logger.warning(
            "[iPEPS-AD] fresh final CTM did not converge; "
            "reporting the converged warm env's energy"
        )
        return "warm"
    if skippable and ctm_cfg.on_unconverged == "raise":
        _logger.warning(
            f"[iPEPS-AD] fresh final CTM at the {label} did not converge "
            "and has no converged warm env; reporting the other candidate instead"
        )
        return "skip"
    from tenax.algorithms._ctm_convergence_policy import check_ctm_converged

    check_ctm_converged(
        info,
        site="final_energy",
        policy=ctm_cfg.on_unconverged,
        conv_tol=ctm_cfg.conv_tol,
        chi=ctm_cfg.chi,
        # The best point and the last iterate are different evaluations, so
        # each keeps its own warning (#1083).  Keyed by the label: since
        # #1081 both can be skippable, so ``skippable`` no longer tells them
        # apart.
        key=label,
    )
    return "fresh"


def _drop_env_cache_for_reset(env_cache: dict) -> None:
    """Clear the env warm-start cache AND the implicit-AD λ warm-start seed.

    Called from stall-recovery rollbacks (``params = best_params`` paths)
    and checkpoint restore.  After these events the env that the next CTM
    sweep produces decouples from whatever the implicit-AD backward
    cached, so the Neumann seed in ``_VJP_CACHE`` is no longer a good
    initial guess (issue #501).  Bump-driven env shape changes are
    handled by ``_apply_chi_bump`` directly.
    """
    env_cache.clear()
    invalidate_implicit_ad_warm_start()


def _layout_changed(old_envs, new_envs) -> bool:
    """True when a step-boundary re-check returned a different chi layout.

    ``None`` (no previous env) is never a change.  Module-level so tests can
    script it.
    """
    if old_envs is None:
        return False
    from tenax.algorithms._ctm_python_loop import _chi_layout

    return _chi_layout(old_envs) != _chi_layout(new_envs)


def _layout_key(envs) -> str:
    """Short stable identity of ``envs``'s chi layout (12 hex digits).

    Equal layouts give equal keys, so a run that returns to an earlier
    layout (A -> B -> A) shows the same key twice in
    ``history["layout_change_keys"]``.
    """
    from tenax.algorithms._ctm_python_loop import _chi_layout

    return hashlib.sha1(repr(_chi_layout(envs)).encode()).hexdigest()[:12]


def _should_restore_best_env(
    best_envs, chi, *, chi_max: int | None = None, in_ctm_growth: bool = False
) -> bool:
    """CTMNotConvergedError reset (and the site-4 warm check): is the converged
    best env usable at the current chi?  Else the #518 clear path.

    Without in-CTM growth the env must sit at exactly ``chi``.  With
    ``ctmrg_heuristic_increase_chi`` the forward grows the env inside the
    loop but ``ctm_cfg.chi`` is never synced, so the env legitimately
    carries any chi the forward itself accepts as a seed
    (``_validate_chi_bump_args``): ``chi <= chi(env) <= chi_max``.  An env
    below ``chi`` is still stale -- an outer bump moved past it (#518).
    """
    if not best_envs:
        return False
    from tenax.algorithms.ad_utils import _env_chi

    env_chi = _env_chi(best_envs)
    if env_chi == chi:
        return True
    return in_ctm_growth and chi_max is not None and chi < env_chi <= chi_max


def _restore_chi_kwargs(ctm_cfg) -> dict:
    """The in-CTM growth window of ``ctm_cfg`` for ``_should_restore_best_env``."""
    return {
        "chi_max": ctm_cfg.chi_max,
        "in_ctm_growth": bool(ctm_cfg.ctmrg_heuristic_increase_chi),
    }


def _gradient_forward_info(d: dict, stationarity_tol: float | None = None):
    """``GradientForwardInfo`` from implicit-AD forward diagnostics ``d``.

    None when ``d`` has no ``forward_converged`` key (no forward wrote one).
    With ``stationarity_tol`` set, a converged forward whose measured #841
    residual fails it reads as unconverged (#1080); a forward that did not
    measure the residual (no ``forward_stationarity_residual`` key) is not
    gated.
    """
    from tenax.algorithms._ctm_convergence_policy import (
        GradientForwardInfo,
        apply_stationarity_gate,
    )

    if "forward_converged" not in d:
        return None
    nan = float("nan")
    info = GradientForwardInfo(
        converged=bool(d["forward_converged"]),
        iterations=int(d.get("forward_iterations", -1)),
        sv_diff=float(d.get("forward_sv_diff", nan)),
        best_iteration=int(d.get("forward_best_iteration", 0)),
        stationarity_residual=float(d.get("forward_stationarity_residual", nan)),
        stationarity_threshold=d.get("forward_stationarity_threshold"),
        step_multiplier=float(d.get("forward_step_multiplier", nan)),
    )
    return apply_stationarity_gate(
        info, stationarity_tol, "forward_stationarity_residual" in d
    )


def _policy_scope(enabled: bool, stationarity_tol: float | None = None):
    """Scope a forward whose convergence verdict the caller acts on (#1059).

    Inside it the implicit-AD forward defers its #841 stationarity warning
    for an unconverged loop, so a caller promoting warnings to errors gets
    the policy's ``CTMNotConvergedError`` rather than the legacy warning.
    With ``stationarity_tol`` (#1080) it does the same for a converged
    forward that fails the stationarity gate.
    """
    import contextlib

    import tenax.algorithms._ctm_energy_ad as _cea

    if not enabled:
        return contextlib.nullcontext()
    return _cea.policy_owns_unconverged_forward(stationarity_tol)


def _site1_forward_info(
    step_index: int, ctm_cfg, history: tuple | None, *, diagnostics: dict | None = None
):
    """Site 1 of #1059: check the gradient forward's convergence verdict.

    Reads the implicit-AD forward diagnostics through the module attribute at
    call time (so tests can monkeypatch it).  A missing ``forward_converged``
    key means no forward wrote one this call (the caller popped it before
    ``value_and_grad``): skip the check rather than reuse a stale value.
    Raises ``CTMNotConvergedError`` under ``on_unconverged="raise"``; warns
    under ``"warn"``.  When ``history`` is given (``(converged, sv_diff,
    multiplier, stationarity)`` lists), appends one entry per checked step:
    ``sv_diff`` is the CTM loop's own metric, ``stationarity`` the #841
    one-sweep residual (a different quantity with its own threshold).
    ``diagnostics`` overrides the module read: the step reused the accepted
    line-search probe's ``value_and_grad`` (#1062), whose forward diagnostics
    were snapshotted when the probe ran.

    Returns the verdict (True converged / False unconverged under ``"warn"``),
    or None when no forward wrote one.  #1095 gates a rising re-measure of
    ``best_params`` on it.
    """
    import tenax.algorithms._ctm_energy_ad as _cea
    from tenax.algorithms._ctm_convergence_policy import check_ctm_converged

    d = (
        diagnostics
        if diagnostics is not None
        else _cea.get_last_implicit_ad_diagnostics()
    )
    info = _gradient_forward_info(d, ctm_cfg.stationarity_tol)
    if info is None:
        return None
    ok = check_ctm_converged(
        info,
        site="gradient",
        policy=ctm_cfg.on_unconverged,
        step=step_index,
        conv_tol=ctm_cfg.conv_tol,
        chi=ctm_cfg.chi,
    )
    if history is not None:
        conv_list, sv_list, mult_list, stat_list = history
        conv_list.append(bool(ok))
        sv_list.append(float(info.sv_diff))
        m = float(info.step_multiplier)
        mult_list.append(None if m != m else m)  # NaN -> None (spec section 3)
        stat_list.append(float(info.stationarity_residual))
    return bool(ok)


def _remeasure_certified(site1_ok: bool | None, env_cache: dict) -> bool:
    """May a re-measure of ``best_params`` RAISE ``best_energy``? (#1095)

    The re-measure after a reset is usually a cold CTM, the forward most
    likely to be unconverged under ``on_unconverged="warn"``.  An uncertified
    high value must not raise the bar: a worse state could then become best
    and the original ``best_params`` would be lost.  Uses this step's site-1
    verdict when one was written (fused implicit or explicit AD, #1084);
    otherwise the env refresh's verdict, accepting anything not positively
    unconverged (the split paths record none).  A LOWER re-measure is accepted by the normal
    rule regardless.
    """
    if site1_ok is not None:
        return site1_ok
    return _cached_env_state(env_cache) != "unconverged"


def _site1_value_and_grad(loss_fn, params, *, enabled: bool, step_index: int, ctm_cfg):
    """``value_and_grad`` for the site-1 step gradient, policy first.

    The backward can raise ``CTMRGGradientError`` (the Arnoldi spectral
    precheck) before the caller's site-1 check sees the forward verdict.
    For an unconverged forward the policy owns the outcome (Codex P2 on
    #1070): ``"raise"`` turns it into ``CTMNotConvergedError``, which goes to
    the policy's reset path; ``"warn"`` warns and re-raises the gradient
    error to the legacy recovery.  No history entry: the step is not
    recorded either way.
    """
    from tenax.algorithms.ad_utils import CTMRGGradientError

    with _policy_scope(enabled, ctm_cfg.stationarity_tol):
        try:
            return jax.value_and_grad(loss_fn)(params)
        except CTMRGGradientError:
            if enabled:
                _site1_forward_info(step_index, ctm_cfg, None)
            raise


def _adjoint_over_ceiling(diag: dict | None, ctm_cfg) -> float | None:
    """#1004: the adjoint residual when it is above ``adjoint_residual_ceiling``.

    ``None`` when the ceiling is off, when no solve recorded a residual
    (``diag`` empty, or no ``adjoint_residual`` key), or when the residual is
    within the ceiling.  A NaN residual is above it: fails closed, like
    ``_adjoint_converged``.
    """
    ceiling = ctm_cfg.adjoint_residual_ceiling
    if ceiling is None or not diag:
        return None
    residual = diag.get("adjoint_residual")
    if residual is None or float(residual) <= ceiling:
        return None
    return float(residual)


def _site1_adjoint_check(
    step_index: int, ctm_cfg, *, policy: bool, diagnostics: dict | None = None
) -> None:
    """#1004 at site 1: refuse a step gradient whose adjoint solve failed.

    Raises ``AdjointResidualError``, a ``CTMRGGradientError``, when the
    recorded residual is above ``adjoint_residual_ceiling``, so the loop's
    gradient-error recovery takes the step.  With ``policy`` (the loops that
    apply #1059 site 1) the forward verdict comes first, as in
    ``_site1_value_and_grad``: an unconverged forward raises the policy's
    ``CTMNotConvergedError``, or warns under ``"warn"``.  Call it before the
    site-1 history entry: a refused step records no energy (#1082).
    ``diagnostics`` as in ``_site1_forward_info``.
    """
    import tenax.algorithms._ctm_energy_ad as _cea
    from tenax.algorithms._ad_primitives import AdjointResidualError

    d = (
        diagnostics
        if diagnostics is not None
        else _cea.get_last_implicit_ad_diagnostics()
    )
    residual = _adjoint_over_ceiling(d, ctm_cfg)
    if residual is None:
        return
    if policy:
        _site1_forward_info(step_index, ctm_cfg, None, diagnostics=diagnostics)
    raise AdjointResidualError(residual, ctm_cfg.adjoint_residual_ceiling)


def _gradient_error_text(exc) -> str:
    """Why a ``CTMRGGradientError`` refused a gradient, for the loops' logs."""
    from tenax.algorithms._ad_primitives import AdjointResidualError

    if isinstance(exc, AdjointResidualError):
        return (
            f"adjoint residual {exc.residual:.3e} > adjoint_residual_ceiling "
            f"{exc.ceiling:.1e}"
        )
    return f"Arnoldi precheck: rho(J^T) = {exc.spectral_radius:.4f} >= 1"


def _site3_reject(info, ctm_cfg) -> bool:
    """Site 3 of #1059: should a line-search probe forward be rejected?

    Returns True (caller returns ``+inf`` without caching the env) for an
    unconverged probe under ``on_unconverged="raise"``.  Under ``"warn"`` the
    warning is emitted and False is returned (legacy path).  Probes with
    ``probe_max_iter`` / ``probe_conv_tol`` set are designed to stop early
    (#503): legacy path, no warning.
    """
    from tenax.algorithms._ctm_convergence_policy import check_ctm_converged

    if info.converged:
        return False
    if ctm_cfg.probe_max_iter is not None or ctm_cfg.probe_conv_tol is not None:
        return False
    if ctm_cfg.on_unconverged == "raise":
        return True
    check_ctm_converged(
        info,
        site="line_search",
        policy="warn",
        conv_tol=ctm_cfg.conv_tol,
        chi=ctm_cfg.chi,
    )
    return False


def _env_seed_hash(env) -> str:
    """First 8 hex chars of the md5 of every array leaf of ``env``; ``cold`` if None.

    Pulls each leaf to the host, so call it only when probe logging is on.
    """
    if env is None:
        return "cold"
    h = hashlib.md5()
    for leaf in jax.tree_util.tree_leaves(env):
        h.update(np.asarray(leaf).tobytes())
    return h.hexdigest()[:8]


def _format_probe_line(
    tag, step, kind, alpha, energy, sweeps, sv_diff, converged, seed
) -> str:
    """One ``gs_log_probes`` line; ``None`` sweeps/sv_diff/converged print ``n/a``."""
    na = sweeps is None
    return (
        f"[iPEPS-AD:{tag}] step {step} probe {kind} "
        f"alpha={float(alpha):.3e} E={float(energy):.10f} "
        f"sweeps={'n/a' if na else int(sweeps)} "
        f"sv_diff={'n/a' if na else format(float(sv_diff), '.3e')} "
        f"conv={'n/a' if na else bool(converged)} seed={seed}"
    )


def _probe_log_kw(plog, env_cache) -> dict:
    """``_AcceptedProbeEval.probe`` kwargs; empty (call unchanged) when logging is off."""
    if not plog.enabled:
        return {}
    return {"plog": plog, "seed_env": env_cache.get("envs")}


class _ProbeLog:
    """Opt-in (``gs_log_probes``) record of every line-search probe.

    One instance per optimizer.  ``step`` and ``alpha`` are set by the line
    search around each probe (``alpha`` stays NaN on the backtracking path,
    which has no alpha).  Does nothing when ``enabled`` is False.
    """

    def __init__(self, tag: str, enabled: bool):
        self.tag = tag
        self.enabled = enabled
        self.step = 0
        self.alpha = float("nan")
        self.records: list[dict] = []

    def log(self, kind, energy, seed_env, sweeps=None, sv_diff=None, converged=None):
        if not self.enabled:
            return
        seed = _env_seed_hash(seed_env)
        energy = float(energy)
        self.records.append(
            {
                "step": self.step,
                "kind": kind,
                "alpha": self.alpha,
                "energy": energy,
                "sweeps": sweeps,
                "sv_diff": sv_diff,
                "converged": converged,
                "seed": seed,
            }
        )
        print(
            _format_probe_line(
                self.tag,
                self.step,
                kind,
                self.alpha,
                energy,
                sweeps,
                sv_diff,
                converged,
                seed,
            ),
            flush=True,
        )

    def log_phi(self, energy, seed_env, info):
        """Log a φ probe from the ``python_loop_ctm_converge`` info."""
        self.log("phi", energy, seed_env, info.iterations, info.sv_diff, info.converged)

    def log_dphi(self, energy, seed_env, diag):
        """Log a dφ probe from implicit-AD forward diagnostics (None -> n/a)."""
        info = _gradient_forward_info(diag) if diag else None
        if info is None:
            self.log("dphi", energy, seed_env)
        else:
            self.log(
                "dphi", energy, seed_env, info.iterations, info.sv_diff, info.converged
            )


def _probe_forward_rejected(diag: dict, ctm_cfg) -> bool:
    """#1059 for the HZ ``dφ`` probe: reject a gradient from an unconverged forward.

    True (the caller aborts the line search with ``LineSearchAborted``, which
    keeps the best converged φ point found so far, and carries nothing to
    the next step) for an unconverged forward
    under ``on_unconverged="raise"``.  Under ``"warn"`` the warning is
    emitted and False is returned (legacy path).  No ``forward_converged``
    key means no forward verdict was written: not rejected.
    """
    from tenax.algorithms._ctm_convergence_policy import check_ctm_converged

    info = _gradient_forward_info(diag, ctm_cfg.stationarity_tol)
    if info is None or info.converged:
        return False
    if ctm_cfg.on_unconverged == "raise":
        return True
    check_ctm_converged(
        info,
        site="line_search",
        policy="warn",
        conv_tol=ctm_cfg.conv_tol,
        chi=ctm_cfg.chi,
    )
    return False


class _AcceptedProbeEval:
    """Hand the HZ ``dφ`` probe's ``value_and_grad`` to the next step.

    Hager-Zhang accepts an α right after ``dφ(α)`` checked Wolfe at it, and
    ``dφ`` runs a full ``value_and_grad(loss_fn)`` there (CTM forward plus
    implicit-AD backward).  The next step's top-of-step ``value_and_grad``
    then recomputed the same (energy, gradient) at the same parameters —
    one wasted forward+backward per step.  This carries the probe's result
    across instead.

    Reuse requires an exact match, checked by object identity rather than
    by value:

    * ``params is trial`` — on a match ``accept`` returns the very object
      the probe evaluated as the new ``params``, so anything that moves the
      parameters afterwards (noise, rollback to ``best_params``, ...) breaks
      the match without having to be listed here.
    * ``ctm_cfg is cfg`` — every χ bump and every conv_tol / max_iter /
      plateau-patience schedule change rebinds ``ctm_cfg`` to a new object,
      and ``loss_fn`` reads the live binding, so a changed loss breaks it.

    Only the implicit-AD loss is reused: it lands on the CTM fixed point
    whatever env it is warm-started from, so the probe (seeded from the φ
    probe at the same α) and a fresh call (seeded from the pre-line-search
    env) agree to the CTM tolerance.  The explicit-AD loss is not reused:
    it ran a fixed number of sweeps from the seed, so its value depended on
    the seed.  Since #1084 its warmup converges first, which may make reuse
    valid there too (not measured); its forward verdict is checked
    (``explicit_verdict``).

    The env cache needs nothing: the differentiated loss only *reads*
    ``env_cache["envs"]``, so the skipped call would have left it exactly
    as ``_restore_env_cache_after_line_search`` does (the pre-line-search
    env), and the ``_update_env_cache*`` refresh that follows still runs.
    The implicit-AD λ seed and ``get_last_implicit_ad_diagnostics()`` are
    those of the probe's backward — the last backward run, at the same
    parameters.
    """

    def __init__(
        self,
        enabled: bool,
        check_policy: bool = False,
        check_adjoint: bool = False,
        explicit_verdict: bool = False,
    ):
        self._enabled = enabled
        # The fused explicit-AD loss writes a forward verdict too (#1084):
        # check it, but never reuse its probe (see above).
        self._diag = enabled or explicit_verdict
        # Apply ``on_unconverged`` to the probe forward (#1059; every
        # optimizer passes it, multisite since #1228).
        self._check_policy = self._diag and check_policy
        # Apply ``adjoint_residual_ceiling`` to the probe's backward (#1004):
        # only where the fused engine runs, since the split CTM's backward
        # records no residual and a stale one may sit in the diagnostics.
        self._check_adjoint = enabled and check_adjoint
        self._probe = None
        self._carry = None
        # Forward diagnostics of the probe whose result ``take`` last handed
        # back (#1059 site 1 checks that forward); None when nothing reused.
        self.reused_diagnostics = None

    def start(self) -> None:
        """Drop any probe left by an earlier line search."""
        self._probe = None

    def discard(self) -> None:
        """Drop the probe AND the result ``accept`` carried to the next step.

        ``start`` leaves the carry alone (``take`` consumes it first in every
        step).  A caller that changes the loss between ``accept`` and
        ``take`` -- the 2-site layout re-check -- must drop the carry too, or
        ``take`` hands back the old loss's value and gradient.
        """
        self._probe = None
        self._carry = None

    def probe(self, loss_fn, alpha, trial, cfg, plog=None, seed_env=None):
        """``value_and_grad`` at the ``dφ`` trial point.

        Returns the grads, or (with ``check_policy``) None when the probe's
        forward did not converge under ``on_unconverged="raise"`` (#1059,
        Codex P1 on #1070): the
        gradient of an unconverged forward must not steer the line search,
        and a rejected probe is never carried to the next step.  Under
        ``"warn"`` it warns and returns the grads (legacy).  With
        ``check_adjoint`` it also returns None when the adjoint residual of
        the probe's backward is above ``adjoint_residual_ceiling`` (#1004).
        """
        self._probe = None  # only the latest successful probe can match
        import tenax.algorithms._ctm_energy_ad as _cea

        t0 = _time.perf_counter()
        if self._diag:
            _cea.reset_forward_diagnostics()
        # The verdict is acted on just below, so the forward defers its #841
        # stationarity warning for an unconverged loop to us.
        from tenax.algorithms.ad_utils import CTMRGGradientError

        with _policy_scope(self._check_policy, cfg.stationarity_tol):
            try:
                energy, grads = jax.value_and_grad(loss_fn)(trial)
            except CTMRGGradientError:
                # The backward's spectral precheck fired ahead of the verdict
                # below; an unconverged forward is still a rejection, not a
                # gradient error (Codex P2 on #1070).  The log shows the
                # forward diagnostics that the verdict read (Codex P2 on #1168).
                diag = _cea.get_last_implicit_ad_diagnostics()
                if self._check_policy and _probe_forward_rejected(diag, cfg):
                    if plog is not None:
                        plog.log_dphi(float("inf"), seed_env, diag)
                    return None
                raise
        grads = _euclidean_grads(grads)
        diag = None
        if self._diag:
            # Snapshot now: later φ probes and env refreshes overwrite the
            # module diagnostics before the next step's site-1 check.
            diag = _cea.get_last_implicit_ad_diagnostics()
            if self._check_policy and _probe_forward_rejected(diag, cfg):
                if plog is not None:
                    plog.log_dphi(float("inf"), seed_env, diag)
                return None
        if self._enabled:
            # #1004: nor may a gradient whose adjoint solve failed.
            if self._check_adjoint and _adjoint_over_ceiling(diag, cfg) is not None:
                if plog is not None:
                    plog.log_dphi(float("inf"), seed_env, diag)
                return None
            # Async backends (CUDA/TPU) return once the work is enqueued; sync
            # so ``dt`` is evaluation time, like the fresh path's step timer.
            jax.block_until_ready((energy, grads))
            dt = _time.perf_counter() - t0
            self._probe = (alpha, trial, cfg, energy, grads, dt, diag)
        if plog is not None:
            # The split paths write no forward diagnostics (diag stays None: n/a).
            plog.log_dphi(energy, seed_env, diag)
        return grads

    def accept(self, alpha, params, direction):
        """New params for an accepted α — the probe's own trial on a match."""
        probe, self._probe = self._probe, None
        if probe is not None and probe[0] == alpha:
            self._carry = probe
            return probe[1]
        return _normalize_params(_tree_add(params, _tree_scale(direction, alpha)))

    def take(self, params, cfg):
        """``(energy, grads, probe_seconds)`` if the carry matches, else None."""
        carry, self._carry = self._carry, None
        self.reused_diagnostics = None
        if carry is None or carry[1] is not params or carry[2] is not cfg:
            return None
        self.reused_diagnostics = carry[6]
        return carry[3], carry[4], carry[5]


def _apply_chi_bump(
    ctm_cfg: CTMConfig,
    env_cache: dict,
    chi_new: int,
    *,
    base_charges: np.ndarray | None = None,
) -> tuple[CTMConfig, dict]:
    """Pure mechanism: bump logical χ and pad cached envs in-place.

    Used by both the reactive auto-χ_E bump (``_maybe_bump_chi``,
    variPEPS §2.8.2) and the scheduled bump driven by
    ``gs_chi_schedule_steps`` (``_advance_chi_stage_if_due``, issue #455).
    No policy here — callers decide *whether* and *to what* to bump.

    ``env_cache`` is mutated in-place so closures that captured the
    dict reference (notably ``env_cache`` inside ``make_ctm_energy_fn``
    in ``optimize_gs_ad``) see the padded envs without rebinding.

    For SymmetricTensor envs, ``base_charges`` should be the bond
    charges of the iPEPS A tensor (the same ``base_charges`` the
    symmetric projector consumes).  Ignored on the dense path.
    """
    new_cfg = dataclasses.replace(ctm_cfg, chi=chi_new)
    if "envs" in env_cache:
        env_cache["envs"] = {
            c: pad_dense_env_chi(
                env_cache["envs"][c], chi_new, base_charges=base_charges
            )
            for c in env_cache["envs"]
        }
    # Issue #501: env shape just changed, so the cached Neumann warm-start
    # λ lives in the wrong vector space.  The shape-mismatch guard inside
    # ``f_bwd`` already drops it on the next call, but doing so here is
    # cheap and defensive (covers symmetric-tensor padding paths whose
    # leaf shape may not change even though the logical χ did).
    invalidate_implicit_ad_warm_start()
    return new_cfg, env_cache


def _maybe_bump_chi(
    ctm_cfg: CTMConfig,
    env_cache: dict,
    last_eps_t: float,
    *,
    last_smallest_S: float | None = None,
    base_charges: np.ndarray | None = None,
) -> tuple[CTMConfig, dict]:
    """variPEPS §2.8.2 reactive χ_E bump.

    When ``ctm_cfg.chi_auto_bump`` is enabled and the chosen indicator
    (``last_eps_t`` or ``last_smallest_S`` per
    ``ctm_cfg.chi_auto_bump_metric``) exceeds ``ctm_cfg.chi_auto_bump_eps``,
    return a new ``(ctm_cfg, env_cache)`` pair with χ raised by
    ``chi_auto_bump_step`` (capped at ``chi_max`` if set).  The cached env
    is zero-padded to the new χ.  Otherwise the input pair is returned
    unchanged.

    ``last_smallest_S`` is only consulted when
    ``ctm_cfg.chi_auto_bump_metric == "norm_smallest_S"`` (Tenax extension
    matching variPEPS's literal trigger).  When the metric is selected
    but the caller has not plumbed the indicator (``last_smallest_S is
    None``), the bump silently falls back to the ``last_eps_t`` (default
    ``eps_T``) signal so non-2-site paths still grow χ reactively.  This
    matches the ``CTMConfig.chi_auto_bump_metric`` docstring contract.

    See ``_apply_chi_bump`` for the in-place mutation contract.

    For SymmetricTensor envs, ``base_charges`` should be the bond
    charges of the iPEPS A tensor (the same ``base_charges`` the
    symmetric projector consumes).  Ignored on the dense path.
    """
    if not ctm_cfg.chi_auto_bump:
        return ctm_cfg, env_cache
    metric = ctm_cfg.chi_auto_bump_metric
    if metric == "norm_smallest_S" and last_smallest_S is not None:
        # variPEPS-literal trigger when the caller supplies the indicator.
        indicator = float(last_smallest_S)
        label = "norm_smallest_S"
    else:
        # Default ``eps_T`` path and fallback for callers (non-2-site paths)
        # that have not been plumbed for ``norm_smallest_S`` yet — see the
        # ``CTMConfig.chi_auto_bump_metric`` doc.  Mapping a missing
        # indicator to 0.0 would suppress all bumps on unsupported paths.
        indicator = last_eps_t
        label = "eps_T"
    _logger.debug(
        "_maybe_bump_chi: chi=%d %s=%.3e threshold=%.3e",
        ctm_cfg.chi,
        label,
        indicator,
        ctm_cfg.chi_auto_bump_eps,
    )
    if indicator <= ctm_cfg.chi_auto_bump_eps:
        return ctm_cfg, env_cache
    chi_new = ctm_cfg.chi + ctm_cfg.chi_auto_bump_step
    if ctm_cfg.chi_max is not None:
        chi_new = min(chi_new, ctm_cfg.chi_max)
    if chi_new <= ctm_cfg.chi:
        _logger.info(
            "_maybe_bump_chi: at chi_max=%d ceiling; %s=%.3e exceeded threshold %.3e but no headroom",
            ctm_cfg.chi,
            label,
            indicator,
            ctm_cfg.chi_auto_bump_eps,
        )
        return ctm_cfg, env_cache  # at ceiling
    _logger.info(
        "_maybe_bump_chi: reactive bump chi %d -> %d (%s=%.3e > threshold=%.3e)",
        ctm_cfg.chi,
        chi_new,
        label,
        indicator,
        ctm_cfg.chi_auto_bump_eps,
    )
    return _apply_chi_bump(ctm_cfg, env_cache, chi_new, base_charges=base_charges)


def _advance_chi_stage_if_due(
    ctm_cfg: CTMConfig,
    env_cache: dict,
    *,
    chi_schedule: list[tuple[int, int]] | None,
    current_stage_idx: int,
    steps_in_stage: int,
    config: iPEPSConfig,
    grad_norm: float,
    delta_energy: float,
    stall_count: int,
    base_charges: np.ndarray | None = None,
) -> tuple[CTMConfig, dict, int, bool, bool]:
    """Decide whether to advance to the next χ stage and apply it (#455).

    Three signals trigger an advance at non-final stages:
        - ``steps_in_stage >= max_steps`` (budget; existing).
        - ``_converged_outer(config, delta_energy, grad_norm)``
          (NEW PR 2 — reuses user's gs_conv_criterion).
        - ``stall_count > config.gs_stall_recovery_retries`` AND
          ``config.gs_stall_recovery == "reset"`` (NEW PR 2 —
          gated to reset path; noise path has its own retries).
          Mirrors the existing reset-budget exit logic (the third
          retry only counts as exhausted on the *fourth* failed
          attempt, not the third — codex review #467).

    At the final stage all three trigger ``should_break=True`` with
    no bump (matches existing exit semantics).
    """
    if not chi_schedule:
        return ctm_cfg, env_cache, current_stage_idx, False, False

    _, stage_max_steps = chi_schedule[current_stage_idx]
    budget_exhausted = steps_in_stage >= stage_max_steps

    converged = _converged_outer(config, delta_energy, grad_norm)

    stall_exhausted = (
        config.gs_stall_recovery == "reset"
        and stall_count > config.gs_stall_recovery_retries
    )

    should_advance = budget_exhausted or converged or stall_exhausted
    if not should_advance:
        return ctm_cfg, env_cache, current_stage_idx, False, False

    has_next = (current_stage_idx + 1) < len(chi_schedule)
    if not has_next:
        return ctm_cfg, env_cache, current_stage_idx, False, True

    next_chi, _ = chi_schedule[current_stage_idx + 1]
    if ctm_cfg.chi_max is not None:
        next_chi = min(next_chi, ctm_cfg.chi_max)

    if next_chi <= ctm_cfg.chi:
        return ctm_cfg, env_cache, current_stage_idx + 1, False, False

    new_ctm_cfg, new_env_cache = _apply_chi_bump(
        ctm_cfg, env_cache, next_chi, base_charges=base_charges
    )
    return new_ctm_cfg, new_env_cache, current_stage_idx + 1, True, False


def _lattice_to_neighbors(
    lattice: Lattice,
) -> tuple[dict[Coord, dict[str, Coord]], dict[str, Coord], dict[Coord, str]]:
    """Convert a Lattice neighbor_map to coordinate-keyed dicts.

    Returns (neighbors, name_to_coord, coord_to_name).
    """
    name_to_coord: dict[str, Coord] = {
        name: (i, 0) for i, name in enumerate(lattice.sites)
    }
    coord_to_name: dict[Coord, str] = {v: k for k, v in name_to_coord.items()}
    neighbors: dict[Coord, dict[str, Coord]] = {
        name_to_coord[name]: {
            direction: name_to_coord[nb]
            for direction, nb in lattice.neighbor_map[name].items()
        }
        for name in lattice.sites
    }
    return neighbors, name_to_coord, coord_to_name


def _refuse_non_square_lattice(lattice: Lattice) -> None:
    """Refuse a Lattice whose declared bonds are not the bonds its energy sums.

    ``compute_energy_ctm_tensor_multisite`` sums each site's ``right`` and
    ``bottom`` neighbour in ``neighbor_map`` -- the nearest-neighbour model of
    a square lattice coloured by that map -- and has no term for any other
    bond.  So a non-empty ``bonds`` must name exactly those pairs, as
    ``"horizontal"`` and ``"vertical"`` bonds; ``bonds=()`` declares them, as
    ``square()`` does.  Pairs are compared unordered, because the builders do
    not orient them alike (``kagome()``'s vertical u-w has w above u).
    ``kagome()``, ``honeycomb()`` and ``triangular()`` declare bonds off that
    grid, and were optimised as the square lattice (#1004).  The comparison
    is of bond types: it cannot see a lattice that wants fewer copies of a
    summed bond per cell (a brick wall on a 2x2 cell declares the same types
    as the 2x2 square lattice), and no check on ``Bond`` can, since a Bond
    carries no count or cell offset.
    """
    if not lattice.bonds:
        return
    summed = {
        (frozenset((site, lattice.neighbor_map[site][side])), direction)
        for site in lattice.sites
        for side, direction in (("right", "horizontal"), ("bottom", "vertical"))
    }
    declared = {
        (frozenset((bond.site_i, bond.site_j)), bond.direction)
        for bond in lattice.bonds
    }
    if declared == summed:
        return

    def _shown(bonds):
        rows = sorted((min(pair), max(pair), direction) for pair, direction in bonds)
        return ", ".join(map(str, rows)) or "none"

    raise NotImplementedError(
        "optimize_gs_ad cannot optimise this Lattice: its multisite energy sums "
        "each site's 'right' and 'bottom' neighbour in neighbor_map -- the "
        "nearest-neighbour model of a square lattice coloured by that map -- "
        "and has no term for any other bond, so it would minimise a different "
        "model than Lattice.bonds declares.\n"
        f"  declared, never summed: {_shown(declared - summed)}\n"
        f"  summed, never declared: {_shown(summed - declared)}\n"
        "kagome(), honeycomb() and triangular() are refused for this reason. "
        "For honeycomb, differentiate the native honeycomb CTM energy "
        "(honeycomb_ctm_energy_implicit); for kagome, use the iPESS optimizer "
        "optimize_pess_ad with loss_builder='exact' and "
        "kagome_xxz_pess_cg_gates_exact gates. This path optimises square-"
        "lattice colourings only: it sums every site's right and bottom bond, "
        "whatever bonds lists. Such a colouring is accepted with bonds=() or "
        "with exactly its right/bottom pairs as 'horizontal' and 'vertical' "
        "bonds."
    )


def _resolve_projector_backward(config: iPEPSConfig) -> iPEPSConfig:
    """Compatibility wrapper around the shared AD policy helper."""
    return resolve_projector_backward(config, logger=_logger)


def _rise_chi(ctm_cfg, envs) -> int | None:
    """The χ that keys a ``gs_reject_energy_rise`` comparison.

    ``ctm_cfg.chi``, except under ``ctmrg_heuristic_increase_chi``: the forward
    then grows the env inside the CTM loop and ``ctm_cfg.chi`` is never synced
    (see ``_should_restore_best_env``), so the env's own χ is read.  ``None``
    (unknown, which disarms the check) when that env is missing or has no
    readable corner.
    """
    if not getattr(ctm_cfg, "ctmrg_heuristic_increase_chi", False):
        return ctm_cfg.chi
    if not envs:
        return None
    from tenax.algorithms.ad_utils import _env_chi

    try:
        return int(_env_chi(envs))
    except (AttributeError, TypeError, IndexError, StopIteration):
        return None


_RISE_NOISE_PER_CONV_TOL: float = 1.0
"""The ``gs_reject_energy_rise`` threshold per unit of ``CTMConfig.conv_tol``.

Two converged CTMs at one point, one started cold and one warm from a nearby
point, give energies up to 0.071 × ``conv_tol`` apart (#1224: Heisenberg J=1,
1x1 states at D=2 and D=3, χ=16 to 48).  The element-wise stop leaves the
tail of a geometric series, and the start sets its sign.  One ``conv_tol`` is
14 times that spread, and still far below a false accept like the +1.5e-4 of
#1166.  Tied to the J=1 convention, like ``_STALL_NOISE_FLOOR``.
"""


def _energy_rise_threshold(pending: tuple | None, conv_tol: float | None) -> float:
    """The rise above φ0 that ``gs_reject_energy_rise`` rejects (#1224).

    The CTM energy noise is linear in ``conv_tol``.  φ0 was converged at the
    tolerance recorded in ``pending`` (``(φ0, χ, conv_tol)``), and the energy
    it is compared with at ``conv_tol``.  ``gs_ctm_conv_tol_schedule`` can
    change the tolerance in between, so the larger one counts.  A ``pending``
    checkpointed before #1224 is ``(φ0, χ)``, with no tolerance.  Never below
    the stall noise floor, which is also the threshold when no tolerance is
    known.
    """
    recorded = pending[2] if pending is not None and len(pending) > 2 else None
    tols = [t for t in (recorded, conv_tol) if t is not None]
    if not tols:
        return _STALL_NOISE_FLOOR
    return max(_STALL_NOISE_FLOOR, _RISE_NOISE_PER_CONV_TOL * max(tols))


def _accepted_step_rose(
    energy: float,
    pending: tuple | None,
    *,
    chi: int | None,
    rolled_back: bool,
    threshold: float = _STALL_NOISE_FLOOR,
) -> bool:
    """True iff the converged energy at a line-search-accepted point is above
    that line search's φ0 (``gs_reject_energy_rise``).

    The line search accepts α on its φ probe, a forward-only CTM; a probe
    that stops on a CTM plateau can report a decrease that the converged
    fixed point does not have.  ``energy`` is the next step's converged
    gradient-forward energy at the accepted point.  ``pending`` is
    ``(φ0, χ, conv_tol)`` recorded at the accept (``(φ0, χ)`` from a
    checkpoint written before #1224), or ``None`` when the previous step
    accepted nothing.  A rollback since the accept (the point is now
    ``best_params``, not the trial) or a χ change (energies at two χ are not
    comparable; ``None`` is an unknown χ, see ``_rise_chi``) disarms the
    check.  A rise must exceed ``threshold``; the loops pass
    ``_energy_rise_threshold``, since a smaller rise is CTM noise (#1224).
    """
    if pending is None or rolled_back:
        return False
    phi0, chi0 = pending[0], pending[1]
    if chi is None or chi0 is None or chi != chi0:
        return False
    return _is_real_decrease(phi0, energy, noise=threshold)


class _FoldWatch:
    """Hager-Zhang line searches in a row parked at a CTM fold (#1219).

    A search counts when it ends unconverged after at least one probe whose
    CTM was rejected: a φ probe returned ``+inf``, or a dφ probe's forward was
    refused.  Any other search restarts the count.  An unconverged search
    alone is common (the ``max_step`` cap), and so is a rejected probe that
    the search steps around; neither is a fold.  At D=3, chi=16 C4v every
    search from step 126 on had both (#1219).  A fold belongs to one chi's
    fixed point, so a chi change (a schedule stage, a bump) also restarts it.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.streak = 0
        self._rejected = 0
        self._chi = None

    def start(self) -> None:
        self._rejected = 0

    def phi(self, value: float) -> float:
        """Pass a φ probe's energy through, counting a rejected one."""
        if value == math.inf:
            self._rejected += 1
        return value

    def rejected(self) -> None:
        """A dφ probe's forward was refused."""
        self._rejected += 1

    def finish(self, converged: bool, chi: int | None) -> bool:
        """True when this search makes ``patience`` fold searches in a row."""
        if chi != self._chi:
            self.streak = 0
            self._chi = chi
        if converged or self._rejected == 0:
            self.streak = 0
        else:
            self.streak += 1
        return 0 < self.patience <= self.streak


def _warn_ctm_fold(patience: int, chi: int, step: int) -> None:
    import warnings

    warnings.warn(
        f"iPEPS AD stopped at step {step} (stop_reason='ctm_fold'): "
        f"{patience} line searches in a row ended unconverged after probes "
        f"whose CTM did not converge.  The CTM fixed point at chi={chi} "
        "probably ends a short way along the descent direction (a fold, "
        "#1219), so the optimizer cannot make progress at this chi.  Raise "
        "chi, or set chi_max with ctmrg_heuristic_increase_chi=True.",
        RuntimeWarning,
        stacklevel=3,
    )


def _log_energy_rise_reject(
    tag: str,
    step: int,
    num_steps: int,
    phi0: float,
    energy: float,
    n: int,
    retries: int,
    verbose: bool,
    *,
    threshold: float,
) -> None:
    msg = (
        f"[iPEPS-AD:{tag}] step {step + 1}/{num_steps} energy rose after an "
        f"accepted line search: phi0={phi0:.10f} -> E={energy:.10f} "
        f"(+{energy - phi0:.3e} > threshold {threshold:.1e}); rollback to best, "
        f"clear history (reject {n}/{retries + 1})"
    )
    _logger.warning(msg)
    if verbose:
        print(msg, flush=True)


def _energy_rise_stop(n: int, retries: int) -> str | None:
    """The ``stop_reason`` that ends the run at this reject, or ``None``.

    ``n`` counts the consecutive rejects, this one included; past ``retries``
    (``gs_stall_recovery_retries``) the budget is spent.  A reject of the
    retry no longer ends the run on its own (#1220 did): the retry's line
    search is capped below the rejected α (``_retry_alpha_cap``, #1223), so
    it does not repeat the rejected step.
    """
    if n > retries:
        return "energy_rise_budget"
    return None


def _retry_alpha_cap(alpha) -> float | None:
    """The α cap of the retry after an energy-rise reject (#1223).

    Half the rejected accept's α.  A rollback restores ``best_params``, a
    cold env and no curvature history, so an uncapped retry repeats the
    rejected step.  A retry accept is at most the cap, so each further
    reject halves it again.  No α recorded (a checkpoint from before
    #1223) or a zero or non-finite one: no cap.
    """
    if alpha is None:
        return None
    a = abs(float(alpha))
    if not math.isfinite(a) or a == 0.0:
        return None
    return 0.5 * a


def _capped_max_step(alpha0: float, cap: float | None) -> float:
    """Hager-Zhang ``max_step``: ``2 alpha0``, at most the retry cap (#1223).

    The search starts at half of it, ``alpha0`` when there is no cap.
    """
    m = 2.0 * alpha0
    return m if cap is None else min(m, cap)


def _log_energy_rise_stop(
    reason: str, n: int, best_energy: float, verbose: bool
) -> None:
    """Print why ``reason`` (from ``_energy_rise_stop``) ends the run."""
    if not verbose:
        return
    why = f"energy-rise budget exhausted after {n} rejections"
    print(f"[iPEPS-AD] {why}, returning best E={best_energy:.10f}", flush=True)


def _random_noise(key, shape, dtype):
    """Generate noise matching the dtype of the parameter (real or complex)."""
    if jnp.issubdtype(dtype, jnp.complexfloating):
        k1, k2 = jax.random.split(key)
        return jax.random.normal(k1, shape) + 1j * jax.random.normal(k2, shape)
    return jax.random.normal(key, shape)


def _tangent_project_unit(direction, params):
    """Project ``direction`` onto the tangent space of the unit-norm
    constraint ``||p|| = 1`` at ``params``.

    For a constraint ``||p|| = 1``, the tangent space at ``p`` is
    ``{v : <p, v> = 0}`` and the orthogonal projection of ``v`` is
    ``v - (<p, v> / <p, p>) p``.  Applied element-wise for tuple
    parameter trees.

    Used by the 2-site iPEPS AD optimizer to kill the radial component
    of the search direction before the line search (issue #328).
    Without this, the Euclidean L-BFGS direction can have a large
    component along ``A`` (or ``B``) that takes the line search on a
    long chord into a non-variational CTM region before
    ``_normalize_params`` retracts the iterate back.  Stale curvature
    pairs computed on that chord then corrupt subsequent L-BFGS steps.
    """
    if isinstance(params, tuple):
        return tuple(_tangent_project_unit(d, p) for d, p in zip(direction, params))
    if hasattr(params, "todense"):
        p_flat = params.todense().reshape(-1)
        d_flat = direction.todense().reshape(-1)
        # Use ``vdot`` (Hermitian inner product ``p^H v``) rather than
        # ``dot`` (bilinear ``p^T v``) so the projection works correctly
        # for complex-valued iPEPS site tensors — matches the optimizer's
        # ``_tree_dot`` convention elsewhere.  For real tensors this is
        # equivalent to ``jnp.dot``.
        p_norm_sq = jnp.vdot(p_flat, p_flat).real + 1e-30
        coef = jnp.vdot(p_flat, d_flat) / p_norm_sq
        return direction - params * coef
    p_norm_sq = jnp.vdot(params, params).real + 1e-30
    coef = jnp.vdot(params, direction) / p_norm_sq
    return direction - coef * params


def _cg_beta_pr(grad_new, grad_old):
    """Polak-Ribiere+ beta for conjugate gradient."""
    # beta = max(0, g_new . (g_new - g_old) / (g_old . g_old))
    diff = jax.tree.map(lambda gn, go: gn - go, grad_new, grad_old)
    num = _tree_dot(grad_new, diff)
    den = _tree_dot(grad_old, grad_old)
    if den < 1e-30:
        return 0.0
    return max(0.0, num / den)


def _should_log_step(step: int, num_steps: int, interval: int) -> bool:
    if step == 0 or step == num_steps - 1:
        return True
    return (step + 1) % interval == 0


def optimize_gs_ad_chi_schedule(
    hamiltonian_gate: jax.Array | Tensor,
    A_init: jax.Array | Tensor | tuple | None,
    config: iPEPSConfig,
    chi_schedule: list[tuple[int, int]],
):
    """AD optimization with chi-ramping schedule (unified -- #453).

    Runs ``optimize_gs_ad`` ONCE with envs padded to ``max(chi)`` from
    the first iteration; the logical chi is ramped via
    ``_advance_chi_stage_if_due`` at each stage's budget boundary.  The
    JIT-compiled CTM / energy / backward kernels therefore see a single
    fixed env shape across the whole run -- no per-stage retraces.

    Trade-off: stages running at logical chi < ``max(chi)`` contract
    ``max(chi)``-shaped envs (zeros in the unused rows), paying more
    FLOPs per CTM iteration than a per-stage cold-start would.  The
    recompile cost this avoids (issue #453) dominates in practice.

    Reference: Zhang, Yang & Corboz, arXiv:2505.00494 (2025).

    Args:
        hamiltonian_gate: 2-site Hamiltonian of shape ``(d, d, d, d)``.
        A_init:           Initial site tensor(s) or ``None``.
        config:           Base ``iPEPSConfig``.  ``ctm.chi``,
                          ``ctm.chi_max``, ``gs_num_steps``, and
                          ``gs_chi_schedule_steps`` are overridden by the
                          shim per the schedule.
        chi_schedule:     List of ``(chi, max_steps)`` pairs, e.g.
                          ``[(8, 100), (16, 50), (32, 30)]``.  Each pair
                          says "run up to max_steps optimizer iterations
                          at logical chi = chi, then advance to the next
                          stage".

                          Three signals advance a stage at non-final
                          stages (#455):

                          - the per-stage ``max_steps`` budget is
                            exhausted;
                          - the user's ``gs_conv_criterion`` (dE,
                            grad_norm, or both) is met;
                          - the L-BFGS reset-recovery stall cap
                            ``gs_stall_recovery_retries`` is hit.

                          Unused steps from an early-exiting stage are
                          discarded (each stage's max_steps is an
                          upper bound, not a fixed quota).

                          Note: when stall-cap triggers a non-final
                          advance, the next stage starts from the
                          rolled-back ``best_params`` — fresh landscape,
                          fresh retry budget (PR #464's intent
                          preserved).

    Returns:
        Same as ``optimize_gs_ad`` at the final chi level.
    """
    from dataclasses import replace

    chi_max = max(chi for chi, _ in chi_schedule)
    total_steps = sum(n for _, n in chi_schedule)

    # #455 PR 1: pass the per-stage schedule straight through. Each
    # stage's max_steps is now a per-stage budget (was cumulative).
    # The optimizer loop tracks current_stage_idx + stage_start_step
    # and advances via _advance_chi_stage_if_due.
    ctm_cfg = replace(config.ctm, chi=chi_schedule[0][0], chi_max=chi_max)
    step_cfg = replace(
        config,
        ctm=ctm_cfg,
        gs_num_steps=total_steps,
        gs_chi_schedule_steps=list(chi_schedule),
    )

    if config.gs_verbose:
        print(
            f"[chi-ramp] unified: chi_max={chi_max}, "
            f"total_steps={total_steps}, stages={list(chi_schedule)}",
            flush=True,
        )

    return optimize_gs_ad(hamiltonian_gate, A_init, step_cfg)


def _with_ctm_warning_scope(fn):
    """Run ``fn`` inside a warn-dedupe scope and report the suppressed count (#1083)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with ctm_warning_scope() as scope:
            out = fn(*args, **kwargs)
        if scope.pending:
            _logger.info(
                "[iPEPS-AD] %d unconverged-CTM warning(s) suppressed after the "
                "last one emitted (%d in total this run)",
                scope.pending,
                scope.suppressed,
            )
        if isinstance(out, tuple) and out and isinstance(out[-1], dict):
            if "energies" in out[-1]:
                out[-1]["ctm_warnings_suppressed"] = scope.suppressed
        return out

    return wrapper


@_with_ctm_warning_scope
def optimize_gs_ad(
    hamiltonian_gate: jax.Array | Tensor,
    A_init: jax.Array | Tensor | tuple | dict | None,
    config: iPEPSConfig,
    *,
    envs_init: dict[Coord, CTMTensorEnv] | None = None,
):
    """AD-based ground state optimization of iPEPS.

    Uses automatic differentiation through the CTM fixed-point equation
    (Francuz et al. PRR 7, 013237) to compute exact gradients of the
    energy with respect to the site tensor(s), then optimizes with optax.

    Supports 1-site (``unit_cell="1x1"``), 2-site (``unit_cell="2site"``),
    and multi-site (``unit_cell=Lattice(...)``) unit cells.  A multi-site
    cell is a square lattice coloured by ``Lattice.neighbor_map``: the energy
    sums each site's right and bottom bonds, so a ``Lattice`` whose non-empty
    ``bonds`` are not exactly those pairs -- ``kagome()``, ``honeycomb()``,
    ``triangular()`` -- raises ``NotImplementedError`` (#1004).  The check
    compares bond types, so a cell that drops some copies of a bond (a brick
    wall on a 2x2 cell) passes and is optimised as the full square lattice.
    Accepts dense
    ``jax.Array`` or Tensor-protocol objects (``DenseTensor``,
    ``SymmetricTensor``).

    A charged C4v ``SymmetricTensor`` (a virtual charge q with
    ``q != dual(q)``, which ``ctm_tensor_c4v`` runs as the 2-sublattice
    state (A, negate(A)), #1211) with ``unit_cell="1x1"``, ``gs_c4v=True``
    and no ``ctm_ad_mode`` takes its own loop: implicit AD through the #1211
    sweep at the layout of its cold start, on the block data, with L-BFGS
    and the configured line search.  This path refuses
    ``gs_implicit_ad=False``, complex data, ``projector_method="qr"``, a
    ``forward_gauge`` other than ``"auto"`` or ``"bond_phase"``,
    ``ctm_conv_method="sv"``, ``projector_backward`` ``"standard"`` or
    ``"lorentzian"``, ``on_unconverged="warn"``, ``chi_ramp``,
    ``chi_auto_bump``, ``ctmrg_heuristic_increase_chi``, the
    ``gs_chi_schedule_steps`` and ``gs_ctm_*`` / ``gs_plateau_*``
    schedules, ``gs_stall_recovery="noise"``, ``gs_checkpoint_path``,
    ``gs_recipe="1x1"``, ``cg_gates``, ``fuse_virtual_legs=False``, a
    ``gs_optimizer`` other than ``"lbfgs"``, ``gs_line_search=False``,
    ``ctm_mixing > 0``, ``ctm_anderson_depth > 0`` and a ``device_mesh``
    that is not ``None``.  It does
    not apply ``gs_metric_precond``, ``gs_max_grad_norm``,
    ``gs_reject_energy_rise``, ``gs_grad_spike_ratio``, ``gs_log_interval``
    or ``gs_log_probes``, and it does not read ``adjoint_solver``,
    ``adjoint_method``, ``adjoint_chain_rule``, ``adjoint_degen_tol``,
    ``adjoint_diag_shift``, ``adjoint_arnoldi_precheck``,
    ``adjoint_arnoldi_threshold``, ``adjoint_residual_ceiling``,
    ``stationarity_tol``, ``ad_backward_method``, ``gmres_tol``,
    ``gmres_restart``, ``gmres_maxiter``, ``gmres_precondition``,
    ``ad_regularize_svd``, ``min_iter``, ``renormalize``,
    ``plateau_patience``, ``probe_max_iter`` or ``probe_conv_tol``, nor the
    settings that act only through a refused setting or on another engine
    (the ``chi_auto_bump_*`` and ``ctmrg_heuristic_increase_chi_*``
    sub-settings, ``chi_max``, ``qr_warmup_steps``, ``chi_I``,
    ``rel_floor`` and ``ctm_chunk_size``).  A charged C4v site with
    ``unit_cell="2site"`` and ``gs_c4v=True`` is refused.  See Path 4b in
    ``docs/guide/algorithms/ipeps_ad_paths.md``.

    Args:
        hamiltonian_gate: 2-site Hamiltonian of shape ``(d, d, d, d)``.
        A_init:           Initial site tensor ``(D, D, D, D, d)`` for 1-site,
                          ``(A, B)`` tuple for 2-site, ``dict[str, Tensor]``
                          for multi-site, or ``None`` for random
                          initialization.  When ``None`` and
                          ``config.su_init`` is ``True``, the tensor(s) are
                          initialized via simple update (``ipeps()``).
        config:           iPEPSConfig with AD optimization settings.
        envs_init:        A converged environment to seed the first forward
                          CTM with -- pass the output of an eager
                          ``ctm_tensor_2site`` (or
                          ``symmetric_layout_seed``) on the initial
                          tensors.  Its keys must equal the 2-site cell's,
                          ``{(0, 0), (1, 0)}``.  Under tracing the CTM
                          keeps the χ-sector layout it is given, and the
                          warm-start refresh and the line-search probes
                          pass ``eager_layout_sweeps=0`` to
                          ``python_loop_ctm_converge``, so within one
                          optimizer step the layout is frozen (the line
                          search sees one function of alpha).

                          With ``config.gs_layout_recheck=True`` (the
                          default) and a symmetric seed, every step
                          boundary after the first runs one warm,
                          layout-adapting CTM.  When it converges, certifies
                          its layout (``CTMConvergeInfo.layout_certified``)
                          and that layout differs from the cached one, the
                          run moves to the new layout and clears the
                          optimizer state and best tracking; later rollbacks
                          restore the new layout, not the seed.  The steps
                          of these changes and the layout keys are in
                          ``history["layout_changes"]``,
                          ``history["layout_change_keys"]`` and
                          ``history["layout_seed_key"]``; a return to an
                          earlier layout warns (``RuntimeWarning``).  With
                          ``gs_layout_recheck=False`` the seed's layout is
                          fixed for the whole optimisation and every
                          optimizer-level rollback restores the seed
                          (rather than cold-starting).  A dense seed has no
                          χ layout and runs no re-check.  The
                          final evaluation is cold (no ``env_init``, #899):
                          it does not start from the seed, and it adapts its
                          layout like an unseeded call (an unconverged one
                          falls back to the warm cache, see
                          ``_final_eval_use_warm``).

                          Also accepted with ``config.gs_implicit_ad=False``
                          (the explicit-AD path): it seeds that path's first
                          forward CTM the same way, it just has no special
                          coupling to the explicit backward -- the seed only
                          warm-starts the forward.

                          2-site fused only; refused (``ValueError``) with:
                          a unit cell other than ``"2site"``;
                          ``gs_c4v=True``; the split CTM
                          (``CTMConfig.fuse_virtual_legs=False``);
                          ``chi_auto_bump``; ``ctmrg_heuristic_increase_chi``;
                          a ``chi_ramp``; a χ schedule
                          (``gs_chi_schedule_steps``); a χ that does not
                          match ``CTMConfig.chi``; the root-implicit AD
                          path (``CTMConfig.ctm_ad_mode="root_implicit"`` /
                          ``"root_implicit_symmetric"``); keys other than
                          ``{(0, 0), (1, 0)}``; or an edge whose D² leg does
                          not carry the charges of the matching face of
                          ``A``'s/``B``'s double layer (a seed built for a
                          different virtual charge layout).

    Returns:
        For 1-site:    ``(A_opt, env, E_gs)``
        For 2-site:    ``((A_opt, B_opt), (env_A, env_B), E_gs)``
        For multi-site: ``(dict[str, Tensor], dict[str, CTMTensorEnv], E_gs)``

        With ``config.return_history=True`` a ``history`` dict is appended as
        the last element.  Besides ``energies``, ``step_times`` and the
        ``ctm_*`` per-step lists, it holds ``ctm_warnings_suppressed`` (int):
        how many repeated unconverged-CTM warnings ``on_unconverged="warn"``
        swallowed (one warning is kept per site and step, #1083).  On the
        charged C4v path the only ``ctm_*`` list is ``ctm_converged``, and
        the path adds the per-step lists ``forward_sweeps``,
        ``adjoint_matvecs`` and ``adjoint_residual``.

        ``history["stop_reason"]`` (str) names the exit that ended the
        loop (#1220): ``"converged"``, ``"max_steps"``,
        ``"stall_budget"``, ``"ctm_error_budget"``,
        ``"energy_rise_budget"``,
        ``"ctm_fold"`` (``gs_fold_patience``, #1219) or
        ``"chi_ceiling_bailout"``.  ``converged`` still says whether to
        trust the result; on ``ctm_ad_mode="root_implicit"`` a run whose
        test passed after a masked gradient step has
        ``stop_reason="converged"`` and ``converged=False`` (#792).
    """
    # First, ahead of the root-implicit dispatch (which refuses every Lattice
    # for its own reason) and of every warning: the multisite energy sums the
    # square-lattice bonds of neighbor_map only (#1004).
    if isinstance(config.unit_cell, Lattice):
        _refuse_non_square_lattice(config.unit_cell)
    if envs_init is not None:
        if config.unit_cell != "2site":
            raise ValueError("envs_init is supported on unit_cell='2site' only")
        if use_root_implicit_path(config):
            raise ValueError(
                "envs_init is not supported on the root-implicit AD path "
                "(config.ctm.ctm_ad_mode='root_implicit'/"
                "'root_implicit_symmetric'); use the default ctm_ad_mode for "
                "unit_cell='2site'."
            )
        if config.gs_c4v:
            # The C4v path rebuilds A and B as DenseTensor from C4v
            # coefficients, so a block-sparse seed cannot meet its first CTM
            # (PR #1051 review, finding 3).
            raise ValueError(
                "envs_init is not supported with gs_c4v=True: the C4v path "
                "rebuilds the sites as DenseTensor from C4v coefficients, "
                "which a seed built on the input tensors does not match."
            )
    if config.gs_log_interval < 1:
        raise ValueError(f"gs_log_interval must be >= 1, got {config.gs_log_interval}")
    if config.gs_num_steps < 0:
        raise ValueError(f"gs_num_steps must be >= 0, got {config.gs_num_steps}")

    # The reference-C4v sub-path has no bump logic; reject early so the user
    # gets a clear error rather than silent no-op.
    if config.ctm.chi_auto_bump and _use_reference_c4v_path(config):
        raise NotImplementedError(
            "chi_auto_bump is not supported on the reference-C4v AD path; "
            "tracked as a follow-up issue."
        )

    # Validate the implicit-AD CTM combination -- but only for configs that
    # reach the path those requirements describe.  ``svd``/``qr`` projectors,
    # phase gauge and element-wise convergence are properties of the *fused
    # fixed-point* implicit backward, not of implicit AD in general, and the
    # two engines dispatched below own their own validation: the root-implicit
    # path runs ``validate_root_implicit_config`` and reads none of these three
    # knobs, while the C4v-reference sweep's natural projector is the isometric
    # ``"eigh"`` this check rejected outright.
    #
    # That rejection was a false one, not a guard doing its job: on a C4v state
    # the enlarged corner is symmetric, so Fishman's two projectors coincide
    # (‖P_1 - P_2‖ ~ 3e-15) and eigh / qr / svd converge to the same energy to
    # 12 digits.  The check was refusing a configuration it had no claim over.
    #
    # No silent gauge promotion either way -- explicit user choices are
    # preserved on every path.  See
    # docs/plans/2026-04-13-multisite-c4v-reference-ad-plan.md Task 8.
    # The charged C4v loop checks its own settings (spec 2) and accepts the
    # "eigh" projector that this check refuses.
    if not (
        use_root_implicit_path(config)
        or _use_reference_c4v_path(config)
        or use_charged_c4v_path(config, A_init)
    ):
        config = _resolve_projector_backward(config)

    # Checkpointing is wired for the 2-site, 1-site (incl. coarse-grained
    # cg_gates) and generic Lattice multisite (#1245) paths.  The dense
    # C4v-reference path (_optimize_gs_ad_tensor_reference_c4v) and the
    # charged C4v path are NOT wired — block them explicitly so
    # gs_checkpoint_path is never silently ignored (#497).
    if config.gs_checkpoint_path is not None and (
        _use_reference_c4v_path(config) or use_charged_c4v_path(config, A_init)
    ):
        raise NotImplementedError(
            "iPEPSConfig.gs_checkpoint_path is not yet supported for the dense "
            "C4v-reference path; use unit_cell='2site', '1x1' "
            "(non-C4v-reference, incl. cg_gates) or a Lattice unit cell. "
            "C4v-reference checkpoint wiring is a follow-up (#497). "
            "The charged C4v path (spec 2) is not wired either."
        )

    # gs_recipe='1x1' is wired end-to-end only on the single-site split-CTM
    # path (fuse_virtual_legs=False), whose forwards all thread the recipe.
    # Every fused path packs its warm-start, line-search probe, and final
    # evaluation through ctm_converge_kwargs, which deliberately does not
    # forward recipe (#938): accepting '1x1' there descends a 1x1 gradient
    # and then reports an energy measured on a 2x2 environment -- an
    # internally inconsistent, mislabelled experiment (the same
    # accept-then-silently-run-2x2 class #755 closed for one branch).
    # The c4v_reference and root-implicit engines are the same class with a
    # different mechanism: they read no recipe at all, so '1x1' would be
    # silently ignored even with fuse_virtual_legs=False (Codex on #972).
    # So are the non-single-site cells (Codex round 4): the 2-site split
    # branch rejects '1x1' at loss build but its zero-step _eval_fresh path
    # measures 2x2 without ever building the loss, and the multisite Lattice
    # loss threads gs_recipe while its env-cache/forward evals go through
    # ctm_converge_kwargs, which drops it. Only unit_cell='1x1' threads the
    # recipe end to end.
    # Refuse rather than thread: threading would make nine forwards
    # genuinely non-convergent, since '1x1' reaches no fixed point (#911).
    _reject_mislabelled_1x1(config)
    _refuse_sign_free_fermionic(hamiltonian_gate, A_init, config)
    config = _drop_metric_precond_for_fermions(hamiltonian_gate, A_init, config)

    # Root implicit AD (#715).  Placed ahead of the unit-cell branches because
    # the variant (dense 1x1 vs dense cell vs symmetric) is selected from the
    # unit cell *inside* that dispatcher, and its own validator decides what it
    # can honour -- routing through the ordinary branches first would apply
    # warm-start machinery the entry points cannot use.
    if use_root_implicit_path(config):
        from tenax.algorithms.ipeps_optimize_root_implicit import (
            optimize_gs_ad_root_implicit,
        )

        return optimize_gs_ad_root_implicit(hamiltonian_gate, A_init, config)

    if isinstance(config.unit_cell, Lattice):
        return _optimize_gs_ad_multisite(hamiltonian_gate, A_init, config)

    if config.unit_cell == "2site":
        _refuse_charged_c4v_2site(A_init, config)
        return _optimize_gs_ad_2site(
            hamiltonian_gate, A_init, config, envs_init=envs_init
        )
    if _use_reference_c4v_path(config):
        return _optimize_gs_ad_tensor_reference_c4v(hamiltonian_gate, A_init, config)
    if use_charged_c4v_path(config, A_init):
        # A charged C4v SymmetricTensor (spec 2): implicit AD through the #1211
        # 2-sublattice sweep on the block data, with no densification.
        from tenax.algorithms.ipeps_optimize_c4v_charged import (
            optimize_gs_ad_c4v_charged,
        )

        return optimize_gs_ad_c4v_charged(hamiltonian_gate, A_init, config)

    # CG-with-map_fn: optimizer params are a tuple of raw site arrays.
    # The user can pass that tuple directly as A_init for warm-start /
    # restart; otherwise we generate it via cg_gates.init_fn here so the
    # downstream optimizer doesn't have to.  In both cases we also build a
    # contracted A_init for shape / index inference.
    cg_raw_params: tuple | None = None
    cg_with_map_fn = (
        config.cg_gates is not None
        and getattr(config.cg_gates, "map_fn", None) is not None
    )
    if cg_with_map_fn and isinstance(A_init, tuple):
        cg_raw_params = A_init
        cg_data = config.cg_gates.map_fn(*cg_raw_params)
        A_init = _wrap_as_dense_tensor(cg_data)
    elif cg_with_map_fn and A_init is not None:
        # A single Tensor / array is ambiguous: the optimizer would have to
        # invert map_fn to recover raw params, which isn't generally possible.
        # Require the user to pass the raw-params tuple instead.
        raise ValueError(
            "When cg_gates.map_fn is set, A_init must be either None "
            "(auto-init via cg_gates.init_fn) or a tuple matching "
            "cg_gates.init_fn's output (raw site tensors).  Got "
            f"{type(A_init).__name__}; pass the raw-params tuple."
        )

    # Wrap raw jax.Array as DenseTensor so we always use the Tensor-protocol path.
    if A_init is not None and not isinstance(A_init, Tensor):
        A_init = _wrap_as_dense_tensor(A_init)

    init_from_su = False
    if A_init is None:
        from tenax.algorithms.ipeps import _perturb_su_start, ipeps

        gate = (
            hamiltonian_gate.todense()
            if isinstance(hamiltonian_gate, Tensor)
            else jnp.array(hamiltonian_gate)
        )
        d_phys = gate.shape[0]
        D = config.max_bond_dim

        if config.su_init:
            _, (A_su, _B_su), _ = ipeps(gate, None, config, compute_energy=False)
            if config.su_engine == "rewrite":
                # Off the near-symmetric SU state (#1314).
                (A_su,) = _perturb_su_start((A_su,))
            A_init = A_su
            init_from_su = True
        elif cg_with_map_fn and config.cg_gates.init_fn is not None:
            key = jax.random.PRNGKey(0)
            cg_raw_params = config.cg_gates.init_fn(D, key)
            cg_data = config.cg_gates.map_fn(*cg_raw_params)
            A_init = _wrap_as_dense_tensor(cg_data)
        else:
            key = jax.random.PRNGKey(0)
            k1, k2 = jax.random.split(key)
            A_data = jax.random.normal(
                k1, (D, D, D, D, d_phys)
            ) + 1j * jax.random.normal(k2, (D, D, D, D, d_phys))
            A_init = _wrap_as_dense_tensor(A_data)

    return _optimize_gs_ad_tensor(
        hamiltonian_gate,
        A_init,
        config,
        _cg_raw_params=cg_raw_params,
        _init_from_su=init_from_su,
    )


def _use_reference_c4v_path(config: iPEPSConfig) -> bool:
    """Compatibility wrapper around the shared AD policy helper."""
    return use_reference_c4v_path(config)


def _refuse_sign_free_fermionic(hamiltonian_gate, A_init, config: iPEPSConfig) -> None:
    """Refuse fermionic input on a path that would drop its signs (#1059).

    Grading lives in the tensor type: a fermionic ``SymmetricTensor`` made
    dense, or contracted next to non-fermionic sites, falls silently to
    hard-core-boson semantics, and the run optimises (and reports) the
    boson model.  Two such paths:

    - ``gs_c4v=True`` (#1059 finding 2): the 1-site and 2-site C4v branches
      rebuild the site from a dense C4v basis and make the gate dense.
    - A fermionic gate with sites that are not fermionic, including
      ``A_init=None``, which builds a random dense site (or a simple-update
      one from the dense gate).

    Every ``ctm_ad_mode`` root-implicit engine (finding 3) is refused by its
    own entry point, ``optimize_gs_ad_root_implicit``.  ``optimize_fpeps_ad``
    reaches this helper through ``optimize_gs_ad``.
    """
    from tenax.algorithms._ctm_graded import is_fermionic, site_tensors_of

    sites = site_tensors_of(A_init)
    fermionic_sites = [is_fermionic(t) for t in sites]
    fermionic = is_fermionic(hamiltonian_gate) or any(fermionic_sites)
    if not fermionic:
        return
    if config.gs_c4v:
        raise NotImplementedError(
            "gs_c4v=True is not supported for fermionic tensors (#1059): the "
            "C4v path rebuilds the site from a dense C4v basis and makes the "
            "gate dense, which drops the fermionic signs and optimises the "
            "hard-core-boson model. Use gs_c4v=False."
        )
    if is_fermionic(hamiltonian_gate) and not (sites and all(fermionic_sites)):
        raise NotImplementedError(
            "A fermionic gate needs fermionic site tensors (#1059): with "
            + (
                "A_init=None the optimizer builds a dense site"
                if not sites
                else "a non-fermionic site the contractions carry no signs"
            )
            + ", and the run optimises the hard-core-boson model. Pass "
            "FermionParity SymmetricTensors as A_init (optimize_fpeps_ad "
            "builds them from an FPEPSConfig)."
        )


def _resumed_params_are_fermionic(config: iPEPSConfig) -> bool:
    """True if ``gs_resume`` will restore fermionic tensors.

    A resume restores ``params`` from the checkpoint, not from ``A_init``,
    so a run with a dense gate and ``A_init=None`` can still optimize
    fermionic tensors.
    """
    from tenax.algorithms._checkpoint import checkpoint_exists, load_checkpoint
    from tenax.algorithms._ctm_graded import is_fermionic

    if not config.gs_resume or not checkpoint_exists(config.gs_checkpoint_path):
        return False
    bundle = load_checkpoint(config.gs_checkpoint_path)
    leaves = jax.tree_util.tree_leaves(
        (bundle.get("params"), bundle.get("best_params")),
        is_leaf=lambda x: isinstance(x, SymmetricTensor),
    )
    return any(is_fermionic(t) for t in leaves)


def _drop_metric_precond_for_fermions(
    hamiltonian_gate, A_init, config: iPEPSConfig
) -> iPEPSConfig:
    """Turn off metric preconditioning for fermionic input, with a warning.

    The metric's norm matrix (``_metric_precond``) is built with the
    sign-free contractor and ``.todense()``, so on fermionic tensors it is
    the hard-core-boson metric (#1059 finding 27).  The descent guard keeps
    it from changing the fixed point or the reported energy, but L-BFGS and
    CG can lose efficiency or fall back to steepest descent repeatedly.  The
    split and ``cg_gates`` map_fn paths drop it the same way.
    """
    if not config.gs_metric_precond or config.gs_optimizer.lower() not in (
        "lbfgs",
        "cg",
    ):
        return config
    from tenax.algorithms._ctm_graded import is_fermionic, site_tensors_of

    if not (
        is_fermionic(hamiltonian_gate)
        or any(is_fermionic(t) for t in site_tensors_of(A_init))
        or _resumed_params_are_fermionic(config)
    ):
        return config
    import warnings
    from dataclasses import replace

    warnings.warn(
        "gs_metric_precond=True is not supported for fermionic tensors "
        "(#1059): the metric's norm matrix is built without fermionic signs. "
        "Falling back to non-preconditioned optimization. Set "
        "gs_metric_precond=False to silence this.",
        stacklevel=3,
    )
    return replace(config, gs_metric_precond=False)


def _refuse_charged_c4v_2site(A_init, config) -> None:
    """Refuse a charged C4v site on the 2-site C4v path (spec 2, section 5).

    The 1x1 charged C4v ansatz is already the 2-sublattice state
    (A, negate(A)) (#1211).  With ``gs_c4v=False`` the general symmetric
    2-site path runs as before.
    """
    if not config.gs_c4v:
        return
    from tenax.algorithms._ctm_c4v_charges import _is_charged_c4v

    sites = A_init if isinstance(A_init, tuple) else (A_init,)
    if any(_is_charged_c4v(site) for site in sites):
        raise ValueError(
            "charged C4v input with unit_cell='2site' and gs_c4v=True is not "
            "supported: the 1x1 charged C4v ansatz is already the 2-sublattice "
            "state (A, negate(A)); use unit_cell='1x1'"
        )


def _reject_mislabelled_1x1(config: iPEPSConfig) -> None:
    """Refuse gs_recipe='1x1' everywhere it is not threaded end to end (#938).

    Called by ``optimize_gs_ad``, which ``optimize_fpeps_ad`` also goes
    through (#1059; before that it called ``_optimize_gs_ad_tensor`` directly
    and ran this check itself, Codex round 5 on #972). See the call site in
    ``optimize_gs_ad`` for the per-path inventory of where the recipe gets
    dropped."""
    if config.gs_recipe == "1x1" and (
        config.ctm.fuse_virtual_legs
        or config.unit_cell != "1x1"
        or _use_reference_c4v_path(config)
        or use_root_implicit_path(config)
    ):
        raise ValueError(
            "gs_recipe='1x1' is only supported with fuse_virtual_legs=False, "
            "unit_cell='1x1', and no ctm_ad_mode engine override (the "
            "single-site split-CTM path). Every other configuration runs or "
            "measures on recipe='2x2' somewhere (#938) -- fused warm-starts, "
            "line-search probes and final evaluations, the 2-site zero-step "
            "evaluation, and the multisite env cache all drop the recipe, "
            "while the c4v_reference and root-implicit engines read no "
            "recipe at all -- so a '1x1' run would mislabel a 2x2 result or "
            "descend a gradient inconsistent with the energy it reports. Set "
            "gs_recipe='2x2', or use the single-site split path -- and note "
            "that recipe='1x1' is deprecated and reaches no CTM fixed point "
            "for D > 1 (#911)."
        )


def _optimize_gs_ad_tensor_reference_c4v(
    hamiltonian_gate: jax.Array | Tensor,
    A_init: jax.Array | Tensor | None,
    config: iPEPSConfig,
):
    """Reference-mode dense C4v path with implicit-AD CTM backward."""
    if config.return_history:
        raise NotImplementedError(
            "return_history is currently only supported for unit_cell='1x1' "
            "(non-C4v-reference) and unit_cell='2site'."
        )
    _warn_implicit_ad_variational_caveat(config, path="1-site dense C4v reference")
    import optax

    from tenax.algorithms._ctm_tensor import compute_energy_ctm_tensor
    from tenax.algorithms._ctm_tensor_c4v import _c4v_to_full_env
    from tenax.algorithms._ctm_tensor_c4v_reference_ad import (
        ctm_tensor_c4v_reference_converge_reduced,
        ctm_tensor_c4v_reference_fixed_point,
    )
    from tenax.algorithms.ad_utils import CTMRGGradientError
    from tenax.algorithms.ipeps import (
        _perturb_su_start,
        build_c4v_basis,
        c4v_coeffs_from_tensor,
        c4v_tensor_from_coeffs,
        ipeps,
    )

    gate = (
        hamiltonian_gate.todense()
        if isinstance(hamiltonian_gate, Tensor)
        else jnp.array(hamiltonian_gate)
    )
    d_phys = gate.shape[0]
    D = config.max_bond_dim

    if A_init is not None and not isinstance(A_init, Tensor):
        A = _wrap_as_dense_tensor(A_init)
    elif A_init is None:
        if config.su_init:
            _, (A_su, _), _ = ipeps(gate, None, config, compute_energy=False)
            if config.su_engine == "rewrite":
                # Off the near-symmetric SU state (#1314).
                (A_su,) = _perturb_su_start((A_su,))
            A = A_su
        else:
            key = jax.random.PRNGKey(0)
            k1, k2 = jax.random.split(key)
            A_data = jax.random.normal(
                k1, (D, D, D, D, d_phys)
            ) + 1j * jax.random.normal(k2, (D, D, D, D, d_phys))
            A = _wrap_as_dense_tensor(A_data)
    else:
        A = A_init

    if not isinstance(A, DenseTensor):
        raise TypeError(
            "ctm_ad_mode='c4v_reference' currently supports DenseTensor inputs only."
        )

    A = A * (1.0 / (A.norm() + 1e-10))
    # Enforce C4v by projecting to the C4v basis and reconstructing.
    D_bond = A.todense().shape[0]
    d_loc = A.todense().shape[-1]
    tensor_shape = (D_bond, D_bond, D_bond, D_bond, d_loc)
    c4v_basis = jnp.array(build_c4v_basis(D_bond, d_loc))
    coeffs = c4v_coeffs_from_tensor(A.todense(), c4v_basis)
    A_c4v = c4v_tensor_from_coeffs(coeffs, c4v_basis, tensor_shape)
    A = DenseTensor(
        A_c4v / (jnp.linalg.norm(A_c4v) + 1e-10),
        A.indices,
    )

    from dataclasses import replace as _replace

    ctm_cfg = config.ctm
    if config.gs_projector_method is not None:
        ctm_cfg = _replace(ctm_cfg, projector_method=config.gs_projector_method)

    if config.gs_num_steps == 0:
        env, _meta = ctm_tensor_c4v_reference_fixed_point(A, ctm_cfg)
        E0 = float(compute_energy_ctm_tensor(A, env, gate, d_phys))
        return A, env, E0

    optimizer = _build_optimizer(config)
    use_cg = optimizer is None
    params = A.todense()
    opt_state = None if optimizer is None else optimizer.init(params)
    best_energy = float("inf")
    best_params = params
    prev_energy = float("inf")

    def _project_c4v_and_normalize(A_data: jax.Array) -> jax.Array:
        coeffs = c4v_coeffs_from_tensor(A_data, c4v_basis)
        A_proj = c4v_tensor_from_coeffs(coeffs, c4v_basis, tensor_shape)
        return A_proj / (jnp.linalg.norm(A_proj) + 1e-10)

    def _loss_fn(A_data):
        A_proj = _project_c4v_and_normalize(A_data)
        A_tensor = DenseTensor(A_proj, A.indices)
        C, T = ctm_tensor_c4v_reference_converge_reduced(A_tensor, ctm_cfg)
        env = _c4v_to_full_env(C, T)
        energy = compute_energy_ctm_tensor(A_tensor, env, gate, d_phys)
        return energy, (env, A_tensor)

    # No stall recovery on this path: the guard is skip-and-continue.
    _su_guard = _su_start_guard_armed(A_init is None and config.su_init, 0)
    for _step in range(config.gs_num_steps):
        try:
            (energy_val, _aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                params
            )
        except CTMRGGradientError as exc:
            _logger.warning(
                "[iPEPS-AD] Arnoldi precheck: rho(J^T) = %.4f >= 1 at step %d — "
                "skipping step (c4v_reference)",
                exc.spectral_radius,
                _step,
            )
            if config.gs_verbose:
                print(
                    f"[iPEPS-AD:c4v_reference] step {_step + 1}/{config.gs_num_steps} "
                    f"rho(J^T)={exc.spectral_radius:.4f} — skipping",
                    flush=True,
                )
            continue
        # Count before masking: the masked gradient is what keeps the run
        # alive, and it is also a false stationarity signal -- an all-NaN
        # gradient masks to norm exactly 0.0 (fires ``grad_norm`` on this
        # step) and to a no-op update (fires ``dE`` on the next).  Same
        # guard as ``ipeps_optimize_root_implicit`` (#812).
        n_nonfinite = int(jnp.sum(~jnp.isfinite(grads)))
        grads = jnp.where(jnp.isfinite(grads), grads, 0.0)
        grads = _euclidean_grads(grads)
        E = float(energy_val)

        # Score / convergence-check on the *pre-step* params.  ``energy_val``
        # and ``grads`` describe ``params`` before the optimizer update, so
        # ``best_params`` and the convergence break must use that snapshot —
        # not the post-update value.  The 1-site / 2-site / multisite
        # dispatchers check before stepping for the same reason (codex
        # follow-up on PR #449 / #451).
        if _should_accept_best(
            current_best=best_energy,
            candidate=E,
            floor=getattr(config, "gs_energy_floor", None),
        ):
            best_energy = E
            best_params = params

        # Outer convergence (issue #448).  Mirrors the other dispatchers
        # so ``gs_conv_criterion`` and ``gs_conv_tol`` are honoured on the
        # reference-C4v path too — until this commit they were silently
        # ignored and every run consumed ``gs_num_steps``.  Grad-norm is
        # computed only when the chosen criterion needs it.
        delta_energy = abs(E - prev_energy)
        prev_energy = E
        grad_norm_val = (
            _grad_l2_norm(grads)
            if config.gs_conv_criterion in ("grad_norm", "both")
            else None
        )
        _skip_conv, _su_guard = _su_guard, False
        if n_nonfinite:
            prev_energy = float("inf")
        elif not _skip_conv and _converged_outer(config, delta_energy, grad_norm_val):
            if config.gs_verbose:
                _log_ad_converged(
                    "c4v_reference",
                    _step,
                    delta_energy,
                    config.gs_conv_tol,
                    grad_norm=grad_norm_val,
                    grad_norm_tol=config.gs_grad_norm_tol,
                    criterion=config.gs_conv_criterion,
                )
            break

        if use_cg:
            params = _normalize_params(params - config.gs_learning_rate * grads)
        else:
            assert optimizer is not None
            if config.gs_optimizer.lower() == "lbfgs":
                updates, opt_state = optimizer.update(
                    grads,
                    opt_state,
                    params,
                    value=energy_val,
                    grad=grads,
                    value_fn=lambda p: _loss_fn(p)[0],
                )
            else:
                updates, opt_state = optimizer.update(grads, opt_state, params)
            params = _normalize_params(optax.apply_updates(params, updates))

    final_energy, (final_env, final_A) = _loss_fn(best_params)
    return final_A, final_env, float(final_energy)


def _log_ad_compile_notice(config) -> None:
    """Emit a one-time, verbose-gated notice before the first gradient step.

    Step 1 traces and XLA-compiles the CTM backward.  For block-sparse
    (symmetric / fermionic) site tensors this trace+compile scales with the
    number of charge blocks and can take minutes at larger ``D``/``chi`` —
    a *one-time* cost per optimizer run (the implicit-AD backward is cached
    across steps).  Without this notice the first step looks like a silent
    hang, which is exactly how issue #565 was reported.  The underlying
    compile-time scaling is tracked in issue #566.
    """
    if config.gs_verbose:
        print(
            "[iPEPS-AD] Tracing + compiling the CTM backward for step 1 "
            "(one-time per run). For block-sparse symmetric/fermionic "
            "tensors this scales with charge-block count and can take "
            "minutes at larger D/chi — see issue #566.",
            flush=True,
        )


def _optimize_gs_ad_tensor(
    hamiltonian_gate: jax.Array,
    A_init: Tensor,
    config: iPEPSConfig,
    *,
    _cg_raw_params: tuple | None = None,
    _init_from_su: bool = False,
):
    """AD-based ground state optimization for Tensor-protocol iPEPS (1-site).

    Uses ``ctm_tensor_converge`` with implicit differentiation through
    the standard Tensor-protocol CTM.

    Private kwargs:
        _cg_raw_params: Initial raw site-tensor tuple for CG-with-map_fn
            warm-start.  When provided, used in place of ``cg_gates.init_fn``;
            ``optimize_gs_ad`` forwards a tuple ``A_init`` (or its own
            init_fn output) here so the user's starting state is honored.
    """
    # #973: drop any previous run's adjoint seed before this run's first
    # gradient -- see invalidate_implicit_ad_warm_start's docstring.
    invalidate_implicit_ad_warm_start(run_start=True)
    config = _normalize_stall_recovery(config, unit_cell="1x1")
    _warn_implicit_ad_variational_caveat(config, path="1-site Tensor-protocol")
    import optax

    import tenax.algorithms._ctm_energy_ad as _cea
    from tenax.algorithms._checkpoint import (
        _config_to_dict,
        cg_gates_fingerprint,
        checkpoint_exists,
        gate_fingerprint,
        load_checkpoint,
        save_checkpoint,
        validate_config,
    )
    from tenax.algorithms._ctm_convergence_policy import CTMNotConvergedError
    from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
    from tenax.algorithms._ctm_tensor import compute_energy_ctm_tensor
    from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
    from tenax.algorithms._split_ctm_energy_ad import converge_split_env
    from tenax.algorithms._split_ctm_tensor_energy import (
        compute_energy_split_ctm_tensor,
    )
    from tenax.algorithms.ad_utils import CTMRGGradientError
    from tenax.algorithms.ipeps_ad_policy import (
        ctm_converge_kwargs,
        make_ctm_energy_fn,
        validate_split_ctm_config,
    )

    cg_gates = config.cg_gates
    _use_cg = cg_gates is not None
    if _use_cg:
        from tenax.algorithms.coarse_grain import compute_energy_cg

        _cg_d_eff = int(cg_gates.h_intra.shape[0])
        _cg_map_fn = cg_gates.map_fn
        _cg_init_fn = cg_gates.init_fn
    else:
        compute_energy_cg = None
        _cg_d_eff = None
        _cg_map_fn = None
        _cg_init_fn = None

    gate = (
        hamiltonian_gate.todense()
        if isinstance(hamiltonian_gate, Tensor)
        else jnp.array(hamiltonian_gate)
    )
    d_phys = gate.shape[0]

    A = A_init
    A = A * (1.0 / (A.norm() + 1e-10))

    # Apply AD policy overrides (projector method + explicit-AD gauge promotion)
    # in one place so 1-site and 2-site paths stay consistent.
    ctm_cfg = build_ad_ctm_config(config)

    use_c4v = config.gs_c4v
    if use_c4v:
        from tenax.algorithms.ipeps import (
            build_c4v_basis,
            c4v_coeffs_from_tensor,
            c4v_tensor_from_coeffs,
        )

        D_bond = A.todense().shape[0]
        d_loc = A.todense().shape[-1]
        tensor_shape = (D_bond, D_bond, D_bond, D_bond, d_loc)
        c4v_basis = jnp.array(build_c4v_basis(D_bond, d_loc))
        # Project initial tensor into C4v subspace
        c4v_coeffs = c4v_coeffs_from_tensor(A.todense(), c4v_basis)
        A_sym_data = c4v_tensor_from_coeffs(c4v_coeffs, c4v_basis, tensor_shape)
        A = DenseTensor(A_sym_data, A.indices)
    else:
        c4v_basis = None
        c4v_coeffs = None
        tensor_shape = None

    # Env warm-start cache — replaces flat env_leaves threading.
    _env_cache: dict[str, dict] = {}

    # Split-CTM (fuse_virtual_legs=False) single-site path (#463 Phase 2).
    # Routes the AD energy AND the forward-only CTMs (warm-start, line-search
    # probe, final-env eval) through the split χ²·D⁴ forward so the memory win
    # is real and the line-search φ(α)/dφ(α) stay consistent.  Only the
    # simplest stable config is supported; reject the fused-env-coupled
    # accelerators (bump, ramp, schedules, metric, cg) up front rather than
    # silently feeding a SplitCTMTensorEnv to fused-only machinery.
    use_split = not ctm_cfg.fuse_virtual_legs
    if use_split:
        # Shared single source of truth for the CTMConfig-level rejects
        # (recipe + the three χ-changing knobs); see validate_split_ctm_config.
        # ``single_site=True`` narrows the recipe to '1x1' here rather than only
        # inside the loss (#726): with gs_num_steps=0, or a resumed checkpoint
        # already at the final step, the loss never runs and the final
        # ``_eval_fresh`` -> ``_split_forward`` would otherwise still return the
        # 1x1 chi-independent energy under the default gs_recipe='2x2'.
        validate_split_ctm_config(ctm_cfg, config.gs_recipe, single_site=True)
        # iPEPSConfig-level rejects the shared helper can't see.
        if _use_cg:
            raise NotImplementedError(
                "fuse_virtual_legs=False (split CTM) does not support cg_gates; "
                "use fuse_virtual_legs=True."
            )
        if (
            config.gs_ctm_conv_tol_schedule is not None
            or config.gs_ctm_max_iter_schedule is not None
            or config.gs_plateau_patience_schedule is not None
            # gs_chi_schedule_steps (set by optimize_gs_ad_chi_schedule) drives
            # _advance_chi_stage_if_due -> _apply_chi_bump -> pad_dense_env_chi,
            # which assumes a fused CTMTensorEnv and crashes on a split env.
            or config.gs_chi_schedule_steps is not None
        ):
            raise NotImplementedError(
                "CTM conv_tol/max_iter/plateau and chi (gs_chi_schedule_steps / "
                "optimize_gs_ad_chi_schedule) schedules are not supported on the "
                "split-CTM path; use fuse_virtual_legs=True."
            )

    use_explicit = not config.gs_implicit_ad
    explicit_steps = config.gs_explicit_ad_steps
    explicit_warmup = config.gs_explicit_ad_warmup
    explicit_backward_steps = config.gs_explicit_ad_backward_steps

    def _params_to_A_norm(params):
        """Convert raw optimizer params to a normalized DenseTensor."""
        if _use_cg and _cg_map_fn is not None:
            cg_data = _cg_map_fn(*params)
            cg_data = cg_data / (jnp.linalg.norm(cg_data) + 1e-10)
            return DenseTensor(cg_data, A.indices)
        if use_c4v:
            A_data = c4v_tensor_from_coeffs(params, c4v_basis, tensor_shape)
            A_norm_data = A_data / (jnp.linalg.norm(A_data) + 1e-10)
            return DenseTensor(A_norm_data, A.indices)
        return params * (1.0 / (params.norm() + 1e-10))

    if _use_cg:
        # Without map_fn/init_fn, which the energy never reads, so the
        # callback below is keyed by value (#1049).
        _cg_energy_gates = cg_gates._energy_gates()

        def _cg_energy_callable(site_tensors, envs, _gate):
            """energy_fn closure for ctm_energy_explicit/implicit (CG path)."""
            A_norm = site_tensors[(0, 0)]
            return compute_energy_cg(A_norm, envs[(0, 0)], _cg_energy_gates, _cg_d_eff)

        # #1049: keyed by value, so a new optimize_gs_ad call reuses the compiled
        # backward.  Lists exactly what the closure captures.
        declare_cache_key(_cg_energy_callable, _cg_energy_gates, _cg_d_eff)
        _energy_fn_kw = _cg_energy_callable
    else:
        _energy_fn_kw = None

    _ctm_energy_fn = make_ctm_energy_fn(
        neighbors=SINGLE_SITE_NEIGHBORS,
        gate=gate,
        # Resolved live so gs_ctm_conv_tol_schedule rebindings of
        # ``ctm_cfg`` propagate to the AD loss closure (codex P1, #382).
        get_ctm_cfg=lambda: ctm_cfg,
        env_cache=_env_cache,
        use_explicit=use_explicit,
        explicit_warmup=explicit_warmup,
        explicit_steps=explicit_steps,
        explicit_backward_steps=explicit_backward_steps,
        energy_fn=_energy_fn_kw,
        recipe=config.gs_recipe,
    )

    def loss_fn(params):
        A_norm = _params_to_A_norm(params)
        site_tensors = {(0, 0): A_norm}
        energy = _ctm_energy_fn(site_tensors)
        return energy

    def _split_env_seed(envs_dict):
        """Extract the single-site SplitCTMTensorEnv seed from a cache dict."""
        return envs_dict.get((0, 0)) if envs_dict else None

    def _split_forward(A_norm, env_init=None):
        """Forward-only gauge-fixed split-CTM converge (warm-start/probe/final).

        Reads ``ctm_cfg`` live so any in-loop rebinding is honored (schedules
        are rejected on the split path, so it is effectively static here).
        Lands on the same fixed point the implicit-AD loss differentiates.
        *env_init* (a ``SplitCTMTensorEnv``) warm-starts the forward; the seed
        is gradient-free so it only speeds convergence.
        """
        return converge_split_env(
            A_norm,
            chi=ctm_cfg.chi,
            max_iter=ctm_cfg.max_iter,
            conv_tol=ctm_cfg.conv_tol,
            chi_I=ctm_cfg.chi_I,
            renormalize=ctm_cfg.renormalize,
            min_iter=ctm_cfg.min_iter,
            env_init=env_init,
            recipe=config.gs_recipe,
        )

    def _update_env_cache(params):
        """Re-run forward CTM (no grad) to warm-start next step."""
        A_norm = _params_to_A_norm(params)
        if use_split:
            # χ²·D⁴ split forward — no fused double layer is ever built.
            # eps_T is unused (auto-bump is rejected on the split path).
            seed = _split_env_seed(_env_cache.get("envs"))
            _env_cache["envs"] = {(0, 0): _split_forward(A_norm, env_init=seed)}
            _env_cache["max_truncation_error"] = 0.0
            return
        site_tensors = {(0, 0): A_norm}
        envs, info = python_loop_ctm_converge(
            site_tensors,
            SINGLE_SITE_NEIGHBORS,
            **ctm_converge_kwargs(ctm_cfg, env_init=_env_cache.get("envs", None)),
        )
        _refresh_env_cache(_env_cache, envs, info, ctm_cfg, params)
        # ``info.max_truncation_error`` comes from the JIT-compiled CTM step,
        # which sets eps_T = 0.0 for any input that is a JAX tracer during
        # JIT compilation.  For the auto-bump path we need a real eps_T from
        # a non-JIT-compiled sweep so we can compare against the threshold.
        #
        # We use the ``"eigh"`` projector for this measurement regardless of
        # the optimizer's configured projector_method: eigh builds the full
        # density matrix rho = C1g @ C1g^H + C4g @ C4g^H (shape chi*D² × chi*D²)
        # and discards chi*D² - chi eigenvalues, giving a meaningful eps_T > 0
        # whenever chi < chi_eff = D² * chi (i.e. always when D > 1).  The
        # SVD cross-product M = C1g^H @ C4g is chi×chi and retains all chi
        # singular values, so the SVD-path eps_T is identically 0.
        #
        # This measurement is NOT used for the gradient computation — it only
        # drives the bump decision, so the projector choice here does not
        # affect optimization accuracy.
        if ctm_cfg.chi_auto_bump and not _use_cg:
            from tenax.algorithms._ctm_tensor_convergence import _ctm_tensor_sweep
            from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

            a_dl = _build_double_layer_tensor(A_norm)
            _, real_eps_t = _ctm_tensor_sweep(
                envs[(0, 0)],
                a_dl,
                ctm_cfg.chi,
                ctm_cfg.renormalize,
                "eigh",  # eigh gives eps_T > 0 for chi < D²*chi; SVD always gives 0
                projector_backward="auto",
            )
            _env_cache["max_truncation_error"] = float(real_eps_t)
        else:
            _env_cache["max_truncation_error"] = float(info.max_truncation_error)

    # Metric L-BFGS preconditioning calls .todense() on grads/params (see
    # _metric_precond.py:146 and the metric branch below).  CG with map_fn
    # parameterizes the optimizer state as a tuple of raw site arrays, so the
    # metric path crashes with AttributeError.  Disable it for that case and
    # warn the user once so silent loss-of-preconditioning is visible.
    _cg_uses_tuple_params = _use_cg and _cg_map_fn is not None
    is_metric_lbfgs = (
        config.gs_metric_precond
        and config.gs_optimizer.lower() == "lbfgs"
        and not _cg_uses_tuple_params
        # Metric preconditioning builds its inner product from the fused
        # CTMTensorEnv (``env_for_metric`` below); the split path stores a
        # SplitCTMTensorEnv, so disable it there rather than feed an
        # incompatible env to the preconditioner.
        and not use_split
    )
    if (
        _cg_uses_tuple_params
        and config.gs_metric_precond
        and config.gs_optimizer.lower() == "lbfgs"
    ):
        import warnings

        warnings.warn(
            "gs_metric_precond=True is incompatible with cg_gates that "
            "supply a map_fn (params are a tuple of raw site tensors, but "
            "the metric path expects tensor-like params with .todense()). "
            "Falling back to non-preconditioned L-BFGS for this run.",
            stacklevel=3,
        )
    if (
        use_split
        and config.gs_metric_precond
        and config.gs_optimizer.lower() in ("lbfgs", "cg")
    ):
        import warnings

        warnings.warn(
            "gs_metric_precond=True is not yet supported on the split-CTM path "
            "(fuse_virtual_legs=False); the metric inner product needs the "
            "fused CTMTensorEnv. Falling back to non-preconditioned optimization.",
            stacklevel=3,
        )
    if _use_cg and _cg_map_fn is not None:
        # CG with map_fn: optimize raw site tensors, contract via map_fn in
        # _params_to_A_norm.  Use caller-supplied raw params when provided
        # (warm-start / restart); otherwise call init_fn.
        if _cg_raw_params is not None:
            params = _cg_raw_params
        elif _cg_init_fn is not None:
            params = _cg_init_fn(config.max_bond_dim, jax.random.PRNGKey(0))
        else:
            raise ValueError(
                "cg_gates.map_fn is set but neither cg_gates.init_fn nor a "
                "raw-params A_init was provided; cannot construct optimizer "
                "params."
            )
    elif use_c4v:
        params = c4v_coeffs
    else:
        params = A
    optimizer = None if is_metric_lbfgs else _build_optimizer(config)
    opt_state = optimizer.init(params) if optimizer is not None else None
    use_ls = _use_line_search(config)
    # Resolve ``gs_line_search_method`` once per dispatch (#509 / codex P2 on
    # #549).  ``ctm_cfg.chi`` can shift mid-run under legacy ``chi_ramp`` /
    # ``chi_auto_bump`` paths (deprecated by #512 but still functional), so
    # re-resolving inside the line-search step would silently flip Armijo↔HZ
    # after a bump.  Cache the initial-chi decision and keep it stable.
    line_search_method = _resolve_line_search_method(config, ctm_cfg)
    is_cg = config.gs_optimizer.lower() == "cg"

    best_energy = float("inf")
    best_params = params
    best_env_cache: dict[str, dict] = {}  # tracked for fresh-CTM warm-start (#317)
    prev_energy = float("inf")
    # Set by every rollback to best_params: the next step re-evaluates an
    # already-evaluated state, so its dE is ~0 by construction and must not
    # count toward convergence.  Only the convergence decisions consume it;
    # delta_energy itself (log, metric preconditioner) stays as measured.
    _rolled_back = False
    # gs_reject_energy_rise: (φ0, χ) of the line search that accepted the
    # current point, checked against the next converged energy.
    _rise_pending = None
    _rise_rejects = 0  # consecutive rejections
    # #1223: the α of the pending accept, and the α cap of the retry after
    # a reject (half the rejected α, halved again on each further reject;
    # None once an accept holds).  The retry then tests a nearer point.
    _rise_alpha = None
    _rise_alpha_cap = None
    prev_grad = None
    cg_direction = None
    prev_precond_grad = None  # for preconditioned CG beta
    log_interval = config.gs_log_interval
    # L-BFGS history for metric-preconditioned path
    lbfgs_history: list = []
    prev_A_flat: jnp.ndarray | None = None
    prev_grad_flat: jnp.ndarray | None = None
    # Rolling gradient-norm window for the spike guard (mirrors the 2-site
    # path; #524).  Non-variational drift on the implicit-AD path shows up as
    # a >Nx gradient blowup; rolling back the step before the line search both
    # protects best-state tracking and avoids the line search thrashing on the
    # exploded gradient.  Off unless ``gs_grad_spike_ratio`` is set.
    recent_gnorms: list[float] = []

    from tenax.algorithms.ad_utils import (
        _wrap_tensor,
    )

    _plog = _ProbeLog("1site-tensor", config.gs_log_probes)

    def loss_fn_fwd(p):
        """Forward-only loss for line search — warm-starts CTM from env cache."""
        A_norm = _params_to_A_norm(p)
        if use_split:
            # Same gauge-fixed split forward + split energy as the AD loss, so
            # φ(α) (this probe) and dφ/dα (the implicit-AD gradient) agree.
            seed = _split_env_seed(_env_cache.get("envs"))
            env = _split_forward(A_norm, env_init=seed)
            _env_cache["envs"] = {(0, 0): env}
            E_split = float(compute_energy_split_ctm_tensor(A_norm, env, gate))
            _plog.log("phi", E_split, seed)
            return E_split
        site_tensors = {(0, 0): A_norm}
        _seed_env = _env_cache.get("envs", None)
        envs, info = python_loop_ctm_converge(
            site_tensors,
            SINGLE_SITE_NEIGHBORS,
            **ctm_converge_kwargs(
                ctm_cfg,
                env_init=_seed_env,
                for_probe=True,
            ),
        )
        if _site3_reject(info, ctm_cfg):
            _plog.log_phi(float("inf"), _seed_env, info)
            return float("inf")
        # Issue #502: share the just-converged env with the subsequent
        # ``_dphi(α)`` call (and any nearby ``_phi(α')`` probe).  The
        # implicit-AD ``loss_fn`` warm-starts from the same ``_env_cache``
        # dict, so this turns the second CTM converge at the same α into
        # an effectively-no-op warm restart.  The line-search end-of-step
        # ``_update_env_cache(params)`` overwrites this with the
        # accepted-step env, so intermediate writes never persist past
        # the L-BFGS step boundary.
        _env_cache["envs"] = envs
        if _use_cg:
            E_probe = float(
                compute_energy_cg(A_norm, envs[(0, 0)], cg_gates, _cg_d_eff)
            )
        else:
            E_probe = float(
                compute_energy_ctm_tensor(A_norm, envs[(0, 0)], gate, d_phys)
            )
        _plog.log_phi(E_probe, _seed_env, info)
        return E_probe

    stall_count = 0  # noise recovery: consecutive line search failures
    # HZ dφ evaluation carried into the next step (see _AcceptedProbeEval).
    # Line searches in a row parked at a CTM fold (#1219).
    _fold = _FoldWatch(config.gs_fold_patience)
    _ls_eval = _AcceptedProbeEval(
        enabled=config.gs_implicit_ad,
        check_policy=True,
        check_adjoint=not use_split,
        explicit_verdict=not use_split,  # #1084
    )
    current_stage_idx = 0
    stage_start_step = 0

    # Optional trajectory capture (config.return_history).  Always allocated
    # but only populated/returned when the flag is set, so there is no
    # extra wall-clock cost when the flag is False (only the bool check
    # below is added per step).
    _history_energies: list[float] = []
    _history_step_times: list[float] = []
    _jit_compile_time: float = 0.0
    _first_step = True
    _converged = False
    # Why the loop ended, for the history (#1220): each exit sets its own.
    _stop_reason = "max_steps"
    # Site 1 of #1059: per-step gradient-forward convergence verdicts.
    _hist_ctm_converged: list[bool] = []
    _hist_ctm_sv_diff: list[float] = []
    _hist_ctm_mult: list = []
    _hist_ctm_stationarity: list[float] = []
    # The fused forward writes ``forward_converged``, implicit or explicit
    # AD (#1084); the split paths do not, so skip the check (and the pop)
    # there.  Only the implicit backward records an adjoint residual (#1004).
    _site1_check = not use_split
    _adjoint_check = config.gs_implicit_ad and not use_split

    def _restore_best_env():
        """Reset for CTMNotConvergedError: restore the best env when it is
        certified converged at ``best_params`` and its chi matches; otherwise
        clear it (#518).  A cold-start refresh caches an unconverged env, and
        the best snapshot can copy it; restoring that would reinstate the
        poisoned warm start site 2 refuses (Codex P1 on #1070)."""
        best = best_env_cache.get("envs") if best_env_cache else None
        _drop_env_cache_for_reset(_env_cache)
        if _cache_env_known_converged(
            best_env_cache, best_params
        ) and _should_restore_best_env(
            best, ctm_cfg.chi, **_restore_chi_kwargs(ctm_cfg)
        ):
            _env_cache.update(best_env_cache)

    # CTM conv_tol schedule: update ctm_cfg when tolerance changes
    _conv_tol_schedule = config.gs_ctm_conv_tol_schedule
    _current_conv_tol = ctm_cfg.conv_tol

    # CTM max_iter schedule (issue #507): same lookup contract as the
    # conv_tol schedule but caps the accepted-step CTM converge budget.
    _max_iter_schedule = config.gs_ctm_max_iter_schedule
    _current_max_iter = ctm_cfg.max_iter

    # CTM plateau-patience schedule: update ctm_cfg when patience changes.
    # Independent of the conv_tol schedule (intentionally — see
    # iPEPSConfig.gs_plateau_patience_schedule docstring on auto-tuning).
    _patience_schedule = config.gs_plateau_patience_schedule
    _current_patience = ctm_cfg.plateau_patience

    # variPEPS §2.8.2 auto-χ_E bump padding policy: for a SymmetricTensor
    # A, derive the same ``base_charges`` the projector uses so the bump
    # pads χ-leg charges to match the projector's per-sector allocation
    # rather than tiling the post-projector grouped pattern. A's bond
    # charges are fixed across optimization iterations, so we compute
    # this once outside the loop. (PR #430 codex review on
    # ``_ctm_env_pad.py``.)
    def _bump_charges_1s(site_params) -> np.ndarray | None:
        if not (ctm_cfg.chi_auto_bump or config.gs_chi_schedule_steps is not None):
            return None
        _A_init = _params_to_A_norm(site_params)
        if not isinstance(_A_init, SymmetricTensor):
            return None
        from tenax.algorithms._ctm_tensor_convergence import _get_base_charges
        from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

        return _get_base_charges(_build_double_layer_tensor(_A_init))

    _bump_base_charges = _bump_charges_1s(params)

    def _get_scheduled_conv_tol(step_idx, num_steps):
        """Look up conv_tol from schedule based on step fraction."""
        if _conv_tol_schedule is None:
            return _current_conv_tol
        frac = step_idx / max(num_steps, 1)
        tol = _conv_tol_schedule[0][1]  # default to first entry
        for threshold, t in _conv_tol_schedule:
            if frac >= threshold:
                tol = t
        return tol

    def _get_scheduled_max_iter(step_idx, num_steps):
        """Look up max_iter from schedule based on step fraction (issue #507)."""
        if _max_iter_schedule is None:
            return _current_max_iter
        frac = step_idx / max(num_steps, 1)
        mi = _max_iter_schedule[0][1]  # default to first entry
        for threshold, m in _max_iter_schedule:
            if frac >= threshold:
                mi = m
        return mi

    def _get_scheduled_plateau_patience(step_idx, num_steps):
        """Look up plateau_patience from schedule based on step fraction."""
        if _patience_schedule is None:
            return _current_patience
        frac = step_idx / max(num_steps, 1)
        patience = _patience_schedule[0][1]
        for threshold, p in _patience_schedule:
            if frac >= threshold:
                patience = p
        return patience

    _gate_fp = (
        gate_fingerprint(gate)
        if (config.gs_checkpoint_path is not None and gate is not None)
        else None
    )
    _cg_fp = (
        cg_gates_fingerprint(config.cg_gates)
        if (config.gs_checkpoint_path is not None and config.cg_gates is not None)
        else None
    )

    # ---- Checkpoint resume ----------------------------------------
    # When gs_resume=True and a checkpoint exists at gs_checkpoint_path,
    # restore optimizer state and pick up at step ``saved_step + 1``.
    # All other branches keep the fresh-init values set above.  These
    # statements reassign function locals (params, ctm_cfg, _env_cache
    # contents, ...) at function scope, so plain assignment is correct.
    start_step = 0
    if config.gs_resume:
        # Fail fast on a typo'd / deleted / never-written checkpoint
        # path rather than silently falling through to fresh init.
        if not checkpoint_exists(config.gs_checkpoint_path):
            raise FileNotFoundError(
                f"gs_resume=True but no checkpoint found at "
                f"{config.gs_checkpoint_path!r} (looked for 'ckpt.last.pkl'). "
                f"Either point gs_checkpoint_path at the directory of a prior "
                f"run, or set gs_resume=False to start fresh."
            )
        bundle = load_checkpoint(config.gs_checkpoint_path)
        validate_config(bundle.get("config", {}), config)

        saved_fp = bundle.get("hamiltonian_fingerprint")
        if saved_fp is not None and tuple(saved_fp) != _gate_fp:
            raise ValueError(
                "Cannot resume: the hamiltonian gate has changed since the "
                "checkpoint was written.\n"
                f"  saved fingerprint:   {tuple(saved_fp)!r}\n"
                f"  current fingerprint: {_gate_fp!r}\n"
                "If this is intentional, start a fresh run."
            )

        # Full inequality (not `is not None and ...`): a plain checkpoint
        # (saved_cg_fp is None) resumed with cg_gates set, or vice versa, or a
        # changed parameterization mode, are ALL fatal mismatches — restoring a
        # param tree that doesn't match the live (CG vs plain) path would crash
        # or silently run with incompatible dims.
        saved_cg_fp = bundle.get("cg_gates_fingerprint")
        if saved_cg_fp != _cg_fp:
            raise ValueError(
                "Cannot resume: the coarse-grained cg_gates (or parameterization "
                "mode / plain-vs-CG path) have changed since the checkpoint was "
                "written.\n"
                f"  saved cg fingerprint:   {saved_cg_fp!r}\n"
                f"  current cg fingerprint: {_cg_fp!r}\n"
                "If this is intentional, start a fresh run."
            )

        saved_cfg = bundle.get("config", {})
        _opt_compat = (
            saved_cfg.get("gs_optimizer") == config.gs_optimizer
            and saved_cfg.get("gs_metric_precond") == config.gs_metric_precond
        )

        params = bundle["params"]
        best_params = bundle["best_params"]
        # The padding charges above came from the start tensors; with
        # A_init=None those are dense, so a symmetric checkpoint needs them
        # again (#1269).
        _bump_base_charges = _bump_charges_1s(params)
        best_energy = float(bundle["best_energy"])
        prev_energy = float(bundle["prev_energy"])
        # Missing key (pre-#1073 checkpoint): whether that run had just rolled
        # back is unknowable, so assume it did -- invalidating one dE test
        # costs a step, a false convergence costs the run.
        _rolled_back = bool(bundle.get("rolled_back", True))
        # Clear the env warm-start cache AND the implicit-AD lambda seed on
        # restore (issue #501), matching the 2-site resume path. The restored
        # env below is a fresh starting point; the prior Neumann seed is stale.
        _drop_env_cache_for_reset(_env_cache)
        _env_cache.update(bundle.get("env_cache", {}))
        best_env_cache = dict(bundle.get("best_env_cache", {}))
        stall_count = int(bundle.get("stall_count", 0))
        # gs_reject_energy_rise: the φ0 of an accept not yet checked, and the
        # consecutive-reject count.  Old checkpoints have neither: no check.
        _rise_pending = bundle.get("rise_pending")
        _rise_rejects = int(bundle.get("rise_rejects", 0))
        # The retry cap (#1223); an older checkpoint has none: no cap.
        _rise_alpha = bundle.get("rise_alpha")
        _rise_alpha_cap = bundle.get("rise_alpha_cap")

        if _opt_compat:
            if optimizer is not None and bundle.get("opt_state") is not None:
                opt_state = bundle["opt_state"]
            lbfgs_history = list(bundle.get("lbfgs_history") or [])
            prev_A_flat = bundle.get("prev_params_flat")
            prev_grad_flat = bundle.get("prev_grad_flat")
            cg_direction = bundle.get("cg_direction")
            prev_grad = bundle.get("prev_grad")
            prev_precond_grad = bundle.get("prev_precond_grad")
        else:
            import warnings as _warnings

            _warnings.warn(
                "Optimizer-defining config differs from checkpoint "
                f"(saved: gs_optimizer={saved_cfg.get('gs_optimizer')!r}, "
                f"gs_metric_precond={saved_cfg.get('gs_metric_precond')!r}; "
                f"current: gs_optimizer={config.gs_optimizer!r}, "
                f"gs_metric_precond={config.gs_metric_precond!r}). "
                "Restoring params/envs/energies but discarding saved "
                "optimizer history (curvature/momentum will restart fresh).",
                stacklevel=2,
            )
            # The state built before the resume matches the start
            # tensors, not the restored params: their pytree structure
            # (index charges, symmetric blocks) can differ.
            if optimizer is not None:
                opt_state = optimizer.init(params)

        current_stage_idx = int(bundle.get("current_stage_idx", 0))
        stage_start_step = int(bundle.get("stage_start_step", 0))
        saved_chi = bundle.get("ctm_cfg_chi")
        if saved_chi is not None and int(saved_chi) != ctm_cfg.chi:
            ctm_cfg = _replace(ctm_cfg, chi=int(saved_chi))
        saved_conv_tol = bundle.get("current_conv_tol")
        if saved_conv_tol is not None:
            _current_conv_tol = float(saved_conv_tol)
            ctm_cfg = _replace(ctm_cfg, conv_tol=_current_conv_tol)
        saved_patience = bundle.get("current_patience")
        if saved_patience is not None:
            _current_patience = int(saved_patience)
            ctm_cfg = _replace(ctm_cfg, plateau_patience=_current_patience)

        start_step = int(bundle["step"]) + 1
        if config.gs_verbose:
            print(
                f"[iPEPS-AD:1site-tensor] resumed from step {start_step} "
                f"(best E={best_energy:.10f}, chi={ctm_cfg.chi})",
                flush=True,
            )

    # Last step each checkpoint file was written for.  Every exit path pairs
    # a save with the post-loop force flush (#958): cadence-aligned normal
    # completion pairs it with the end-of-step save, and the in-body break
    # sites pair it with their own force_last call.  No state mutates between
    # a same-step pair, so the second serialization of the large
    # params/env bundle is pure I/O waste — skip it (codex P2 on #963).
    _ckpt_written_1s = {"last": None, "best": None}

    def _maybe_save_1s_checkpoint(step, chi_before, e_prev, *, force_last=False):
        if config.gs_checkpoint_path is None:
            return
        chi_changed = ctm_cfg.chi != chi_before
        # ``!=`` not ``<``: a re-measure of best_params can raise best_energy
        # (#1095), and the on-disk best must follow it.
        is_new_best = best_energy != e_prev and _ckpt_written_1s["best"] != step
        should_save_last = (
            force_last or chi_changed or (step + 1) % config.gs_checkpoint_every == 0
        ) and _ckpt_written_1s["last"] != step
        if not (should_save_last or is_new_best):
            return
        _ckpt_state = {
            "step": step,
            "config": _config_to_dict(config),
            "hamiltonian_fingerprint": _gate_fp,
            "cg_gates_fingerprint": _cg_fp,
            "params": params,
            "best_params": best_params,
            "best_energy": float(best_energy),
            "prev_energy": float(prev_energy),
            "rolled_back": bool(_rolled_back),
            "env_cache": dict(_env_cache),
            "best_env_cache": dict(best_env_cache),
            "opt_state": opt_state,
            "lbfgs_history": list(lbfgs_history),
            "prev_params_flat": prev_A_flat,
            "prev_grad_flat": prev_grad_flat,
            "cg_direction": cg_direction,
            "prev_grad": prev_grad,
            "prev_precond_grad": prev_precond_grad,
            "stall_count": stall_count,
            "rise_pending": _rise_pending,
            "rise_rejects": _rise_rejects,
            "rise_alpha": _rise_alpha,
            "rise_alpha_cap": _rise_alpha_cap,
            "current_stage_idx": current_stage_idx,
            "stage_start_step": stage_start_step,
            "ctm_cfg_chi": ctm_cfg.chi,
            "current_conv_tol": _current_conv_tol,
            "current_patience": _current_patience,
        }
        if should_save_last:
            save_checkpoint(_ckpt_state, config.gs_checkpoint_path)
            _ckpt_written_1s["last"] = step
        if is_new_best:
            save_checkpoint(_ckpt_state, config.gs_checkpoint_path, is_best=True)
            _ckpt_written_1s["best"] = step

    _log_ad_compile_notice(config)
    # Sentinel for the post-loop checkpoint flush: stays None only if the
    # loop body never ran (nothing new to save).
    _chi_at_step_start = None
    _su_guard = _su_start_guard_armed(_init_from_su, start_step)
    for step in range(start_step, config.gs_num_steps):
        set_ctm_warning_step(step)
        # Snapshots for checkpoint "did chi change / new best" detection.
        # ``best_energy`` changes only when a best is accepted (a decrease, or
        # a re-measure of best_params that may rise, #1095), so a ``!=``
        # comparison after the step body identifies it.  Both snapshots are
        # passed to ``_maybe_save_1s_checkpoint`` at every save call site so
        # the helper can decide what to flush.
        _best_energy_at_step_start = best_energy
        _chi_at_step_start = ctm_cfg.chi
        # Update conv_tol if schedule is active
        if _conv_tol_schedule is not None:
            new_tol = _get_scheduled_conv_tol(step, config.gs_num_steps)
            if new_tol != _current_conv_tol:
                _current_conv_tol = new_tol
                ctm_cfg = _replace(ctm_cfg, conv_tol=new_tol)
        # Update max_iter if schedule is active (#507)
        if _max_iter_schedule is not None:
            new_max_iter = _get_scheduled_max_iter(step, config.gs_num_steps)
            if new_max_iter != _current_max_iter:
                _current_max_iter = new_max_iter
                ctm_cfg = _replace(ctm_cfg, max_iter=new_max_iter)
        # Update plateau_patience if schedule is active
        if _patience_schedule is not None:
            new_patience = _get_scheduled_plateau_patience(step, config.gs_num_steps)
            if new_patience != _current_patience:
                _current_patience = new_patience
                ctm_cfg = _replace(ctm_cfg, plateau_patience=new_patience)
        if config.return_history:
            _step_t0 = _time.perf_counter()
        _site1_ok = None
        try:
            _reused = _ls_eval.take(params, ctm_cfg)
            _reused_diag = None
            if _reused is not None:
                energy_val, grads, _probe_dt = _reused
                # #1059 site 1 checks the probe's own forward (#1062 reuse).
                _reused_diag = _ls_eval.reused_diagnostics
                if config.return_history:
                    _step_t0 -= _probe_dt  # step_times = this point's grad eval
            else:
                if _site1_check:
                    _cea.reset_forward_diagnostics()
                energy_val, grads = _site1_value_and_grad(
                    loss_fn,
                    params,
                    enabled=_site1_check,
                    step_index=step + 1,
                    ctm_cfg=ctm_cfg,
                )
                grads = _euclidean_grads(grads)
            if _adjoint_check:
                # #1004: refuse a gradient whose adjoint solve failed,
                # before the step records anything.
                _site1_adjoint_check(
                    step + 1, ctm_cfg, policy=True, diagnostics=_reused_diag
                )
            if _site1_check:
                _site1_ok = _site1_forward_info(
                    step + 1,
                    ctm_cfg,
                    (
                        _hist_ctm_converged,
                        _hist_ctm_sv_diff,
                        _hist_ctm_mult,
                        _hist_ctm_stationarity,
                    ),
                    diagnostics=_reused_diag,
                )
        except (CTMRGGradientError, CTMNotConvergedError) as exc:
            if isinstance(exc, CTMNotConvergedError):
                # #1059 section 3: restore the converged best env rather than
                # cold-start; checkpoint and re-raise when recovery is
                # impossible (the reset target is the failing point, no best
                # accepted yet, budget spent, or not "reset").
                if (
                    params is best_params
                    or best_energy == float("inf")
                    or config.gs_stall_recovery != "reset"
                    or stall_count + 1 > config.gs_stall_recovery_retries
                ):
                    _maybe_save_1s_checkpoint(
                        step, ctm_cfg.chi, best_energy, force_last=True
                    )
                    raise
                _log_ctm_not_converged_reset(
                    exc,
                    conv_tol=ctm_cfg.conv_tol,
                    n_reset=stall_count + 1,
                    retries=config.gs_stall_recovery_retries,
                    verbose=config.gs_verbose,
                )
                stall_count += 1
                params = best_params
                _restore_best_env()
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                # Same as the 2-site reset and the 1-site spike/stall resets
                # (#1059 final review I2): drop the abandoned trajectory's
                # optax L-BFGS curvature pairs.
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                _rolled_back = True  # next step's dE cannot converge
                continue
            _logger.warning(
                "[iPEPS-AD] %s at step %d — skipping, triggering stall recovery",
                _gradient_error_text(exc),
                step,
            )
            if config.gs_verbose:
                print(
                    f"[iPEPS-AD:1site-tensor] step {step + 1}/{config.gs_num_steps} "
                    f"{_gradient_error_text(exc)} — stall recovery",
                    flush=True,
                )
            stall_count += 1
            if (
                config.gs_stall_recovery == "noise"
                and stall_count <= config.gs_noise_recovery_retries
            ):
                noise_key = jax.random.PRNGKey(step * 1000 + stall_count)
                if use_c4v:
                    noise = config.gs_noise_amplitude * _random_noise(
                        noise_key, params.shape, params.dtype
                    )
                    params = params + noise * jnp.linalg.norm(params)
                    params = params / (jnp.linalg.norm(params) + 1e-10)
                else:
                    data = params.todense()
                    noise = config.gs_noise_amplitude * _random_noise(
                        noise_key, data.shape, data.dtype
                    )
                    noisy = data + noise * jnp.linalg.norm(data)
                    noisy = noisy / (jnp.linalg.norm(noisy) + 1e-10)
                    params = _wrap_tensor(noisy, params)
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
            elif config.gs_stall_recovery == "reset":
                # Cap on CTMRGGradientError-driven reset path (#454 follow-up,
                # codex review on PR #457).  Same retry budget as the
                # post-line-search reset block; without this, an Arnoldi
                # precheck failure loop could spin for all gs_num_steps.
                if stall_count > config.gs_stall_recovery_retries:
                    n_resets_done = stall_count - 1
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD] CTM-error stall budget exhausted after "
                            f"{n_resets_done} resets, "
                            f"returning best E={best_energy:.10f}",
                            flush=True,
                        )
                    _stop_reason = "ctm_error_budget"
                    break
                params = best_params
                _rolled_back = True  # next step's dE cannot converge
                # #518: ``best_env_cache`` may be at a stale χ if a
                # reactive/scheduled bump fired after it was last
                # snapshotted.  Clear instead of restoring; the next
                # CTM call cold-starts at the current ctm_cfg.chi.
                _drop_env_cache_for_reset(_env_cache)
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
            continue
        energy_float = float(energy_val)
        grad_norm_val = _grad_l2_norm(grads)

        # Record the step BEFORE the spike guard below can ``continue`` (#1082):
        # the CTM-forward lists were already appended for this step, so a
        # rolled-back step must still get its energy / timing, as in the
        # 2-site loop, or ``energies`` drifts one short per rollback.
        if config.return_history:
            _step_dt = _time.perf_counter() - _step_t0
            if _first_step:
                _jit_compile_time = float(_step_dt)
                _first_step = False
            else:
                _history_step_times.append(float(_step_dt))
            _history_energies.append(energy_float)

        # gs_reject_energy_rise: the converged energy at a line-search-accepted
        # point must not be above that search's φ0 (a φ probe can stop on a CTM
        # plateau below the fixed point).  Roll back before the bad point can
        # update the env cache, best-state tracking or the curvature history.
        _pending, _rise_pending = _rise_pending, None
        _rise_threshold = _energy_rise_threshold(_pending, ctm_cfg.conv_tol)
        if config.gs_reject_energy_rise and _accepted_step_rose(
            energy_float,
            _pending,
            chi=_rise_chi(ctm_cfg, _env_cache.get("envs")),
            rolled_back=_rolled_back,
            threshold=_rise_threshold,
        ):
            _rise_rejects += 1
            _log_energy_rise_reject(
                "1site-tensor",
                step,
                config.gs_num_steps,
                _pending[0],
                energy_float,
                _rise_rejects,
                config.gs_stall_recovery_retries,
                config.gs_verbose,
                threshold=_rise_threshold,
            )
            params = best_params
            _stop = _energy_rise_stop(
                _rise_rejects,
                config.gs_stall_recovery_retries,
            )
            if _stop is not None:
                _log_energy_rise_stop(
                    _stop, _rise_rejects, best_energy, config.gs_verbose
                )
                _stop_reason = _stop
                break
            _rolled_back = True  # next step re-measures best_params
            _rise_alpha_cap = _retry_alpha_cap(_rise_alpha)  # #1223: a nearer retry
            _drop_env_cache_for_reset(_env_cache)
            if is_metric_lbfgs:
                lbfgs_history.clear()
                prev_A_flat = None
                prev_grad_flat = None
            if is_cg:
                cg_direction = None
                prev_grad = None
                prev_precond_grad = None
            if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                opt_state = optimizer.init(params)
            continue
        if _pending is not None and not _rolled_back:
            _rise_rejects = 0  # an accepted step held its decrease
            _rise_alpha_cap = None

        # Gradient-spike guard (ported from the 2-site path, #524): a
        # non-variational implicit-AD step shows up as a >Nx gradient blowup
        # (e.g. |g| jumping from ~0.2 to ~5e3) whose energy can dip below the
        # variational floor.  Roll back to best BEFORE the line search so the
        # bad step neither poisons best-state tracking nor makes the line
        # search thrash on the exploded gradient.  Off unless
        # ``gs_grad_spike_ratio`` is set.
        if (
            config.gs_grad_spike_ratio is not None
            and len(recent_gnorms) >= 1
            and best_energy < float("inf")
        ):
            spike_floor = max(float(np.median(recent_gnorms)), 1.0)
            if grad_norm_val > config.gs_grad_spike_ratio * spike_floor:
                params = best_params
                _drop_env_cache_for_reset(_env_cache)
                recent_gnorms.clear()
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                _logger.warning(
                    "[iPEPS-AD:1site-tensor] step %d/%d gradient spike "
                    "|g|=%.3e > %.1fx median %.3e — rolling back to best",
                    step + 1,
                    config.gs_num_steps,
                    grad_norm_val,
                    config.gs_grad_spike_ratio,
                    spike_floor,
                )
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD:1site-tensor] step {step + 1}/"
                        f"{config.gs_num_steps} |g|={grad_norm_val:.3e} spike "
                        f"(>{config.gs_grad_spike_ratio:.1f}x median "
                        f"{spike_floor:.3e}) — rollback to best, clear history",
                        flush=True,
                    )
                # A rollback leaves params == best_params, so the NEXT step
                # re-evaluates the same state and sees dE == 0 — which the "dE"
                # convergence criterion would misread as convergence (the
                # gradient is still large).  Flag it so the post-rollback step
                # cannot false-converge.
                _rolled_back = True
                continue
        recent_gnorms.append(grad_norm_val)
        if len(recent_gnorms) > config.gs_grad_spike_window:
            recent_gnorms.pop(0)

        # Update env cache for warm-starting next step
        _update_env_cache(params)

        _accepted_best_this_iter = False
        if _should_accept_best(
            current_best=best_energy,
            candidate=energy_float,
            floor=config.gs_energy_floor,
            # #1095: a certified re-measure of best_params (after a rollback)
            # replaces best_energy even when higher.
            remeasured=params is best_params
            and _remeasure_certified(_site1_ok, _env_cache),
        ):
            best_energy = energy_float
            best_params = params
            best_env_cache = dict(_env_cache)  # snapshot for warm-start (#317)
            _accepted_best_this_iter = True

        delta_energy = abs(energy_float - prev_energy)
        logged = False
        if config.gs_verbose and _should_log_step(
            step, config.gs_num_steps, log_interval
        ):
            _log_ad_step(
                "1site-tensor",
                step,
                config.gs_num_steps,
                energy_float,
                delta_energy,
                best_energy,
                grad_norm=grad_norm_val,
            )
            logged = True

        prev_energy = energy_float
        _conv_dE = float("inf") if _rolled_back else delta_energy
        _rolled_back = False
        _skip_conv, _su_guard = _su_guard, False
        if not _skip_conv and _converged_outer(config, _conv_dE, grad_norm_val):
            # Convergence break short-circuits the end-of-iter bump. If
            # the energy stalled because χ is too small (high eps_T from
            # _update_env_cache above), the user-requested auto-bump
            # would silently no-op and the final env would stay at the
            # old χ. Fire the bump here so the final state matches
            # ctm_cfg.chi at exit — same behaviour as before the #419
            # move-to-end refactor. (PR #432 codex review; not picked up
            # in #432's squash, so re-included here.)
            # Snapshot χ before either bump fires; the reset below triggers
            # on EITHER reactive (_maybe_bump_chi) or scheduled
            # (_advance_chi_stage_if_due) bump changing it — both are landscape
            # transitions (#464 codex review).
            chi_before_bump = ctm_cfg.chi
            last_eps_t = float(_env_cache.get("max_truncation_error", 0.0))
            ctm_cfg, _env_cache = _maybe_bump_chi(
                ctm_cfg,
                _env_cache,
                last_eps_t,
                base_charges=_bump_base_charges,
            )
            # Scheduled outer-loop χ bump (#453 / #455).  In PR 1
            # this still only fires on the budget-exhausted path —
            # PR 2 layers convergence/stall signals on top.
            if config.gs_chi_schedule_steps is not None:
                steps_in_stage = (step + 1) - stage_start_step
                _gn_for_bump = (
                    grad_norm_val
                    if grad_norm_val is not None
                    else (
                        _grad_l2_norm(grads)
                        if config.gs_conv_criterion != "dE"
                        else 0.0
                    )
                )
                ctm_cfg, _env_cache, new_stage_idx, bump_fired, _ = (
                    _advance_chi_stage_if_due(
                        ctm_cfg,
                        _env_cache,
                        chi_schedule=config.gs_chi_schedule_steps,
                        current_stage_idx=current_stage_idx,
                        steps_in_stage=steps_in_stage,
                        config=config,
                        grad_norm=_gn_for_bump,
                        delta_energy=_conv_dE,
                        stall_count=stall_count,
                        base_charges=_bump_base_charges,
                    )
                )
                # Codex review (PR #467): the helper's idempotent-advance
                # branch returns ``bump_fired=False`` AND
                # ``new_stage_idx > current_stage_idx`` when a reactive
                # ε_T-bump already raised χ past the next stage's target.
                # The schedule index must STILL advance, and the
                # ``continue`` below must STILL fire — otherwise the
                # optimizer exits at the previous stage's converged
                # energy.  ``stage_advanced`` decouples the two signals.
                stage_advanced = new_stage_idx != current_stage_idx
                if stage_advanced:
                    current_stage_idx = new_stage_idx
                    stage_start_step = step + 1
            else:
                bump_fired = False
                stage_advanced = False
            if ctm_cfg.chi != chi_before_bump:
                # Reactive or scheduled bump fired — fresh landscape,
                # fresh stall budget (#464 codex review).
                stall_count = 0
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
            if _accepted_best_this_iter:
                best_env_cache = dict(_env_cache)
            if bump_fired or stage_advanced:
                # #455 PR2: converged at non-final stage → advance and
                # continue, NOT break.  The reset block above already
                # cleared stall_count, L-BFGS history, and opt_state at
                # the new χ; let the optimizer keep stepping on the
                # fresh landscape rather than exit prematurely.
                #
                # Codex review (PR #467): ``stage_advanced`` covers the
                # idempotent-advance branch where the reactive bump
                # already raised χ past the next stage's target — the
                # schedule index moved forward but ``bump_fired=False``.
                # Without the disjunction, we would fall through to
                # break and exit at stage N's converged energy without
                # ever running stage N+1.
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD step {step + 1}] converged at "
                        f"chi={chi_before_bump} → bumping to "
                        f"chi={ctm_cfg.chi} (#455 PR2)",
                        flush=True,
                    )
                # Force a checkpoint on stage advance before continuing so a
                # crash inside the next stage's first step doesn't roll back
                # across the boundary (mirror 2-site, Codex P2 #497).
                _maybe_save_1s_checkpoint(
                    step,
                    _chi_at_step_start,
                    _best_energy_at_step_start,
                    force_last=True,
                )
                continue
            if config.gs_verbose:
                if not logged:
                    _log_ad_step(
                        "1site-tensor",
                        step,
                        config.gs_num_steps,
                        energy_float,
                        delta_energy,
                        best_energy,
                        grad_norm=grad_norm_val,
                    )
                _log_ad_converged(
                    "1site-tensor",
                    step,
                    delta_energy,
                    config.gs_conv_tol,
                    grad_norm=grad_norm_val,
                    grad_norm_tol=config.gs_grad_norm_tol,
                    criterion=config.gs_conv_criterion,
                )
            _converged = True
            _stop_reason = "converged"
            break

        # Compute search direction
        if is_cg:
            # ``not use_split``: the metric inner product (precondition_gradient)
            # consumes the fused CTMTensorEnv edge fields; on the split path the
            # cache holds a SplitCTMTensorEnv, so fall back to plain CG (a
            # warning was emitted up front).  Mirrors is_metric_lbfgs.
            if config.gs_metric_precond and not use_c4v and not use_split:
                from tenax.algorithms._metric_precond import precondition_gradient

                env_for_metric = _env_cache["envs"][(0, 0)]
                delta_metric = delta_energy if step > 0 else _tree_dot(grads, grads)
                # The metric at the current iterate: ``A`` is the initial
                # tensor and never moves; ``params`` does.
                z_dense = precondition_gradient(
                    params, env_for_metric, grads, delta_metric, config
                )
                z = _wrap_tensor(z_dense, grads)
                neg_z = jax.tree.map(lambda g: -g, z)
                if prev_precond_grad is not None and cg_direction is not None:
                    z_diff = jax.tree.map(lambda a, b: a - b, z, prev_precond_grad)
                    num = _tree_dot(grads, z_diff)
                    den = _tree_dot(prev_grad, prev_precond_grad)
                    beta = max(0.0, num / den) if den > 1e-30 else 0.0
                    cg_direction = _tree_add(neg_z, _tree_scale(cg_direction, beta))
                else:
                    cg_direction = neg_z
                prev_precond_grad = z
            else:
                neg_grad = jax.tree.map(lambda g: -g, grads)
                if prev_grad is not None and cg_direction is not None:
                    beta = _cg_beta_pr(grads, prev_grad)
                    cg_direction = _tree_add(neg_grad, _tree_scale(cg_direction, beta))
                else:
                    cg_direction = neg_grad
            prev_grad = grads
            direction = cg_direction
        elif is_metric_lbfgs:
            from tenax.algorithms._metric_precond import keep_lbfgs_pair, lbfgs_two_loop

            if use_c4v:
                # Plain L-BFGS in coefficient space (already reduced)
                g_flat = grads
                p_flat = params
            else:
                # The current iterate, not ``A`` (the initial tensor, which
                # never moves): with ``A``, s = 0 at every step and no
                # curvature pair was ever stored.
                A_cur = params
                g_flat = grads.todense().reshape(-1)
                p_flat = A_cur.todense().reshape(-1)

            # Update L-BFGS history
            if prev_A_flat is not None:
                s = p_flat - prev_A_flat
                y = g_flat - prev_grad_flat
                sy = float(jnp.real(jnp.vdot(s, y)))
                if keep_lbfgs_pair(s, y):
                    rho = 1.0 / sy
                    lbfgs_history.append((s, y, rho))
                    if len(lbfgs_history) > 10:
                        lbfgs_history.pop(0)
            prev_A_flat = p_flat
            prev_grad_flat = g_flat

            if use_c4v:
                # Identity H0 in coefficient space (no metric preconditioning)
                direction = -lbfgs_two_loop(g_flat, lbfgs_history, lambda v: v)
            else:
                from tenax.algorithms._metric_precond import precondition_gradient

                env_for_metric = _env_cache["envs"][(0, 0)]
                delta_metric = (
                    delta_energy
                    if step > 0
                    else float(jnp.real(jnp.vdot(g_flat, g_flat)))
                )
                D_bond = A_cur.todense().shape[0]
                d_loc = A_cur.todense().shape[-1]

                def h0_matvec(v):
                    v_tensor = _wrap_tensor(
                        v.reshape(D_bond, D_bond, D_bond, D_bond, d_loc), A_cur
                    )
                    result = precondition_gradient(
                        A_cur, env_for_metric, v_tensor, delta_metric, config
                    )
                    return result.reshape(-1)

                direction_flat = lbfgs_two_loop(g_flat, lbfgs_history, h0_matvec)
                direction_dense = -direction_flat.reshape(
                    D_bond, D_bond, D_bond, D_bond, d_loc
                )
                direction = _wrap_tensor(direction_dense, A_cur)
        elif optimizer is not None:
            updates, opt_state = optimizer.update(grads, opt_state, params)
            direction = updates
        else:
            direction = jax.tree.map(lambda g: -g, grads)

        if use_ls:
            # Snapshot for env-cache restore after the line search; see
            # ``_restore_env_cache_after_line_search`` (#502 Codex P1).
            _ls_env_snap = ("envs" in _env_cache, _env_cache.get("envs"))
            _plog.step = step + 1
            _plog.alpha = float("nan")
            _fold_hit = False
            if line_search_method == "hager_zhang":
                from tenax.algorithms._line_search import (
                    LineSearchAborted,
                    hager_zhang_line_search,
                )

                slope = _tree_dot(grads, direction)
                if slope >= 0:
                    direction = jax.tree.map(lambda g: -g, grads)
                    slope = -_tree_dot(grads, grads)
                    if is_metric_lbfgs:
                        lbfgs_history.clear()

                hz_counter = {"phi": 0, "dphi": 0}
                _ls_eval.start()
                _fold.start()

                def _phi(alpha):
                    hz_counter["phi"] += 1
                    trial = _normalize_params(
                        _tree_add(params, _tree_scale(direction, alpha))
                    )
                    # Warm-start from the step's env, not the last probe's (which the
                    # #502 write-back left in the cache): dphi0 is the slope of the
                    # branch through alpha = 0, and an env carried down from a larger
                    # alpha can fail to converge in the sweep budget and be rejected
                    # as +inf (#1059) right where the decrease is.  dphi
                    # at this alpha still reuses this probe's env.
                    _restore_env_cache_after_line_search(_env_cache, _ls_env_snap)
                    _plog.alpha = alpha
                    try:
                        return _fold.phi(loss_fn_fwd(trial))
                    finally:
                        _plog.alpha = float("nan")

                def _dphi(alpha):
                    hz_counter["dphi"] += 1
                    trial = _normalize_params(
                        _tree_add(params, _tree_scale(direction, alpha))
                    )
                    # Keeps the energy too: on acceptance at this α the next step
                    # reuses this evaluation instead of repeating it.
                    _plog.alpha = alpha
                    try:
                        g = _ls_eval.probe(
                            loss_fn,
                            alpha,
                            trial,
                            ctm_cfg,
                            **_probe_log_kw(_plog, _env_cache),
                        )
                    finally:
                        _plog.alpha = float("nan")
                    if g is None:  # unconverged forward rejected (#1059)
                        _fold.rejected()
                        raise LineSearchAborted
                    return _tree_dot(g, direction)

                dir_norm = math.sqrt(max(_tree_dot(direction, direction), 1e-30))
                param_norm = math.sqrt(max(_tree_dot(params, params), 1e-30))
                alpha0 = min(1.0, 0.1 * param_norm / dir_norm)

                alpha, f_alpha, converged = hager_zhang_line_search(
                    _phi,
                    _dphi,
                    energy_float,
                    slope,
                    alpha_init=0.5 * _capped_max_step(alpha0, _rise_alpha_cap),
                    rho=1.5,
                    max_step=_capped_max_step(alpha0, _rise_alpha_cap),
                    energy_bound=max(2.0, 2.0 * abs(best_energy)),
                    max_iter=config.gs_hz_max_iter,
                    bracket_only_phi=True,  # #504: skip dphi in bracket
                )
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD:1site-tensor] HZ probes phi={hz_counter['phi']} "
                        f"dphi={hz_counter['dphi']} alpha={alpha:.3e} "
                        f"converged={converged}",
                        flush=True,
                    )
                _fold_hit = _fold.finish(
                    converged, _rise_chi(ctm_cfg, _env_cache.get("envs")) or ctm_cfg.chi
                )
                if _is_real_decrease(f_alpha, energy_float):
                    params = _ls_eval.accept(alpha, params, direction)
                    stall_count = 0
                    _rise_pending = (
                        energy_float,
                        _rise_chi(ctm_cfg, _ls_env_snap[1]),
                        ctm_cfg.conv_tol,
                    )
                    _rise_alpha = alpha
                else:
                    stall_count += 1
            else:
                slope_bt = _tree_dot(grads, direction)
                if slope_bt >= 0:
                    direction = jax.tree.map(lambda g: -g, grads)
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                params, new_energy, step_size = _backtracking_line_search(
                    params,
                    direction,
                    grads,
                    energy_float,
                    loss_fn_fwd,
                    max_steps=config.gs_line_search_max_steps,
                    alpha_max=_rise_alpha_cap,
                )
                if _is_real_decrease(new_energy, energy_float):
                    stall_count = 0
                    _rise_pending = (
                        energy_float,
                        _rise_chi(ctm_cfg, _ls_env_snap[1]),
                        ctm_cfg.conv_tol,
                    )
                    _rise_alpha = step_size
                else:
                    stall_count += 1

            _restore_env_cache_after_line_search(_env_cache, _ls_env_snap)
            if _fold_hit:
                _warn_ctm_fold(
                    config.gs_fold_patience,
                    _rise_chi(ctm_cfg, _env_cache.get("envs")) or ctm_cfg.chi,
                    step + 1,
                )
                _stop_reason = "ctm_fold"
                break

            # Noise recovery on persistent stall (legacy; see issue #298).
            if (
                config.gs_stall_recovery == "noise"
                and stall_count > 0
                and stall_count <= config.gs_noise_recovery_retries
            ):
                noise_key = jax.random.PRNGKey(step * 1000 + stall_count)
                if use_c4v:
                    noise = config.gs_noise_amplitude * _random_noise(
                        noise_key, params.shape, params.dtype
                    )
                    params = params + noise * jnp.linalg.norm(params)
                    params = params / (jnp.linalg.norm(params) + 1e-10)
                else:
                    data = params.todense()
                    noise = config.gs_noise_amplitude * _random_noise(
                        noise_key, data.shape, data.dtype
                    )
                    noisy = data + noise * jnp.linalg.norm(data)
                    noisy = noisy / (jnp.linalg.norm(noisy) + 1e-10)
                    params = _wrap_tensor(noisy, params)
                if config.gs_verbose:
                    print(f"[iPEPS-AD] stall #{stall_count}, adding noise", flush=True)
                # Reset optimizer state
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
            elif config.gs_stall_recovery == "reset" and stall_count > 0:
                # Rollback to best on reset (#454). The CTM-error reset path
                # above (around L1206-1207) already does this for the
                # CTMRGGradientError branch; we extend the same pattern to the
                # Wolfe-failure path that was missed. #298's anti-rollback
                # evidence was on a pre-trifecta CTM stack (pre-PR #406 2x2
                # projector, pre-multisite-CTM rewrite, pre-PR #447 AD
                # stop_gradient) and no longer applies.
                if stall_count > config.gs_stall_recovery_retries:
                    # #455 PR2: at non-final χ stages, the stall-cap hit
                    # means "this χ is too small to make progress" —
                    # advance to the next stage and keep optimizing
                    # instead of returning best_energy.  Final stage
                    # falls through to the existing break.
                    if config.gs_chi_schedule_steps is not None:
                        steps_in_stage = (step + 1) - stage_start_step
                        _gn_for_bump = (
                            grad_norm_val
                            if grad_norm_val is not None
                            else (
                                _grad_l2_norm(grads)
                                if config.gs_conv_criterion != "dE"
                                else 0.0
                            )
                        )
                        (
                            ctm_cfg,
                            _env_cache,
                            new_stage_idx,
                            bump_fired,
                            _,
                        ) = _advance_chi_stage_if_due(
                            ctm_cfg,
                            _env_cache,
                            chi_schedule=config.gs_chi_schedule_steps,
                            current_stage_idx=current_stage_idx,
                            steps_in_stage=steps_in_stage,
                            config=config,
                            grad_norm=_gn_for_bump,
                            delta_energy=_conv_dE,
                            stall_count=stall_count,
                            base_charges=_bump_base_charges,
                        )
                        # Codex review (PR #467): treat idempotent
                        # advance (bump_fired=False AND
                        # new_stage_idx>current_stage_idx) the same as
                        # a real bump for control-flow purposes —
                        # otherwise the stall-cap intercept would still
                        # break.  The reset block (params rollback,
                        # stall_count=0, L-BFGS clear, opt_state init)
                        # stays gated on bump_fired because it only
                        # makes sense when χ actually changed.
                        stage_advanced = new_stage_idx != current_stage_idx
                        if stage_advanced:
                            current_stage_idx = new_stage_idx
                            stage_start_step = step + 1
                        if bump_fired:
                            # Rollback params to best from the previous
                            # stage; _env_cache stays at the freshly
                            # padded post-bump state (the budget-path
                            # invariant — see _apply_chi_bump).
                            params = best_params
                            _rolled_back = True  # next step's dE cannot converge
                            stall_count = 0
                            if is_metric_lbfgs:
                                lbfgs_history.clear()
                                prev_A_flat = None
                                prev_grad_flat = None
                            if is_cg:
                                cg_direction = None
                                prev_grad = None
                                prev_precond_grad = None
                            if (
                                optimizer is not None
                                and config.gs_optimizer.lower() == "lbfgs"
                            ):
                                opt_state = optimizer.init(params)
                            if config.gs_verbose:
                                print(
                                    f"[iPEPS-AD step {step + 1}] stall-cap at "
                                    f"chi={ctm_cfg.chi} → advancing to next "
                                    f"stage (#455 PR2)",
                                    flush=True,
                                )
                        if bump_fired or stage_advanced:
                            # Force a checkpoint on stall-cap stage advance
                            # before continuing (mirror 2-site, Codex P2 #497).
                            _maybe_save_1s_checkpoint(
                                step,
                                _chi_at_step_start,
                                _best_energy_at_step_start,
                                force_last=True,
                            )
                            continue
                    n_resets_done = stall_count - 1
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD] stall budget exhausted after "
                            f"{n_resets_done} resets, "
                            f"returning best E={best_energy:.10f}",
                            flush=True,
                        )
                    _stop_reason = "stall_budget"
                    break
                params = best_params
                _rolled_back = True  # next step's dE cannot converge
                # #518: ``best_env_cache`` may be at a stale χ if a
                # reactive/scheduled bump fired after it was last
                # snapshotted.  Clear instead of restoring; the next
                # CTM call cold-starts at the current ctm_cfg.chi.
                _drop_env_cache_for_reset(_env_cache)
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_A_flat = None
                    prev_grad_flat = None
                # Optax-backed L-BFGS stores curvature history in opt_state,
                # not in lbfgs_history.  Reinitialize it on the rolled-back
                # params so the next step really is steepest descent.
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD] stall #{stall_count}, reset L-BFGS history "
                        f"(rollback to best, retry "
                        f"{stall_count}/{config.gs_stall_recovery_retries})",
                        flush=True,
                    )
        else:
            params = optax.apply_updates(params, direction)
            if not use_c4v and not (_use_cg and _cg_map_fn is not None):
                params = params * (1.0 / (params.norm() + 1e-10))

        # variPEPS §2.8.2 auto-χ_E bump — must fire AFTER the line search
        # and parameter update so that ``value_and_grad`` (start of next
        # iteration), the metric preconditioner (when L-BFGS) and the
        # Hager-Zhang ``_phi`` / ``_dphi`` closures all evaluate at the
        # SAME χ. Otherwise the Wolfe sufficient-decrease and curvature
        # conditions compare ``f(0)`` / ``f'(0)`` at OLD χ against
        # ``f(α)`` at NEW χ — a valid step gets rejected (or an invalid
        # one accepted) purely because of the χ-induced discontinuity.
        # Issue #419.
        # Snapshot χ before either bump fires; the reset below triggers
        # on EITHER reactive or scheduled bump changing it (#464 codex review).
        chi_before_bump = ctm_cfg.chi
        last_eps_t = float(_env_cache.get("max_truncation_error", 0.0))
        ctm_cfg, _env_cache = _maybe_bump_chi(
            ctm_cfg,
            _env_cache,
            last_eps_t,
            base_charges=_bump_base_charges,
        )
        # Scheduled outer-loop χ bump (#453 / #455).  Composes with the
        # reactive bump above; ctm_cfg.chi_max caps both.  Per-stage
        # state (current_stage_idx, stage_start_step) drives the new
        # helper; #455 PR2 will add convergence/stall-cap triggers.
        if config.gs_chi_schedule_steps is not None:
            steps_in_stage = (step + 1) - stage_start_step
            _gn_for_bump = (
                grad_norm_val
                if grad_norm_val is not None
                else (_grad_l2_norm(grads) if config.gs_conv_criterion != "dE" else 0.0)
            )
            ctm_cfg, _env_cache, new_stage_idx, bump_fired, _should_break = (
                _advance_chi_stage_if_due(
                    ctm_cfg,
                    _env_cache,
                    chi_schedule=config.gs_chi_schedule_steps,
                    current_stage_idx=current_stage_idx,
                    steps_in_stage=steps_in_stage,
                    config=config,
                    # The SU-start guard withheld this step's convergence
                    # test; it must not reach the stage advance either.
                    grad_norm=math.inf if _skip_conv else _gn_for_bump,
                    delta_energy=math.inf if _skip_conv else _conv_dE,
                    stall_count=stall_count,
                    base_charges=_bump_base_charges,
                )
            )
            stage_advanced = new_stage_idx != current_stage_idx
            if stage_advanced:
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD step {step + 1}] schedule advance: "
                        f"stage {current_stage_idx} → {new_stage_idx}, "
                        f"chi {chi_before_bump} → {ctm_cfg.chi} (#455)",
                        flush=True,
                    )
                current_stage_idx = new_stage_idx
                stage_start_step = step + 1
        if ctm_cfg.chi != chi_before_bump:
            # Reactive or scheduled bump fired — fresh landscape, fresh
            # stall budget (#464 codex review).
            stall_count = 0
            if is_metric_lbfgs:
                lbfgs_history.clear()
                prev_A_flat = None
                prev_grad_flat = None
            if is_cg:
                cg_direction = None
                prev_grad = None
                prev_precond_grad = None
            if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                opt_state = optimizer.init(params)
        # If best was accepted at this iter's pre-line-search params, refresh
        # the snapshot so its env matches the new ctm_cfg.chi. ``_env_cache``
        # still holds envs for those params (line search updates ``params``
        # but does not touch ``_env_cache``), padded to the new χ by the bump.
        if _accepted_best_this_iter:
            best_env_cache = dict(_env_cache)

        # End-of-step save: cadence-based + new-best detection.
        _maybe_save_1s_checkpoint(step, _chi_at_step_start, _best_energy_at_step_start)

    # Every ``break`` above (convergence, stall budgets) exits before the
    # end-of-step save, so a run that converged at its first evaluation wrote
    # NO checkpoint at all even with gs_checkpoint_every=1, and gs_resume
    # then raised FileNotFoundError (#958).  One forced flush covers every
    # exit path — break or normal exhaustion — and runs before the final
    # fresh-CTM re-evaluation below, so a crash there cannot lose the run.
    if _chi_at_step_start is not None:
        _maybe_save_1s_checkpoint(
            step, _chi_at_step_start, _best_energy_at_step_start, force_last=True
        )

    # Re-evaluate both final A and best_A with fully converged fresh CTM.
    # In-loop energies use warm-started CTM that can produce unphysical values
    # (non-variational at finite chi), so we compare fresh evaluations only.
    # Match in-loop CTM tolerances (#317) by reusing ctm_cfg directly.

    def _eval_fresh(
        p, env_init=None, warm_cache=None, skippable=False, label="last iterate"
    ):
        """Evaluate energy with fully converged fresh CTM.

        Returns ``(A, env, E, source)``; ``source`` is ``"warm_fallback"`` when
        the fresh forward did not converge and ``warm_cache`` (the cache dict
        holding the env converged at exactly ``p``) supplied the energy.
        """
        A_t = _params_to_A_norm(p)
        if use_split:
            # Final env is the split fixed point used by the gradient; return
            # the SplitCTMTensorEnv (not the fused CTMTensorEnv).  Warm-start
            # from the passed env_init dict when available.
            env_ = _split_forward(A_t, env_init=_split_env_seed(env_init))
            E_ = float(compute_energy_split_ctm_tensor(A_t, env_, gate))
            return A_t, env_, E_, "fresh"
        envs, info = python_loop_ctm_converge(
            {(0, 0): A_t},
            SINGLE_SITE_NEIGHBORS,
            **ctm_converge_kwargs(ctm_cfg, env_init=env_init),
        )
        verdict = _final_eval_use_warm(
            info, warm_cache, ctm_cfg, params=p, skippable=skippable, label=label
        )
        source = "fresh"
        if verdict == "warm":
            envs = warm_cache["envs"]
            source = "warm_fallback"
        env_ = envs[(0, 0)]
        if verdict == "skip":
            E_ = float("inf")
        elif _use_cg:
            E_ = float(compute_energy_cg(A_t, env_, cg_gates, _cg_d_eff))
        else:
            E_ = float(compute_energy_ctm_tensor(A_t, env_, gate, d_phys))
        return A_t, env_, E_, source

    # #899: NO env_init.  The block comment above says these evaluations are
    # fresh, and the code then seeded them from ``_env_cache["envs"]`` -- which
    # ``_restore_env_cache_after_line_search`` has just reverted to the
    # environment converged at the PREVIOUS parameters.  The returned number
    # was therefore ``_eval_fresh(params_final, env(previous params))``: not an
    # evaluation of the tensor handed back, and not washed out by a bigger
    # budget (measured bit-identical at max_iter 40/100/300, conv_tol to
    # 1e-12).  ``best_params`` is evaluated cold for the same reason -- the
    # ``E_final <= E_best_fresh`` comparison below only means something if both
    # sides are the same kind of quantity.
    #
    # This also retires the #469 chi-padding of the best-env snapshot: it
    # existed solely to make that snapshot shape-compatible as a SEED, and
    # nothing is seeded now.
    #
    # #1059 site 4: an unconverged cold evaluation falls back to the warm env
    # converged at exactly these params.  After the line search ``_env_cache``
    # was restored to the previous params' env, so it is params' env only when
    # ``params is best_params``; ``best_env_cache`` is always best_params' env.
    #
    # The best point is evaluated first: when the last iterate is unconverged
    # with no converged warm env of its own, it is dropped (E = +inf) in favour
    # of the certified best point rather than failing the whole run.
    if best_params is not params:
        A_best, env_best, E_best_fresh, src_best = _eval_fresh(
            best_params, warm_cache=best_env_cache, skippable=True, label="best point"
        )
    A_final, env_final, E_final, src_final = _eval_fresh(
        params,
        warm_cache=(
            _last_iterate_warm_cache(_env_cache, best_env_cache, params)
            if params is best_params
            else None
        ),
        # skippable only while a finite best point is available to fall back on
        skippable=params is not best_params and math.isfinite(E_best_fresh),
    )
    if best_params is params:
        E_best_fresh = E_final

    if E_final <= E_best_fresh:
        env, E_gs, _final_env_source = env_final, E_final, src_final
    else:
        A_final = A_best
        env, E_gs, _final_env_source = env_best, E_best_fresh, src_best
    if config.gs_verbose:
        print(f"[iPEPS-AD:1site-tensor] final E={E_gs:.10f}", flush=True)

    if config.return_history:
        history = {
            "energies": _history_energies,
            "step_times": _history_step_times,
            "jit_compile_time": _jit_compile_time,
            "num_steps": len(_history_energies),
            "converged": _converged,
            "stop_reason": _stop_reason,
            "ctm_converged": _hist_ctm_converged,
            "ctm_sv_diff": _hist_ctm_sv_diff,
            "ctm_step_multiplier": _hist_ctm_mult,
            "ctm_stationarity": _hist_ctm_stationarity,
            "final_env_source": _final_env_source,
        }
        if _plog.enabled:
            history["probes"] = _plog.records
        return A_final, env, E_gs, history
    return A_final, env, E_gs


def _maybe_relabel_su_tensor(t: Tensor) -> Tensor:
    """Relabel simple-update tensor labels to standard iPEPS convention if needed."""
    _SU_LABEL_MAP = {"up": "u", "down": "d", "left": "l", "right": "r"}
    current_labels = {idx.label for idx in t.indices}
    if current_labels & {"up", "down", "left", "right"}:
        for old, new in _SU_LABEL_MAP.items():
            if old in current_labels:
                t = t.relabel(old, new)
    return t


def _optimize_gs_ad_2site(
    hamiltonian_gate: jax.Array,
    AB_init: tuple[jax.Array, jax.Array] | tuple[Tensor, Tensor] | None,
    config: iPEPSConfig,
    envs_init: dict[Coord, CTMTensorEnv] | None = None,
):
    """AD-based ground state optimization for 2-site iPEPS unit cell.

    Uses implicit differentiation through the 2-site CTM fixed point
    to compute gradients of energy w.r.t. both site tensors (A, B).

    Always uses the Tensor-protocol path. Raw ``jax.Array`` inputs are
    automatically wrapped as ``DenseTensor`` with trivial U(1) charges.
    """
    if AB_init is not None:
        if not isinstance(AB_init, tuple) or len(AB_init) != 2:
            raise TypeError(
                "For unit_cell='2site', A_init must be None or a tuple (A, B)."
            )
        # Wrap raw arrays as DenseTensor
        AB_init = tuple(
            _wrap_as_dense_tensor(t) if not isinstance(t, Tensor) else t
            for t in AB_init
        )

    init_from_su = False
    if AB_init is None:
        gate = (
            hamiltonian_gate.todense()
            if isinstance(hamiltonian_gate, Tensor)
            else jnp.array(hamiltonian_gate)
        )
        d_phys = gate.shape[0]
        D = config.max_bond_dim

        if config.su_init:
            from tenax.algorithms.ipeps import _perturb_su_start, ipeps
            from tenax.algorithms.ipeps_config import _su_warm_start_config

            # Every field this derives has to be forwarded explicitly, and
            # ``su_independent_bond_lambdas`` is the one that decides what
            # *state* the warm start produces: without it a caller who opted
            # into four independent spectra silently got the shared-spectrum
            # initialisation here, which is exactly the dimerised case the
            # option exists for (#851).
            su_config = _su_warm_start_config(
                max_bond_dim=D,
                num_imaginary_steps=config.num_imaginary_steps,
                dt=config.dt,
                ctm=config.ctm,
                su_independent_bond_lambdas=config.su_independent_bond_lambdas,
                su_engine=config.su_engine,
            )
            _, (A_su, B_su), _ = ipeps(gate, None, su_config, compute_energy=False)
            AB_init = (A_su, B_su)
            if config.su_engine == "rewrite":
                # Off the near-symmetric SU state (#1314).
                AB_init = _perturb_su_start(AB_init)
            init_from_su = True
        else:
            # Random complex128 initialization for 2-site AD (matches variPEPS)
            key_A, key_B = jax.random.split(jax.random.PRNGKey(0))
            kA1, kA2 = jax.random.split(key_A)
            kB1, kB2 = jax.random.split(key_B)
            A_data = jax.random.normal(
                kA1, (D, D, D, D, d_phys)
            ) + 1j * jax.random.normal(kA2, (D, D, D, D, d_phys))
            B_data = jax.random.normal(
                kB1, (D, D, D, D, d_phys)
            ) + 1j * jax.random.normal(kB2, (D, D, D, D, d_phys))
            A = _wrap_as_dense_tensor(A_data)
            B = _wrap_as_dense_tensor(B_data)
            AB_init = (A, B)

    return _optimize_gs_ad_tensor_2site(
        hamiltonian_gate,
        AB_init,
        config,
        envs_init=envs_init,
        _init_from_su=init_from_su,
    )


#: Edge field -> the site leg whose double-layer face it contracts with.
#: Measured: every edge of ``envs[c]`` carries exactly the charges of
#: ``double_layer[c]``'s matching face, on a pair whose four legs all differ
#: (PR #1051 review).
_EDGE_FACE = (("T1", "u"), ("T2", "r"), ("T3", "d"), ("T4", "l"))


def _double_layer_face(site: Tensor, leg: str):
    """``(charges, flow)`` of ``site``'s double-layer face ``leg + "2"``.

    Index arithmetic only -- the charges ``_build_double_layer_tensor`` would
    give that face, without contracting anything: the ket leg fused with its
    bra copy (``bar``: same charges, flipped flow).  The fused flow is the
    bosonic builder's fixed one, or the bra leg's on the graded builder
    (``graded_fuse_pair``); the two agree on the fPEPS site flows.
    """
    from tenax.algorithms._ctm_tensor_init import IN, OUT, _is_fermionic
    from tenax.algorithms._tensor_utils import _compute_fused_charges

    ket = site.indices[site.labels().index(leg)]
    bra = ket.flip_flow()
    if _is_fermionic(site):
        flow = bra.flow
    else:
        flow = {"u": IN, "d": OUT, "l": IN, "r": OUT}[leg]
    return _compute_fused_charges(ket, bra, flow, ket.symmetry), flow


def _check_envs_init_matches_sites(
    envs_init: dict[Coord, CTMTensorEnv], sites: dict[Coord, Tensor]
) -> None:
    """Refuse an ``envs_init`` whose edge D² legs are not the sites' faces.

    A seed built for a different layout (another ``su_grow_layout`` result)
    either fails deep inside the first sweep's contraction (different sector
    counts) or -- same counts, different charge order -- is silently
    contracted against the wrong in-sector basis.  Compares the ordered
    charge list and flow of each edge's D² leg with the face the CTM's double
    layer will have (:func:`_double_layer_face`); index metadata only,
    nothing is built or densified.

    It cannot see a layout change that leaves the fused D² charges identical
    (e.g. FermionParity ``(2, 1)`` vs ``(1, 2)`` at D=3 in the same order):
    there the seed is structurally valid and only its values are stale.
    """
    for coord, site in sites.items():
        for field, leg in _EDGE_FACE:
            face = f"{leg}2"
            edge = getattr(envs_init[coord], field)
            e_ix = edge.indices[edge.labels().index(face)]
            charges, flow = _double_layer_face(site, leg)
            e_q = np.asarray(e_ix.charges)
            # A dense env keeps no flow discipline (measured: its init edges
            # share the face's flow), so only a block-sparse edge's is read.
            flow_bad = isinstance(edge, SymmetricTensor) and e_ix.flow == flow
            if flow_bad or not np.array_equal(e_q, charges):
                raise ValueError(
                    f"envs_init[{coord}].{field} leg {face!r} does not match "
                    f"the site's double layer (charges {e_q.tolist()} vs "
                    f"{np.asarray(charges).tolist()}): the seed was built for "
                    "a different virtual charge layout."
                )


def _optimize_gs_ad_tensor_2site(
    hamiltonian_gate: jax.Array,
    AB_init: tuple[Tensor, Tensor],
    config: iPEPSConfig,
    envs_init: dict[Coord, CTMTensorEnv] | None = None,
    *,
    _init_from_su: bool = False,
):
    """AD-based ground state optimization for 2-site Tensor-protocol iPEPS.

    Uses ``ctm_tensor_converge`` with implicit differentiation through
    the 2-site Tensor-protocol CTM.

    With ``gs_c4v=True`` (recommended), optimizes a single C4v coefficient
    vector and derives B from A via sublattice rotation on the physical leg.
    This enforces A and B to be related by a spin-π rotation, preventing
    the A/B drift that plagues independent 2-site optimization.

    .. warning::

        Without ``gs_c4v=True``, the 2-site AD optimizer is
        unstable and produces unphysical energies.  For antiferromagnetic
        models, prefer ``gs_c4v=True`` or 1-site optimization with
        ``sublattice_rotate_gate()`` + ``gs_c4v=True``.
    """
    # #973: drop any previous run's adjoint seed before this run's first
    # gradient -- see invalidate_implicit_ad_warm_start's docstring.
    invalidate_implicit_ad_warm_start(run_start=True)
    config = _normalize_stall_recovery(config, unit_cell="2site")
    use_c4v = config.gs_c4v
    if not use_c4v:
        import warnings

        if not config.gs_implicit_ad:
            # Issue #328: non-C4v 2-site *explicit* AD is non-variational at
            # finite chi for general models.  The forward-mode AD chain
            # through the finite-sweep CTM reliably finds unphysical
            # minima of <H>_ctm/<psi|psi>_ctm where the surrogate energy
            # falls well below the true ground state.  Bench evidence
            # (D=2 Heisenberg, chi=16, 30 AD steps, Armijo L-BFGS):
            #   gs_explicit_ad_steps=10 -> E = -0.06  (stuck)
            #   gs_explicit_ad_steps=30 -> E = -0.26  (descending, non-var)
            #   gs_explicit_ad_steps=60 -> E = -1.18  (below physical)
            # vs physical ground state E/site = -0.6694.  Implicit AD
            # (gs_implicit_ad=True) lands at E = -0.566 for the same
            # config — variational and close to physical.
            warnings.warn(
                "Non-C4v 2-site *explicit* AD (gs_c4v=False, "
                "gs_implicit_ad=False) is known to be non-variational at "
                "finite chi: the optimizer drifts below the physical "
                "ground state (see issue #328). Set gs_implicit_ad=True "
                "to use the implicit-AD path, which is variational at "
                "chi >= 16 for 2-site Heisenberg. For antiferromagnetic "
                "bipartite models, gs_c4v=True is also a stable option.",
                stacklevel=2,
            )
        else:
            warnings.warn(
                "2-site AD with gs_c4v=False uses the implicit-AD path. "
                "This is variational **only when the CTM environment is a "
                "converged fixed point at the current chi**.  This condition "
                "is automatically satisfied for fixed chi (no ramp, no bump) "
                "and for runs using ctmrg_heuristic_increase_chi=True (in-CTM "
                "bump, #492/#514).  It is NOT satisfied immediately after a "
                "scheduled chi_ramp stage advance or an end-of-outer-step "
                "chi_auto_bump event, where env rows for newly-active chi "
                "indices are zero-initialized; several gradient evaluations "
                "may be required before CTM repopulates them, during which "
                "the optimizer can descend to a non-physical ghost minimum "
                "(see issue #511).  For chi-ramped runs prefer "
                "ctmrg_heuristic_increase_chi=True over scheduled chi_ramp "
                "or end-of-outer-step chi_auto_bump.  Without raising chi "
                "manually, chi >= 16 is typically needed for generic 2-site "
                "Heisenberg.  For antiferromagnetic bipartite models, "
                "consider gs_c4v=True or 1-site with sublattice_rotate_gate().",
                stacklevel=2,
            )
    import optax

    import tenax.algorithms._ctm_energy_ad as _cea
    from tenax.algorithms._checkpoint import (
        _config_to_dict,
        checkpoint_exists,
        gate_fingerprint,
        load_checkpoint,
        save_checkpoint,
        validate_config,
    )
    from tenax.algorithms._ctm_convergence_policy import CTMNotConvergedError
    from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
    from tenax.algorithms._ctm_tensor import (
        compute_energy_ctm_tensor_2site,
    )
    from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
    from tenax.algorithms.ad_utils import (
        CTMRGGradientError,
        _wrap_tensor,
    )
    from tenax.algorithms.ipeps_ad_policy import (
        ctm_converge_kwargs,
        make_ctm_energy_fn,
    )

    gate = (
        hamiltonian_gate.todense()
        if isinstance(hamiltonian_gate, Tensor)
        else jnp.array(hamiltonian_gate)
    )
    d_phys = gate.shape[0]

    A, B = AB_init
    A = A * (1.0 / (A.norm() + 1e-10))
    B = B * (1.0 / (B.norm() + 1e-10))

    ctm_cfg_2s = build_ad_ctm_config(config)
    use_explicit = not config.gs_implicit_ad
    explicit_steps = config.gs_explicit_ad_steps
    explicit_warmup = config.gs_explicit_ad_warmup
    explicit_backward_steps = config.gs_explicit_ad_backward_steps

    # Split-CTM (fuse_virtual_legs=False) 2-site path (#463 Phase 2).
    # Routes the AD energy AND the forward-only CTMs (warm-start, line-search
    # probe, final-env eval) through the split χ²·D⁴ forward so the memory win
    # is real and the line-search φ(α)/dφ(α) land on the SAME fixed point the
    # implicit-AD gradient differentiates.  The 2-site analogue of the 1-site
    # ``use_split`` branch.  Only the simplest stable config is supported;
    # reject the fused-env-coupled schedules up front rather than silently
    # feeding a SplitCTMTensorEnv to fused-only machinery.
    from tenax.algorithms._split_ctm_energy_ad import converge_split_env_2site
    from tenax.algorithms._split_ctm_tensor_energy import (
        compute_energy_split_ctm_tensor_2site,
    )
    from tenax.algorithms.ipeps_ad_policy import validate_split_ctm_config

    use_split_2s = not ctm_cfg_2s.fuse_virtual_legs
    if use_split_2s:
        # Shared single source of truth for the CTMConfig-level rejects
        # (recipe + the χ-changing knobs); see validate_split_ctm_config.
        validate_split_ctm_config(ctm_cfg_2s, config.gs_recipe)
        # iPEPSConfig-level rejects the shared helper can't see: the CTM
        # conv_tol/max_iter/plateau and chi schedules drive fused-only
        # env-padding machinery that crashes on a SplitCTMTensorEnv.
        if (
            config.gs_ctm_conv_tol_schedule is not None
            or config.gs_ctm_max_iter_schedule is not None
            or config.gs_plateau_patience_schedule is not None
            or config.gs_chi_schedule_steps is not None
        ):
            raise NotImplementedError(
                "CTM conv_tol/max_iter/plateau and chi (gs_chi_schedule_steps / "
                "optimize_gs_ad_chi_schedule) schedules are not supported on the "
                "split-CTM path; use fuse_virtual_legs=True."
            )

    def _split_forward_2s(site_tensors, envs_init=None):
        """Forward-only gauge-fixed 2-site split-CTM converge (warm-start/probe/
        final-env).  Lands on the same fixed point the implicit-AD loss
        differentiates so the line-search φ(α)/dφ(α) stay consistent.

        Note: the fused line-search probe honors ``probe_max_iter`` /
        ``probe_conv_tol`` (#503) to shorten HZ φ-probes; those overrides are
        not wired here yet, so split probes run a full converge (perf follow-up,
        same gap as the 1-site split path)."""
        return converge_split_env_2site(
            site_tensors,
            CHECKERBOARD_NEIGHBORS,
            chi=ctm_cfg_2s.chi,
            max_iter=ctm_cfg_2s.max_iter,
            conv_tol=ctm_cfg_2s.conv_tol,
            chi_I=ctm_cfg_2s.chi_I,
            renormalize=ctm_cfg_2s.renormalize,
            min_iter=ctm_cfg_2s.min_iter,
            envs_init=envs_init,
        )

    def _forward_energy_2s(A_norm, B_norm, envs):
        """Forward-only 2-site energy on the accepted envs; split or fused."""
        if use_split_2s:
            return compute_energy_split_ctm_tensor_2site(
                A_norm, B_norm, envs[(0, 0)], envs[(1, 0)], gate, d_phys
            )
        return compute_energy_ctm_tensor_2site(
            A_norm, B_norm, envs[(0, 0)], envs[(1, 0)], gate, d_phys
        )

    # Env warm-start cache — replaces flat env_leaves threading.
    _env_cache_2s: dict[str, dict] = {}

    if envs_init is not None:
        if set(envs_init.keys()) != set(CHECKERBOARD_NEIGHBORS.keys()):
            raise ValueError(
                f"envs_init keys {sorted(envs_init.keys())} must match the "
                f"2-site cell {sorted(CHECKERBOARD_NEIGHBORS.keys())}"
            )
        if use_split_2s:
            raise ValueError(
                "envs_init: the split CTM is not supported; use fuse_virtual_legs=True"
            )
        if (
            ctm_cfg_2s.chi_auto_bump
            or ctm_cfg_2s.ctmrg_heuristic_increase_chi
            or ctm_cfg_2s.chi_ramp is not None
            or config.gs_chi_schedule_steps is not None
        ):
            raise ValueError(
                "envs_init fixes the environment layout; chi_auto_bump, "
                "ctmrg_heuristic_increase_chi, chi_ramp, and a chi schedule "
                "all change it. Turn them off."
            )
        chi_seen = {e.C1.indices[0].dim for e in envs_init.values()}
        if chi_seen != {ctm_cfg_2s.chi}:
            raise ValueError(
                f"envs_init has chi {sorted(chi_seen)}, the CTM config "
                f"chi={ctm_cfg_2s.chi}"
            )
        _check_envs_init_matches_sites(envs_init, {(0, 0): A, (1, 0): B})
        # The first forward the optimizer runs -- both the differentiated
        # loss (make_ctm_energy_fn reads env_cache["envs"] as env_init, see
        # ipeps_ad_policy._ctm_energy_fn) and the grad-free warm-start
        # refresh (_update_env_cache_2s below) -- sees this seed, so the
        # traced CTM keeps the χ-sector layout envs_init was built with
        # (#1035) instead of cold-starting from a tiled/identity env.
        _env_cache_2s["envs"] = envs_init

    # #1098 vs #1035 (rulings R21, R23): a seeded run freezes the seed's
    # layout in the forward CTMs that start from it -- the warm-start refresh
    # and the line-search probes -- so they skip the eager layout phase.
    # The final evaluation ``_eval_fresh_2site`` is cold (no env_init, #899):
    # it never sees the seed, and freezing it would pin the cold-init tiling
    # (the #1098 defect), so it adapts as an unseeded call does.  An
    # unconverged final evaluation falls back via ``_final_eval_use_warm``.
    # Without the seed every call adapts.
    _seeded_layout_kw = {"eager_layout_sweeps": 0} if envs_init is not None else {}

    if use_c4v:
        from tenax.algorithms.ipeps import (
            build_c4v_basis,
            c4v_coeffs_from_tensor,
            c4v_tensor_from_coeffs,
        )

        D_bond = A.todense().shape[0]
        d_loc = A.todense().shape[-1]
        if d_loc != 2:
            raise ValueError(
                "2-site C4v shared-tensor path requires physical dimension "
                f"d=2 (spin-1/2), got d={d_loc}. The sublattice rotation "
                "U = e^{i π σ^y/2} is spin-1/2 specific; higher-spin models "
                "need a model-specific sublattice rotation."
            )
        if config.gs_stall_recovery == "noise":
            raise ValueError(
                "gs_stall_recovery='noise' is incompatible with "
                "gs_c4v=True on the 2-site path (noise recovery assumes "
                "tuple-of-DenseTensor params, not a C4v coefficient vector). "
                "Use gs_stall_recovery='reset' instead."
            )
        tensor_shape = (D_bond, D_bond, D_bond, D_bond, d_loc)
        c4v_basis = jnp.array(build_c4v_basis(D_bond, d_loc))
        c4v_coeffs = c4v_coeffs_from_tensor(A.todense(), c4v_basis)
        A_indices = A.indices
        # Sublattice rotation: B = A with physical leg rotated by U = e^{iπ σ^y/2}
        _U_sub = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=A.todense().dtype)
    else:
        c4v_basis = None
        tensor_shape = None
        A_indices = None
        _U_sub = None

    def _c4v_AB(coeffs_):
        """Build normalized (A, B) DenseTensors from a single C4v coeff vector."""
        A_data = c4v_tensor_from_coeffs(coeffs_, c4v_basis, tensor_shape)
        A_data = A_data / (jnp.linalg.norm(A_data) + 1e-10)
        B_data = jnp.einsum("luRDs,sS->luRDS", A_data, _U_sub)
        return DenseTensor(A_data, A_indices), DenseTensor(B_data, A_indices)

    def _energy_fn_2site(site_tensors, envs, gate_):
        """2-site energy from site_tensors dict and envs dict."""
        return compute_energy_ctm_tensor_2site(
            site_tensors[(0, 0)],
            site_tensors[(1, 0)],
            envs[(0, 0)],
            envs[(1, 0)],
            gate_,
            d_phys,
        )

    # #1049: keyed by value, so a new optimize_gs_ad call reuses the compiled
    # backward.  Lists exactly what the closure captures.
    declare_cache_key(_energy_fn_2site, d_phys)

    _ctm_energy_fn_2s = make_ctm_energy_fn(
        neighbors=CHECKERBOARD_NEIGHBORS,
        gate=gate,
        get_ctm_cfg=lambda: ctm_cfg_2s,
        env_cache=_env_cache_2s,
        use_explicit=use_explicit,
        explicit_warmup=explicit_warmup,
        explicit_steps=explicit_steps,
        explicit_backward_steps=explicit_backward_steps,
        energy_fn=_energy_fn_2site,
        recipe=config.gs_recipe,
    )

    def loss_fn(params):
        if use_c4v:
            A_norm, B_norm = _c4v_AB(params)
        else:
            A_p, B_p = params
            A_norm = A_p * (1.0 / (A_p.norm() + 1e-10))
            B_norm = B_p * (1.0 / (B_p.norm() + 1e-10))
        site_tensors = {(0, 0): A_norm, (1, 0): B_norm}
        energy = _ctm_energy_fn_2s(site_tensors)
        return energy

    def _update_env_cache_2s(params):
        """Re-run forward CTM (no grad) to warm-start next step."""
        if use_c4v:
            A_norm, B_norm = _c4v_AB(params)
        else:
            A_p, B_p = params
            A_norm = A_p * (1.0 / (A_p.norm() + 1e-10))
            B_norm = B_p * (1.0 / (B_p.norm() + 1e-10))
        site_tensors = {(0, 0): A_norm, (1, 0): B_norm}
        if use_split_2s:
            # χ²·D⁴ split forward — no fused double layer is ever built.
            # Schedules/bump are rejected on the split path, so the ε_T /
            # smallest-S trigger fields are unused; set them to 0.0.
            _env_cache_2s["envs"] = _split_forward_2s(
                site_tensors, _env_cache_2s.get("envs", None)
            )
            _env_cache_2s["max_truncation_error"] = 0.0
            _env_cache_2s["max_smallest_S"] = 0.0
            return
        envs, info = python_loop_ctm_converge(
            site_tensors,
            CHECKERBOARD_NEIGHBORS,
            **ctm_converge_kwargs(ctm_cfg_2s, env_init=_env_cache_2s.get("envs", None)),
            **_seeded_layout_kw,
        )
        _refresh_env_cache(_env_cache_2s, envs, info, ctm_cfg_2s, params)
        # Capture ``info.max_truncation_error`` so the end-of-step
        # ``_maybe_bump_chi`` reactive trigger (#472) has an ε_T to
        # compare against.  As of #474 the 2x2 plaquette projector
        # returns a real ε_T (previously a 0.0 placeholder), so reactive
        # bumps fire on the 2-site forward stack with the default recipe.
        _env_cache_2s["max_truncation_error"] = float(info.max_truncation_error)
        # Also capture ``info.max_smallest_S`` (smallest retained SV /
        # largest, per projector SVD) so ``chi_auto_bump_metric =
        # "norm_smallest_S"`` can match variPEPS's literal trigger.
        _env_cache_2s["max_smallest_S"] = float(info.max_smallest_S)

    # Step-boundary layout re-check (layout-recheck plan; R32-R35): a seeded
    # run freezes the seed's chi layout in every forward, and the frozen
    # layout can stop being a top-chi cut as the tensors move -- the
    # optimizer then follows a non-variational branch.  One warm,
    # layout-adapting CTM call per step boundary moves the layout; the line
    # search inside a step stays frozen so phi is one function of alpha.
    # A dense seed has no chi layout (``_chi_layout`` is empty: it skips
    # non-symmetric legs), so a re-check could never see a change -- it would
    # only add one CTM to convergence per step.
    from tenax.algorithms._ctm_python_loop import _chi_layout

    _recheck_on = (
        envs_init is not None
        and config.gs_layout_recheck
        and not use_split_2s
        and bool(_chi_layout(envs_init))
    )

    def _recheck_layout_2s(params_) -> str:
        """Re-check the cached env's layout at ``params_``.

        Returns ``"changed"`` (a change acted on), ``"refused"`` (the layout
        differs but the re-check is unconverged or uncertified, so it is not
        acted on; recorded in ``history["layout_recheck_uncertified"]``) or
        ``"kept"`` (same layout).

        A change is acted on only when the re-check converged (sv criterion)
        AND certified its layout as a global top-chi cut
        (``info.layout_certified``).  The two are separate: the CTM loop can
        report ``converged=True`` after its layout phase hit the eager cap or
        a two-cycle, or after the end-of-call check gave up -- that layout
        is not a certified cut.  An uncertified re-check with a different
        layout is not cached either (every frozen forward would inherit its
        layout, without the reset a change makes); an unconverged one is
        not cached by ``_refresh_env_cache`` itself.
        """
        if use_c4v:
            A_norm, B_norm = _c4v_AB(params_)
        else:
            A_p, B_p = params_
            A_norm = A_p * (1.0 / (A_p.norm() + 1e-10))
            B_norm = B_p * (1.0 / (B_p.norm() + 1e-10))
        site_tensors = {(0, 0): A_norm, (1, 0): B_norm}
        old = _env_cache_2s.get("envs", None)
        envs, info = python_loop_ctm_converge(
            site_tensors,
            CHECKERBOARD_NEIGHBORS,
            **ctm_converge_kwargs(ctm_cfg_2s, env_init=old),
            layout_tie_rtol=config.gs_layout_tie_rtol,
        )
        moved = _layout_changed(old, envs)
        changed = bool(info.converged) and bool(info.layout_certified) and moved
        if info.converged and moved and not changed:
            # Converged but uncertified: keep the previous env.  Caching this
            # one would move the layout of every frozen forward without the
            # reset below.  (Unconverged: ``_refresh_env_cache`` keeps it.)
            return "refused"
        if changed:
            # New shapes: the implicit-AD lambda seed is stale too.
            _drop_env_cache_for_reset(_env_cache_2s)
        _refresh_env_cache(_env_cache_2s, envs, info, ctm_cfg_2s, params_)
        if changed:
            return "changed"
        return "refused" if moved else "kept"

    params = c4v_coeffs if use_c4v else (A, B)
    is_metric_lbfgs = (
        config.gs_metric_precond
        and config.gs_optimizer.lower() == "lbfgs"
        # Metric preconditioning builds its inner product from the fused
        # CTMTensorEnv; the split path stores a SplitCTMTensorEnv, so disable
        # it there rather than feed an incompatible env to the preconditioner.
        # Mirrors the 1-site split guard.
        and not use_split_2s
    )
    if (
        use_split_2s
        and config.gs_metric_precond
        and config.gs_optimizer.lower() in ("lbfgs", "cg")
    ):
        import warnings

        warnings.warn(
            "gs_metric_precond=True is not yet supported on the split-CTM path "
            "(fuse_virtual_legs=False); the metric inner product needs the "
            "fused CTMTensorEnv. Falling back to non-preconditioned optimization.",
            stacklevel=3,
        )
    optimizer = None if is_metric_lbfgs else _build_optimizer(config)
    opt_state = optimizer.init(params) if optimizer is not None else None
    use_ls = _use_line_search(config)
    # Resolve ``gs_line_search_method`` once per dispatch (#509 / codex P2 on
    # #549) — see comment in the 1-site path.  2-site uses ``ctm_cfg_2s``.
    line_search_method = _resolve_line_search_method(config, ctm_cfg_2s)
    is_cg = config.gs_optimizer.lower() == "cg"

    best_energy = float("inf")
    best_params = params
    best_env_cache_2s: dict[str, dict] = {}  # tracked for fresh-CTM warm-start (#317)
    prev_energy = float("inf")
    # Set by every rollback to best_params: the next step re-evaluates an
    # already-evaluated state, so its dE is ~0 by construction and must not
    # count toward convergence.  Only the convergence decisions consume it;
    # delta_energy itself (log, metric preconditioner) stays as measured.
    _rolled_back = False
    # gs_reject_energy_rise: (φ0, χ) of the line search that accepted the
    # current point, checked against the next converged energy.
    _rise_pending = None
    _rise_rejects = 0  # consecutive rejections
    # #1223: the α of the pending accept, and the α cap of the retry after
    # a reject (half the rejected α, halved again on each further reject;
    # None once an accept holds).  The retry then tests a nearer point.
    _rise_alpha = None
    _rise_alpha_cap = None
    prev_grad = None
    cg_direction = None
    prev_precond_grad = None
    log_interval = config.gs_log_interval
    lbfgs_history: list = []
    prev_params_flat: jnp.ndarray | None = None
    prev_grad_flat: jnp.ndarray | None = None
    stall_count = 0  # noise recovery: consecutive line search failures
    # HZ dφ evaluation carried into the next step (see _AcceptedProbeEval).
    # Line searches in a row parked at a CTM fold (#1219).
    _fold = _FoldWatch(config.gs_fold_patience)
    _ls_eval = _AcceptedProbeEval(
        enabled=config.gs_implicit_ad,
        check_policy=True,
        check_adjoint=not use_split_2s,
        explicit_verdict=not use_split_2s,  # #1084
    )
    current_stage_idx = 0
    stage_start_step = 0
    # Rolling buffer of accepted ``||grad||_2`` for the gradient-spike
    # guard (config.gs_grad_spike_ratio).  Bad implicit-AD steps land in
    # a region where the gradient explodes by >10x relative to recent
    # magnitudes; rejecting those steps prevents the v9-style collapse
    # below the QMC floor.
    recent_gnorms_2s: list[float] = []
    # Consecutive "at chi_max with indicator above threshold" counter for
    # the variPEPS §2.8.2 bail-out (config.gs_chi_ceiling_bailout).  Reset
    # on chi bump or when the indicator dips below threshold.
    chi_ceiling_consecutive_2s = 0

    def _reset_env_cache_2s():
        """Roll back the env cache alongside a ``params = best_params`` revert.

        ``_drop_env_cache_for_reset`` always fires: it invalidates the
        implicit-AD λ warm start regardless of ``envs_init`` (#501 --
        after a rollback, the adjoint's cached seed no longer matches
        ``best_params``).  Without ``envs_init`` it also clears the env
        cache outright, because of #518: a reactive/scheduled χ bump may
        have left ``best_env_cache_2s`` at a stale χ, so the next CTM call
        cold-starts at the current ``ctm_cfg_2s.chi`` rather than risk
        restoring the wrong shape.

        With ``envs_init`` set that hazard cannot arise -- the validation
        block above already refuses ``chi_auto_bump`` and
        ``gs_chi_schedule_steps``, so χ is pinned for the whole run.  A bare
        clear would then just cold-start the next forward, silently losing
        the χ-sector layout ``envs_init`` exists to freeze (Task 5 review,
        ruling R17): restore ``best_env_cache_2s`` (the env that matches
        ``best_params``, snapshotted at the same moment -- see the
        ``_should_accept_best`` branch below) instead, or the seed itself
        if no best snapshot exists yet (a rollback before the first
        accepted step).
        """
        _drop_env_cache_for_reset(_env_cache_2s)
        if envs_init is not None:
            _env_cache_2s.update(best_env_cache_2s or {"envs": envs_init})

    def _restore_best_env_2s():
        """Reset for CTMNotConvergedError: restore the best env when it is
        certified converged at ``best_params`` and its chi matches; otherwise
        fall back to _reset_env_cache_2s (see ``_restore_best_env``)."""
        best = best_env_cache_2s.get("envs") if best_env_cache_2s else None
        if _cache_env_known_converged(
            best_env_cache_2s, best_params
        ) and _should_restore_best_env(
            best, ctm_cfg_2s.chi, **_restore_chi_kwargs(ctm_cfg_2s)
        ):
            _drop_env_cache_for_reset(_env_cache_2s)
            _env_cache_2s.update(best_env_cache_2s)
        else:
            _reset_env_cache_2s()

    # Optional trajectory capture (config.return_history).  Always allocated
    # but only populated/returned when the flag is set.
    _history_energies: list[float] = []
    _history_step_times: list[float] = []
    _jit_compile_time: float = 0.0
    _first_step = True
    _converged = False
    # Why the loop ended, for the history (#1220): each exit sets its own.
    _stop_reason = "max_steps"
    # Site 1 of #1059: per-step gradient-forward convergence verdicts.
    _hist_ctm_converged: list[bool] = []
    _hist_ctm_sv_diff: list[float] = []
    _hist_ctm_mult: list = []
    _hist_ctm_stationarity: list[float] = []
    # 1-based steps at which a step-boundary layout change was acted on.
    _layout_changes: list[int] = []
    # The new layout's key (``_layout_key``) per change, and the seed's: a
    # key seen before (the seed included) is a recurrence, A -> B -> A.
    _layout_change_keys: list[str] = []
    _layout_seed_key = _layout_key(envs_init) if _recheck_on else None
    # 1-based steps whose re-check found a different layout but was not acted
    # on (unconverged or uncertified, R10).  Visibility only.
    _layout_recheck_uncertified: list[int] = []
    # The implicit-AD fused forward writes ``forward_converged``; the split
    # and explicit-AD paths do not, so skip the check (and the pop) there.
    # As in the 1-site loop: fused implicit or explicit AD (#1084).
    _site1_check_2s = not use_split_2s
    _adjoint_check_2s = config.gs_implicit_ad and not use_split_2s

    # CTM conv_tol schedule (shared helper with 1-site optimizer)
    _conv_tol_schedule_2s = config.gs_ctm_conv_tol_schedule
    _current_conv_tol_2s = ctm_cfg_2s.conv_tol

    # CTM max_iter schedule (#507): same lookup contract as conv_tol.
    _max_iter_schedule_2s = config.gs_ctm_max_iter_schedule
    _current_max_iter_2s = ctm_cfg_2s.max_iter

    # CTM plateau-patience schedule (independent of conv_tol — see
    # iPEPSConfig.gs_plateau_patience_schedule docstring).
    _patience_schedule_2s = config.gs_plateau_patience_schedule
    _current_patience_2s = ctm_cfg_2s.plateau_patience

    def _get_scheduled_conv_tol_2s(step_idx, num_steps):
        if _conv_tol_schedule_2s is None:
            return _current_conv_tol_2s
        frac = step_idx / max(num_steps, 1)
        tol = _conv_tol_schedule_2s[0][1]
        for threshold, t in _conv_tol_schedule_2s:
            if frac >= threshold:
                tol = t
        return tol

    def _get_scheduled_max_iter_2s(step_idx, num_steps):
        """Look up max_iter from schedule based on step fraction (issue #507)."""
        if _max_iter_schedule_2s is None:
            return _current_max_iter_2s
        frac = step_idx / max(num_steps, 1)
        mi = _max_iter_schedule_2s[0][1]
        for threshold, m in _max_iter_schedule_2s:
            if frac >= threshold:
                mi = m
        return mi

    def _get_scheduled_plateau_patience_2s(step_idx, num_steps):
        if _patience_schedule_2s is None:
            return _current_patience_2s
        frac = step_idx / max(num_steps, 1)
        patience = _patience_schedule_2s[0][1]
        for threshold, p in _patience_schedule_2s:
            if frac >= threshold:
                patience = p
        return patience

    _plog = _ProbeLog("2site-tensor", config.gs_log_probes)

    def loss_fn_fwd(params_):
        """Forward-only loss for line search — warm-starts CTM from env cache."""
        if use_c4v:
            A_norm, B_norm = _c4v_AB(params_)
        else:
            A_p, B_p = params_
            A_norm = A_p * (1.0 / (A_p.norm() + 1e-10))
            B_norm = B_p * (1.0 / (B_p.norm() + 1e-10))
        site_tensors = {(0, 0): A_norm, (1, 0): B_norm}
        if use_split_2s:
            # Same gauge-fixed split forward + split energy as the AD loss, so
            # φ(α) (this probe) and dφ/dα (the implicit-AD gradient) agree.
            _seed_split = _env_cache_2s.get("envs", None)
            envs = _split_forward_2s(site_tensors, _seed_split)
            _env_cache_2s["envs"] = envs
            E_split = float(_forward_energy_2s(A_norm, B_norm, envs))
            _plog.log("phi", E_split, _seed_split)
            return E_split
        _seed_env = _env_cache_2s.get("envs", None)
        envs, info = python_loop_ctm_converge(
            site_tensors,
            CHECKERBOARD_NEIGHBORS,
            **ctm_converge_kwargs(
                ctm_cfg_2s,
                env_init=_seed_env,
                for_probe=True,
            ),
            **_seeded_layout_kw,
        )
        if _site3_reject(info, ctm_cfg_2s):
            _plog.log_phi(float("inf"), _seed_env, info)
            return float("inf")
        # Issue #502: see 1-site loss_fn_fwd above for rationale.
        _env_cache_2s["envs"] = envs
        E_probe = float(
            compute_energy_ctm_tensor_2site(
                A_norm,
                B_norm,
                envs[(0, 0)],
                envs[(1, 0)],
                gate,
                d_phys,
            )
        )
        _plog.log_phi(E_probe, _seed_env, info)
        return E_probe

    # Base charges for SymmetricTensor env-padding (#453).  Same shape
    # infrastructure used by the 1-site auto-bump.  ``A``'s bond charges
    # are fixed across optimization steps, so compute once outside the
    # loop.  Only needed when either the reactive auto-bump or the
    # scheduled-bump (gs_chi_schedule_steps) may fire.  C4v always
    # works in dense coefficient space, so we only inspect A in the
    # non-C4v branch.
    def _bump_charges_2s(site_params) -> np.ndarray | None:
        if use_c4v or not (
            ctm_cfg_2s.chi_auto_bump or config.gs_chi_schedule_steps is not None
        ):
            return None
        # 2-site non-C4v: the first tensor; A and B share the same bond
        # charges in a uniform iPEPS.
        _A_init = site_params[0]
        if not isinstance(_A_init, SymmetricTensor):
            return None
        from tenax.algorithms._ctm_tensor_convergence import _get_base_charges
        from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

        return _get_base_charges(_build_double_layer_tensor(_A_init))

    _bump_base_charges_2s = _bump_charges_2s(params)

    # ---- Checkpoint resume ----------------------------------------
    # When gs_resume=True and a checkpoint exists at gs_checkpoint_path,
    # restore optimizer state and pick up at step `saved_step + 1`.
    # All other branches keep the fresh-init values set above.
    _gate_fp = gate_fingerprint(gate) if config.gs_checkpoint_path is not None else None
    start_step = 0
    _resumed_2s = False
    if config.gs_resume:
        # Fail fast on a typo'd / deleted / never-written checkpoint
        # path rather than silently falling through to fresh init —
        # the user explicitly asked to resume, and a silent fresh
        # start would discard their intended long-run state and begin
        # overwriting checkpoints in the wrong place (Codex P2 review
        # on PR #497).
        if not checkpoint_exists(config.gs_checkpoint_path):
            raise FileNotFoundError(
                f"gs_resume=True but no checkpoint found at "
                f"{config.gs_checkpoint_path!r} (looked for "
                f"'ckpt.last.pkl').  Either point gs_checkpoint_path "
                f"at the directory of a prior run, or set "
                f"gs_resume=False to start fresh."
            )
        bundle = load_checkpoint(config.gs_checkpoint_path)
        validate_config(bundle.get("config", {}), config)

        # Reject silent gate swaps: the checkpoint records the
        # fingerprint of the hamiltonian it was optimized against, so
        # resuming with a different gate (same shape but different
        # bytes — e.g. transverse-field model vs Heisenberg, or J=1
        # vs J=2) is a fatal config-style mismatch.
        saved_fp = bundle.get("hamiltonian_fingerprint")
        if saved_fp is not None and tuple(saved_fp) != _gate_fp:
            raise ValueError(
                "Cannot resume: the hamiltonian gate has changed since the "
                "checkpoint was written.\n"
                f"  saved fingerprint:   {tuple(saved_fp)!r}\n"
                f"  current fingerprint: {_gate_fp!r}\n"
                "If this is intentional, start a fresh run (delete the "
                "checkpoint or point gs_checkpoint_path elsewhere)."
            )

        # Optimizer-defining fields (gs_optimizer, gs_metric_precond)
        # are validated soft, but the saved ``opt_state`` /
        # L-BFGS curvature pytree are only valid for the optimizer
        # they came from.  If either changed across resume, restore
        # the model state (params, envs, energies, schedule) but
        # discard the optimizer history so the new optimizer starts
        # from a fresh state.
        saved_cfg = bundle.get("config", {})
        _opt_compat = (
            saved_cfg.get("gs_optimizer") == config.gs_optimizer
            and saved_cfg.get("gs_metric_precond") == config.gs_metric_precond
        )

        params = bundle["params"]
        best_params = bundle["best_params"]
        # The padding charges above came from the start tensors; with
        # A_init=None those are dense, so a symmetric checkpoint needs them
        # again (#1269).
        _bump_base_charges_2s = _bump_charges_2s(params)
        best_energy = float(bundle["best_energy"])
        prev_energy = float(bundle["prev_energy"])
        # Missing key (pre-#1073 checkpoint): whether that run had just rolled
        # back is unknowable, so assume it did -- invalidating one dE test
        # costs a step, a false convergence costs the run.
        _rolled_back = bool(bundle.get("rolled_back", True))
        _drop_env_cache_for_reset(_env_cache_2s)
        _env_cache_2s.update(bundle.get("env_cache", {}))
        best_env_cache_2s = dict(bundle.get("best_env_cache", {}))
        stall_count = int(bundle.get("stall_count", 0))
        # gs_reject_energy_rise: the φ0 of an accept not yet checked, and the
        # consecutive-reject count.  Old checkpoints have neither: no check.
        _rise_pending = bundle.get("rise_pending")
        _rise_rejects = int(bundle.get("rise_rejects", 0))
        # The retry cap (#1223); an older checkpoint has none: no cap.
        _rise_alpha = bundle.get("rise_alpha")
        _rise_alpha_cap = bundle.get("rise_alpha_cap")

        if _opt_compat:
            if optimizer is not None and bundle.get("opt_state") is not None:
                opt_state = bundle["opt_state"]
            lbfgs_history = list(bundle.get("lbfgs_history") or [])
            prev_params_flat = bundle.get("prev_params_flat")
            prev_grad_flat = bundle.get("prev_grad_flat")
            cg_direction = bundle.get("cg_direction")
            prev_grad = bundle.get("prev_grad")
            prev_precond_grad = bundle.get("prev_precond_grad")
        else:
            import warnings as _warnings

            _warnings.warn(
                "Optimizer-defining config differs from checkpoint "
                f"(saved: gs_optimizer={saved_cfg.get('gs_optimizer')!r}, "
                f"gs_metric_precond={saved_cfg.get('gs_metric_precond')!r}; "
                f"current: gs_optimizer={config.gs_optimizer!r}, "
                f"gs_metric_precond={config.gs_metric_precond!r}). "
                "Restoring params/envs/energies but discarding saved "
                "optimizer history (curvature/momentum will restart fresh).",
                stacklevel=2,
            )
            # The state built before the resume matches the start
            # tensors, not the restored params: their pytree structure
            # (index charges, symmetric blocks) can differ.
            if optimizer is not None:
                opt_state = optimizer.init(params)

        current_stage_idx = int(bundle.get("current_stage_idx", 0))
        stage_start_step = int(bundle.get("stage_start_step", 0))
        saved_chi = bundle.get("ctm_cfg_chi")
        if saved_chi is not None and int(saved_chi) != ctm_cfg_2s.chi:
            ctm_cfg_2s = _replace(ctm_cfg_2s, chi=int(saved_chi))
        saved_conv_tol = bundle.get("current_conv_tol")
        if saved_conv_tol is not None:
            _current_conv_tol_2s = float(saved_conv_tol)
            ctm_cfg_2s = _replace(ctm_cfg_2s, conv_tol=_current_conv_tol_2s)
        saved_patience = bundle.get("current_patience")
        if saved_patience is not None:
            _current_patience_2s = (
                int(saved_patience) if saved_patience is not None else None
            )
            ctm_cfg_2s = _replace(ctm_cfg_2s, plateau_patience=_current_patience_2s)

        start_step = int(bundle["step"]) + 1
        # The checkpoint's tensors were updated after its last evaluation, so
        # the first resumed step re-checks the layout (Codex on #1135).
        _resumed_2s = True
        if config.gs_verbose:
            print(
                f"[iPEPS-AD:2site-tensor] resumed from step {start_step} "
                f"(best E={best_energy:.10f}, chi={ctm_cfg_2s.chi})",
                flush=True,
            )

    # Nested save helper so the three checkpoint-save call sites
    # (end-of-step, mid-loop convergence-bump intercept, mid-loop
    # stall-cap stage-advance) stay in sync.  Captures most state by
    # closure; step-local snapshots (``chi_before``, ``e_prev``) are
    # passed explicitly so the caller controls the "did chi change /
    # did we accept a new best this step" detection.
    # Same-step rewrite guard — see ``_ckpt_written_1s`` in the 1-site path.
    _ckpt_written_2s = {"last": None, "best": None}

    def _maybe_save_2s_checkpoint(
        step: int,
        chi_before: int,
        e_prev: float,
        *,
        force_last: bool = False,
    ) -> None:
        if config.gs_checkpoint_path is None:
            return
        chi_changed = ctm_cfg_2s.chi != chi_before
        # ``!=`` not ``<``: a re-measure of best_params can raise best_energy
        # (#1095), and the on-disk best must follow it.
        is_new_best = best_energy != e_prev and _ckpt_written_2s["best"] != step
        should_save_last = (
            force_last or chi_changed or (step + 1) % config.gs_checkpoint_every == 0
        ) and _ckpt_written_2s["last"] != step
        if not (should_save_last or is_new_best):
            return
        _ckpt_state = {
            "step": step,
            "config": _config_to_dict(config),
            "hamiltonian_fingerprint": _gate_fp,
            "params": params,
            "best_params": best_params,
            "best_energy": float(best_energy),
            "prev_energy": float(prev_energy),
            "rolled_back": bool(_rolled_back),
            "env_cache": dict(_env_cache_2s),
            "best_env_cache": dict(best_env_cache_2s),
            "opt_state": opt_state,
            "lbfgs_history": list(lbfgs_history),
            "prev_params_flat": prev_params_flat,
            "prev_grad_flat": prev_grad_flat,
            "cg_direction": cg_direction,
            "prev_grad": prev_grad,
            "prev_precond_grad": prev_precond_grad,
            "stall_count": stall_count,
            "rise_pending": _rise_pending,
            "rise_rejects": _rise_rejects,
            "rise_alpha": _rise_alpha,
            "rise_alpha_cap": _rise_alpha_cap,
            "current_stage_idx": current_stage_idx,
            "stage_start_step": stage_start_step,
            "ctm_cfg_chi": ctm_cfg_2s.chi,
            "current_conv_tol": _current_conv_tol_2s,
            "current_patience": _current_patience_2s,
        }
        if should_save_last:
            save_checkpoint(_ckpt_state, config.gs_checkpoint_path)
            _ckpt_written_2s["last"] = step
        if is_new_best:
            save_checkpoint(_ckpt_state, config.gs_checkpoint_path, is_best=True)
            _ckpt_written_2s["best"] = step

    # Enable per-backward ``||lam||`` extraction in the implicit-AD F3 path
    # only when a consumer is reading them (verbose logging in this loop).
    # Default-off saves one ``jax.device_get`` per env-leaf per gradient
    # call on production runs (codex PR #524 P2).  Restore via ``finally``
    # below so an exception in the loop or in the post-loop fresh-CTM eval
    # does not leak the diagnostics flag (codex PR #524 follow-up).
    if config.gs_implicit_ad and config.gs_verbose:
        from tenax.algorithms._ctm_energy_ad import (
            set_implicit_ad_norm_diagnostics,
        )

        _prev_norm_diag = set_implicit_ad_norm_diagnostics(True)
    else:
        set_implicit_ad_norm_diagnostics = None  # type: ignore[assignment]
        _prev_norm_diag = None

    try:
        _log_ad_compile_notice(config)
        # Sentinel for the post-loop checkpoint flush, as in the 1-site path.
        _chi_at_step_start = None
        _su_guard = _su_start_guard_armed(_init_from_su, start_step)
        for step in range(start_step, config.gs_num_steps):
            set_ctm_warning_step(step)
            # Snapshots for checkpoint "did chi change / new best" detection.
            # ``best_energy`` changes only when a best is accepted (a
            # decrease, or a re-measure of best_params that may rise, #1095),
            # so a ``!=`` comparison after the step body identifies it.  Both
            # snapshots are passed to ``_maybe_save_2s_checkpoint`` at every
            # save call site so the helper can decide what to flush.
            _best_energy_at_step_start = best_energy
            _chi_at_step_start = ctm_cfg_2s.chi
            # Update conv_tol if schedule is active
            if _conv_tol_schedule_2s is not None:
                new_tol = _get_scheduled_conv_tol_2s(step, config.gs_num_steps)
                if new_tol != _current_conv_tol_2s:
                    _current_conv_tol_2s = new_tol
                    ctm_cfg_2s = _replace(ctm_cfg_2s, conv_tol=new_tol)
            # Update max_iter if schedule is active (#507)
            if _max_iter_schedule_2s is not None:
                new_max_iter = _get_scheduled_max_iter_2s(step, config.gs_num_steps)
                if new_max_iter != _current_max_iter_2s:
                    _current_max_iter_2s = new_max_iter
                    ctm_cfg_2s = _replace(ctm_cfg_2s, max_iter=new_max_iter)
            # Update plateau_patience if schedule is active
            if _patience_schedule_2s is not None:
                new_patience = _get_scheduled_plateau_patience_2s(
                    step, config.gs_num_steps
                )
                if new_patience != _current_patience_2s:
                    _current_patience_2s = new_patience
                    ctm_cfg_2s = _replace(ctm_cfg_2s, plateau_patience=new_patience)

            if config.return_history:
                _step_t0 = _time.perf_counter()
            _site1_ok = None
            try:
                _recheck = (
                    _recheck_layout_2s(params)
                    if _recheck_on and (step > start_step or _resumed_2s)
                    else "off"
                )
                if _recheck == "refused":
                    _layout_recheck_uncertified.append(step + 1)
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD:2site-tensor] step {step + 1}/"
                            f"{config.gs_num_steps} chi layout re-check found "
                            "a different layout but it is not certified (or "
                            "not converged) -- not acted on",
                            flush=True,
                        )
                if _recheck == "changed":
                    _layout_changes.append(step + 1)
                    _new_key = _layout_key(_env_cache_2s["envs"])
                    _recurred = _new_key == _layout_seed_key or (
                        _new_key in _layout_change_keys
                    )
                    _layout_change_keys.append(_new_key)
                    if _recurred:
                        import warnings

                        warnings.warn(
                            f"optimize_gs_ad: at step {step + 1} the chi layout "
                            f"{_new_key} recurred (seen earlier in this run; "
                            f"seed {_layout_seed_key}, changes "
                            f"{_layout_change_keys[:-1]}).  The step-boundary "
                            "re-check is flip-flopping between layouts.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    # The HZ dphi evaluation carried from the last line search
                    # was computed on the old layout: drop it so
                    # value_and_grad runs on the new one.
                    _ls_eval.discard()
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    # Every optax optimizer: Adam moments from the old layout
                    # would steer the first update on the new one (Codex on #1135).
                    if optimizer is not None:
                        opt_state = optimizer.init(params)
                    # Energies on different layouts are not comparable: the
                    # old best may sit on the branch the old layout made.
                    best_energy = float("inf")
                    best_params = params
                    # Never empty: a rollback must restore THIS layout, not
                    # fall back to envs_init (_reset_env_cache_2s).
                    best_env_cache_2s = dict(_env_cache_2s)
                    # The next dE is across layouts.  prev_energy is kept
                    # finite: the metric preconditioner takes |dE| as its
                    # shift, and an infinite one zeroes the direction.
                    _rolled_back = True
                    recent_gnorms_2s.clear()
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD:2site-tensor] step {step + 1}/"
                            f"{config.gs_num_steps} chi layout changed -- "
                            "re-evaluating on the new layout, optimizer "
                            f"state cleared (layout {_new_key}"
                            + (", recurred" if _recurred else "")
                            + ")",
                            flush=True,
                        )
                _reused = _ls_eval.take(params, ctm_cfg_2s)
                _reused_diag = None
                if _reused is not None:
                    energy_val, grads, _probe_dt = _reused
                    # #1059 site 1 checks the probe's own forward (#1062 reuse).
                    _reused_diag = _ls_eval.reused_diagnostics
                    if config.return_history:
                        _step_t0 -= _probe_dt  # step_times = this point's grad eval
                else:
                    if _site1_check_2s:
                        _cea.reset_forward_diagnostics()
                    energy_val, grads = _site1_value_and_grad(
                        loss_fn,
                        params,
                        enabled=_site1_check_2s,
                        step_index=step + 1,
                        ctm_cfg=ctm_cfg_2s,
                    )
                    grads = _euclidean_grads(grads)
                if _adjoint_check_2s:
                    # #1004: refuse a gradient whose adjoint solve failed,
                    # before the step records anything.
                    _site1_adjoint_check(
                        step + 1,
                        ctm_cfg_2s,
                        policy=True,
                        diagnostics=_reused_diag,
                    )
                if _site1_check_2s:
                    _site1_ok = _site1_forward_info(
                        step + 1,
                        ctm_cfg_2s,
                        (
                            _hist_ctm_converged,
                            _hist_ctm_sv_diff,
                            _hist_ctm_mult,
                            _hist_ctm_stationarity,
                        ),
                        diagnostics=_reused_diag,
                    )
            except (CTMRGGradientError, CTMNotConvergedError) as exc:
                if isinstance(exc, CTMNotConvergedError):
                    # #1059 section 3: restore the converged best env rather
                    # than cold-start; checkpoint and re-raise when recovery
                    # is impossible (the reset target is the failing point,
                    # no best accepted yet, budget spent, or not "reset").
                    if (
                        params is best_params
                        or best_energy == float("inf")
                        or config.gs_stall_recovery != "reset"
                        or stall_count + 1 > config.gs_stall_recovery_retries
                    ):
                        _maybe_save_2s_checkpoint(
                            step, ctm_cfg_2s.chi, best_energy, force_last=True
                        )
                        raise
                    _log_ctm_not_converged_reset(
                        exc,
                        conv_tol=ctm_cfg_2s.conv_tol,
                        n_reset=stall_count + 1,
                        retries=config.gs_stall_recovery_retries,
                        verbose=config.gs_verbose,
                    )
                    stall_count += 1
                    params = best_params
                    _restore_best_env_2s()
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                        opt_state = optimizer.init(params)
                    # Same streak contract as the CTMRGGradientError branch.
                    chi_ceiling_consecutive_2s = 0
                    _rolled_back = True  # next step's dE cannot converge
                    continue
                _logger.warning(
                    "[iPEPS-AD] %s at step %d — skipping, triggering stall recovery",
                    _gradient_error_text(exc),
                    step,
                )
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD:2site-tensor] step {step + 1}/{config.gs_num_steps} "
                        f"{_gradient_error_text(exc)} — stall recovery",
                        flush=True,
                    )
                stall_count += 1
                if (
                    config.gs_stall_recovery == "noise"
                    and stall_count <= config.gs_noise_recovery_retries
                ):
                    noise_key = jax.random.PRNGKey(step * 1000 + stall_count)
                    if use_c4v:
                        noise = config.gs_noise_amplitude * _random_noise(
                            noise_key, params.shape, params.dtype
                        )
                        params = params + noise * jnp.linalg.norm(params)
                        params = params / (jnp.linalg.norm(params) + 1e-10)
                    else:
                        noisy_params = []
                        for i, p in enumerate(params):
                            k = jax.random.fold_in(noise_key, i)
                            data = p.todense()
                            noise = config.gs_noise_amplitude * _random_noise(
                                k, data.shape, data.dtype
                            )
                            noisy = data + noise * jnp.linalg.norm(data)
                            noisy = noisy / (jnp.linalg.norm(noisy) + 1e-10)
                            noisy_params.append(_wrap_tensor(noisy, p))
                        params = tuple(noisy_params)
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                elif config.gs_stall_recovery == "reset":
                    # Cap on CTMRGGradientError-driven reset path (#454 follow-up,
                    # codex review on PR #457).
                    if stall_count > config.gs_stall_recovery_retries:
                        n_resets_done = stall_count - 1
                        if config.gs_verbose:
                            print(
                                f"[iPEPS-AD] CTM-error stall budget exhausted after "
                                f"{n_resets_done} resets, "
                                f"returning best E={best_energy:.10f}",
                                flush=True,
                            )
                        _stop_reason = "ctm_error_budget"
                        break
                    params = best_params
                    _rolled_back = True  # next step's dE cannot converge
                    # #518 / R17: see _reset_env_cache_2s's docstring -- with
                    # envs_init set, restore the seed's env instead of a bare
                    # clear, since envs_init already pins χ.
                    _reset_env_cache_2s()
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                        opt_state = optimizer.init(params)
                # Counter-reset contract (codex PR #524 follow-up): the
                # ``gs_chi_ceiling_bailout`` docstring states the streak
                # resets on stall recovery.  This branch is the
                # ``CTMRGGradientError`` recovery path, so clear the
                # counter before the ``continue`` — otherwise a
                # recovered CTM-error step would still count toward the
                # K-consecutive bail-out trigger.
                chi_ceiling_consecutive_2s = 0
                continue
            energy_float = float(energy_val)

            if config.return_history:
                _step_dt = _time.perf_counter() - _step_t0
                if _first_step:
                    _jit_compile_time = float(_step_dt)
                    _first_step = False
                else:
                    _history_step_times.append(float(_step_dt))
                _history_energies.append(energy_float)

            # gs_reject_energy_rise: the converged energy at a line-search-accepted
            # point must not be above that search's φ0 (a φ probe can stop on a CTM
            # plateau below the fixed point).  Roll back before the bad point can
            # update the env cache, best-state tracking or the curvature history.
            _pending, _rise_pending = _rise_pending, None
            _rise_threshold = _energy_rise_threshold(_pending, ctm_cfg_2s.conv_tol)
            if config.gs_reject_energy_rise and _accepted_step_rose(
                energy_float,
                _pending,
                chi=_rise_chi(ctm_cfg_2s, _env_cache_2s.get("envs")),
                rolled_back=_rolled_back,
                threshold=_rise_threshold,
            ):
                _rise_rejects += 1
                _log_energy_rise_reject(
                    "2site-tensor",
                    step,
                    config.gs_num_steps,
                    _pending[0],
                    energy_float,
                    _rise_rejects,
                    config.gs_stall_recovery_retries,
                    config.gs_verbose,
                    threshold=_rise_threshold,
                )
                params = best_params
                _stop = _energy_rise_stop(
                    _rise_rejects,
                    config.gs_stall_recovery_retries,
                )
                if _stop is not None:
                    _log_energy_rise_stop(
                        _stop, _rise_rejects, best_energy, config.gs_verbose
                    )
                    _stop_reason = _stop
                    break
                _rolled_back = True  # next step re-measures best_params
                _rise_alpha_cap = _retry_alpha_cap(_rise_alpha)  # #1223: a nearer retry
                _reset_env_cache_2s()  # #518 / R17
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                continue
            if _pending is not None and not _rolled_back:
                _rise_rejects = 0  # an accepted step held its decrease
                _rise_alpha_cap = None

            # Update env cache for warm-starting next step
            _update_env_cache_2s(params)

            grad_norm_val = _grad_l2_norm(grads)

            # Gradient-spike guard: reject steps whose new ||grad||_2 exceeds
            # ``gs_grad_spike_ratio * max(median(recent), 1.0)``.  See
            # project_v9_collapse_findings.md — non-variational drift shows up
            # as a >10x gradient blowup before the best_energy crosses the QMC
            # floor.  We check BEFORE updating best so the bad step never gets
            # accepted as the new best.
            if (
                config.gs_grad_spike_ratio is not None
                and len(recent_gnorms_2s) >= 1
                and best_energy < float("inf")
            ):
                # ``len >= 1`` (was ``>= 2``, codex PR #524 P2): with
                # ``gs_grad_spike_window == 1`` the buffer is trimmed back to
                # length 1 each step, so the previous ``>= 2`` guard silently
                # disabled the spike check for that valid config.  ``len == 1``
                # is enough: the median is just the prior step's gradient norm,
                # which is the right baseline for "is this step a >5x jump?".
                spike_floor = max(float(np.median(recent_gnorms_2s)), 1.0)
                if grad_norm_val > config.gs_grad_spike_ratio * spike_floor:
                    params = best_params
                    _rolled_back = True  # next step's dE cannot converge
                    # #518 / R17: see _reset_env_cache_2s's docstring.
                    _reset_env_cache_2s()
                    # Clear the rolling buffer too (codex PR #524 P1): if a chi
                    # bump or stall recovery has shifted the legitimate
                    # gradient scale upward, the stale median would keep
                    # tripping the guard on every subsequent step, locking the
                    # optimizer into perpetual rollback.  Re-seed from the
                    # rolled-back state instead.
                    recent_gnorms_2s.clear()
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                        opt_state = optimizer.init(params)
                    _logger.warning(
                        "[iPEPS-AD:2site-tensor] step %d/%d gradient spike "
                        "|g|=%.3e > %.1fx median %.3e — rolling back to best",
                        step + 1,
                        config.gs_num_steps,
                        grad_norm_val,
                        config.gs_grad_spike_ratio,
                        spike_floor,
                    )
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD:2site-tensor] step {step + 1}/{config.gs_num_steps} "
                            f"|g|={grad_norm_val:.3e} spike "
                            f"(>{config.gs_grad_spike_ratio:.1f}x median {spike_floor:.3e}) "
                            f"— rollback to best, clear L-BFGS history",
                            flush=True,
                        )
                    continue
            recent_gnorms_2s.append(grad_norm_val)
            if len(recent_gnorms_2s) > config.gs_grad_spike_window:
                recent_gnorms_2s.pop(0)

            if _should_accept_best(
                current_best=best_energy,
                candidate=energy_float,
                floor=config.gs_energy_floor,
                # #1095: a certified re-measure of best_params (after a
                # rollback) replaces best_energy even when higher.
                remeasured=params is best_params
                and _remeasure_certified(_site1_ok, _env_cache_2s),
            ):
                best_energy = energy_float
                best_params = params
                best_env_cache_2s = dict(
                    _env_cache_2s
                )  # snapshot for warm-start (#317)

            delta_energy = abs(energy_float - prev_energy)
            logged = False
            if config.gs_verbose and _should_log_step(
                step, config.gs_num_steps, log_interval
            ):
                _log_ad_step(
                    "2site-tensor",
                    step,
                    config.gs_num_steps,
                    energy_float,
                    delta_energy,
                    best_energy,
                    grad_norm=grad_norm_val,
                )
                # Implicit-AD adjoint diagnostics: surface ||lam||/||init_lam||
                # amplification so chi-ceiling collapse runs (e.g. v9d/v9h)
                # have a smoking-gun trace.  Populated by the fused fixed-point
                # backward; empty dict on the explicit-AD path.
                #
                # ``resid`` is the one to read: ``converged`` reports only
                # that the solver hit its own stopping criterion, which is a
                # different norm from the gate's and so can be True while the
                # relative residual is 1e-2 (#824).  Unlike ||lam||/amp it is
                # not gated on _F3_DIAG_COMPUTE_NORMS, so it is always real.
                if config.gs_implicit_ad:
                    from tenax.algorithms._ctm_energy_ad import (
                        get_last_implicit_ad_diagnostics,
                    )

                    _diag = get_last_implicit_ad_diagnostics()
                    if _diag:
                        print(
                            f"[iPEPS-AD:2site-tensor] step {step + 1}/{config.gs_num_steps} "
                            f"GMRES n_iter={_diag.get('n_iter', '?')} "
                            f"converged={_diag.get('converged', '?')} "
                            f"resid={_diag.get('adjoint_residual', float('nan')):.3e} "
                            f"diverged={_diag.get('diverged', '?')} "
                            f"||lam||={_diag.get('lam_norm', float('nan')):.3e} "
                            f"amp={_diag.get('amplification', float('nan')):.3e}",
                            flush=True,
                        )
                logged = True

            prev_energy = energy_float
            _conv_dE = float("inf") if _rolled_back else delta_energy
            _rolled_back = False
            _skip_conv, _su_guard = _su_guard, False
            if not _skip_conv and _converged_outer(config, _conv_dE, grad_norm_val):
                # #455 PR2: at non-final χ stages, treat convergence as a
                # signal to advance to the next stage rather than exit.
                # Mirrors the 1-site convergence-block intercept, including
                # the reactive ε_T bump (#472 codex review on PR #473):
                # converged-at-too-small-χ runs must apply the requested
                # auto-bump before exiting so the final env reflects the
                # bumped χ, and the bump can also unstick a stalled-at-χ_old
                # landscape via the ``continue`` below.
                chi_before_bump = ctm_cfg_2s.chi
                last_eps_t = float(_env_cache_2s.get("max_truncation_error", 0.0))
                ctm_cfg_2s, _env_cache_2s = _maybe_bump_chi(
                    ctm_cfg_2s,
                    _env_cache_2s,
                    last_eps_t,
                    base_charges=_bump_base_charges_2s,
                )
                if config.gs_chi_schedule_steps is not None:
                    steps_in_stage = (step + 1) - stage_start_step
                    _gn_for_bump = (
                        grad_norm_val
                        if grad_norm_val is not None
                        else (
                            _grad_l2_norm(grads)
                            if config.gs_conv_criterion != "dE"
                            else 0.0
                        )
                    )
                    (
                        ctm_cfg_2s,
                        _env_cache_2s,
                        new_stage_idx,
                        bump_fired,
                        _,
                    ) = _advance_chi_stage_if_due(
                        ctm_cfg_2s,
                        _env_cache_2s,
                        chi_schedule=config.gs_chi_schedule_steps,
                        current_stage_idx=current_stage_idx,
                        steps_in_stage=steps_in_stage,
                        config=config,
                        grad_norm=_gn_for_bump,
                        delta_energy=_conv_dE,
                        stall_count=stall_count,
                        base_charges=_bump_base_charges_2s,
                    )
                    # Codex review (PR #467): decouple the schedule index
                    # advance from bump_fired so idempotent advances
                    # (bump_fired=False AND new_stage_idx>current_stage_idx)
                    # still continue rather than fall through to break.
                    stage_advanced = new_stage_idx != current_stage_idx
                    if stage_advanced:
                        current_stage_idx = new_stage_idx
                        stage_start_step = step + 1
                else:
                    bump_fired = False
                    stage_advanced = False
                if ctm_cfg_2s.chi != chi_before_bump:
                    # Reactive (#472) or scheduled (#455) bump fired —
                    # fresh landscape, fresh stall budget.  Gated on the
                    # χ delta so a reactive-only bump also clears state.
                    stall_count = 0
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                        opt_state = optimizer.init(params)
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD step {step + 1}] converged at "
                            f"chi={chi_before_bump} → bumping to "
                            f"chi={ctm_cfg_2s.chi} (#455 PR2 / #472)",
                            flush=True,
                        )
                if bump_fired or stage_advanced:
                    # Force a checkpoint on stage advance before continuing
                    # so a crash inside the next stage's first step doesn't
                    # roll back across the boundary (Codex P2 #497).
                    _maybe_save_2s_checkpoint(
                        step,
                        _chi_at_step_start,
                        _best_energy_at_step_start,
                        force_last=True,
                    )
                    continue
                if config.gs_verbose:
                    if not logged:
                        _log_ad_step(
                            "2site-tensor",
                            step,
                            config.gs_num_steps,
                            energy_float,
                            delta_energy,
                            best_energy,
                            grad_norm=grad_norm_val,
                        )
                    _log_ad_converged(
                        "2site-tensor",
                        step,
                        delta_energy,
                        config.gs_conv_tol,
                        grad_norm=grad_norm_val,
                        grad_norm_tol=config.gs_grad_norm_tol,
                        criterion=config.gs_conv_criterion,
                    )
                _converged = True
                _stop_reason = "converged"
                break

            # Compute search direction
            if is_cg:
                # ``not use_split_2s``: the multisite metric inner product
                # consumes the fused CTMTensorEnv edge fields; on the split
                # path the cache holds a SplitCTMTensorEnv, so fall back to
                # plain CG (a warning was emitted up front).  Mirrors the
                # 1-site guard and is_metric_lbfgs.
                if config.gs_metric_precond and not use_c4v and not use_split_2s:
                    from tenax.algorithms._metric_precond import (
                        precondition_gradient_multisite,
                    )

                    envs_cached = _env_cache_2s["envs"]
                    A_g, B_g = grads
                    envs_m = {(0, 0): envs_cached[(0, 0)], (1, 0): envs_cached[(1, 0)]}
                    sites_m = {(0, 0): params[0], (1, 0): params[1]}
                    grads_m = {(0, 0): A_g, (1, 0): B_g}
                    delta_metric = delta_energy if step > 0 else _tree_dot(grads, grads)
                    z_dict = precondition_gradient_multisite(
                        sites_m, envs_m, grads_m, delta_metric, config
                    )
                    z = (
                        _wrap_tensor(z_dict[(0, 0)], A_g),
                        _wrap_tensor(z_dict[(1, 0)], B_g),
                    )
                    neg_z = jax.tree.map(lambda g: -g, z)
                    if prev_precond_grad is not None and cg_direction is not None:
                        z_diff = jax.tree.map(lambda a, b: a - b, z, prev_precond_grad)
                        num = _tree_dot(grads, z_diff)
                        den = _tree_dot(prev_grad, prev_precond_grad)
                        beta = max(0.0, num / den) if den > 1e-30 else 0.0
                        cg_direction = _tree_add(neg_z, _tree_scale(cg_direction, beta))
                    else:
                        cg_direction = neg_z
                    prev_precond_grad = z
                else:
                    neg_grad = jax.tree.map(lambda g: -g, grads)
                    if prev_grad is not None and cg_direction is not None:
                        beta = _cg_beta_pr(grads, prev_grad)
                        cg_direction = _tree_add(
                            neg_grad, _tree_scale(cg_direction, beta)
                        )
                    else:
                        cg_direction = neg_grad
                prev_grad = grads
                direction = cg_direction
            elif is_metric_lbfgs:
                from tenax.algorithms._metric_precond import (
                    keep_lbfgs_pair,
                    lbfgs_two_loop,
                )

                if use_c4v:
                    p_flat = params
                    g_flat = grads
                else:
                    from tenax.algorithms._metric_precond import (
                        precondition_gradient_multisite,
                    )

                    A_cur, B_cur = params
                    A_g, B_g = grads
                    p_flat = jnp.concatenate(
                        [
                            A_cur.todense().reshape(-1),
                            B_cur.todense().reshape(-1),
                        ]
                    )
                    g_flat = jnp.concatenate(
                        [
                            A_g.todense().reshape(-1),
                            B_g.todense().reshape(-1),
                        ]
                    )

                if prev_params_flat is not None:
                    s = p_flat - prev_params_flat
                    y = g_flat - prev_grad_flat
                    sy = float(jnp.real(jnp.vdot(s, y)))
                    if keep_lbfgs_pair(s, y):
                        rho = 1.0 / sy
                        lbfgs_history.append((s, y, rho))
                        if len(lbfgs_history) > 10:
                            lbfgs_history.pop(0)
                prev_params_flat = p_flat
                prev_grad_flat = g_flat

                if use_c4v:
                    direction_flat = lbfgs_two_loop(g_flat, lbfgs_history, lambda v: v)
                    direction = -direction_flat
                else:
                    envs_cached = _env_cache_2s["envs"]
                    envs_m = {(0, 0): envs_cached[(0, 0)], (1, 0): envs_cached[(1, 0)]}
                    sites_m = {(0, 0): A_cur, (1, 0): B_cur}
                    delta_metric = (
                        delta_energy
                        if step > 0
                        else float(jnp.real(jnp.vdot(g_flat, g_flat)))
                    )
                    n_A = A_cur.todense().size

                    def h0_matvec(v):
                        v_A = v[:n_A]
                        v_B = v[n_A:]
                        D_b = A_cur.todense().shape[0]
                        d_l = A_cur.todense().shape[-1]
                        grads_v = {
                            (0, 0): _wrap_tensor(
                                v_A.reshape(D_b, D_b, D_b, D_b, d_l), A_cur
                            ),
                            (1, 0): _wrap_tensor(
                                v_B.reshape(D_b, D_b, D_b, D_b, d_l), B_cur
                            ),
                        }
                        z_dict = precondition_gradient_multisite(
                            sites_m, envs_m, grads_v, delta_metric, config
                        )
                        return jnp.concatenate(
                            [
                                z_dict[(0, 0)].reshape(-1),
                                z_dict[(1, 0)].reshape(-1),
                            ]
                        )

                    direction_flat = lbfgs_two_loop(g_flat, lbfgs_history, h0_matvec)
                    D_b = A_cur.todense().shape[0]
                    d_l = A_cur.todense().shape[-1]
                    dir_A = -direction_flat[:n_A].reshape(D_b, D_b, D_b, D_b, d_l)
                    dir_B = -direction_flat[n_A:].reshape(D_b, D_b, D_b, D_b, d_l)
                    direction = (
                        _wrap_tensor(dir_A, A_cur),
                        _wrap_tensor(dir_B, B_cur),
                    )
            elif optimizer is not None:
                updates, opt_state = optimizer.update(grads, opt_state, params)
                direction = updates
            else:
                direction = jax.tree.map(lambda g: -g, grads)

            # Issue #328: kill the radial component of the search direction
            # so the line-search chord stays on-manifold to first order.
            # ``_normalize_params`` projects the final iterate back to unit
            # norm, but the intermediate chord ``params + alpha * direction``
            # drifts off the sphere proportional to ``alpha * <params, dir>``
            # — for a Euclidean L-BFGS direction this can be large and push
            # the line search into non-variational CTM regions before
            # retraction.  Stale curvature pairs accumulated on that chord
            # then corrupt subsequent L-BFGS steps.
            if not use_c4v:
                direction = _tangent_project_unit(direction, params)

            if use_ls:
                # Snapshot for env-cache restore after the line search; see
                # ``_restore_env_cache_after_line_search`` (#502 Codex P1).
                _ls_env_snap = (
                    "envs" in _env_cache_2s,
                    _env_cache_2s.get("envs"),
                )
                _plog.step = step + 1
                _plog.alpha = float("nan")
                _fold_hit = False
                if line_search_method == "hager_zhang":
                    from tenax.algorithms._line_search import (
                        LineSearchAborted,
                        hager_zhang_line_search,
                    )

                    slope = _tree_dot(grads, direction)
                    if slope >= 0:
                        direction = jax.tree.map(lambda g: -g, grads)
                        if not use_c4v:
                            direction = _tangent_project_unit(direction, params)
                        slope = _tree_dot(grads, direction)
                        if is_metric_lbfgs:
                            lbfgs_history.clear()

                    hz_counter = {"phi": 0, "dphi": 0}
                    _ls_eval.start()
                    _fold.start()

                    def _phi(alpha):
                        hz_counter["phi"] += 1
                        trial = _normalize_params(
                            _tree_add(params, _tree_scale(direction, alpha))
                        )
                        # Warm-start from the step's env, not the last probe's (which the
                        # #502 write-back left in the cache): dphi0 is the slope of the
                        # branch through alpha = 0, and an env carried down from a larger
                        # alpha can fail to converge in the sweep budget and be rejected
                        # as +inf (#1059) right where the decrease is.  dphi
                        # at this alpha still reuses this probe's env.
                        _restore_env_cache_after_line_search(
                            _env_cache_2s, _ls_env_snap
                        )
                        _plog.alpha = alpha
                        try:
                            return _fold.phi(loss_fn_fwd(trial))
                        finally:
                            _plog.alpha = float("nan")

                    def _dphi(alpha):
                        hz_counter["dphi"] += 1
                        trial = _normalize_params(
                            _tree_add(params, _tree_scale(direction, alpha))
                        )
                        # Keeps the energy too: on acceptance at this α the next step
                        # reuses this evaluation instead of repeating it.
                        _plog.alpha = alpha
                        try:
                            g = _ls_eval.probe(
                                loss_fn,
                                alpha,
                                trial,
                                ctm_cfg_2s,
                                **_probe_log_kw(_plog, _env_cache_2s),
                            )
                        finally:
                            _plog.alpha = float("nan")
                        if g is None:  # unconverged forward rejected (#1059)
                            _fold.rejected()
                            raise LineSearchAborted
                        return _tree_dot(g, direction)

                    dir_norm = math.sqrt(max(_tree_dot(direction, direction), 1e-30))
                    param_norm = math.sqrt(max(_tree_dot(params, params), 1e-30))
                    alpha0 = min(1.0, 0.1 * param_norm / dir_norm)

                    alpha, f_alpha, converged = hager_zhang_line_search(
                        _phi,
                        _dphi,
                        energy_float,
                        slope,
                        alpha_init=0.5 * _capped_max_step(alpha0, _rise_alpha_cap),
                        rho=1.5,
                        max_step=_capped_max_step(alpha0, _rise_alpha_cap),
                        energy_bound=max(2.0, 2.0 * abs(best_energy)),
                        max_iter=config.gs_hz_max_iter,
                        bracket_only_phi=True,  # #504: skip dphi in bracket
                    )
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD:2site-tensor] HZ probes phi={hz_counter['phi']} "
                            f"dphi={hz_counter['dphi']} alpha={alpha:.3e} "
                            f"converged={converged}",
                            flush=True,
                        )
                    _fold_hit = _fold.finish(
                        converged,
                        _rise_chi(ctm_cfg_2s, _env_cache_2s.get("envs"))
                        or ctm_cfg_2s.chi,
                    )
                    if _is_real_decrease(f_alpha, energy_float):
                        params = _ls_eval.accept(alpha, params, direction)
                        stall_count = 0
                        _rise_pending = (
                            energy_float,
                            _rise_chi(ctm_cfg_2s, _ls_env_snap[1]),
                            ctm_cfg_2s.conv_tol,
                        )
                        _rise_alpha = alpha
                    else:
                        stall_count += 1
                else:
                    slope_bt = _tree_dot(grads, direction)
                    if slope_bt >= 0:
                        direction = jax.tree.map(lambda g: -g, grads)
                        if not use_c4v:
                            direction = _tangent_project_unit(direction, params)
                        if is_metric_lbfgs:
                            lbfgs_history.clear()
                    params, new_energy, step_size = _backtracking_line_search(
                        params,
                        direction,
                        grads,
                        energy_float,
                        loss_fn_fwd,
                        max_steps=config.gs_line_search_max_steps,
                        alpha_max=_rise_alpha_cap,
                    )
                    if _is_real_decrease(new_energy, energy_float):
                        stall_count = 0
                        _rise_pending = (
                            energy_float,
                            _rise_chi(ctm_cfg_2s, _ls_env_snap[1]),
                            ctm_cfg_2s.conv_tol,
                        )
                        _rise_alpha = step_size
                    else:
                        stall_count += 1

                _restore_env_cache_after_line_search(_env_cache_2s, _ls_env_snap)
                if _fold_hit:
                    _warn_ctm_fold(
                        config.gs_fold_patience,
                        _rise_chi(ctm_cfg_2s, _env_cache_2s.get("envs"))
                        or ctm_cfg_2s.chi,
                        step + 1,
                    )
                    _stop_reason = "ctm_fold"
                    break

                # Noise recovery on persistent stall (legacy; see issue #298).
                # Only used by the non-C4v path; C4v defaults to "reset".
                if (
                    config.gs_stall_recovery == "noise"
                    and stall_count > 0
                    and stall_count <= config.gs_noise_recovery_retries
                ):
                    noise_key = jax.random.PRNGKey(step * 1000 + stall_count)
                    noisy_params = []
                    for i, p in enumerate(params):
                        k = jax.random.fold_in(noise_key, i)
                        data = p.todense()
                        noise = config.gs_noise_amplitude * _random_noise(
                            k, data.shape, data.dtype
                        )
                        noisy = data + noise * jnp.linalg.norm(data)
                        noisy = noisy / (jnp.linalg.norm(noisy) + 1e-10)
                        noisy_params.append(_wrap_tensor(noisy, p))
                    params = tuple(noisy_params)
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD] stall #{stall_count}, adding noise", flush=True
                        )
                    # Reset optimizer state
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                elif config.gs_stall_recovery == "reset" and stall_count > 0:
                    # Rollback to best on reset (#454). The CTM-error reset path
                    # above (around L1998-2002) already does this for the
                    # CTMRGGradientError branch; we extend the same pattern to the
                    # Wolfe-failure path that was missed. #298's anti-rollback
                    # evidence was on a pre-trifecta CTM stack (pre-PR #406 2x2
                    # projector, pre-multisite-CTM rewrite, pre-PR #447 AD
                    # stop_gradient) and no longer applies.
                    if stall_count > config.gs_stall_recovery_retries:
                        # #455 PR2: at non-final χ stages, treat stall-cap
                        # exhaustion as a signal to advance the χ schedule
                        # rather than exit with best_energy.  Mirrors the
                        # 1-site stall-cap intercept (commit 07ffe8e).
                        if config.gs_chi_schedule_steps is not None:
                            steps_in_stage = (step + 1) - stage_start_step
                            _gn_for_bump = (
                                grad_norm_val
                                if grad_norm_val is not None
                                else (
                                    _grad_l2_norm(grads)
                                    if config.gs_conv_criterion != "dE"
                                    else 0.0
                                )
                            )
                            (
                                ctm_cfg_2s,
                                _env_cache_2s,
                                new_stage_idx,
                                bump_fired,
                                _,
                            ) = _advance_chi_stage_if_due(
                                ctm_cfg_2s,
                                _env_cache_2s,
                                chi_schedule=config.gs_chi_schedule_steps,
                                current_stage_idx=current_stage_idx,
                                steps_in_stage=steps_in_stage,
                                config=config,
                                grad_norm=_gn_for_bump,
                                delta_energy=_conv_dE,
                                stall_count=stall_count,
                                base_charges=_bump_base_charges_2s,
                            )
                            # Codex review (PR #467): see 1-site stall-cap
                            # intercept for rationale.  Decouple schedule
                            # advance from bump_fired; keep reset block
                            # gated on bump_fired.
                            stage_advanced = new_stage_idx != current_stage_idx
                            if stage_advanced:
                                current_stage_idx = new_stage_idx
                                stage_start_step = step + 1
                            if bump_fired:
                                # Rollback params to best from the previous
                                # stage; _env_cache_2s stays at the freshly
                                # padded post-bump state (the budget-path
                                # invariant — see _apply_chi_bump).
                                params = best_params
                                _rolled_back = True  # next step's dE cannot converge
                                stall_count = 0
                                if is_metric_lbfgs:
                                    lbfgs_history.clear()
                                    prev_params_flat = None
                                    prev_grad_flat = None
                                if is_cg:
                                    cg_direction = None
                                    prev_grad = None
                                    prev_precond_grad = None
                                if (
                                    optimizer is not None
                                    and config.gs_optimizer.lower() == "lbfgs"
                                ):
                                    opt_state = optimizer.init(params)
                                if config.gs_verbose:
                                    print(
                                        f"[iPEPS-AD step {step + 1}] stall-cap at "
                                        f"chi={ctm_cfg_2s.chi} → advancing to next "
                                        f"stage (#455 PR2)",
                                        flush=True,
                                    )
                            if bump_fired or stage_advanced:
                                # Force a checkpoint on stall-cap stage
                                # advance before continuing (Codex P2 #497).
                                _maybe_save_2s_checkpoint(
                                    step,
                                    _chi_at_step_start,
                                    _best_energy_at_step_start,
                                    force_last=True,
                                )
                                continue
                        n_resets_done = stall_count - 1
                        if config.gs_verbose:
                            print(
                                f"[iPEPS-AD] stall budget exhausted after "
                                f"{n_resets_done} resets, "
                                f"returning best E={best_energy:.10f}",
                                flush=True,
                            )
                        _stop_reason = "stall_budget"
                        break
                    params = best_params
                    _rolled_back = True  # next step's dE cannot converge
                    # #518 / R17: see _reset_env_cache_2s's docstring.
                    _reset_env_cache_2s()
                    if is_cg:
                        cg_direction = None
                        prev_grad = None
                        prev_precond_grad = None
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                        prev_params_flat = None
                        prev_grad_flat = None
                    # Optax-backed L-BFGS stores curvature history in opt_state,
                    # not in lbfgs_history.  Reinitialize it on the rolled-back
                    # params so the next step really is steepest descent.
                    if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                        opt_state = optimizer.init(params)
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD] stall #{stall_count}, reset L-BFGS history "
                            f"(rollback to best, retry "
                            f"{stall_count}/{config.gs_stall_recovery_retries})",
                            flush=True,
                        )
            else:
                params = optax.apply_updates(params, direction)
                params = _normalize_params(params)

            # Reactive ε_T auto-bump (variPEPS §2.8.2, #472) followed by the
            # scheduled outer-loop χ bump (#453 / #455).  Compose order
            # mirrors the 1-site path: reactive first so it can pre-empt the
            # schedule, scheduled second to advance the stage index even on
            # idempotent (post-reactive) bumps.  ``chi_before`` is snapshotted
            # before either fires so the post-bump reset block below catches
            # either trigger via ``ctm_cfg_2s.chi != chi_before``.
            chi_before = ctm_cfg_2s.chi
            last_eps_t = float(_env_cache_2s.get("max_truncation_error", 0.0))
            last_smallest_S = float(_env_cache_2s.get("max_smallest_S", 0.0))
            ctm_cfg_2s, _env_cache_2s = _maybe_bump_chi(
                ctm_cfg_2s,
                _env_cache_2s,
                last_eps_t,
                last_smallest_S=last_smallest_S,
                base_charges=_bump_base_charges_2s,
            )
            # Scheduled outer-loop χ bump (#453 / #455).  No-ops when
            # ``gs_chi_schedule_steps`` is None.  Fires at the step boundary
            # so the next iteration's value_and_grad sees the bumped χ — same
            # invariant as the 1-site path.  Per-stage state
            # (current_stage_idx, stage_start_step) drives the new helper;
            # #455 PR2 will add convergence/stall-cap triggers.
            if config.gs_chi_schedule_steps is not None:
                steps_in_stage = (step + 1) - stage_start_step
                _gn_for_bump = (
                    grad_norm_val
                    if grad_norm_val is not None
                    else (
                        _grad_l2_norm(grads)
                        if config.gs_conv_criterion != "dE"
                        else 0.0
                    )
                )
                ctm_cfg_2s, _env_cache_2s, new_stage_idx, bump_fired, _should_break = (
                    _advance_chi_stage_if_due(
                        ctm_cfg_2s,
                        _env_cache_2s,
                        chi_schedule=config.gs_chi_schedule_steps,
                        current_stage_idx=current_stage_idx,
                        steps_in_stage=steps_in_stage,
                        config=config,
                        # The SU-start guard withheld this step's convergence
                        # test; it must not reach the stage advance either.
                        grad_norm=math.inf if _skip_conv else _gn_for_bump,
                        delta_energy=math.inf if _skip_conv else _conv_dE,
                        stall_count=stall_count,
                        base_charges=_bump_base_charges_2s,
                    )
                )
                stage_advanced = new_stage_idx != current_stage_idx
                if stage_advanced:
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD step {step + 1}] schedule advance: "
                            f"stage {current_stage_idx} → {new_stage_idx}, "
                            f"chi {chi_before} → {ctm_cfg_2s.chi} (#455)",
                            flush=True,
                        )
                    current_stage_idx = new_stage_idx
                    stage_start_step = step + 1
            # Reset block must live OUTSIDE the schedule-only ``if`` so a
            # reactive-only bump (``chi_auto_bump=True`` with no schedule)
            # still clears stall_count, CG state, and L-BFGS history at the
            # new χ.  Gated solely on ``ctm_cfg_2s.chi != chi_before``, which
            # is set by EITHER reactive (#472) or scheduled (#455) bumps.
            # (Codex PR #473 review.)
            if ctm_cfg_2s.chi != chi_before:
                # χ bump fired: a new landscape begins.  Reset the stall
                # counter so the next stage gets a fresh retry budget;
                # also clear L-BFGS curvature history so the first step
                # at the new χ is plain steepest descent (curvature from
                # the previous χ landscape isn't valid here).
                stall_count = 0
                chi_ceiling_consecutive_2s = 0
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)

            # variPEPS §2.8.2 chi-ceiling bail-out.  After the post-step bump
            # has been attempted, if χ is still at chi_max AND the indicator
            # remains above threshold for K consecutive steps, exit early and
            # return ``best_params``.  Counter resets on any bump (handled
            # above), any successful headroom recovery, or stall recovery.
            if (
                config.gs_chi_ceiling_bailout > 0
                and ctm_cfg_2s.chi_max is not None
                and ctm_cfg_2s.chi >= ctm_cfg_2s.chi_max
            ):
                # ``getattr`` fallback (codex PR #524 follow-up): the
                # ``chi_auto_bump_metric`` field is added by PR #525.  Until
                # that lands this PR must still resolve to a working
                # indicator instead of raising ``AttributeError`` when the
                # bail-out fires.  Default ``"eps_T"`` matches CTMConfig's
                # eventual default and the existing 2-site bump cadence.
                _bail_metric = getattr(ctm_cfg_2s, "chi_auto_bump_metric", "eps_T")
                if _bail_metric == "norm_smallest_S":
                    _bail_indicator = float(_env_cache_2s.get("max_smallest_S", 0.0))
                else:
                    _bail_indicator = float(
                        _env_cache_2s.get("max_truncation_error", 0.0)
                    )
                if _bail_indicator > ctm_cfg_2s.chi_auto_bump_eps:
                    chi_ceiling_consecutive_2s += 1
                    if chi_ceiling_consecutive_2s >= config.gs_chi_ceiling_bailout:
                        if config.gs_verbose:
                            print(
                                f"[iPEPS-AD:2site-tensor] step {step + 1}/"
                                f"{config.gs_num_steps} chi-ceiling bail-out: "
                                f"chi={ctm_cfg_2s.chi} at chi_max, "
                                f"{_bail_metric}={_bail_indicator:.3e} > "
                                f"{ctm_cfg_2s.chi_auto_bump_eps:.3e} for "
                                f"{chi_ceiling_consecutive_2s} consecutive steps "
                                f"— rolling back to best E={best_energy:.10f}",
                                flush=True,
                            )
                        params = best_params
                        # Saved below: a resume re-evaluates best_params and
                        # must not read the dE ~ 0 as convergence.
                        _rolled_back = True
                        _maybe_save_2s_checkpoint(
                            step, chi_before, _best_energy_at_step_start
                        )
                        _stop_reason = "chi_ceiling_bailout"
                        break
                else:
                    chi_ceiling_consecutive_2s = 0
            else:
                chi_ceiling_consecutive_2s = 0

            # End-of-step save: cadence-based + new-best detection.
            _maybe_save_2s_checkpoint(step, chi_before, _best_energy_at_step_start)

        # Same #958 flush as the 1-site path.  ``_chi_at_step_start`` (top of
        # the iteration), not ``chi_before``: the latter is assigned after the
        # convergence/stall breaks, so it can be undefined on a first-step
        # convergence exit.
        if _chi_at_step_start is not None:
            _maybe_save_2s_checkpoint(
                step, _chi_at_step_start, _best_energy_at_step_start, force_last=True
            )

        # Re-evaluate both final params and best_params with fully converged
        # fresh CTM.  In-loop energies use warm-started CTM that can produce
        # unphysical values, so we compare fresh evaluations only.
        # Match in-loop CTM tolerances (#317) by reusing ctm_cfg_2s directly.

        def _eval_fresh_2site(
            p, env_init=None, warm_cache=None, skippable=False, label="last iterate"
        ):
            """Evaluate energy with fully converged fresh CTM.

            Returns ``(A, B, envs, E, source)``; see the 1-site ``_eval_fresh``.
            """
            if use_c4v:
                A_t, B_t = _c4v_AB(p)
            else:
                A_t, B_t = _normalize_params(p)
            st = {(0, 0): A_t, (1, 0): B_t}
            if use_split_2s:
                # Final env is the split fixed point used by the gradient;
                # return the SplitCTMTensorEnv dict (not the fused envs).
                envs = _split_forward_2s(st, env_init)
                E_ = float(_forward_energy_2s(A_t, B_t, envs))
                return A_t, B_t, envs, E_, "fresh"
            envs, info = python_loop_ctm_converge(
                st,
                CHECKERBOARD_NEIGHBORS,
                **ctm_converge_kwargs(ctm_cfg_2s, env_init=env_init),
            )
            verdict = _final_eval_use_warm(
                info,
                warm_cache,
                ctm_cfg_2s,
                params=p,
                skippable=skippable,
                label=label,
            )
            source = "fresh"
            if verdict == "warm":
                envs = warm_cache["envs"]
                source = "warm_fallback"
            if verdict == "skip":
                E_ = float("inf")
            else:
                E_ = float(
                    compute_energy_ctm_tensor_2site(
                        A_t, B_t, envs[(0, 0)], envs[(1, 0)], gate, d_phys
                    )
                )
            return A_t, B_t, envs, E_, source

        # #899: NO env_init -- see the 1-site path for the full reasoning.
        # The seed was the line-search-reverted cache, i.e. a different
        # state's environment, and ``best_params`` is evaluated cold for the
        # same reason so the comparison below compares like with like.
        # #1059 site 4: warm fallback only from a cache certified converged at
        # exactly these params (see the 1-site path).
        # The best point goes first: an unconverged last iterate with no
        # converged warm env of its own is dropped (E = +inf) in favour of it.
        if best_params is not params:
            A_best, B_best, envs_best, E_best_fresh, src_best = _eval_fresh_2site(
                best_params,
                warm_cache=best_env_cache_2s,
                skippable=True,
                label="best point",
            )
            env_A_best = envs_best[(0, 0)]
            env_B_best = envs_best[(1, 0)]
        A_last, B_last, envs_last, E_last, src_last = _eval_fresh_2site(
            params,
            warm_cache=(
                _last_iterate_warm_cache(_env_cache_2s, best_env_cache_2s, params)
                if params is best_params
                else None
            ),
            # skippable only while a finite best point is available
            skippable=params is not best_params and math.isfinite(E_best_fresh),
        )
        env_A_last, env_B_last = envs_last[(0, 0)], envs_last[(1, 0)]
        if best_params is params:
            E_best_fresh = E_last

        # Pick whichever fresh evaluation is lower
        if E_last <= E_best_fresh:
            A_final, B_final = A_last, B_last
            env_A, env_B, E_gs = env_A_last, env_B_last, E_last
            _final_env_source = src_last
        else:
            A_final, B_final = A_best, B_best
            env_A, env_B, E_gs = env_A_best, env_B_best, E_best_fresh
            _final_env_source = src_best
        if config.gs_verbose:
            print(f"[iPEPS-AD:2site-tensor] final E={E_gs:.10f}", flush=True)

        if config.return_history:
            history = {
                "energies": _history_energies,
                "step_times": _history_step_times,
                "jit_compile_time": _jit_compile_time,
                "num_steps": len(_history_energies),
                "converged": _converged,
                "stop_reason": _stop_reason,
                "ctm_converged": _hist_ctm_converged,
                "ctm_sv_diff": _hist_ctm_sv_diff,
                "ctm_step_multiplier": _hist_ctm_mult,
                "ctm_stationarity": _hist_ctm_stationarity,
                "final_env_source": _final_env_source,
                "layout_changes": _layout_changes,
                "layout_change_keys": _layout_change_keys,
                "layout_seed_key": _layout_seed_key,
                "layout_recheck_uncertified": _layout_recheck_uncertified,
            }
            if _plog.enabled:
                history["probes"] = _plog.records
            return (A_final, B_final), (env_A, env_B), E_gs, history
        return (A_final, B_final), (env_A, env_B), E_gs
    finally:
        if _prev_norm_diag is not None:
            set_implicit_ad_norm_diagnostics(_prev_norm_diag)


def _optimize_gs_ad_multisite(
    hamiltonian_gate: jax.Array | Tensor,
    A_init: dict[str, Tensor] | None,
    config: iPEPSConfig,
):
    """AD-based ground state optimization for multi-site iPEPS (Lattice unit cell).

    Uses implicit differentiation through the multisite CTM fixed point.
    Generalizes the 2-site Tensor-protocol optimizer to N sites on a ``Lattice``
    that colours the square lattice; ``optimize_gs_ad`` refuses any other
    first (``_refuse_non_square_lattice``).

    Returns ``(site_tensors_dict, envs_dict, E_gs)`` where the dicts are
    keyed by site name (e.g. ``"u"``, ``"v"``, ``"w"``).
    """
    # #973: drop any previous run's adjoint seed before this run's first
    # gradient -- see invalidate_implicit_ad_warm_start's docstring.
    invalidate_implicit_ad_warm_start(run_start=True)
    config = _normalize_stall_recovery(config, unit_cell="multisite")
    _warn_implicit_ad_variational_caveat(config, path="Multisite Lattice")

    import tenax.algorithms._ctm_energy_ad as _cea
    from tenax.algorithms._checkpoint import (
        _config_to_dict,
        checkpoint_exists,
        gate_fingerprint,
        load_checkpoint,
        save_checkpoint,
        validate_config,
    )
    from tenax.algorithms._ctm_convergence_policy import CTMNotConvergedError
    from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
    from tenax.algorithms._ctm_tensor_energy import (
        compute_energy_ctm_tensor_multisite,
    )
    from tenax.algorithms.ad_utils import (
        CTMRGGradientError,
        _wrap_tensor,
    )
    from tenax.algorithms.ipeps_ad_policy import (
        ctm_converge_kwargs,
        make_ctm_energy_fn,
    )

    # ── Lattice → coordinate dicts ──────────────────────────────────────
    lattice: Lattice = config.unit_cell  # type: ignore[assignment]
    neighbors, name_to_coord, coord_to_name = _lattice_to_neighbors(lattice)
    coords = sorted(neighbors.keys())  # deterministic ordering

    # ── Gate ─────────────────────────────────────────────────────────────
    gate = (
        hamiltonian_gate.todense()
        if isinstance(hamiltonian_gate, Tensor)
        else jnp.array(hamiltonian_gate)
    )
    d_phys = gate.shape[0]

    # ── Initial site tensors ─────────────────────────────────────────────
    if A_init is not None:
        # Convert name-keyed dict → coord-keyed, normalize
        site_tensors_init: dict[Coord, Tensor] = {}
        for name, tensor in A_init.items():
            c = name_to_coord[name]
            site_tensors_init[c] = tensor * (1.0 / (tensor.norm() + 1e-10))
        # Build ordered tuple for params
        params: tuple[Tensor, ...] = tuple(site_tensors_init[c] for c in coords)
    else:
        # Random complex128 initialization
        D = config.max_bond_dim
        tensors = []
        for i, c in enumerate(coords):
            key = jax.random.PRNGKey(42 + i)
            k1, k2 = jax.random.split(key)
            data = jax.random.normal(k1, (D, D, D, D, d_phys), dtype=jnp.float64) + (
                1j * jax.random.normal(k2, (D, D, D, D, d_phys), dtype=jnp.float64)
            )
            data = data / (jnp.linalg.norm(data) + 1e-10)
            tensors.append(_wrap_as_dense_tensor(data))
        params = tuple(tensors)

    # ── CTM config & AD mode ─────────────────────────────────────────────
    ctm_cfg = build_ad_ctm_config(config)
    use_explicit = not config.gs_implicit_ad
    explicit_steps = config.gs_explicit_ad_steps
    explicit_warmup = config.gs_explicit_ad_warmup
    explicit_backward_steps = config.gs_explicit_ad_backward_steps

    # Env warm-start cache
    _env_cache: dict[str, dict] = {}

    # ── Energy function for multisite ────────────────────────────────────
    def _energy_fn(site_tensors, envs, gate_):
        return compute_energy_ctm_tensor_multisite(
            site_tensors,
            envs,
            neighbors,
            gate_,
        )

    # #1049: keyed by value, so a new optimize_gs_ad call reuses the compiled
    # backward.  Lists exactly what the closure captures.
    declare_cache_key(_energy_fn, neighbors)

    _ctm_energy_fn = make_ctm_energy_fn(
        neighbors=neighbors,
        gate=gate,
        get_ctm_cfg=lambda: ctm_cfg,
        env_cache=_env_cache,
        use_explicit=use_explicit,
        explicit_warmup=explicit_warmup,
        explicit_steps=explicit_steps,
        explicit_backward_steps=explicit_backward_steps,
        energy_fn=_energy_fn,
        recipe=config.gs_recipe,
    )

    def loss_fn(params_):
        site_tensors = {}
        for i, c in enumerate(coords):
            p = params_[i]
            site_tensors[c] = p * (1.0 / (p.norm() + 1e-10))
        return _ctm_energy_fn(site_tensors)

    def _update_env_cache(params_):
        site_tensors = {}
        for i, c in enumerate(coords):
            p = params_[i]
            site_tensors[c] = p * (1.0 / (p.norm() + 1e-10))
        envs, info = python_loop_ctm_converge(
            site_tensors,
            neighbors,
            **ctm_converge_kwargs(ctm_cfg, env_init=_env_cache.get("envs", None)),
        )
        # #1059 site 2 (#1244): an unconverged refresh never replaces an
        # existing env.  It records the verdict #1095's re-measure reads.
        _refresh_env_cache(_env_cache, envs, info, ctm_cfg, params_)
        # See ``_update_env_cache_2s`` (#472, #474): the 2x2 plaquette
        # projector tracks ε_T directly so reactive bumps fire on the
        # multisite forward stack with the default recipe.
        _env_cache["max_truncation_error"] = float(info.max_truncation_error)

    _plog = _ProbeLog("multisite-tensor", config.gs_log_probes)

    def loss_fn_fwd(params_):
        """Forward-only loss for line search — warm-starts CTM from env cache."""
        site_tensors = {}
        for i, c in enumerate(coords):
            p = params_[i]
            site_tensors[c] = p * (1.0 / (p.norm() + 1e-10))
        _seed_env = _env_cache.get("envs", None)
        envs, info = python_loop_ctm_converge(
            site_tensors,
            neighbors,
            **ctm_converge_kwargs(
                ctm_cfg,
                env_init=_seed_env,
                for_probe=True,
            ),
        )
        # #1059 site 3, multisite since #1228.
        if _site3_reject(info, ctm_cfg):
            _plog.log_phi(float("inf"), _seed_env, info)
            return float("inf")
        # Issue #502: see 1-site loss_fn_fwd above for rationale.
        _env_cache["envs"] = envs
        E_probe = float(
            compute_energy_ctm_tensor_multisite(
                site_tensors,
                envs,
                neighbors,
                gate,
            )
        )
        _plog.log_phi(E_probe, _seed_env, info)
        return E_probe

    # ── Optimizer setup ──────────────────────────────────────────────────
    is_metric_lbfgs = (
        config.gs_metric_precond and config.gs_optimizer.lower() == "lbfgs"
    )
    optimizer = None if is_metric_lbfgs else _build_optimizer(config)
    opt_state = optimizer.init(params) if optimizer is not None else None
    use_ls = _use_line_search(config)
    # Resolve ``gs_line_search_method`` once per dispatch (#509 / codex P2 on
    # #549) — see comment in the 1-site path.
    line_search_method = _resolve_line_search_method(config, ctm_cfg)
    is_cg = config.gs_optimizer.lower() == "cg"

    best_energy = float("inf")
    best_params = params
    # best_params' env and its refresh verdict: the final evaluation's warm
    # fallback (#1059 site 4, #1228).
    best_env_cache: dict = {}
    prev_energy = float("inf")
    # Set by every rollback to best_params: the next step re-evaluates an
    # already-evaluated state, so its dE is ~0 by construction and must not
    # count toward convergence.  Only the convergence decisions consume it;
    # delta_energy itself (log, metric preconditioner) stays as measured.
    _rolled_back = False
    # gs_reject_energy_rise: (φ0, χ) of the line search that accepted the
    # current point, checked against the next converged energy.
    _rise_pending = None
    _rise_rejects = 0  # consecutive rejections
    # #1223: the α of the pending accept, and the α cap of the retry after
    # a reject (half the rejected α, halved again on each further reject;
    # None once an accept holds).  The retry then tests a nearer point.
    _rise_alpha = None
    _rise_alpha_cap = None
    prev_grad = None
    cg_direction = None
    prev_precond_grad = None
    log_interval = config.gs_log_interval
    lbfgs_history: list = []
    prev_params_flat: jnp.ndarray | None = None
    prev_grad_flat: jnp.ndarray | None = None
    stall_count = 0
    # HZ dφ evaluation carried into the next step (see _AcceptedProbeEval).
    # #1004: the residual ceiling, where the fused implicit-AD engine runs
    # (the split CTM's backward records no residual).
    _adjoint_check = config.gs_implicit_ad and ctm_cfg.fuse_virtual_legs
    # Site 1 of #1059 (#1228): the fused implicit-AD forward writes
    # ``forward_converged``; the split and explicit-AD paths do not, so skip
    # the check (and the pop) there, as on 2-site.
    _site1_check = ctm_cfg.fuse_virtual_legs  # implicit or explicit AD (#1084)
    # Per-step gradient-forward convergence verdicts (site 1).
    _hist_ctm_converged: list[bool] = []
    _hist_ctm_sv_diff: list[float] = []
    _hist_ctm_mult: list = []
    _hist_ctm_stationarity: list[float] = []

    def _restore_best_env():
        """Reset for CTMNotConvergedError: restore the best env when it is
        certified converged at ``best_params`` and its chi matches; otherwise
        clear the cache so the next forward cold-starts (#518)."""
        best = best_env_cache.get("envs") if best_env_cache else None
        _drop_env_cache_for_reset(_env_cache)
        if _cache_env_known_converged(
            best_env_cache, best_params
        ) and _should_restore_best_env(
            best, ctm_cfg.chi, **_restore_chi_kwargs(ctm_cfg)
        ):
            _env_cache.update(best_env_cache)

    # Line searches in a row parked at a CTM fold (#1219).
    _fold = _FoldWatch(config.gs_fold_patience)
    _ls_eval = _AcceptedProbeEval(
        enabled=config.gs_implicit_ad,
        check_policy=True,  # #1228
        check_adjoint=_adjoint_check,
        explicit_verdict=ctm_cfg.fuse_virtual_legs,  # #1084
    )
    current_stage_idx = 0
    stage_start_step = 0

    # CTM conv_tol schedule
    _conv_tol_schedule = config.gs_ctm_conv_tol_schedule
    _current_conv_tol = ctm_cfg.conv_tol

    # CTM max_iter schedule (#507): same lookup contract as conv_tol.
    _max_iter_schedule = config.gs_ctm_max_iter_schedule
    _current_max_iter = ctm_cfg.max_iter

    # CTM plateau-patience schedule (independent of conv_tol — see
    # iPEPSConfig.gs_plateau_patience_schedule docstring).
    _patience_schedule = config.gs_plateau_patience_schedule
    _current_patience = ctm_cfg.plateau_patience

    # Optional trajectory capture (config.return_history).  Always allocated
    # so the post-loop return doesn't have to special-case the disabled path;
    # values are only populated under ``if config.return_history`` (#458).
    _history_energies: list[float] = []
    _history_step_times: list[float] = []
    _jit_compile_time: float = 0.0
    _first_step = True
    _converged = False
    # Why the loop ended, for the history (#1220): each exit sets its own.
    _stop_reason = "max_steps"

    def _get_scheduled_conv_tol(step_idx, num_steps):
        if _conv_tol_schedule is None:
            return _current_conv_tol
        frac = step_idx / max(num_steps, 1)
        tol = _conv_tol_schedule[0][1]
        for threshold, t in _conv_tol_schedule:
            if frac >= threshold:
                tol = t
        return tol

    def _get_scheduled_max_iter(step_idx, num_steps):
        """Look up max_iter from schedule based on step fraction (issue #507)."""
        if _max_iter_schedule is None:
            return _current_max_iter
        frac = step_idx / max(num_steps, 1)
        mi = _max_iter_schedule[0][1]
        for threshold, m in _max_iter_schedule:
            if frac >= threshold:
                mi = m
        return mi

    def _get_scheduled_plateau_patience(step_idx, num_steps):
        if _patience_schedule is None:
            return _current_patience
        frac = step_idx / max(num_steps, 1)
        patience = _patience_schedule[0][1]
        for threshold, p in _patience_schedule:
            if frac >= threshold:
                patience = p
        return patience

    # Base charges for SymmetricTensor env-padding (#453).  Same shape
    # infrastructure used by the 1-site auto-bump.  All sites in a uniform
    # iPEPS share the same bond charges; ``params[0]`` is representative.
    def _multi_bump_base_charges(site_params) -> np.ndarray | None:
        if not (ctm_cfg.chi_auto_bump or config.gs_chi_schedule_steps is not None):
            return None
        _A_init = site_params[0]
        if not isinstance(_A_init, SymmetricTensor):
            return None
        from tenax.algorithms._ctm_tensor_convergence import _get_base_charges
        from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

        return _get_base_charges(_build_double_layer_tensor(_A_init))

    _bump_base_charges_multi = _multi_bump_base_charges(params)

    # ── Checkpoint resume (#1245) ────────────────────────────────────────
    # The 2-site lifecycle, per site: params and envs are keyed by the
    # lattice's site order, which ``validate_config`` pins through the
    # ``unit_cell`` snapshot (sites, bonds, neighbour map), together with
    # ``gs_recipe`` (#794) and the other fatal fields.
    _gate_fp = gate_fingerprint(gate) if config.gs_checkpoint_path is not None else None
    start_step = 0
    if config.gs_resume:
        if not checkpoint_exists(config.gs_checkpoint_path):
            raise FileNotFoundError(
                f"gs_resume=True but no checkpoint found at "
                f"{config.gs_checkpoint_path!r} (looked for "
                f"'ckpt.last.pkl').  Either point gs_checkpoint_path "
                f"at the directory of a prior run, or set "
                f"gs_resume=False to start fresh."
            )
        bundle = load_checkpoint(config.gs_checkpoint_path)
        validate_config(bundle.get("config", {}), config)
        saved_fp = bundle.get("hamiltonian_fingerprint")
        if saved_fp is not None and tuple(saved_fp) != _gate_fp:
            raise ValueError(
                "Cannot resume: the hamiltonian gate has changed since the "
                "checkpoint was written.\n"
                f"  saved fingerprint:   {tuple(saved_fp)!r}\n"
                f"  current fingerprint: {_gate_fp!r}\n"
                "If this is intentional, start a fresh run (delete the "
                "checkpoint or point gs_checkpoint_path elsewhere)."
            )
        saved_cfg = bundle.get("config", {})
        _opt_compat = (
            saved_cfg.get("gs_optimizer") == config.gs_optimizer
            and saved_cfg.get("gs_metric_precond") == config.gs_metric_precond
        )

        params = bundle["params"]
        best_params = bundle["best_params"]
        # The charges above came from the start tensors; with A_init=None
        # those are dense, so a symmetric checkpoint needs them again.
        _bump_base_charges_multi = _multi_bump_base_charges(params)
        best_energy = float(bundle["best_energy"])
        prev_energy = float(bundle["prev_energy"])
        # Missing key: assume a rollback, as on 2-site (#1073).
        _rolled_back = bool(bundle.get("rolled_back", True))
        _drop_env_cache_for_reset(_env_cache)
        _env_cache.update(bundle.get("env_cache", {}))
        best_env_cache = dict(bundle.get("best_env_cache", {}))
        stall_count = int(bundle.get("stall_count", 0))
        _rise_pending = bundle.get("rise_pending")
        _rise_rejects = int(bundle.get("rise_rejects", 0))
        # The retry cap (#1223); an older checkpoint has none: no cap.
        _rise_alpha = bundle.get("rise_alpha")
        _rise_alpha_cap = bundle.get("rise_alpha_cap")

        if _opt_compat:
            if optimizer is not None and bundle.get("opt_state") is not None:
                opt_state = bundle["opt_state"]
            lbfgs_history = list(bundle.get("lbfgs_history") or [])
            prev_params_flat = bundle.get("prev_params_flat")
            prev_grad_flat = bundle.get("prev_grad_flat")
            cg_direction = bundle.get("cg_direction")
            prev_grad = bundle.get("prev_grad")
            prev_precond_grad = bundle.get("prev_precond_grad")
        else:
            import warnings as _warnings

            _warnings.warn(
                "Optimizer-defining config differs from checkpoint "
                f"(saved: gs_optimizer={saved_cfg.get('gs_optimizer')!r}, "
                f"gs_metric_precond={saved_cfg.get('gs_metric_precond')!r}; "
                f"current: gs_optimizer={config.gs_optimizer!r}, "
                f"gs_metric_precond={config.gs_metric_precond!r}). "
                "Restoring params/envs/energies but discarding saved "
                "optimizer history (curvature/momentum will restart fresh).",
                stacklevel=2,
            )
            # The state built before the resume matches the start
            # tensors, not the restored params: their pytree structure
            # (index charges, symmetric blocks) can differ.
            if optimizer is not None:
                opt_state = optimizer.init(params)

        current_stage_idx = int(bundle.get("current_stage_idx", 0))
        stage_start_step = int(bundle.get("stage_start_step", 0))
        saved_chi = bundle.get("ctm_cfg_chi")
        if saved_chi is not None and int(saved_chi) != ctm_cfg.chi:
            ctm_cfg = _replace(ctm_cfg, chi=int(saved_chi))
        saved_conv_tol = bundle.get("current_conv_tol")
        if saved_conv_tol is not None:
            _current_conv_tol = float(saved_conv_tol)
            ctm_cfg = _replace(ctm_cfg, conv_tol=_current_conv_tol)
        saved_patience = bundle.get("current_patience")
        if saved_patience is not None:
            _current_patience = int(saved_patience)
            ctm_cfg = _replace(ctm_cfg, plateau_patience=_current_patience)

        start_step = int(bundle["step"]) + 1
        if config.gs_verbose:
            print(
                f"[iPEPS-AD:multisite] resumed from step {start_step} "
                f"(best E={best_energy:.10f}, chi={ctm_cfg.chi})",
                flush=True,
            )

    # Same-step rewrite guard and save helper, as ``_maybe_save_2s_checkpoint``.
    _ckpt_written_ms = {"last": None, "best": None}

    def _maybe_save_ms_checkpoint(
        step: int,
        chi_before: int,
        e_prev: float,
        *,
        force_last: bool = False,
    ) -> None:
        if config.gs_checkpoint_path is None:
            return
        chi_changed = ctm_cfg.chi != chi_before
        # ``!=`` not ``<``: a re-measure of best_params can raise best_energy
        # (#1095), and the on-disk best must follow it.
        is_new_best = best_energy != e_prev and _ckpt_written_ms["best"] != step
        should_save_last = (
            force_last or chi_changed or (step + 1) % config.gs_checkpoint_every == 0
        ) and _ckpt_written_ms["last"] != step
        if not (should_save_last or is_new_best):
            return
        _ckpt_state = {
            "step": step,
            "config": _config_to_dict(config),
            "hamiltonian_fingerprint": _gate_fp,
            "params": params,
            "best_params": best_params,
            "best_energy": float(best_energy),
            "prev_energy": float(prev_energy),
            "rolled_back": bool(_rolled_back),
            "env_cache": dict(_env_cache),
            "best_env_cache": dict(best_env_cache),
            "opt_state": opt_state,
            "lbfgs_history": list(lbfgs_history),
            "prev_params_flat": prev_params_flat,
            "prev_grad_flat": prev_grad_flat,
            "cg_direction": cg_direction,
            "prev_grad": prev_grad,
            "prev_precond_grad": prev_precond_grad,
            "stall_count": stall_count,
            "rise_pending": _rise_pending,
            "rise_rejects": _rise_rejects,
            "rise_alpha": _rise_alpha,
            "rise_alpha_cap": _rise_alpha_cap,
            "current_stage_idx": current_stage_idx,
            "stage_start_step": stage_start_step,
            "ctm_cfg_chi": ctm_cfg.chi,
            "current_conv_tol": _current_conv_tol,
            "current_patience": _current_patience,
        }
        if should_save_last:
            save_checkpoint(_ckpt_state, config.gs_checkpoint_path)
            _ckpt_written_ms["last"] = step
        if is_new_best:
            save_checkpoint(_ckpt_state, config.gs_checkpoint_path, is_best=True)
            _ckpt_written_ms["best"] = step

    # ── Optimization loop ────────────────────────────────────────────────
    # Sentinel for the post-loop flush: stays None when no step ran.
    _chi_at_step_start = None
    for step in range(start_step, config.gs_num_steps):
        set_ctm_warning_step(step)
        # Snapshots for the checkpoint's "did chi change / new best" tests.
        _best_energy_at_step_start = best_energy
        _chi_at_step_start = ctm_cfg.chi
        # Update conv_tol if schedule is active
        if _conv_tol_schedule is not None:
            new_tol = _get_scheduled_conv_tol(step, config.gs_num_steps)
            if new_tol != _current_conv_tol:
                _current_conv_tol = new_tol
                ctm_cfg = _replace(ctm_cfg, conv_tol=new_tol)
        # Update max_iter if schedule is active (#507)
        if _max_iter_schedule is not None:
            new_max_iter = _get_scheduled_max_iter(step, config.gs_num_steps)
            if new_max_iter != _current_max_iter:
                _current_max_iter = new_max_iter
                ctm_cfg = _replace(ctm_cfg, max_iter=new_max_iter)
        # Update plateau_patience if schedule is active
        if _patience_schedule is not None:
            new_patience = _get_scheduled_plateau_patience(step, config.gs_num_steps)
            if new_patience != _current_patience:
                _current_patience = new_patience
                ctm_cfg = _replace(ctm_cfg, plateau_patience=new_patience)

        if config.return_history:
            _step_t0 = _time.perf_counter()
        _site1_ok = None
        try:
            _reused = _ls_eval.take(params, ctm_cfg)
            _reused_diag = None
            if _reused is not None:
                energy_val, grads, _probe_dt = _reused
                # #1059 site 1 checks the probe's own forward (#1062 reuse).
                _reused_diag = _ls_eval.reused_diagnostics
                if config.return_history:
                    _step_t0 -= _probe_dt  # step_times = this point's grad eval
            else:
                if _site1_check:
                    _cea.reset_forward_diagnostics()
                energy_val, grads = _site1_value_and_grad(
                    loss_fn,
                    params,
                    enabled=_site1_check,
                    step_index=step + 1,
                    ctm_cfg=ctm_cfg,
                )
                grads = _euclidean_grads(grads)
            if _adjoint_check:
                # #1004: refuse a gradient whose adjoint solve failed, before
                # the step records anything; the forward verdict comes first.
                _site1_adjoint_check(
                    step + 1,
                    ctm_cfg,
                    policy=_site1_check,
                    diagnostics=_reused_diag,
                )
            if _site1_check:
                _site1_ok = _site1_forward_info(
                    step + 1,
                    ctm_cfg,
                    (
                        _hist_ctm_converged,
                        _hist_ctm_sv_diff,
                        _hist_ctm_mult,
                        _hist_ctm_stationarity,
                    ),
                    diagnostics=_reused_diag,
                )
        except (CTMRGGradientError, CTMNotConvergedError) as exc:
            if isinstance(exc, CTMNotConvergedError):
                # #1059 section 3 (#1228): restore the converged best env
                # rather than cold-start; re-raise when recovery is
                # impossible (the reset target is the failing point, no best
                # accepted yet, budget spent, or not "reset").  Flush a
                # checkpoint before the re-raise, as on 2-site (#1245).
                if (
                    params is best_params
                    or best_energy == float("inf")
                    or config.gs_stall_recovery != "reset"
                    or stall_count + 1 > config.gs_stall_recovery_retries
                ):
                    _maybe_save_ms_checkpoint(
                        step, ctm_cfg.chi, best_energy, force_last=True
                    )
                    raise
                _log_ctm_not_converged_reset(
                    exc,
                    conv_tol=ctm_cfg.conv_tol,
                    n_reset=stall_count + 1,
                    retries=config.gs_stall_recovery_retries,
                    verbose=config.gs_verbose,
                )
                stall_count += 1
                params = best_params
                _restore_best_env()
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                _rolled_back = True  # next step's dE cannot converge
                continue
            _logger.warning(
                "[iPEPS-AD] %s at step %d — skipping, triggering stall recovery",
                _gradient_error_text(exc),
                step,
            )
            if config.gs_verbose:
                print(
                    f"[iPEPS-AD:multisite] step {step + 1}/{config.gs_num_steps} "
                    f"{_gradient_error_text(exc)} — stall recovery",
                    flush=True,
                )
            stall_count += 1
            if config.gs_stall_recovery == "reset":
                # Cap on CTMRGGradientError-driven reset path (#454 follow-up,
                # codex review on PR #457).
                if stall_count > config.gs_stall_recovery_retries:
                    n_resets_done = stall_count - 1
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD] CTM-error stall budget exhausted after "
                            f"{n_resets_done} resets, "
                            f"returning best E={best_energy:.10f}",
                            flush=True,
                        )
                    _stop_reason = "ctm_error_budget"
                    break
                params = best_params
                _rolled_back = True  # next step's dE cannot converge
                # #518: ``best_env_cache`` may be at a stale χ if a
                # reactive/scheduled bump fired after it was last
                # snapshotted.  Clear instead of restoring; the next
                # CTM call cold-starts at the current ctm_cfg.chi.
                _drop_env_cache_for_reset(_env_cache)
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
            elif (
                config.gs_stall_recovery == "noise"
                and stall_count <= config.gs_noise_recovery_retries
            ):
                noise_key = jax.random.PRNGKey(step * 1000 + stall_count)
                noisy_params = []
                for i, p in enumerate(params):
                    k = jax.random.fold_in(noise_key, i)
                    data = p.todense()
                    noise = config.gs_noise_amplitude * _random_noise(
                        k, data.shape, data.dtype
                    )
                    noisy = data + noise * jnp.linalg.norm(data)
                    noisy = noisy / (jnp.linalg.norm(noisy) + 1e-10)
                    noisy_params.append(_wrap_tensor(noisy, p))
                params = tuple(noisy_params)
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
            continue
        energy_float = float(energy_val)

        if config.return_history:
            _step_dt = _time.perf_counter() - _step_t0
            if _first_step:
                _jit_compile_time = float(_step_dt)
                _first_step = False
            else:
                _history_step_times.append(float(_step_dt))
            _history_energies.append(energy_float)

        # gs_reject_energy_rise: the converged energy at a line-search-accepted
        # point must not be above that search's φ0 (a φ probe can stop on a CTM
        # plateau below the fixed point).  Roll back before the bad point can
        # update the env cache, best-state tracking or the curvature history.
        _pending, _rise_pending = _rise_pending, None
        _rise_threshold = _energy_rise_threshold(_pending, ctm_cfg.conv_tol)
        if config.gs_reject_energy_rise and _accepted_step_rose(
            energy_float,
            _pending,
            chi=_rise_chi(ctm_cfg, _env_cache.get("envs")),
            rolled_back=_rolled_back,
            threshold=_rise_threshold,
        ):
            _rise_rejects += 1
            _log_energy_rise_reject(
                "multisite-tensor",
                step,
                config.gs_num_steps,
                _pending[0],
                energy_float,
                _rise_rejects,
                config.gs_stall_recovery_retries,
                config.gs_verbose,
                threshold=_rise_threshold,
            )
            params = best_params
            _stop = _energy_rise_stop(
                _rise_rejects,
                config.gs_stall_recovery_retries,
            )
            if _stop is not None:
                _log_energy_rise_stop(
                    _stop, _rise_rejects, best_energy, config.gs_verbose
                )
                _stop_reason = _stop
                break
            _rolled_back = True  # next step re-measures best_params
            _rise_alpha_cap = _retry_alpha_cap(_rise_alpha)  # #1223: a nearer retry
            _drop_env_cache_for_reset(_env_cache)
            if is_metric_lbfgs:
                lbfgs_history.clear()
                prev_params_flat = None
                prev_grad_flat = None
            if is_cg:
                cg_direction = None
                prev_grad = None
                prev_precond_grad = None
            if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                opt_state = optimizer.init(params)
            continue
        if _pending is not None and not _rolled_back:
            _rise_rejects = 0  # an accepted step held its decrease
            _rise_alpha_cap = None

        # Update env cache for warm-starting next step
        _update_env_cache(params)

        if _should_accept_best(
            current_best=best_energy,
            candidate=energy_float,
            floor=config.gs_energy_floor,
            # #1095: a certified re-measure of best_params (after a rollback)
            # replaces best_energy even when higher; the step's site-1
            # verdict gates it, else the env refresh's (#1228).
            remeasured=params is best_params
            and _remeasure_certified(_site1_ok, _env_cache),
        ):
            best_energy = energy_float
            best_params = params
            best_env_cache = dict(_env_cache)

        delta_energy = abs(energy_float - prev_energy)
        grad_norm_val = _grad_l2_norm(grads)
        logged = False
        if config.gs_verbose and _should_log_step(
            step, config.gs_num_steps, log_interval
        ):
            _log_ad_step(
                "multisite",
                step,
                config.gs_num_steps,
                energy_float,
                delta_energy,
                best_energy,
                grad_norm=grad_norm_val,
            )
            logged = True

        prev_energy = energy_float

        # Early-step / post-stall warmup gate.  For dE-based criteria the
        # gate protects against false ``dE ≈ 0`` exits on step 0
        # (``prev_energy = inf`` → ``delta_energy = inf`` actually fails
        # the dE check, but a stall reset can leave ``prev_energy ≈
        # current`` and produce a real false-zero) and right after a
        # stall recovery.  Grad-norm is variationally meaningful, so if
        # the user's initial multisite state already satisfies
        # ``||grad||_2 < tol`` we should respect that and exit on step 0
        # — gating it would silently force the optimizer through up to
        # ``gs_num_steps`` even when the user explicitly opted into a
        # loose ``gs_grad_norm_tol`` for early-stop (codex #449
        # follow-up).
        needs_warmup = config.gs_conv_criterion in ("dE", "both")
        warmup_ok = (not needs_warmup) or (step > 5 and stall_count == 0)
        _conv_dE = float("inf") if _rolled_back else delta_energy
        _rolled_back = False
        if _converged_outer(config, _conv_dE, grad_norm_val) and warmup_ok:
            # #455 PR2: at non-final χ stages, treat convergence as a
            # signal to advance to the next stage rather than exit.
            # Mirrors the 1-site / 2-site convergence-block intercepts,
            # including the reactive ε_T bump (#472 codex review on
            # PR #473): the reactive trigger must also fire here so a
            # converged-at-too-small-χ multisite run exits with the
            # bumped χ rather than the stale one.
            chi_before_bump = ctm_cfg.chi
            last_eps_t = float(_env_cache.get("max_truncation_error", 0.0))
            ctm_cfg, _env_cache = _maybe_bump_chi(
                ctm_cfg,
                _env_cache,
                last_eps_t,
                base_charges=_bump_base_charges_multi,
            )
            if config.gs_chi_schedule_steps is not None:
                steps_in_stage = (step + 1) - stage_start_step
                _gn_for_bump = (
                    grad_norm_val
                    if grad_norm_val is not None
                    else (
                        _grad_l2_norm(grads)
                        if config.gs_conv_criterion != "dE"
                        else 0.0
                    )
                )
                (
                    ctm_cfg,
                    _env_cache,
                    new_stage_idx,
                    bump_fired,
                    _,
                ) = _advance_chi_stage_if_due(
                    ctm_cfg,
                    _env_cache,
                    chi_schedule=config.gs_chi_schedule_steps,
                    current_stage_idx=current_stage_idx,
                    steps_in_stage=steps_in_stage,
                    config=config,
                    grad_norm=_gn_for_bump,
                    delta_energy=_conv_dE,
                    stall_count=stall_count,
                    base_charges=_bump_base_charges_multi,
                )
                # Codex review (PR #467): see 1-site / 2-site
                # convergence intercept for rationale.  Decouple
                # schedule advance from bump_fired.
                stage_advanced = new_stage_idx != current_stage_idx
                if stage_advanced:
                    current_stage_idx = new_stage_idx
                    stage_start_step = step + 1
            else:
                bump_fired = False
                stage_advanced = False
            if ctm_cfg.chi != chi_before_bump:
                # Reactive (#472) or scheduled (#455) bump fired —
                # fresh landscape, fresh stall budget.  Gated on the
                # χ delta so a reactive-only bump also clears state.
                stall_count = 0
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD step {step + 1}] converged at "
                        f"chi={chi_before_bump} → bumping to "
                        f"chi={ctm_cfg.chi} (#455 PR2 / #472)",
                        flush=True,
                    )
            if bump_fired or stage_advanced:
                # Force a checkpoint on stage advance, as on 2-site (#497).
                _maybe_save_ms_checkpoint(
                    step,
                    _chi_at_step_start,
                    _best_energy_at_step_start,
                    force_last=True,
                )
                continue
            if config.gs_verbose:
                if not logged:
                    _log_ad_step(
                        "multisite",
                        step,
                        config.gs_num_steps,
                        energy_float,
                        delta_energy,
                        best_energy,
                        grad_norm=grad_norm_val,
                    )
                _log_ad_converged(
                    "multisite",
                    step,
                    delta_energy,
                    config.gs_conv_tol,
                    grad_norm=grad_norm_val,
                    grad_norm_tol=config.gs_grad_norm_tol,
                    criterion=config.gs_conv_criterion,
                )
            _converged = True
            _stop_reason = "converged"
            break

        # ── Search direction ─────────────────────────────────────────────
        if is_cg:
            if config.gs_metric_precond:
                from tenax.algorithms._metric_precond import (
                    precondition_gradient_multisite,
                )

                envs_cached = _env_cache["envs"]
                sites_m = {c: params[i] for i, c in enumerate(coords)}
                grads_m = {c: grads[i] for i, c in enumerate(coords)}
                delta_metric = delta_energy if step > 0 else _tree_dot(grads, grads)
                z_dict = precondition_gradient_multisite(
                    sites_m, envs_cached, grads_m, delta_metric, config
                )
                z = tuple(
                    _wrap_tensor(z_dict[c], grads[i]) for i, c in enumerate(coords)
                )
                neg_z = jax.tree.map(lambda g: -g, z)
                if prev_precond_grad is not None and cg_direction is not None:
                    z_diff = jax.tree.map(lambda a, b: a - b, z, prev_precond_grad)
                    num = _tree_dot(grads, z_diff)
                    den = _tree_dot(prev_grad, prev_precond_grad)
                    beta = max(0.0, num / den) if den > 1e-30 else 0.0
                    cg_direction = _tree_add(neg_z, _tree_scale(cg_direction, beta))
                else:
                    cg_direction = neg_z
                prev_precond_grad = z
            else:
                neg_grad = jax.tree.map(lambda g: -g, grads)
                if prev_grad is not None and cg_direction is not None:
                    beta = _cg_beta_pr(grads, prev_grad)
                    cg_direction = _tree_add(neg_grad, _tree_scale(cg_direction, beta))
                else:
                    cg_direction = neg_grad
            prev_grad = grads
            direction = cg_direction
        elif is_metric_lbfgs:
            from tenax.algorithms._metric_precond import (
                keep_lbfgs_pair,
                lbfgs_two_loop,
                precondition_gradient_multisite,
            )

            # Flatten params and grads for L-BFGS
            p_flat = jnp.concatenate([p.todense().reshape(-1) for p in params])
            g_flat = jnp.concatenate([g.todense().reshape(-1) for g in grads])

            if prev_params_flat is not None:
                s = p_flat - prev_params_flat
                y = g_flat - prev_grad_flat
                sy = float(jnp.real(jnp.vdot(s, y)))
                if keep_lbfgs_pair(s, y):
                    rho = 1.0 / sy
                    lbfgs_history.append((s, y, rho))
                    if len(lbfgs_history) > 10:
                        lbfgs_history.pop(0)
            prev_params_flat = p_flat
            prev_grad_flat = g_flat

            envs_cached = _env_cache["envs"]
            sites_m = {c: params[i] for i, c in enumerate(coords)}
            delta_metric = (
                delta_energy if step > 0 else float(jnp.real(jnp.vdot(g_flat, g_flat)))
            )
            # Compute per-site sizes for slicing
            sizes = [params[i].todense().size for i in range(len(coords))]
            shapes = [params[i].todense().shape for i in range(len(coords))]

            def h0_matvec(v):
                # Slice flat vector into per-site pieces
                grads_v = {}
                offset = 0
                for idx, c in enumerate(coords):
                    sz = sizes[idx]
                    grads_v[c] = _wrap_tensor(
                        v[offset : offset + sz].reshape(shapes[idx]),
                        params[idx],
                    )
                    offset += sz
                z_dict = precondition_gradient_multisite(
                    sites_m, envs_cached, grads_v, delta_metric, config
                )
                return jnp.concatenate([z_dict[c].reshape(-1) for c in coords])

            direction_flat = lbfgs_two_loop(g_flat, lbfgs_history, h0_matvec)
            # Unpack flat direction into per-site Tensors
            dir_parts = []
            offset = 0
            for idx, c in enumerate(coords):
                sz = sizes[idx]
                dir_parts.append(
                    _wrap_tensor(
                        -direction_flat[offset : offset + sz].reshape(shapes[idx]),
                        params[idx],
                    )
                )
                offset += sz
            direction = tuple(dir_parts)
        elif optimizer is not None:
            updates, opt_state = optimizer.update(grads, opt_state, params)
            direction = updates
        else:
            direction = jax.tree.map(lambda g: -g, grads)

        # Tangent projection (no C4v for multisite)
        direction = _tangent_project_unit(direction, params)

        # ── Line search / update ─────────────────────────────────────────
        if use_ls:
            # Snapshot for env-cache restore after the line search; see
            # ``_restore_env_cache_after_line_search`` (#502 Codex P1).
            _ls_env_snap = ("envs" in _env_cache, _env_cache.get("envs"))
            _plog.step = step + 1
            _plog.alpha = float("nan")
            _fold_hit = False
            if line_search_method == "hager_zhang":
                from tenax.algorithms._line_search import (
                    LineSearchAborted,
                    hager_zhang_line_search,
                )

                slope = _tree_dot(grads, direction)
                if slope >= 0:
                    direction = jax.tree.map(lambda g: -g, grads)
                    direction = _tangent_project_unit(direction, params)
                    slope = _tree_dot(grads, direction)
                    if is_metric_lbfgs:
                        lbfgs_history.clear()

                hz_counter = {"phi": 0, "dphi": 0}
                _ls_eval.start()
                _fold.start()

                def _phi(alpha):
                    hz_counter["phi"] += 1
                    trial = _normalize_params(
                        _tree_add(params, _tree_scale(direction, alpha))
                    )
                    # Warm-start from the step's env, not the last probe's (which the
                    # #502 write-back left in the cache): dphi0 is the slope of the
                    # branch through alpha = 0, and an env carried down from a larger
                    # alpha can fail to converge in the sweep budget and be rejected
                    # as +inf (#1059) right where the decrease is.  dphi
                    # at this alpha still reuses this probe's env.
                    _restore_env_cache_after_line_search(_env_cache, _ls_env_snap)
                    _plog.alpha = alpha
                    try:
                        return _fold.phi(loss_fn_fwd(trial))
                    finally:
                        _plog.alpha = float("nan")

                def _dphi(alpha):
                    hz_counter["dphi"] += 1
                    trial = _normalize_params(
                        _tree_add(params, _tree_scale(direction, alpha))
                    )
                    # Keeps the energy too: on acceptance at this α the next step
                    # reuses this evaluation instead of repeating it.
                    _plog.alpha = alpha
                    try:
                        g = _ls_eval.probe(
                            loss_fn,
                            alpha,
                            trial,
                            ctm_cfg,
                            **_probe_log_kw(_plog, _env_cache),
                        )
                    finally:
                        _plog.alpha = float("nan")
                    if g is None:  # unconverged forward rejected (#1059)
                        _fold.rejected()
                        raise LineSearchAborted
                    return _tree_dot(g, direction)

                dir_norm = math.sqrt(max(_tree_dot(direction, direction), 1e-30))
                param_norm = math.sqrt(max(_tree_dot(params, params), 1e-30))
                alpha0 = min(1.0, 0.1 * param_norm / dir_norm)

                alpha, f_alpha, converged = hager_zhang_line_search(
                    _phi,
                    _dphi,
                    energy_float,
                    slope,
                    alpha_init=0.5 * _capped_max_step(alpha0, _rise_alpha_cap),
                    rho=1.5,
                    max_step=_capped_max_step(alpha0, _rise_alpha_cap),
                    energy_bound=max(2.0, 2.0 * abs(best_energy)),
                    max_iter=config.gs_hz_max_iter,
                    bracket_only_phi=True,  # #504: skip dphi in bracket
                )
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD:multisite-tensor] HZ probes phi={hz_counter['phi']} "
                        f"dphi={hz_counter['dphi']} alpha={alpha:.3e} "
                        f"converged={converged}",
                        flush=True,
                    )
                _fold_hit = _fold.finish(
                    converged, _rise_chi(ctm_cfg, _env_cache.get("envs")) or ctm_cfg.chi
                )
                if _is_real_decrease(f_alpha, energy_float):
                    params = _ls_eval.accept(alpha, params, direction)
                    stall_count = 0
                    _rise_pending = (
                        energy_float,
                        _rise_chi(ctm_cfg, _ls_env_snap[1]),
                        ctm_cfg.conv_tol,
                    )
                    _rise_alpha = alpha
                else:
                    stall_count += 1
            else:
                slope_bt = _tree_dot(grads, direction)
                if slope_bt >= 0:
                    direction = jax.tree.map(lambda g: -g, grads)
                    direction = _tangent_project_unit(direction, params)
                    if is_metric_lbfgs:
                        lbfgs_history.clear()
                params, new_energy, step_size = _backtracking_line_search(
                    params,
                    direction,
                    grads,
                    energy_float,
                    loss_fn_fwd,
                    max_steps=config.gs_line_search_max_steps,
                    alpha_max=_rise_alpha_cap,
                )
                if _is_real_decrease(new_energy, energy_float):
                    stall_count = 0
                    _rise_pending = (
                        energy_float,
                        _rise_chi(ctm_cfg, _ls_env_snap[1]),
                        ctm_cfg.conv_tol,
                    )
                    _rise_alpha = step_size
                else:
                    stall_count += 1

            _restore_env_cache_after_line_search(_env_cache, _ls_env_snap)
            if _fold_hit:
                _warn_ctm_fold(
                    config.gs_fold_patience,
                    _rise_chi(ctm_cfg, _env_cache.get("envs")) or ctm_cfg.chi,
                    step + 1,
                )
                _stop_reason = "ctm_fold"
                break

            # Stall recovery
            if config.gs_stall_recovery == "reset" and stall_count > 0:
                # Rollback to best on reset (#454). The CTM-error reset path
                # above (around L2658-2659) already does this for the
                # CTMRGGradientError branch; we extend the same pattern to the
                # Wolfe-failure path that was missed. #298's anti-rollback
                # evidence was on a pre-trifecta CTM stack (pre-PR #406 2x2
                # projector, pre-multisite-CTM rewrite, pre-PR #447 AD
                # stop_gradient) and no longer applies.
                if stall_count > config.gs_stall_recovery_retries:
                    # #455 PR2: at non-final χ stages, treat stall-cap
                    # exhaustion as a signal to advance the χ schedule
                    # rather than exit with best_energy.  Mirrors the
                    # 1-site (07ffe8e) and 2-site (41e590f) intercepts.
                    if config.gs_chi_schedule_steps is not None:
                        steps_in_stage = (step + 1) - stage_start_step
                        _gn_for_bump = (
                            grad_norm_val
                            if grad_norm_val is not None
                            else (
                                _grad_l2_norm(grads)
                                if config.gs_conv_criterion != "dE"
                                else 0.0
                            )
                        )
                        (
                            ctm_cfg,
                            _env_cache,
                            new_stage_idx,
                            bump_fired,
                            _,
                        ) = _advance_chi_stage_if_due(
                            ctm_cfg,
                            _env_cache,
                            chi_schedule=config.gs_chi_schedule_steps,
                            current_stage_idx=current_stage_idx,
                            steps_in_stage=steps_in_stage,
                            config=config,
                            grad_norm=_gn_for_bump,
                            delta_energy=_conv_dE,
                            stall_count=stall_count,
                            base_charges=_bump_base_charges_multi,
                        )
                        # Codex review (PR #467): see 1-site stall-cap
                        # intercept for rationale.  Decouple schedule
                        # advance from bump_fired; keep reset block
                        # gated on bump_fired.
                        stage_advanced = new_stage_idx != current_stage_idx
                        if stage_advanced:
                            current_stage_idx = new_stage_idx
                            stage_start_step = step + 1
                        if bump_fired:
                            # Rollback params to best from the previous
                            # stage; _env_cache stays at the freshly
                            # padded post-bump state (the budget-path
                            # invariant — see _apply_chi_bump).
                            params = best_params
                            _rolled_back = True  # next step's dE cannot converge
                            stall_count = 0
                            if is_metric_lbfgs:
                                lbfgs_history.clear()
                                prev_params_flat = None
                                prev_grad_flat = None
                            if is_cg:
                                cg_direction = None
                                prev_grad = None
                                prev_precond_grad = None
                            if (
                                optimizer is not None
                                and config.gs_optimizer.lower() == "lbfgs"
                            ):
                                opt_state = optimizer.init(params)
                            if config.gs_verbose:
                                print(
                                    f"[iPEPS-AD step {step + 1}] stall-cap at "
                                    f"chi={ctm_cfg.chi} → advancing to next "
                                    f"stage (#455 PR2)",
                                    flush=True,
                                )
                        if bump_fired or stage_advanced:
                            # Force a checkpoint on stall-cap stage advance.
                            _maybe_save_ms_checkpoint(
                                step,
                                _chi_at_step_start,
                                _best_energy_at_step_start,
                                force_last=True,
                            )
                            continue
                    n_resets_done = stall_count - 1
                    if config.gs_verbose:
                        print(
                            f"[iPEPS-AD] stall budget exhausted after "
                            f"{n_resets_done} resets, "
                            f"returning best E={best_energy:.10f}",
                            flush=True,
                        )
                    _stop_reason = "stall_budget"
                    break
                params = best_params
                _rolled_back = True  # next step's dE cannot converge
                # #518: ``best_env_cache`` may be at a stale χ if a
                # reactive/scheduled bump fired after it was last
                # snapshotted.  Clear instead of restoring; the next
                # CTM call cold-starts at the current ctm_cfg.chi.
                _drop_env_cache_for_reset(_env_cache)
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
                # Optax-backed L-BFGS stores curvature history in opt_state,
                # not in lbfgs_history.  Reinitialize it on the rolled-back
                # params so the next step really is steepest descent.
                if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                    opt_state = optimizer.init(params)
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD] stall #{stall_count}, reset L-BFGS history "
                        f"(rollback to best, retry "
                        f"{stall_count}/{config.gs_stall_recovery_retries})",
                        flush=True,
                    )
            elif (
                config.gs_stall_recovery == "noise"
                and stall_count > 0
                and stall_count <= config.gs_noise_recovery_retries
            ):
                noise_key = jax.random.PRNGKey(step * 1000 + stall_count)
                noisy_params = []
                for i, p in enumerate(params):
                    k = jax.random.fold_in(noise_key, i)
                    data = p.todense()
                    noise = config.gs_noise_amplitude * _random_noise(
                        k, data.shape, data.dtype
                    )
                    noisy = data + noise * jnp.linalg.norm(data)
                    noisy = noisy / (jnp.linalg.norm(noisy) + 1e-10)
                    noisy_params.append(_wrap_tensor(noisy, p))
                params = tuple(noisy_params)
                if config.gs_verbose:
                    print(f"[iPEPS-AD] stall #{stall_count}, adding noise", flush=True)
                if is_cg:
                    cg_direction = None
                    prev_grad = None
                    prev_precond_grad = None
                if is_metric_lbfgs:
                    lbfgs_history.clear()
                    prev_params_flat = None
                    prev_grad_flat = None
        else:
            import optax

            params = optax.apply_updates(params, direction)
            params = _normalize_params(params)

        # Reactive ε_T auto-bump (variPEPS §2.8.2, #472) followed by the
        # scheduled outer-loop χ bump (#453 / #455).  Compose order
        # mirrors the 1-site / 2-site paths: reactive first so it can
        # pre-empt the schedule; scheduled second to advance the stage
        # index even on idempotent (post-reactive) bumps.  The reactive
        # bump is NOT gated on ``warmup_ok`` — that gate exists to keep
        # the scheduled ``dE`` trigger from firing on false-convergence
        # signals early in the run, but reactive is driven by the CTM-side
        # ε_T which is well-defined from step 1.  ``chi_before`` is
        # snapshotted before either fires so the post-bump reset block
        # catches either trigger via ``ctm_cfg.chi != chi_before``.
        chi_before = ctm_cfg.chi
        last_eps_t = float(_env_cache.get("max_truncation_error", 0.0))
        ctm_cfg, _env_cache = _maybe_bump_chi(
            ctm_cfg,
            _env_cache,
            last_eps_t,
            base_charges=_bump_base_charges_multi,
        )
        # Scheduled outer-loop χ bump (#453 / #455).  No-ops when
        # ``gs_chi_schedule_steps`` is None.  Fires at the step boundary
        # so the next iteration's value_and_grad sees the bumped χ — same
        # invariant as the 1-site path.  Per-stage state
        # (current_stage_idx, stage_start_step) drives the new helper;
        # #455 PR2 will add convergence/stall-cap triggers.
        if config.gs_chi_schedule_steps is not None:
            steps_in_stage = (step + 1) - stage_start_step
            _gn_for_bump = (
                grad_norm_val
                if grad_norm_val is not None
                else (_grad_l2_norm(grads) if config.gs_conv_criterion != "dE" else 0.0)
            )
            # Codex P2 review on PR #467: the convergence-block above
            # is gated on ``warmup_ok`` to prevent ``dE ≈ 0`` early
            # steps and post-stall resets from acting on a false
            # convergence signal.  This end-of-step bump bypasses that
            # gate, so inject a synthetic large ``delta_energy`` when
            # ``not warmup_ok`` to keep the dE trigger inside
            # ``_advance_chi_stage_if_due`` from firing prematurely.
            # Grad-norm and stall-cap signals are unaffected.
            _dE_for_bump = _conv_dE if warmup_ok else float("inf")
            ctm_cfg, _env_cache, new_stage_idx, bump_fired, _should_break = (
                _advance_chi_stage_if_due(
                    ctm_cfg,
                    _env_cache,
                    chi_schedule=config.gs_chi_schedule_steps,
                    current_stage_idx=current_stage_idx,
                    steps_in_stage=steps_in_stage,
                    config=config,
                    grad_norm=_gn_for_bump,
                    delta_energy=_dE_for_bump,
                    stall_count=stall_count,
                    base_charges=_bump_base_charges_multi,
                )
            )
            stage_advanced = new_stage_idx != current_stage_idx
            if stage_advanced:
                if config.gs_verbose:
                    print(
                        f"[iPEPS-AD step {step + 1}] schedule advance: "
                        f"stage {current_stage_idx} → {new_stage_idx}, "
                        f"chi {chi_before} → {ctm_cfg.chi} (#455)",
                        flush=True,
                    )
                current_stage_idx = new_stage_idx
                stage_start_step = step + 1
        # Reset block lives OUTSIDE the schedule-only ``if`` so a
        # reactive-only bump (no schedule) still clears stall_count,
        # CG state, and L-BFGS history at the new χ.  See the 2-site
        # twin block — same Codex PR #473 review.
        if ctm_cfg.chi != chi_before:
            # Bump fired — fresh landscape, fresh stall budget.
            stall_count = 0
            if is_metric_lbfgs:
                lbfgs_history.clear()
                prev_params_flat = None
                prev_grad_flat = None
            if is_cg:
                cg_direction = None
                prev_grad = None
                prev_precond_grad = None
            if optimizer is not None and config.gs_optimizer.lower() == "lbfgs":
                opt_state = optimizer.init(params)

        # End-of-step save: cadence-based + new-best detection.
        _maybe_save_ms_checkpoint(step, chi_before, _best_energy_at_step_start)

    # Post-loop flush (#958), as on 2-site: a break skips the end-of-step
    # save, so the last state is written here.
    if _chi_at_step_start is not None:
        _maybe_save_ms_checkpoint(
            step, _chi_at_step_start, _best_energy_at_step_start, force_last=True
        )

    # ── Final evaluation ─────────────────────────────────────────────────
    def _eval_fresh(
        p, env_init=None, warm_cache=None, skippable=False, label="last iterate"
    ):
        """Evaluate energy with fully converged fresh CTM.

        Returns ``(sites, envs, E, source)``; see the 1-site ``_eval_fresh``.
        """
        site_tensors = {}
        p_normed = _normalize_params(p)
        for i, c in enumerate(coords):
            site_tensors[c] = p_normed[i]
        envs, info = python_loop_ctm_converge(
            site_tensors,
            neighbors,
            **ctm_converge_kwargs(ctm_cfg, env_init=env_init),
        )
        verdict = _final_eval_use_warm(
            info, warm_cache, ctm_cfg, params=p, skippable=skippable, label=label
        )
        source = "fresh"
        if verdict == "warm":
            envs = warm_cache["envs"]
            source = "warm_fallback"
        if verdict == "skip":
            E_ = float("inf")
        else:
            E_ = float(
                compute_energy_ctm_tensor_multisite(
                    site_tensors,
                    envs,
                    neighbors,
                    gate,
                )
            )
        return site_tensors, envs, E_, source

    # #899: NO env_init -- see the 1-site path for the full reasoning.
    # The seed was the line-search-reverted cache, i.e. a different
    # state's environment, and ``best_params`` is evaluated cold for the
    # same reason so the comparison below compares like with like.
    # #1059 site 4 (#1228): warm fallback only from a cache certified
    # converged at exactly these params (see the 1-site path).  The best
    # point goes first: an unconverged last iterate with no converged warm
    # env of its own is dropped (E = +inf) in favour of it.
    if best_params is not params:
        sites_best, envs_best, E_best_fresh, src_best = _eval_fresh(
            best_params,
            warm_cache=best_env_cache,
            skippable=True,
            label="best point",
        )
    sites_last, envs_last, E_last, src_last = _eval_fresh(
        params,
        warm_cache=(
            _last_iterate_warm_cache(_env_cache, best_env_cache, params)
            if params is best_params
            else None
        ),
        # skippable only while a finite best point is available
        skippable=params is not best_params and math.isfinite(E_best_fresh),
    )
    if best_params is params:
        E_best_fresh = E_last

    # Pick whichever fresh evaluation is lower
    if E_last <= E_best_fresh:
        out_sites, out_envs, E_gs = sites_last, envs_last, E_last
        _final_env_source = src_last
    else:
        out_sites, out_envs, E_gs = sites_best, envs_best, E_best_fresh
        _final_env_source = src_best

    if config.gs_verbose:
        print(f"[iPEPS-AD:multisite] final E={E_gs:.10f}", flush=True)

    # Map coord keys back to site names
    out_tensors = {coord_to_name[c]: out_sites[c] for c in coords}
    out_envs_named = {coord_to_name[c]: out_envs[c] for c in coords}

    if config.return_history:
        history = {
            "energies": _history_energies,
            "step_times": _history_step_times,
            "jit_compile_time": _jit_compile_time,
            "num_steps": len(_history_energies),
            "converged": _converged,
            "stop_reason": _stop_reason,
            "ctm_converged": _hist_ctm_converged,
            "ctm_sv_diff": _hist_ctm_sv_diff,
            "ctm_step_multiplier": _hist_ctm_mult,
            "ctm_stationarity": _hist_ctm_stationarity,
            "final_env_source": _final_env_source,
        }
        if _plog.enabled:
            history["probes"] = _plog.records
        return out_tensors, out_envs_named, E_gs, history
    return out_tensors, out_envs_named, E_gs


def optimize_fpeps_ad(
    hamiltonian_gate: Tensor,
    A_init: Tensor | tuple | dict | None,
    config: iPEPSConfig,
    fpeps_config=None,
    *,
    envs_init: dict[Coord, CTMTensorEnv] | None = None,
) -> tuple:
    """AD-based ground state optimization of fermionic iPEPS.

    Uses automatic differentiation through the CTM fixed-point equation
    to compute exact gradients of the energy with respect to the
    fermionic site tensor(s), then optimizes with optax.

    This is :func:`optimize_gs_ad` with a fermionic initial state: it builds
    ``A_init`` from *fpeps_config* when it is ``None``, then hands off to
    :func:`optimize_gs_ad`, so every unit cell, AD engine and config check
    that function has applies here too (#1059).

    Accepts ``DenseTensor`` or ``SymmetricTensor`` (e.g.
    ``FermionParity`` symmetry) inputs, and returns tensors of the same
    type, preserving charges and flows (#297).

    Args:
        hamiltonian_gate: 2-site Hamiltonian as a ``Tensor`` (typically
            a ``SymmetricTensor`` with ``FermionParity`` symmetry),
            shape ``(d, d, d, d)``.
        A_init:           Initial fPEPS site tensor(s), labels
            ``(u, d, l, r, phys)``: one tensor for ``unit_cell="1x1"``, an
            ``(A, B)`` tuple for ``"2site"``, a ``dict[str, Tensor]`` for a
            ``Lattice``.  If ``None``, random ``FermionParity`` tensors are
            built from *fpeps_config* (``"1x1"`` and ``"2site"`` only).
        config:           ``iPEPSConfig`` with AD optimization settings
            (unit cell, learning rate, number of steps, CTM config, etc.).
        fpeps_config:     ``FPEPSConfig`` used only when ``A_init`` is
            ``None`` to build the initial tensor(s) (bond dimension D,
            physical dimension d=2, FermionParity charges).
        envs_init:        Passed to :func:`optimize_gs_ad`: a converged
            2-site environment that seeds the first forward CTM and fixes
            its sector layout (see ``su_grow_layout``).

    Returns:
        As :func:`optimize_gs_ad`:

        - ``"1x1"``:    ``(A_opt, env, E_gs)``
        - ``"2site"``:  ``((A_opt, B_opt), (env_A, env_B), E_gs)``
        - ``Lattice``:  ``(dict[str, Tensor], dict[str, CTMTensorEnv], E_gs)``
    """
    if A_init is None:
        if fpeps_config is None:
            raise ValueError(
                "fpeps_config is required when A_init is None "
                "(needed to build the initial fPEPS tensor)."
            )
        from tenax.algorithms.fermionic_ipeps import _build_initial_fpeps_tensor

        if isinstance(config.unit_cell, Lattice):
            raise ValueError(
                "optimize_fpeps_ad cannot build the initial tensors of a "
                "Lattice unit cell; pass A_init as a dict[str, Tensor]."
            )
        if config.unit_cell == "2site":
            k_a, k_b = jax.random.split(jax.random.PRNGKey(0))
            A_init = (
                _build_initial_fpeps_tensor(fpeps_config, k_a),
                _build_initial_fpeps_tensor(fpeps_config, k_b),
            )
        else:
            A_init = _build_initial_fpeps_tensor(fpeps_config)

    return optimize_gs_ad(hamiltonian_gate, A_init, config, envs_init=envs_init)
