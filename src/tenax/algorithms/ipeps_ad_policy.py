"""Policy helpers for iPEPS AD dispatch and CTM configuration.

This module centralizes lightweight decision logic used by
``ipeps_optimize`` so routing and config overrides are defined in one place.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import replace

from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig


def validate_ctm_for_implicit_ad(ctm_cfg: CTMConfig) -> None:
    """Raise ``ValueError`` unless ``ctm_cfg`` matches the empirically stable
    implicit-AD CTM combination: SVD projectors, phase forward-gauge,
    element-wise convergence check.

    The gauge checked is the one the implicit path would run, so the
    ``forward_gauge="auto"`` default (resolving to ``"bond_phase"`` or
    ``"phase"``) is accepted.

    Centralizing this check lets the iPEPS dispatchers (operating on
    :class:`iPEPSConfig`) and the PESS multisite path (operating on a raw
    :class:`CTMConfig`) share a single source of truth for the invariant.
    """
    errors: list[str] = []
    if ctm_cfg.projector_method not in ("svd", "qr"):
        errors.append(
            f"projector_method={ctm_cfg.projector_method!r} (expected 'svd' or 'qr')"
        )
    if ctm_cfg.effective_forward_gauge(implicit_ad=True) not in ("phase", "bond_phase"):
        errors.append(
            f"forward_gauge={ctm_cfg.forward_gauge!r} "
            "(expected 'phase' or 'bond_phase')"
        )
    if ctm_cfg.ctm_conv_method != "elementwise":
        errors.append(
            f"ctm_conv_method={ctm_cfg.ctm_conv_method!r} (expected 'elementwise')"
        )
    if errors:
        raise ValueError(
            "Implicit AD requires CTM settings "
            "(projector_method in ('svd', 'qr'), forward_gauge in "
            "('phase', 'bond_phase'), "
            "ctm_conv_method='elementwise'). Got: " + ", ".join(errors)
        )


def validate_split_ctm_config(
    ctm_cfg: CTMConfig, recipe: str, *, single_site: bool = False
) -> None:
    """Reject ``CTMConfig`` combinations the split-CTM path cannot honor.

    The split (``fuse_virtual_legs=False``) forward is fixed-χ (single-site or
    2-site checkerboard), so every χ-changing knob is unsupported.  Raising up
    front beats the failure modes of letting one through: ``chi_ramp`` would be
    *silently ignored*
    (the split forward never reads it), and the end-of-step ``chi_auto_bump``
    would *crash* when ``_maybe_bump_chi`` pads a ``SplitCTMTensorEnv`` with
    the fused-only ``pad_dense_env_chi``.

    Shared single source of truth for ``make_ctm_energy_fn``'s split branch and
    the ``_optimize_gs_ad_tensor`` dispatcher so both entry points reject
    identically.  Covers only the ``CTMConfig``-level knobs; ``cg_gates`` and
    the ``iPEPSConfig`` schedules are guarded by the optimizer dispatcher.
    """
    if recipe not in ("1x1", "2x2"):
        raise NotImplementedError(
            "fuse_virtual_legs=False (split CTM) supports gs_recipe in "
            f"('1x1', '2x2'); got recipe={recipe!r}."
        )
    # The ``single_site and recipe != "1x1"`` narrowing that used to live here
    # is gone: #746 routed the single-site split path through the 2x2 plaquette
    # sweep, so ``gs_recipe`` is honoured rather than rejected.  ``single_site``
    # is kept in the signature because callers pass it and it documents which
    # branch is being validated; both branches now accept both recipes.
    del single_site
    # Only an EXPLICIT ``"bond_phase"`` is refused: the ``"auto"`` default
    # resolves to ``"phase"`` here (``resolve_forward_gauge``), which is what
    # the split forwards effectively run anyway.
    if ctm_cfg.forward_gauge == "bond_phase":
        # The split forwards never read ``forward_gauge``, so accepting it
        # would silently run a different gauge than the one requested (Codex
        # P1 on #1057).  Split CTM is frozen (dense bosonic, experimental):
        # refuse rather than port it.
        raise NotImplementedError(
            "forward_gauge='bond_phase' is not supported on the split-CTM path "
            "(fuse_virtual_legs=False), which ignores forward_gauge; use "
            "fuse_virtual_legs=True, or forward_gauge='phase'."
        )
    if ctm_cfg.adjoint_chain_rule == "joint":
        # The split backward builds its own env and parameter VJPs and never
        # reads the setting, so "joint" would be silently ignored (Codex P2 on
        # #1123).  Split CTM is frozen: refuse rather than port it.  The
        # default "auto" passes: it means "joint where supported".
        raise NotImplementedError(
            f"adjoint_chain_rule={ctm_cfg.adjoint_chain_rule!r} is not supported "
            "on the split-CTM path (fuse_virtual_legs=False); use "
            "fuse_virtual_legs=True, or adjoint_chain_rule='separate'."
        )
    if ctm_cfg.ctmrg_heuristic_increase_chi:
        raise NotImplementedError(
            "in-CTM chi auto-bump (ctmrg_heuristic_increase_chi) is not "
            "supported on the split-CTM path; use fuse_virtual_legs=True."
        )
    # TODO(#512): chi_auto_bump and chi_ramp are deprecated and slated for
    # removal next release; drop these two checks once the fields are gone.
    if ctm_cfg.chi_auto_bump:
        raise NotImplementedError(
            "chi_auto_bump is not supported on the split-CTM path; "
            "use fuse_virtual_legs=True."
        )
    if ctm_cfg.chi_ramp is not None:
        raise NotImplementedError(
            "chi_ramp is not supported on the split-CTM path; "
            "use fuse_virtual_legs=True."
        )


def resolve_projector_backward(
    config: iPEPSConfig,
    *,
    logger: logging.Logger | None = None,
) -> iPEPSConfig:
    """Validate AD policy invariants and return ``config`` unchanged.

    No silent promotion is applied. For the implicit-AD path we enforce the
    empirically stable CTM combination:
    - ``projector_method == "svd"``
    - ``forward_gauge in ("phase", "bond_phase")`` (Frobenius + phase fixing
      path, optionally with the per-bond gauge of #841); the ``"auto"``
      default resolves to one of the two
    - ``ctm_conv_method == "elementwise"``

    Explicit-AD keeps user choices unchanged.
    """
    if not config.gs_implicit_ad:
        return config

    ctm_cfg = build_ad_ctm_config(config)
    try:
        validate_ctm_for_implicit_ad(ctm_cfg)
    except ValueError as exc:
        if logger is not None:
            logger.error(str(exc))
        raise
    return config


def use_reference_c4v_path(config: iPEPSConfig) -> bool:
    """Return ``True`` when the strict reference-mode dispatch gate is met."""
    return (
        config.unit_cell == "1x1"
        and config.gs_c4v
        and config.gs_implicit_ad
        and getattr(config.ctm, "ctm_ad_mode", None) == "c4v_reference"
    )


def use_root_implicit_path(config: iPEPSConfig) -> bool:
    """Return ``True`` when ``ctm_ad_mode`` selects a root-implicit engine (#715).

    Mirrors :func:`use_reference_c4v_path`.  Unlike that gate this does *not*
    require ``gs_c4v`` or a particular unit cell -- the variant is chosen from
    the unit cell inside ``ipeps_optimize_root_implicit.root_implicit_variant``.
    """
    return getattr(config.ctm, "ctm_ad_mode", None) in (
        "root_implicit",
        "root_implicit_symmetric",
    )


def use_charged_c4v_path(config: iPEPSConfig, A_init) -> bool:
    """Return ``True`` when ``A_init`` takes the charged C4v loop (spec 2).

    The gate: ``unit_cell="1x1"``, ``gs_c4v=True``, no ``ctm_ad_mode``, and a
    charged C4v ``SymmetricTensor`` (a virtual charge q with
    ``q != dual(q)``, see ``_is_charged_c4v``).  It reads index metadata
    only.
    """
    from tenax.algorithms._ctm_c4v_charges import _is_charged_c4v

    return (
        config.unit_cell == "1x1"
        and config.gs_c4v
        and getattr(config.ctm, "ctm_ad_mode", None) is None
        and _is_charged_c4v(A_init)
    )


def build_ad_ctm_config(config: iPEPSConfig) -> CTMConfig:
    """Return the effective CTMConfig used by iPEPS AD optimizers.

    Applies AD-only policy overrides while leaving ``config.ctm`` unchanged.
    No silent gauge promotion: explicit user choices are preserved.

    This is the path entry point that resolves the ``forward_gauge="auto"``
    default (:func:`~tenax.algorithms.ipeps_config.resolve_forward_gauge`),
    so every consumer downstream -- the energy closure, the warm-start /
    probe / final-evaluation forwards -- sees one concrete gauge:
    ``"bond_phase"`` on the fused implicit path (no ``chi_ramp``,
    ``ctm_ad_mode=None``), ``"phase"`` on explicit AD, split CTM,
    ``chi_ramp`` and the ``ctm_ad_mode`` engines.  An explicit value is
    returned unchanged.

    It resolves ``projector_backward="auto"`` the same way
    (:meth:`~tenax.algorithms.ipeps_config.CTMConfig.effective_projector_backward`):
    ``"flow"`` wherever the gauge above came out ``"bond_phase"`` on the
    implicit path (#1028), ``"auto"`` (frozen projectors) everywhere else.
    """
    ctm_cfg = config.ctm
    if not config.gs_implicit_ad and ctm_cfg.forward_gauge != "auto":
        # #1074: every explicit-AD route ends in ``ctm_energy_explicit`` or a
        # split variant, which apply no forward gauge, and the warm-start /
        # probe / final forwards apply none off bond_phase
        # (``ctm_converge_kwargs``).  An explicit value would silently run the
        # same ungauged sweep as "auto", so refuse it, as "bond_phase" was
        # (Codex P2 on #1057).  Checked on the raw value: "auto" resolves to
        # "phase" below.
        raise NotImplementedError(
            f"forward_gauge={ctm_cfg.forward_gauge!r} has no effect on the "
            "explicit-AD path (gs_implicit_ad=False): ctm_energy_explicit and "
            "its forwards apply no gauge fix (#1074). Leave forward_gauge at "
            "'auto', or use gs_implicit_ad=True."
        )
    if config.gs_projector_method is not None:
        ctm_cfg = replace(ctm_cfg, projector_method=config.gs_projector_method)
    gauge = ctm_cfg.effective_forward_gauge(implicit_ad=config.gs_implicit_ad)
    if (ctm_cfg.ctm_mixing > 0.0 or ctm_cfg.ctm_anderson_depth > 0) and (
        gauge != "bond_phase"
    ):
        # ``CTMConfig`` lets ``"auto"`` through with mixing because it cannot
        # see the path; here it can.  Same message as the constructor check.
        _knob = (
            "ctm_mixing > 0" if ctm_cfg.ctm_mixing > 0.0 else "ctm_anderson_depth > 0"
        )
        raise ValueError(
            f"{_knob} requires forward_gauge='bond_phase' and "
            f"ctm_conv_method='elementwise', got forward_gauge="
            f"{ctm_cfg.forward_gauge!r} (resolved to {gauge!r} on this path: "
            "'auto' is 'bond_phase' only on the fused implicit-AD path with no "
            "chi_ramp and no ctm_ad_mode), ctm_conv_method="
            f"{ctm_cfg.ctm_conv_method!r}"
        )
    backward = ctm_cfg.effective_projector_backward(implicit_ad=config.gs_implicit_ad)
    if gauge != ctm_cfg.forward_gauge or backward != ctm_cfg.projector_backward:
        # A shallow copy, not ``replace``: ``replace`` re-runs ``__post_init__``
        # and would re-emit the chi_ramp / chi_auto_bump deprecation warnings
        # the user already got when constructing ``config.ctm``.
        ctm_cfg = copy.copy(ctm_cfg)
        ctm_cfg.forward_gauge = gauge
        ctm_cfg.projector_backward = backward
    return ctm_cfg


def ctm_converge_kwargs(
    ctm_cfg: CTMConfig,
    *,
    env_init=None,
    for_probe: bool = False,
) -> dict:
    """Return the policy kwargs forwarded to ``python_loop_ctm_converge``.

    Centralizing this dict means the 1-site, 2-site, and multisite iPEPS
    dispatchers can warm-start CTM with identical settings — fixing the
    historical issue where some warm-start paths silently fell back to
    ``conv_method="sv"`` while the implicit-AD energy used
    ``conv_method="elementwise"`` (#351).

    Set ``for_probe=True`` from forward-only line-search probes
    (``loss_fn_fwd``).  When ``ctm_cfg.probe_max_iter`` /
    ``ctm_cfg.probe_conv_tol`` are also set, those override the
    accepted-step ``max_iter`` / ``conv_tol`` so HZ φ probes bail in
    ~10-15 sweeps instead of 30-60 (issue #503).  Either probe override
    may be ``None`` independently — the un-overridden field keeps the
    accepted-step value.

    ``recipe`` is **deliberately not forwarded** — every consumer runs
    ``python_loop_ctm_converge``'s default ``"2x2"``.  This is safe only
    because ``optimize_gs_ad`` refuses ``gs_recipe='1x1'`` on every fused
    path (#938); if a recipe other than ``"2x2"`` ever becomes wired for
    the fused forwards, it must be threaded here explicitly, or the
    warm-start/probe/final-evaluation CTMs will silently disagree with
    the loss (the #938 defect).
    """
    _max_iter = ctm_cfg.max_iter
    _conv_tol = ctm_cfg.conv_tol
    if for_probe:
        if ctm_cfg.probe_max_iter is not None:
            _max_iter = ctm_cfg.probe_max_iter
        if ctm_cfg.probe_conv_tol is not None:
            _conv_tol = ctm_cfg.probe_conv_tol
    return {
        "chi": ctm_cfg.chi,
        "max_iter": _max_iter,
        "min_iter": ctm_cfg.min_iter,
        "conv_tol": _conv_tol,
        "conv_method": ctm_cfg.ctm_conv_method,
        "renormalize": ctm_cfg.renormalize,
        "projector_method": ctm_cfg.projector_method,
        "qr_warmup_steps": ctm_cfg.qr_warmup_steps,
        "projector_backward": ctm_cfg.projector_backward,
        "chi_ramp": ctm_cfg.chi_ramp,
        "env_init": env_init,
        "plateau_patience": ctm_cfg.plateau_patience,
        # In-CTM χ-bump (variPEPS §2.8.2; Issue #492).
        "ctmrg_heuristic_increase_chi": ctm_cfg.ctmrg_heuristic_increase_chi,
        "ctmrg_heuristic_increase_chi_threshold": (
            ctm_cfg.ctmrg_heuristic_increase_chi_threshold
        ),
        "ctmrg_heuristic_increase_chi_step_size": (
            ctm_cfg.ctmrg_heuristic_increase_chi_step_size
        ),
        "chi_max": ctm_cfg.chi_max,
        # GSPMD device mesh (#632 rung 2): shards the warm-start / probe /
        # final-env forward CTM evals too, so the whole optimize loop runs
        # sharded (not just the value_and_grad). None (default) → single-device.
        "device_mesh": ctm_cfg.device_mesh,
        # Chunked edge absorption (#632 chunk×shard): lowers peak memory ÷K
        # (1×1 recipe, dense envs). Composes with device_mesh (÷N·K total).
        # None (default) → single monolithic contraction, unchanged.
        "ctm_chunk_size": ctm_cfg.ctm_chunk_size,
        # #841 (Codex P2 on #1057): the implicit-AD loss applies the paired
        # per-bond gauge; the warm-start / probe / final-evaluation forwards
        # must converge under the same gauge, or they keep the period-2 sign
        # cycle and hand the loss an env that is not bond-gauged.  Other
        # gauges keep the historical behaviour (these forwards apply none).
        # An unresolved ``"auto"`` is read as the implicit path, matching the
        # loss ``make_ctm_energy_fn`` builds from the same config; the
        # optimize dispatchers resolve it first (``build_ad_ctm_config``), so
        # an explicit-AD run arrives here already as ``"phase"``.
        "forward_gauge": "bond_phase"
        if ctm_cfg.effective_forward_gauge(implicit_ad=True) == "bond_phase"
        else None,
        # #1060: the forwards share the loss's iteration, or a mixed loss
        # forward converges where the warm start / probes keep cycling.
        "mixing": ctm_cfg.ctm_mixing,
        # #1264: Anderson on the same forwards as mixing.
        "anderson_depth": ctm_cfg.ctm_anderson_depth,
    }


def make_ctm_energy_fn(
    *,
    neighbors,
    gate,
    get_ctm_cfg: Callable[[], CTMConfig],
    env_cache: dict,
    use_explicit: bool,
    explicit_warmup: int,
    explicit_steps: int,
    explicit_backward_steps: int | None = None,
    energy_fn=None,
    recipe: str = "2x2",
):
    """Build a ``site_tensors → energy`` closure used by every iPEPS AD dispatcher.

    Encapsulates the explicit-vs-implicit branch and the kwarg unpacking
    from ``ctm_cfg`` so a policy change touches one place rather than three
    (issue #351, item 4).

    ``get_ctm_cfg`` is a zero-arg callable that resolves the current
    ``CTMConfig`` at every invocation.  Dispatchers rebind their local
    ``ctm_cfg`` when ``gs_ctm_conv_tol_schedule`` is active, so the
    callable must read the live binding (typically ``lambda: ctm_cfg``)
    rather than capturing a snapshot.  Passing the dataclass directly
    would freeze ``conv_tol`` on the AD path while the warm-start CTM
    saw updates — the very kind of split-policy bug #351 set out to
    eliminate.

    Args:
        neighbors:        Coord → direction → coord neighbor graph.
        gate:             Two-site Hamiltonian gate.
        get_ctm_cfg:      Zero-arg callable returning the current
                          effective ``CTMConfig`` (e.g.
                          ``lambda: ctm_cfg``).
        env_cache:        Dict storing the warm-start envs under key ``"envs"``.
        use_explicit:     True for the explicit-AD path, False for implicit.
        explicit_warmup:  Number of forward-only warmup CTM sweeps (explicit).
        explicit_steps:   Number of backprop-tracked CTM sweeps (explicit).
        explicit_backward_steps:
                          TBPTT cutoff (#506): when set, only the last K
                          of ``explicit_steps`` sweeps are differentiated;
                          the leading ``explicit_steps - K`` sweeps run
                          under ``jax.lax.stop_gradient``.  ``None``
                          (default) preserves full backward.
        energy_fn:        Optional energy callback for non-default
                          (e.g. coarse-grain) energy evaluation.
        recipe:           CTM sweep recipe for the implicit-AD path:
                          ``"2x2"`` (Fishman, default) or ``"1x1"`` (enables
                          ``projector_method``, incl. reduced-corner "qr").
                          Sourced from ``iPEPSConfig.gs_recipe``.  The fused
                          explicit-AD branch has no ``"1x1"`` step, so it
                          **rejects** any recipe but ``"2x2"`` (#755) rather
                          than accepting one and running ``"2x2"`` anyway.

    Raises:
        NotImplementedError: if ``use_explicit`` is set on the fused path with
            ``recipe != "2x2"``.  ``ctm_energy_explicit`` takes no ``recipe``
            and always runs the 2x2 step, so threading ``"1x1"`` here used to
            return the 2x2 answer under a ``gs_recipe="1x1"`` label — measured
            agreeing with ``2x2``+explicit to all 12 digits (#755).  A study
            mislabelled in its own config is worse than one that fails, and
            the 2-site split branch below already rejects for this reason.
    """
    # Deferred to avoid pulling the CTM/AD stack at module import time.
    from tenax.algorithms._ctm_energy_ad import (
        ctm_energy_explicit,
        ctm_energy_implicit,
    )
    from tenax.algorithms._split_ctm_energy_ad import (
        ctm_energy_split_explicit,
        ctm_energy_split_explicit_2site,
        ctm_energy_split_implicit,
        ctm_energy_split_implicit_2site,
    )

    def _split_ctm_energy_fn(site_tensors, ctm_cfg):
        """Dispatch to the split (``fuse_virtual_legs=False``) path.

        Single-site (``recipe='1x1'``) and 2-site checkerboard (``recipe='2x2'``)
        split forwards exist (#463 Phase 2); guard unsupported combinations up
        front.  Energy-callback handling differs by branch: the single-site
        branch forwards ``energy_fn`` (a genuinely custom CG callback is rejected
        downstream), while the 2-site branch always computes its own split-aware
        energy and ignores any ``energy_fn`` (the fused default, or a custom one).
        """
        validate_split_ctm_config(ctm_cfg, recipe)
        if len(site_tensors) == 2:
            # The 2-site split forward is the genuine joint 2×2 plaquette CTM
            # (#463 Phase 2); every 2-site split AD call hard-codes
            # ``recipe="2x2"`` downstream.  ``recipe="1x1"`` is only wired for
            # the single-site split path, so accept-then-silently-run-2x2 would
            # mislabel the experiment — reject it instead of threading a recipe
            # the 2-site kernels do not implement.
            if recipe != "2x2":
                raise NotImplementedError(
                    "The 2-site split-CTM AD path only supports gs_recipe='2x2'; "
                    f"got recipe={recipe!r}. Use unit_cell='1x1' for the '1x1' "
                    "(single-site) split recipe."
                )
            # TBPTT (#506): the 2-site split explicit path always backprops
            # through every step (``ctm_energy_split_explicit_2site`` does not
            # thread ``backward_steps`` and swallows unknown kwargs).  Full
            # backward — ``K is None`` or ``K == explicit_steps`` — is therefore
            # already correct and must be allowed; only genuine truncation
            # (``K < explicit_steps``) would be silently ignored and defeat the
            # memory cap, so reject only that until the 2-site path implements
            # truncation.
            if (
                use_explicit
                and explicit_backward_steps is not None
                and explicit_backward_steps < explicit_steps
            ):
                raise NotImplementedError(
                    "Truncated backprop (gs_explicit_ad_backward_steps < "
                    "gs_explicit_ad_steps / TBPTT) is not wired into the 2-site "
                    "split explicit-AD path; set gs_explicit_ad_backward_steps to "
                    "None or gs_explicit_ad_steps (full backward), or use the "
                    "single-site split / fused explicit path."
                )
            if use_explicit:
                return ctm_energy_split_explicit_2site(
                    site_tensors,
                    neighbors,
                    gate,
                    chi=ctm_cfg.chi,
                    warmup_steps=explicit_warmup,
                    backprop_steps=explicit_steps,
                    chi_I=ctm_cfg.chi_I,
                    renormalize=ctm_cfg.renormalize,
                    energy_fn=None,
                    projector_backward=ctm_cfg.projector_backward,
                )
            _cached = env_cache.get("envs", None)
            envs_init = _cached if _cached else None
            return ctm_energy_split_implicit_2site(
                site_tensors,
                neighbors,
                gate,
                chi=ctm_cfg.chi,
                max_iter=ctm_cfg.max_iter,
                conv_tol=ctm_cfg.conv_tol,
                chi_I=ctm_cfg.chi_I,
                renormalize=ctm_cfg.renormalize,
                min_iter=ctm_cfg.min_iter,
                energy_fn=None,
                envs_init=envs_init,
            )
        # Single-site split now honours ``gs_recipe`` for real (#746).  The
        # guard that used to sit here rejected everything but ``"1x1"``, because
        # every single-site split entry point ran the ``1x1`` moves
        # unconditionally and "2x2" is the *default* — so without it the default
        # config silently produced 1x1 results.  That mattered: the 1x1
        # corner-pair projector collapses the environment to rank-1 corners
        # (#726, same root cause as #723), giving a chi_eff=1 mean-field
        # boundary whose energy is bit-identical from chi=2 to chi=32.
        #
        # #746 routed the single-site split path (forward, explicit-AD and
        # implicit-AD) through the 2x2 plaquette sweep on a 1-site neighbour
        # map, so the recipe is now threaded rather than rejected.  ``"1x1"``
        # stays reachable for regression bisection.
        if use_explicit:
            # The explicit split forward re-initializes internally; no
            # env_init warm-start yet (perf follow-up).
            return ctm_energy_split_explicit(
                site_tensors,
                neighbors,
                gate,
                chi=ctm_cfg.chi,
                warmup_steps=explicit_warmup,
                backprop_steps=explicit_steps,
                backward_steps=explicit_backward_steps,
                chi_I=ctm_cfg.chi_I,
                renormalize=ctm_cfg.renormalize,
                energy_fn=energy_fn,
                recipe=recipe,
                projector_backward=ctm_cfg.projector_backward,
            )
        # Warm-start the gauge-fixed forward from the cached split env (the
        # optimizer stores a {coord: SplitCTMTensorEnv} dict).  The seed is
        # gradient-free, so this only speeds convergence.
        _cached = env_cache.get("envs", None)
        split_env_init = _cached.get((0, 0)) if _cached else None
        return ctm_energy_split_implicit(
            site_tensors,
            neighbors,
            gate,
            chi=ctm_cfg.chi,
            max_iter=ctm_cfg.max_iter,
            conv_tol=ctm_cfg.conv_tol,
            chi_I=ctm_cfg.chi_I,
            renormalize=ctm_cfg.renormalize,
            min_iter=ctm_cfg.min_iter,
            energy_fn=energy_fn,
            env_init=split_env_init,
            recipe=recipe,
        )

    def _ctm_energy_fn(site_tensors):
        ctm_cfg = get_ctm_cfg()
        if not ctm_cfg.fuse_virtual_legs:
            return _split_ctm_energy_fn(site_tensors, ctm_cfg)
        env_init = env_cache.get("envs", None)
        # In-CTM χ-bump knobs (variPEPS §2.8.2; Issue #492) are inlined at
        # both call sites for grep-ability and type-checker visibility.
        # Defaults in CTMConfig keep the bump off, so this is a no-op for
        # existing callers; downstream ctm_energy_{explicit,implicit}
        # validate the combination (chi_max required, step_size > 0, etc.)
        # so we don't re-check here.
        if use_explicit:
            # ``ctm_energy_explicit`` takes no ``forward_gauge`` and applies no
            # gauge fix, so ``bond_phase`` (a reference-aligned gauge for the
            # implicit fixed point, #841) would be silently ignored here
            # (Codex P2 on #1057).  Refuse, as on the split path.  A backstop
            # for callers that build this closure directly: under
            # ``optimize_gs_ad`` ``build_ad_ctm_config`` already refused every
            # explicit value (#1074), and the ``"auto"`` default arrives here
            # resolved to ``"phase"``, which cannot be told apart from an
            # explicit one.
            if ctm_cfg.forward_gauge == "bond_phase":
                raise NotImplementedError(
                    "forward_gauge='bond_phase' is only implemented on the "
                    "implicit-AD path (gs_implicit_ad=True); the explicit-AD "
                    "path (ctm_energy_explicit) applies no forward gauge and "
                    "would silently ignore it. Use gs_implicit_ad=True, or "
                    "forward_gauge='phase'."
                )
            # #755: ``ctm_energy_explicit`` takes no ``recipe`` and always runs
            # the 2x2 step.  Threading "1x1" here returned the 2x2 answer under
            # a ``gs_recipe="1x1"`` label — measured identical to 2x2+explicit
            # to all 12 digits, with no diagnostic — so the experiment was
            # mislabelled in its own config.  Reject, matching the 2-site split
            # branch above.  Scoped to the *fused* path deliberately: the split
            # explicit path does thread ``recipe`` into
            # ``ctm_energy_split_explicit``, and rejecting there would break a
            # supported combination (``test_split_ctm_fuse_flag.py``).
            if recipe != "2x2":
                raise NotImplementedError(
                    "The fused explicit-AD path only supports gs_recipe='2x2'; "
                    f"got recipe={recipe!r}. ctm_energy_explicit has no '1x1' "
                    "step, so it would silently run '2x2' and mislabel the "
                    "run (#755). Use gs_recipe='2x2': per #911 the '1x1' "
                    "recipe reaches no fixed point for any state with D > 1 "
                    "under any projector method, so it is deprecated and is "
                    "not a result you want under any AD mode. If you need "
                    "'1x1' for regression bisection specifically, and only "
                    "for a single-site cell (unit_cell='1x1'), "
                    "CTMConfig(fuse_virtual_legs=False) routes the split "
                    "explicit path, which does implement it end to end -- "
                    "the 2-site split branch rejects every recipe but '2x2', "
                    "so that route is not available for unit_cell='2site'. "
                    "gs_implicit_ad=True threads '1x1' into the loss but not "
                    "into the line-search or final-evaluation forwards "
                    "(ctm_converge_kwargs drops recipe, #938), so it is not "
                    "a consistent way to get a '1x1' run either."
                )
            return ctm_energy_explicit(
                site_tensors,
                neighbors,
                gate,
                chi=ctm_cfg.chi,
                warmup_steps=explicit_warmup,
                backprop_steps=explicit_steps,
                backward_steps=explicit_backward_steps,
                projector_method=ctm_cfg.projector_method,
                renormalize=ctm_cfg.renormalize,
                projector_backward=ctm_cfg.projector_backward,
                env_init=env_init,
                energy_fn=energy_fn,
                ctmrg_heuristic_increase_chi=ctm_cfg.ctmrg_heuristic_increase_chi,
                ctmrg_heuristic_increase_chi_threshold=(
                    ctm_cfg.ctmrg_heuristic_increase_chi_threshold
                ),
                ctmrg_heuristic_increase_chi_step_size=(
                    ctm_cfg.ctmrg_heuristic_increase_chi_step_size
                ),
                chi_max=ctm_cfg.chi_max,
                # #1084: converge the warmup and record the forward verdict
                # that the optimizer's site-1 check reads.
                conv_tol=ctm_cfg.conv_tol,
                max_iter=ctm_cfg.max_iter,
            )
        return ctm_energy_implicit(
            site_tensors,
            neighbors,
            gate,
            chi=ctm_cfg.chi,
            max_iter=ctm_cfg.max_iter,
            conv_tol=ctm_cfg.conv_tol,
            projector_method=ctm_cfg.projector_method,
            renormalize=ctm_cfg.renormalize,
            # Resolve "auto" like forward_gauge below (#1028); a no-op on a
            # config ``build_ad_ctm_config`` already resolved.
            projector_backward=ctm_cfg.effective_projector_backward(implicit_ad=True),
            qr_warmup_steps=ctm_cfg.qr_warmup_steps,
            chi_ramp=ctm_cfg.chi_ramp,
            env_init=env_init,
            # Resolve the ``"auto"`` default for the implicit path (a no-op on
            # a config ``build_ad_ctm_config`` already resolved).
            forward_gauge=ctm_cfg.effective_forward_gauge(implicit_ad=True),
            conv_method=ctm_cfg.ctm_conv_method,
            min_iter=ctm_cfg.min_iter,
            gmres_tol=ctm_cfg.gmres_tol,
            gmres_maxiter=ctm_cfg.gmres_maxiter,
            gmres_restart=ctm_cfg.gmres_restart,
            arnoldi_precheck=False,
            adjoint_method=ctm_cfg.adjoint_method,
            adjoint_chain_rule=ctm_cfg.adjoint_chain_rule,
            energy_fn=energy_fn,
            # Flows through to the implicit-AD forward CTM.  Default 20
            # (variPEPS-style approximate AD: cheap on the plateau, the
            # gradient is wrong either way during early optimization
            # because the CTM doesn't reach a true fixed point regardless).
            # Set ``CTMConfig.plateau_patience=None`` at the final chi
            # stage when strict variational gradients matter.
            plateau_patience=ctm_cfg.plateau_patience,
            ctmrg_heuristic_increase_chi=ctm_cfg.ctmrg_heuristic_increase_chi,
            ctmrg_heuristic_increase_chi_threshold=(
                ctm_cfg.ctmrg_heuristic_increase_chi_threshold
            ),
            ctmrg_heuristic_increase_chi_step_size=(
                ctm_cfg.ctmrg_heuristic_increase_chi_step_size
            ),
            chi_max=ctm_cfg.chi_max,
            # CTM recipe (gs_recipe): "2x2" (default) or "1x1" (enables qr).
            recipe=recipe,
            # GSPMD device mesh (#632): when set, shards the implicit-AD forward
            # CTM + backward across the mesh. None (default) → single-device.
            device_mesh=ctm_cfg.device_mesh,
            # Chunked edge absorption (#632 chunk×shard): lowers peak memory ÷K
            # (1×1 recipe, dense envs). None (default) → monolithic, unchanged.
            ctm_chunk_size=ctm_cfg.ctm_chunk_size,
            # #1060: same iteration as the warm-start / probe forwards.
            mixing=ctm_cfg.ctm_mixing,
            anderson_depth=ctm_cfg.ctm_anderson_depth,
        )

    return _ctm_energy_fn
