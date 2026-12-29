"""iPEPS configuration dataclasses and environment NamedTuples."""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass, field
from typing import Literal, NamedTuple

import jax

from tenax.core.lattice import Lattice

# Every ``CTMConfig.forward_gauge`` spelling.  ``"auto"`` is a sentinel that
# :func:`resolve_forward_gauge` replaces before any CTM consumer sees it.
FORWARD_GAUGES = ("auto", "phase", "bond_phase", "qr", "sigma", "none")


def resolve_forward_gauge(
    forward_gauge: str,
    *,
    implicit_ad: bool,
    fuse_virtual_legs: bool = True,
    chi_ramp=None,
    ctm_ad_mode: str | None = None,
) -> str:
    """Resolve the ``forward_gauge="auto"`` sentinel for one CTM path.

    The single source of truth for what ``"auto"`` means.  It becomes
    ``"bond_phase"`` (#841) exactly where that gauge is implemented: the
    implicit-AD fixed point (``implicit_ad=True``) on the fused double layer
    (``fuse_virtual_legs=True``), with no ``chi_ramp`` and no reference /
    root-implicit engine (``ctm_ad_mode is None``).  Everywhere else --
    explicit AD, split CTM, ``chi_ramp``, ``ctm_ad_mode``, the legacy
    ``ad_utils`` paths -- it becomes ``"phase"``, the historical default, and
    it does so silently: the default must not warn.

    Every explicit value is returned unchanged ("no silent promotion"), so an
    explicit ``"bond_phase"`` still reaches -- and is refused by -- a path
    that cannot honour it, and an explicit ``"phase"`` stays ``"phase"`` on
    the implicit path.
    """
    if forward_gauge != "auto":
        return forward_gauge
    bond_phase_ok = (
        implicit_ad and fuse_virtual_legs and chi_ramp is None and ctm_ad_mode is None
    )
    return "bond_phase" if bond_phase_ok else "phase"


# Options that no optimizer or CTM entry point reads (found by an
# independent review of main, 2026-12-24).  ``ad_regularize_svd``,
# ``gmres_precondition`` and ``adjoint_degen_tol`` have no reader at all; the
# other three are read only by ``ad_utils.ctm_tensor_converge``, which no
# entry point calls.  A non-default value warns; the fields stay, so code that
# sets them keeps running.  Value: the default.
_NO_EFFECT_CTM_OPTIONS = {
    "ad_regularize_svd": True,
    "gmres_precondition": False,
    "adjoint_degen_tol": 1e-10,
    "ad_backward_method": "vjp",
    "adjoint_arnoldi_precheck": True,
    "adjoint_arnoldi_threshold": 5.0,
}


def _warn_no_effect(owner: str, name: str) -> None:
    import warnings

    warnings.warn(
        f"{owner}.{name} is deprecated and has no effect: no optimizer or CTM "
        f"entry point reads it, so the run is the same with any value. "
        f"Remove the argument.",
        DeprecationWarning,
        stacklevel=4,
    )


@dataclass
class CTMConfig:
    """Configuration for CTM environment computation.

    Attributes:
        chi:                Bond dimension of CTM environment tensors.
        max_iter:           Maximum CTM iterations before declaring convergence.
        conv_tol:           Convergence tolerance (based on singular value change
                            between CTM iterations).
        min_iter:           Minimum CTM sweeps before the loop can stop on
                            ``conv_tol`` (default 10; ``0`` sets no minimum).
                            A ``min_iter`` that is not an integer, or is a
                            bool, raises ``TypeError``, and a negative one
                            ``ValueError``, when the config is built.
        renormalize:        Whether to renormalize environment tensors at each step
                            to prevent exponential growth (always recommended).
        ad_regularize_svd:  **Deprecated, no effect** (warns when set to
                            ``False``).  No path reads it.  The SVD backward
                            is chosen by ``projector_backward``.
        forward_gauge:      Gauge fix applied after each CTM sweep.  One of
                            ``"auto"`` (default), ``"phase"``,
                            ``"bond_phase"`` (implicit-AD path only:
                            ``"phase"`` plus a per-chi-index bond gauge
                            aligned to the previous env, #841), ``"qr"``,
                            ``"sigma"``, or ``"none"``.  ``"auto"`` resolves
                            per path (:func:`resolve_forward_gauge`) to
                            ``"bond_phase"`` on the fused implicit-AD path
                            (no ``chi_ramp``, ``ctm_ad_mode=None``) and to
                            ``"phase"`` everywhere else, silently.  An
                            explicit value is preserved exactly — no silent
                            promotion in AD paths, and an explicit
                            ``"bond_phase"`` on a path that cannot honour it
                            still raises.  See
                            ``docs/guide/algorithms/ipeps_ad_paths.md`` for
                            the full mode matrix and benchmarks.
        ad_backward_method: **Deprecated, no effect** (warns when set to
                            a value other than ``"vjp"``).  Only
                            ``ad_utils.ctm_tensor_converge`` reads it, and
                            no entry point calls that.  The implicit-AD
                            adjoint solver is ``adjoint_method``.
                            ``gmres_precondition``, ``adjoint_degen_tol``,
                            ``adjoint_arnoldi_precheck`` and
                            ``adjoint_arnoldi_threshold`` are deprecated
                            and have no effect for the same reasons.
        adjoint_method:     Solver for the implicit-AD adjoint system.
                            ``"fixed_point"`` (default) runs the fused
                            Neumann loop and falls back to GMRES when it
                            does not converge; ``"gmres"`` goes straight to
                            the single-matvec GMRES solve.
        adjoint_chain_rule: How the implicit-AD backward forms the chain
                            rule's indirect term ``J_params^T λ``.
                            ``"joint"`` takes it from a joint GMRES solve
                            over ``(params, env)``, so the separate
                            params-VJP program never compiles; ``"separate"``
                            compiles that program (the behaviour before
                            #1123).  Same gradient to round-off; at U(1) D=3
                            chi=16 on an A100 the first step compiles 23%
                            faster (7,795 -> 5,977 s) with 12 GB less peak
                            RSS; warm steps unchanged.  ``"auto"`` (default)
                            runs ``"joint"`` on the fused CTM and leaves the
                            split CTM (``fuse_virtual_legs=False``), which
                            has its own chain rule, as it was; an explicit
                            ``"joint"`` is refused there.  See
                            ``docs/guide/algorithms/ipeps_ad_paths.md``.
        chi_ramp:           **Deprecated** (#512; emits ``DeprecationWarning``).
                            Staged ``[(chi, num_sweeps), ...]`` CTM
                            convergence.  It zero-pads the env between
                            L-BFGS steps; use ``ctmrg_heuristic_increase_chi``
                            instead (``chi_ramp=[(9, 20), (12, 20), (16, 20)]``
                            becomes ``chi=9, chi_max=16,
                            ctmrg_heuristic_increase_chi=True``).
        projector_method:   ``"svd"`` (Fishman two-projector, default),
                            ``"eigh"``, or ``"qr"`` (reduced-corner QR-CTMRG,
                            arXiv:2505.00494, dense single-site).  Consulted
                            only on the deprecated ``recipe="1x1"`` path
                            (#911): ``recipe="2x2"`` hardcodes Fishman SVD
                            and ignores it.  For ``qr``/``eigh`` on a
                            C4v-symmetric state use ``ctm_tensor_c4v``.
        chi_auto_bump:      **Deprecated** (#512; emits ``DeprecationWarning``).
                            Reactive auto-χ_E bump (variPEPS §2.8.2).  When
                            ``True``, the optimizer raises ``chi`` by
                            ``chi_auto_bump_step`` between L-BFGS steps
                            whenever the CTM truncation error exceeds
                            ``chi_auto_bump_eps``.  Mutually exclusive with
                            ``chi_ramp`` (a deterministic schedule) and with
                            ``ctmrg_heuristic_increase_chi``.  Off by default.
                            It hands a zero-padded env to the optimizer
                            between steps; prefer
                            ``ctmrg_heuristic_increase_chi=True`` with
                            ``chi_max`` set, which grows chi inside CTM
                            convergence.
        chi_auto_bump_eps:  Truncation-error threshold that triggers an
                            auto-χ bump.  Default ``1e-5`` follows
                            variPEPS §2.8.2.
        chi_auto_bump_step: Additive increment applied to ``chi`` on each
                            bump event.  Must be a positive integer.
                            Default ``2``.
        chi_max:            Hard ceiling on ``chi`` for the auto-bump
                            mechanism.  ``None`` means unbounded.  When
                            set, must satisfy ``chi_max >= chi``.
        fuse_virtual_legs:  When ``True`` (default) the CTM uses the fused
                            double-layer tensor.  When ``False`` the AD path
                            uses the split ket/bra double layer (χ²·D⁴
                            memory) instead, for both the single-site
                            (``unit_cell="1x1"``) and 2-site checkerboard
                            (``unit_cell="2site"``) optimizers.  The split
                            CTM is dense-only and experimental:
                            ``SymmetricTensor`` input (U(1)/Z_n or
                            fermionic) is refused -- symmetric iPEPS uses
                            the fused CTM -- and the χ-changing knobs are
                            rejected.
                            The memory win over the fused path is a large-D
                            effect (D≳16, #825).
        ctm_ad_mode:        ``None`` (default), ``"c4v_reference"`` (dense
                            1-site C4v, Francuz et al. App. C-F, Krylov
                            implicit backward), ``"root_implicit"`` (dense;
                            ``unit_cell="1x1"`` or the ``"2site"``
                            checkerboard, #894) or
                            ``"root_implicit_symmetric"`` (``SymmetricTensor``,
                            1x1 only).  The root-implicit modes drive the
                            arXiv:2607.15030 characteristic equations, so no
                            SVD/eigh backward appears in the gradient path;
                            they are an accuracy/stability lever, not a speed
                            one, and their gradient accuracy is measured with
                            ``measure_gradient_error`` (#785).  Incompatible
                            with ``forward_gauge="bond_phase"``.
        projector_backward: Backward of the CTM projectors under AD.
                            ``"auto"`` (default) promotes to ``"lorentzian"``
                            when ``gs_implicit_ad=False`` and the effective
                            projector is ``eigh``, else ``"standard"``.
                            ``"flow"`` (2x2 recipe, #983) lets the plaquette
                            projectors' ``dP/dA`` reach the gradient instead
                            of freezing them: AD/FD on ``ctm_energy_explicit``
                            goes from 0.229–0.928 to 0.944–0.994.  On
                            implicit AD with the ``"bond_phase"`` gauge,
                            ``"auto"`` resolves to ``"flow"`` (#1028;
                            :meth:`effective_projector_backward`).
                            The eager forward is bit-identical either way.
        ctmrg_heuristic_increase_chi: In-CTM χ-bump (variPEPS §2.8.2, #492).
                            Grows ``chi`` by
                            ``ctmrg_heuristic_increase_chi_step_size`` during
                            CTM convergence whenever the smallest kept
                            singular value relative to the largest exceeds
                            ``ctmrg_heuristic_increase_chi_threshold``
                            (default ``1e-6``), so every gradient is taken
                            at a converged env.  Requires ``chi_max``;
                            mutually exclusive with ``chi_ramp`` and
                            ``chi_auto_bump``.  The recommended way to grow
                            chi.  Off by default.
        rel_floor:          Relative clamp on the retained CTM spectrum for
                            ``ctm_ad_mode="root_implicit"`` (dense 1x1 only).
                            ``None`` (default) uses ``eps**(1/3)``: the
                            characteristic equations depend on ``S``
                            cubically, so a direction below that cannot be
                            resolved (#772/#778).  Two-sided — raising it past
                            genuinely-weighted directions breaks the
                            equations.
        adjoint_residual_ceiling: Largest relative residual
                            ``||(I - J^T) lam - b|| / ||b||`` of the
                            implicit-AD adjoint solve at which the 1x1,
                            2-site and multisite optimizers still use the
                            gradient (#1004).  The default ``1.0`` refuses
                            a NaN residual and a ``lam`` worse than
                            ``lam = 0``; ``lam = 0`` itself records exactly
                            ``1.0`` and is used.  Above the ceiling a
                            step gradient goes to the gradient-error
                            recovery (``stop_reason="ctm_error_budget"``
                            once ``gs_stall_recovery_retries`` is spent)
                            and a Hager-Zhang dphi probe stops the line
                            search.  ``None`` turns the check off; a value
                            below ``gmres_tol`` raises ``ValueError``.
                            Read by the fused implicit-AD engine only.
        stationarity_tol:   Opt-in gate on the #841 stationarity residual,
                            the sup-norm change of the environment under one
                            more gauged CTM step (#1080).  The loop can report
                            converged while this residual is large, and the
                            implicit-AD gradient is then not valid.  When
                            set, a forward whose residual is above it (or
                            NaN) counts as unconverged and goes to
                            ``on_unconverged``.  ``None`` (default) turns the
                            gate off: the residual is gauge-sensitive
                            (#841, #983) and no threshold is calibrated yet.
                            Must be ``None`` or a finite number ``> 0``
                            (``ValueError`` otherwise).  Read where the
                            residual is measured: the fused implicit-AD
                            gradient forward and Hager-Zhang dphi probes of
                            ``optimize_gs_ad`` (1x1, 2-site, multisite) and
                            the PESS optimizers.  Explicit AD, the
                            root-implicit engines and the charged C4v path
                            do not act on it.
    """

    chi: int = 20
    chi_ramp: list[tuple[int, int | None]] | None = None
    max_iter: int = 100
    conv_tol: float = 1e-8
    renormalize: bool = True
    projector_method: str = "svd"  # "svd" (Fishman, default), "eigh", or "qr".
    # "qr" on the dense single-site (recipe="1x1") path runs the reduced-corner
    # QR-CTMRG isometry (arXiv:2505.00494, Zhang/Yang/Corboz); forward-only.
    # SymmetricTensor/block-sparse "qr" and the AD backward are later phases.
    min_iter: int = 10  # minimum CTM sweeps before checking convergence
    qr_warmup_steps: int = 3  # eigh warm-up iterations before QR kicks in
    chi_I: int | None = None  # interlayer bond dim for split-CTMRG; None => chi_I = chi
    fuse_virtual_legs: bool = True  # True: fused double-layer (χ²·D⁶, default).
    # False: split ket/bra double layer (χ²·D⁴): single-site (unit_cell="1x1")
    # and 2-site checkerboard (unit_cell="2site"); other lattices still raise
    # NotImplementedError.  Dense-only and experimental (frozen by design):
    # SymmetricTensor input is refused.
    ad_regularize_svd: bool = True  # deprecated, no effect (_NO_EFFECT_CTM_OPTIONS)
    gmres_precondition: bool = False  # deprecated, no effect (_NO_EFFECT_CTM_OPTIONS)
    ad_backward_method: str = "vjp"  # deprecated, no effect (_NO_EFFECT_CTM_OPTIONS)
    gmres_tol: float = 1e-6  # tolerance for GMRES backward solve
    gmres_restart: int = 20  # Krylov dimension for GMRES (no outer restarts)
    gmres_maxiter: int = 200  # max total GMRES iterations (outer budget)
    # Adjoint solver for the implicit-AD CTM backward.
    #   "fixed_point" (default) — Python-loop ``λ_{k+1} = b + J^T λ_k``.
    #     Mirrors variPEPS's ``_ctmrg_rev_workhorse``.  Converges
    #     geometrically when ρ(J^T) < 1, which the Arnoldi precheck
    #     guarantees.  Each iteration is one cached ``_jit_apply_Jt``
    #     matvec — no Krylov subspace, no per-iter compile cost.
    #   "gmres" — eager Krylov solve via ``gmres_single_matvec`` (one matvec
    #     call site).  Use as a safety opt-out when the fixed-point loop
    #     diverges.
    # Both paths reuse ``gmres_tol`` (residual / step tolerance) and
    # ``gmres_maxiter`` (step cap).  The fixed-point loop additionally
    # falls back to GMRES in-loop when ``diff > prev_diff`` after step 5.
    adjoint_method: Literal["fixed_point", "gmres"] = "fixed_point"
    # How the implicit-AD backward forms the chain rule's indirect term
    # J_params^T lambda.
    #   "auto" (default) -- "joint" on the fused implicit path, which is the
    #     only backward that reads this; the split CTM keeps its own chain
    #     rule.  An explicit "joint" on the split CTM is refused.
    #   "separate" -- its own compiled program, ``_jit_chain_rule``:
    #     the params-VJP of the CTM sweep, the largest single compile at D=3
    #     (2,604 s at chi=16 on GPU).
    #   "joint" -- the GMRES adjoint solve's matvec is one VJP over
    #     (params, env), which yields J_params^T of the solve's own iterate;
    #     the separate program never compiles.  The fused Neumann loop is
    #     unchanged (env only) and is always followed by that joint GMRES
    #     solve, seeded with its lambda.  Gradient equal to "separate" to
    #     round-off.  U(1) D=3 chi=16 on GPU (A100), first step: compile
    #     7,795 -> 5,977 s (-23%), wall 8,231 -> 6,388 s, peak RSS 51 -> 39 GB,
    #     warm steps unchanged.  Default via "auto" since the flip (#1123
    #     shipped it opt-in; docs/superpowers/specs/
    #     2026-10-18-joint-vjp-chain-rule-design.md).
    adjoint_chain_rule: Literal["auto", "separate", "joint"] = "auto"
    # "elementwise" or "sv" (corner singular-value spectrum).
    #
    # #780 -- "elementwise" compares raw env entries between sweeps, so it is
    # gauge-dependent: without a forward gauge fix it measures gauge motion
    # (a pure gauge moves it to 1.0; "sv" stays at 1.1e-16).  With the
    # bond_phase forward gauge it now converges on physical states (#1013,
    # main 94186880, 1-site, chi=16): D=4 (docs/benchmarks/d4_chi_scaling)
    # in 24 sweeps, D=3 (E=-0.668031755611) in 33.
    #
    # #1013 -- implicit AD keeps "elementwise", and
    # `validate_ctm_for_implicit_ad` refuses "sv", for a measured reason.
    # The implicit adjoint needs the env to be a fixed point of the
    # gauge-fixed step.  "sv" certifies only the corner spectra, so it stops
    # on an env that is still moving:
    #   * D=3 above: stationarity 1.2e-8 / 1.8e-8 (cold / warm start) under
    #     "sv", over the #841 threshold 1e-8, against 3.6e-11 / 2.8e-11
    #     under "elementwise".  Warm- and cold-start gradients differ by
    #     3.8e-5 relative under "sv" and 5.6e-8 under "elementwise" -- the
    #     #351 property.
    #   * D=4 above: both pass (2.6e-10 vs 1.9e-11); gradients agree with an
    #     h-scanned FD to 1.6e-9 (FD uncertainty 1.6e-8).
    #   * the #1136 degenerate D=3 SU state (chi=8): on main "elementwise"
    #     never converges (stationarity 1.19) and says so, while "sv"
    #     reports converged with stationarity 7.4e-7 (cold) and 4.8e-3
    #     (warm).  With the #1136 aligned sweep both are stationary.
    # FORWARD-ONLY callers (chi scans, one-off energies) can use "sv": the
    # energy does not depend on the gauge, and "sv" stops earlier.
    ctm_conv_method: str = "elementwise"
    # forward_gauge: "auto" (default -- a sentinel, never handed to a CTM;
    # ``resolve_forward_gauge`` turns it into "bond_phase" on the fused
    # implicit-AD path with no ``chi_ramp`` and ``ctm_ad_mode=None``, and
    # into "phase" on every other path: explicit AD, split CTM, chi_ramp,
    # the reference / root-implicit engines, the legacy ad_utils paths).
    # "phase" (Frobenius-norm phase fix per CTM absorption; applied by the
    # implicit-AD forward and the legacy ad_utils paths, 1-site and 2-site --
    # the explicit/split energies under optimize_gs_ad apply no forward
    # gauge, and explicit AD refuses any value but "auto", #1074).  "bond_phase" (implicit
    # AD only: phase + per-chi-index bond signs/phases aligned to the
    # previous env, #841 -- removes the per-index Z2 sign 2-cycle the SVD
    # projectors re-draw each sweep).  "sigma" (transfer-matrix eigenvector
    # alignment, 1-site only), "qr" (legacy), or "none" (diagnostic).  No
    # silent promotion -- an explicit user choice is preserved exactly, and
    # an explicit "bond_phase" on a path that cannot honour it raises.  The
    # "auto" fallback to "phase" is silent on purpose: the default must not
    # warn.  Mirrors the ``projector_backward="auto"`` pattern below.  See
    # ipeps_ad_paths.md.
    forward_gauge: str = "auto"
    # Optional reference-mode implicit AD mode (App. C-F) for dense 1-site C4v.
    # None | "c4v_reference" | "root_implicit" | "root_implicit_symmetric".
    # The root-implicit modes (#715) drive arXiv:2607.15030 characteristic
    # equations instead of back-propagating the CTM sweep, so no SVD/eigh
    # backward appears in the gradient path.  See
    # ``ipeps_optimize_root_implicit`` -- notably that they own their CTM
    # convergence and reject warm-start-dependent knobs rather than
    # silently ignoring them, and that they are a stability/accuracy
    # lever, not a speed one.
    ctm_ad_mode: str | None = None
    adjoint_solver: str = "bicgstab"  # "bicgstab" or "gmres"
    adjoint_maxiter: int = 50
    adjoint_tol: float = 1e-8
    adjoint_degen_tol: float = 1e-10
    adjoint_diag_shift: float = 1e-12
    # Tikhonov damping applied to the linear adjoint system:
    #   ((I - J^T) + tau I) lambda = g
    # Near a CTM fixed point, J has eigenvalues approaching 1 along the
    # slowest modes, making (I - J^T) near-singular; a small positive tau
    # biases gradients slightly but keeps the Krylov solve stable.
    #
    # Default 1e-6 is a numerical-robustness floor: smaller than the
    # target residual implied by ``adjoint_tol`` (×10 fudge), so it can't
    # bias gradients beyond the tolerance we already accept in the solve,
    # but large enough to prevent Krylov stalls near the physical GS.
    # Set to 0.0 for a strictly exact adjoint; increase to 1e-4…1e-3 when
    # the outer optimizer approaches a well-converged ground state and the
    # solve otherwise fails to reach ``adjoint_tol``.
    #
    # The Krylov-breakdown-near-GS phenomenon and the use of regularization
    # to stabilize implicit-diff CTM are discussed in:
    #   - Liao, Liu, Wang, Xiang, "Differentiable Programming Tensor Networks",
    #     Phys. Rev. X 9, 031041 (2019). (arXiv:1903.09650)
    #   - Francuz, Schmoll, Rizzi, Eisert, Naumann, "Stable and efficient
    #     differentiation of tensor network algorithms",
    #     Phys. Rev. Research 7, 013237 (2025). (arXiv:2311.11894)
    #   - Naumann, Weerda, Rizzi, Eisert, Schmoll, "variPEPS — a versatile
    #     tensor network library for variational ground state simulations in
    #     two spatial dimensions", SciPost Phys. Codebases (arXiv:2308.12358).
    adjoint_tikhonov: float = 1e-6
    # Backward pass used for the eigh projector inside AD.
    #   "auto"       -> default; "flow" on implicit AD with the "bond_phase"
    #                   gauge (#1028, ``effective_projector_backward``).
    #                   Elsewhere ``optimize_gs_ad`` promotes to "lorentzian"
    #                   when ``gs_implicit_ad=False`` and the effective
    #                   projector is "eigh"; otherwise the effective value is
    #                   "standard".  Mirrors the ``forward_gauge`` pattern.
    #   "standard"   -> force the existing ``regularized_eigh`` backward.
    #                   Never auto-promoted away from this value.
    #   "lorentzian" -> force the truncated-eigh Lorentzian backward from
    #                   ``_lorentzian_eigh.py`` (plan PR #315, Task 2).
    #                   Honored even when ``projector_method != "eigh"``, in
    #                   which case the forward doesn't use eigh at all and
    #                   the flag is a no-op.
    #   "flow"       -> 2x2 recipe only (#983): let the plaquette projectors'
    #                   ``dP/dA`` reach the gradient instead of returning them
    #                   as ``stop_gradient`` constants.  Every other value
    #                   above freezes them, which is the historical behaviour.
    #                   Use this on paths with NO fixed-point adjoint solve --
    #                   explicit AD, or a bare sweep -- where it is measurably
    #                   more correct (AD/FD 0.229..0.928 frozen against
    #                   0.944..0.994 flowing on ``ctm_energy_explicit``).
    #                   Under implicit AD it needs an element-wise fixed point
    #                   (#841, fixed), so "auto" picks it only with the
    #                   "bond_phase" gauge (#1028).
    # Kept at the end of the dataclass to preserve positional-argument
    # compatibility for callers that construct CTMConfig positionally.
    projector_backward: Literal["auto", "standard", "lorentzian", "flow"] = "auto"
    adjoint_arnoldi_precheck: bool = True
    adjoint_arnoldi_threshold: float = 5.0
    # variPEPS §2.8.2 reactive auto-χ_E bump.  When enabled, the optimizer
    # raises ``chi`` between L-BFGS steps if the CTM truncation error exceeds
    # ``chi_auto_bump_eps``.  Mutually exclusive with ``chi_ramp`` (which is
    # a deterministic schedule).  Off by default.
    chi_auto_bump: bool = False
    chi_auto_bump_eps: float = 1e-5
    chi_auto_bump_step: int = 2
    # variPEPS §2.8.2 indicator choice (Tenax extension).  ``"eps_T"``
    # (default, backward-compatible) reads ``info.max_truncation_error``
    # (discarded SV tail mass).  ``"norm_smallest_S"`` reads
    # ``info.max_smallest_S`` (smallest *retained* SV / largest), matching
    # variPEPS's literal trigger.  The two metrics produce different bump
    # cadences for the same nominal threshold.  Currently honoured on the
    # 2-site bipartite path; other paths fall back to ``eps_T``.
    chi_auto_bump_metric: str = "eps_T"
    chi_max: int | None = None
    # variPEPS-style in-CTM χ-bump (Issue #492).  When enabled,
    # ``python_loop_ctm_converge`` grows ``chi`` *during* CTM convergence
    # by ``ctmrg_heuristic_increase_chi_step_size`` whenever the running
    # max ``norm_smallest_S`` (smallest kept SV / largest, per projector
    # SVD) exceeds ``ctmrg_heuristic_increase_chi_threshold``.  Capped
    # at ``chi_max``.  Unlike ``chi_auto_bump`` (end-of-outer-step), this
    # never returns a half-formed env to the AD optimizer — every gradient
    # is computed at a converged CTM fixed point.  Off by default; mutually
    # exclusive with ``chi_ramp`` (deterministic schedule).
    ctmrg_heuristic_increase_chi: bool = False
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6
    ctmrg_heuristic_increase_chi_step_size: int = 2
    # Early-bail when the running minimum of the CTM convergence metric
    # has not improved for ``plateau_patience`` consecutive iterations.
    # Default ``20`` is a stop-loss against the known SU/random-init CTM
    # plateau (issue #425/#426, memory
    # ``project_tenax_ctm_doesnt_converge_random_init``).  A healthy
    # converging run never accumulates 20 non-improving iters because
    # each better ``best_diff`` resets the counter, so the default does
    # not interfere with normal convergence.  Set to ``None`` to restore
    # the pre-2026-05-11 "run to ``max_iter``" behavior.
    #
    # **AD-path note**: the implicit-AD backward solves the fixed-point
    # adjoint ``(I - J^T) λ = ∂L/∂env`` around the returned env, which is
    # only well-defined when env is a true fixed point.  In early AD the
    # CTM plateaus regardless (the env is *not* a fixed point even after
    # ``max_iter`` sweeps — see #425/#426), so the implicit-function
    # premise is already broken and gradients are approximate either way.
    # variPEPS exploits the same trade-off via
    # ``optimizer_ctmrg_preconverged_eps=1e-5`` (loose CTM during AD)
    # which is why its AD inner loop is much faster than a tight
    # fixed-point CTM.  Keeping ``plateau_patience`` finite during AD
    # matches that pragmatism.  Drop to ``None`` at the final chi stage
    # (or when the CTM actually converges) for strict variational
    # gradients.
    plateau_patience: int | None = 20
    # Issue #503: line-search φ probes don't need a fully converged env.
    # When set, these override ``max_iter`` / ``conv_tol`` only on the
    # forward-only ``loss_fn_fwd`` path used by ``hager_zhang_line_search``
    # and ``_backtracking_line_search``.  variPEPS caps probe sweeps at
    # 10-15 to bound the worst-case HZ probe cost.  ``None`` (default)
    # preserves prior behavior — probes use the same ``max_iter`` /
    # ``conv_tol`` as the accepted-step CTM converge.
    #
    # **Bias note:** an aggressively-capped probe can produce an
    # under-converged energy estimate at the trial α.  The optimizer's
    # ``best_energy`` and ``best_params`` are still maintained from the
    # full-CTM ``loss_fn`` (the value returned by ``jax.value_and_grad``
    # on the next iteration), so probe bias never corrupts the rolling
    # best.  But the per-step accept gate ``_is_real_decrease(f_alpha,
    # energy_float)`` uses the probe-capped ``f_alpha`` — keep
    # ``probe_max_iter >= max_iter // 2`` (or set ``probe_conv_tol`` no
    # looser than ~10 × ``conv_tol``) to keep the bias below the noise
    # floor.  Appended at the end of the dataclass to preserve positional
    # CTMConfig ABI.
    probe_max_iter: int | None = None
    probe_conv_tol: float | None = None
    # Optional ``jax.sharding.Mesh`` for the GSPMD-sharded dense CTM-AD path
    # (large-D, single-node multi-GPU; #632 rung 1 forward + rung 2 backward).
    # When set, the implicit-AD forward commits env tensors to a D²-sharded
    # layout and GSPMD partitions both the forward CTM and the implicit-AD
    # backward across the mesh; per-device peak memory drops ~N^(1/6) in D
    # (dense CTM memory ~D⁶). ``None`` (default) → single-device, bit-for-bit
    # unchanged. Build a mesh via ``tenax.algorithms.ctm_sharding.build_ctm_mesh``.
    # Appended at the end of the dataclass to preserve positional CTMConfig ABI.
    device_mesh: jax.sharding.Mesh | None = None
    # Chunk the χ²·D⁶ edge absorption over the boundary-χ axis via
    # ``lax.map(batch_size=ctm_chunk_size)`` (1×1 recipe, dense envs only).
    # Lowers per-device peak memory ≈÷K at large D and composes with
    # ``device_mesh`` (≈÷(N·K)). ``None`` (default) → single monolithic
    # contraction (byte-for-byte unchanged). See the #632 chunk×shard gate.
    # Applies to the implicit-AD **forward** CTM sweep (recipe="1x1", dense)
    # only. The explicit-AD path (``ctm_energy_explicit``) and the split-CTM
    # path (``fuse_virtual_legs=False``) do not consult this knob yet
    # (Increment 2). Use it for large-D forward energy/observables.
    # Appended at the end of the dataclass to preserve positional CTMConfig ABI.
    ctm_chunk_size: int | None = None
    # Relative clamp on the retained CTM spectrum for the root-implicit path.
    # ``None`` (default) uses the derived ``eps**(1/3)``: the covariant
    # characteristic equations depend on ``S`` cubically, so a retained
    # direction below that cannot be resolved in working precision (#772/#778).
    # Two-sided -- raising it above genuinely-weighted directions breaks
    # well-conditioned states.  Consulted by ``ctm_ad_mode="root_implicit"``
    # only.  Appended at the end to preserve positional CTMConfig ABI.
    rel_floor: float | None = None
    # Linear mixing of the forward CTM iterate (#1060):
    # e <- (1 - ctm_mixing) * gauge(step(e)) + ctm_mixing * e.  0.0 (default)
    # is the plain iteration.  Same fixed points; a two-state cycle around an
    # unstable fixed point (CTMConvergeInfo.step_multiplier near -1) contracts
    # under mixing, measured on spinless t-V D=3 at chi=20: plain iteration
    # cycles at residual 3.9e-2 forever, 0.3 converges to 6e-9.  Requires
    # forward_gauge="bond_phase" and ctm_conv_method="elementwise".  A sweep
    # whose start has another layout (a cold start's first) is a plain step
    # (#1239).  Appended at the end to preserve positional CTMConfig ABI.
    ctm_mixing: float = 0.0
    # What to do when a CTM forward feeding a gradient or a reported energy
    # returns converged=False (#1059/#1060): "raise" (default) fails loudly;
    # "warn" keeps the legacy control flow and emits CTMNotConvergedWarning.
    # See tenax.algorithms._ctm_convergence_policy.  Appended at the end to
    # preserve positional CTMConfig ABI.
    on_unconverged: Literal["raise", "warn"] = "raise"
    # Refuse an implicit-AD gradient whose adjoint solve ended above this
    # relative residual ||(I - J^T) lam - b|| / ||b|| (#1004).  Between
    # gmres_tol and the ceiling the backward only warns, as before.  Above it
    # the 1x1, 2-site and multisite optimizers do not use the gradient: a step
    # gradient goes to the gradient-error recovery (rollback to the best point,
    # or a noise kick; stop_reason "ctm_error_budget" once the retry budget is
    # spent), and a Hager-Zhang dphi probe ends the line search with the best
    # converged phi point.  The default 1.0 refuses a NaN residual and a lam
    # worse than lam = 0.  The GMRES solve keeps the best of its iterates,
    # with lam = 0 as the incumbent, so lam = 0 records exactly 1.0 and its
    # gradient (the frozen-environment one) is used.  A lower ceiling also
    # refuses solves that beat lam = 0 without converging: 1e-2 stalled the
    # #1004 replay (docs/guide/tuning.md).
    # None turns the check off.  Must not be below gmres_tol.  Read by the
    # fused implicit-AD engine only.  Appended at the end to preserve
    # positional CTMConfig ABI.
    adjoint_residual_ceiling: float | None = 1.0
    # Opt-in gate on the #841 stationarity residual (#1080): the sup-norm
    # change of the environment under one more gauged CTM step.  The loop can
    # report converged=True while this residual is large (about 0.7 seen),
    # and the implicit-AD gradient is then not valid.  When set, a forward
    # whose residual is above it (or NaN) counts as unconverged and goes to
    # ``on_unconverged``.  None (default) keeps the gate off: the residual is
    # gauge-sensitive (#841, #983) and no threshold is calibrated yet.  Read
    # where the residual is measured: the fused implicit-AD gradient forward
    # and line-search dphi probes of optimize_gs_ad (1x1, 2-site, multisite)
    # and the PESS optimizers.  Explicit AD and the root-implicit engines do
    # not measure it, so the gate does not act there.  Appended at the end to
    # preserve positional CTMConfig ABI.
    stationarity_tol: float | None = None
    # Anderson acceleration of the forward CTM iterate (#1264): the history
    # depth m of a type-II Anderson update on the gauge-fixed environment
    # (Walker & Ni 2011).  0 (default) is off.  ``ctm_mixing`` is then the
    # damping of the Anderson update; with an empty history (the first sweep,
    # and after a restart) the update is plain mixing.  The history restarts on
    # a layout or chi change, when its least-squares problem stays
    # ill-conditioned, and when the residual after an accelerated step grows
    # tenfold (CTMConvergeInfo.anderson_restarts).  Near the fixed point the
    # residual stalls at about 1e-9 (2-norm); after 10 accelerated sweeps
    # without a new smallest residual the loop takes plain steps for the rest
    # of the call (CTMConvergeInfo.anderson_stalled), so Anderson saves sweeps
    # down to about conv_tol=1e-9 and none below.  Measured, 2-site chi=16
    # cold starts at conv_tol=1e-8: D=2 82 -> 19 sweeps (m=3 or 5); the D=3
    # start of #1238 converges at no depth tried (3, 5, 8).  Same requirements as
    # ``ctm_mixing``: forward_gauge="bond_phase" and
    # ctm_conv_method="elementwise".  Convergence is tested on the undamped
    # residual, so the fixed point, and the implicit adjoint, are the plain
    # iteration's.  CTMConvergeInfo.step_multiplier is NaN under Anderson.
    # Appended at the end to preserve positional CTMConfig ABI.
    ctm_anderson_depth: int = 0

    def effective_forward_gauge(self, *, implicit_ad: bool) -> str:
        """This config's concrete gauge on an (implicit / other) AD path.

        Thin wrapper over :func:`resolve_forward_gauge` reading this config's
        ``fuse_virtual_legs``, ``chi_ramp`` and ``ctm_ad_mode``; never returns
        ``"auto"``.
        """
        return resolve_forward_gauge(
            self.forward_gauge,
            implicit_ad=implicit_ad,
            fuse_virtual_legs=self.fuse_virtual_legs,
            chi_ramp=self.chi_ramp,
            ctm_ad_mode=self.ctm_ad_mode,
        )

    def effective_projector_backward(self, *, implicit_ad: bool) -> str:
        """This config's projector backward on an (implicit / other) AD path.

        ``"auto"`` becomes ``"flow"`` where the forward gauge resolves to
        ``"bond_phase"`` on the implicit path (#1028): there the adjoint is
        solvable with ``dP/dA`` flowing, and freezing the projectors biases
        the gradient (D=3 chi=16/32: 6.8-74% relative error frozen, 1e-6
        flowing).  Every other path, and every explicit value, is returned
        unchanged.
        """
        if (
            self.projector_backward == "auto"
            and implicit_ad
            and self.effective_forward_gauge(implicit_ad=True) == "bond_phase"
        ):
            return "flow"
        return self.projector_backward

    def __post_init__(self):
        for name, default in _NO_EFFECT_CTM_OPTIONS.items():
            if getattr(self, name) != default:
                _warn_no_effect("CTMConfig", name)
        # Many CTM loops read ``min_iter`` from the config and only two check
        # it, so check it here, for every entry point that takes a config.
        from tenax.algorithms._ctm_tensor_convergence import _check_min_iter

        _check_min_iter(self.min_iter)
        if self.on_unconverged not in ("raise", "warn"):
            raise ValueError(
                f"CTMConfig.on_unconverged must be 'raise' or 'warn', "
                f"got {self.on_unconverged!r}"
            )
        if self.stationarity_tol is not None and not (
            isinstance(self.stationarity_tol, int | float)
            and not isinstance(self.stationarity_tol, bool)
            and 0.0 < float(self.stationarity_tol) < float("inf")
        ):
            raise ValueError(
                f"CTMConfig.stationarity_tol must be None or a finite number "
                f"> 0, got {self.stationarity_tol!r}"
            )
        valid_modes = {
            None,
            "c4v_reference",
            "root_implicit",
            "root_implicit_symmetric",
        }
        if self.ctm_ad_mode not in valid_modes:
            raise ValueError(
                f"ctm_ad_mode must be one of {valid_modes}, got {self.ctm_ad_mode!r}"
            )
        if self.forward_gauge not in FORWARD_GAUGES:
            raise ValueError(
                f"forward_gauge must be one of {FORWARD_GAUGES}, "
                f"got {self.forward_gauge!r}"
            )
        if self.ctm_ad_mode is not None and self.forward_gauge == "bond_phase":
            # The c4v-reference and root-implicit engines own their CTM and
            # never read ``forward_gauge``, so ``bond_phase`` (#841) would be
            # silently ignored there (Codex P2 on #1057).  Refuse, as on the
            # explicit and split paths.
            raise NotImplementedError(
                "forward_gauge='bond_phase' is not supported with "
                f"ctm_ad_mode={self.ctm_ad_mode!r}: that engine owns its CTM "
                "and applies no forward gauge. Use ctm_ad_mode=None, or "
                "forward_gauge='phase'."
            )
        if not 0.0 <= self.ctm_mixing < 1.0:
            raise ValueError(f"ctm_mixing must be in [0, 1), got {self.ctm_mixing!r}")
        if isinstance(self.ctm_anderson_depth, bool) or not isinstance(
            self.ctm_anderson_depth, int
        ):
            raise TypeError(
                f"ctm_anderson_depth must be an int, got {self.ctm_anderson_depth!r}"
            )
        if self.ctm_anderson_depth < 0:
            raise ValueError(
                f"ctm_anderson_depth must be >= 0, got {self.ctm_anderson_depth!r}"
            )
        # ``"auto"`` can only become bond_phase when nothing on the config
        # already forces phase: fused legs, no chi_ramp, no ctm_ad_mode.  The
        # remaining unknown (implicit vs explicit AD) is re-checked at the
        # optimizer entry and in ``ctm_energy_implicit``.
        _auto_may_be_bond = (
            self.fuse_virtual_legs
            and self.chi_ramp is None
            and self.ctm_ad_mode is None
        )
        if (self.ctm_mixing > 0.0 or self.ctm_anderson_depth > 0) and (
            not (
                self.forward_gauge == "bond_phase"
                or (self.forward_gauge == "auto" and _auto_may_be_bond)
            )
            or self.ctm_conv_method != "elementwise"
        ):
            # Mixing is element-wise, so it needs gauge-aligned iterates, and
            # every fused forward (warm start, probe, final evaluation) applies
            # a pair gauge only under bond_phase -- under any other gauge those
            # forwards would refuse at the first call instead of here.
            # ``"auto"`` passes here because the path is not known yet; the
            # optimizer entry (``build_ad_ctm_config``) re-checks the
            # resolved gauge, which is bond_phase exactly where mixing works.
            _knob = (
                "ctm_mixing > 0" if self.ctm_mixing > 0.0 else "ctm_anderson_depth > 0"
            )
            raise ValueError(
                f"{_knob} requires forward_gauge='bond_phase' and "
                f"ctm_conv_method='elementwise', got forward_gauge="
                f"{self.forward_gauge!r}, ctm_conv_method={self.ctm_conv_method!r}"
            )
        valid_solvers = {"bicgstab", "gmres"}
        if self.adjoint_solver not in valid_solvers:
            raise ValueError(
                f"adjoint_solver must be one of {valid_solvers}, "
                f"got {self.adjoint_solver!r}"
            )
        valid_projector_backward = {"auto", "standard", "lorentzian", "flow"}
        if self.projector_backward not in valid_projector_backward:
            raise ValueError(
                f"projector_backward must be one of {valid_projector_backward}, "
                f"got {self.projector_backward!r}"
            )
        valid_adjoint_methods = {"fixed_point", "gmres"}
        if self.adjoint_method not in valid_adjoint_methods:
            raise ValueError(
                f"adjoint_method must be one of {valid_adjoint_methods}, "
                f"got {self.adjoint_method!r}"
            )
        valid_chain_rules = {"auto", "separate", "joint"}
        if self.adjoint_chain_rule not in valid_chain_rules:
            raise ValueError(
                f"adjoint_chain_rule must be one of {valid_chain_rules}, "
                f"got {self.adjoint_chain_rule!r}"
            )
        # Phase-1 deprecation (#512): both the scheduled ``chi_ramp`` and
        # the end-of-outer-step ``chi_auto_bump`` zero-pad the env between
        # L-BFGS steps and hand a non-physical partial env back to the
        # optimizer, which can descend to a ghost minimum below the
        # variational floor.  ``ctmrg_heuristic_increase_chi`` (variPEPS
        # §2.8.2; PR #514) grows chi inside CTM convergence so the env is
        # always converged at the new chi before the optimizer sees it.
        import warnings

        if self.chi_ramp is not None:
            warnings.warn(
                "chi_ramp is deprecated and will be removed in a future "
                "release. Use ctmrg_heuristic_increase_chi=True with "
                "chi_max set instead — it grows chi inside CTM "
                "convergence, avoiding the zero-padded-env cliff-edge "
                "artifact that chi_ramp introduces between L-BFGS steps. "
                "Migration: replace chi_ramp=[(9, 20), (12, 20), (16, 20)] "
                "with chi=9, chi_max=16, ctmrg_heuristic_increase_chi=True. "
                "See issue #512.",
                DeprecationWarning,
                stacklevel=2,
            )
        if self.chi_auto_bump:
            warnings.warn(
                "chi_auto_bump (end-of-outer-step reactive bump) is "
                "deprecated and will be removed in a future release. Use "
                "ctmrg_heuristic_increase_chi=True with chi_max set "
                "instead — it grows chi inside CTM convergence, avoiding "
                "the zero-padded-env cliff-edge artifact that the "
                "end-of-outer-step bump introduces between L-BFGS steps. "
                "See issue #512.",
                DeprecationWarning,
                stacklevel=2,
            )

        # variPEPS §2.8.2 auto-bump validation.
        if self.chi_auto_bump and self.chi_ramp is not None:
            raise ValueError(
                "chi_auto_bump and chi_ramp are mutually exclusive: "
                "chi_ramp is a deterministic schedule, chi_auto_bump is reactive"
            )
        if self.chi_auto_bump and self.chi_auto_bump_step <= 0:
            raise ValueError(
                f"chi_auto_bump_step must be a positive integer, got {self.chi_auto_bump_step}"
            )
        if self.chi_auto_bump_metric not in ("eps_T", "norm_smallest_S"):
            raise ValueError(
                "chi_auto_bump_metric must be 'eps_T' or 'norm_smallest_S', "
                f"got {self.chi_auto_bump_metric!r}"
            )
        if self.chi_max is not None and self.chi_max < self.chi:
            raise ValueError(f"chi_max ({self.chi_max}) must be >= chi ({self.chi})")
        # Issue #492 in-CTM χ-bump validation.
        if self.ctmrg_heuristic_increase_chi and self.chi_ramp is not None:
            raise ValueError(
                "ctmrg_heuristic_increase_chi and chi_ramp are mutually exclusive: "
                "chi_ramp is a deterministic optimizer-side schedule, "
                "ctmrg_heuristic_increase_chi is reactive inside CTM convergence"
            )
        # In-CTM bump and end-of-outer-step chi_auto_bump cannot coexist:
        # the in-CTM bump can raise chi (e.g. 2→8) inside a single CTM
        # call, but ``_maybe_bump_chi`` still reads stale ``ctm_cfg.chi``
        # (still 2) and tries to pad to chi+step (4), which is smaller
        # than the already-grown 8 → ``pad_dense_env_chi`` raises
        # ``chi_new < chi_old`` at runtime.  Reject the combination up
        # front so users get a clear error at config construction.
        if self.ctmrg_heuristic_increase_chi and self.chi_auto_bump:
            raise ValueError(
                "ctmrg_heuristic_increase_chi and chi_auto_bump are mutually "
                "exclusive: both grow chi, but the in-CTM bump operates "
                "inside CTM convergence while chi_auto_bump operates between "
                "L-BFGS steps.  Pick one — typically "
                "ctmrg_heuristic_increase_chi=True is the recommended path "
                "(see Issue #492)."
            )
        if (
            self.ctmrg_heuristic_increase_chi
            and self.ctmrg_heuristic_increase_chi_step_size <= 0
        ):
            raise ValueError(
                "ctmrg_heuristic_increase_chi_step_size must be a positive integer, "
                f"got {self.ctmrg_heuristic_increase_chi_step_size}"
            )
        # ctmrg_heuristic_increase_chi without an explicit chi_max ceiling
        # would be a silent no-op (chi_max_eff defaults to chi → growth
        # guard ``chi_current < chi_max_eff`` is always False).  Require
        # an explicit ceiling so users get a clear error instead.
        if self.ctmrg_heuristic_increase_chi and self.chi_max is None:
            raise ValueError(
                "ctmrg_heuristic_increase_chi=True requires chi_max to be set; "
                "without an explicit ceiling the in-CTM bump would silently "
                "no-op (chi can never grow above its initial value). "
                "Set chi_max to the largest chi you want CTM to grow into."
            )
        if self.ctm_chunk_size is not None and self.ctm_chunk_size < 1:
            raise ValueError(
                f"ctm_chunk_size must be None or a positive int, got {self.ctm_chunk_size}"
            )
        if self.rel_floor is not None and not 0.0 < self.rel_floor < 1.0:
            raise ValueError(
                "rel_floor must be None or lie in (0, 1) -- it is a relative "
                f"clamp on the retained spectrum; got {self.rel_floor}"
            )
        ceiling = self.adjoint_residual_ceiling
        if ceiling is not None and not (ceiling > 0 and ceiling >= self.gmres_tol):
            # Written so that NaN fails too.
            raise ValueError(
                "adjoint_residual_ceiling must be None or a relative residual "
                f">= gmres_tol ({self.gmres_tol:g}); got {ceiling!r}. Below "
                "gmres_tol it would refuse adjoint solves that met their own "
                "tolerance."
            )


@dataclass
class iPEPSConfig:
    """Configuration for iPEPS simple update optimization.

    Attributes:
        max_bond_dim:          PEPS virtual bond dimension D.
        num_imaginary_steps:   Number of imaginary time evolution steps.
        dt:                    Imaginary time step size.
        ctm:                   CTM configuration for environment computation.
        svd_trunc_err:         SVD truncation error for simple update.
        gate_order:            **Deprecated, no effect** (warns when set to
                               a value other than ``"sequential"``).  The
                               simple update always runs its fixed
                               checkerboard sweep.
        su_init:               If True, ``optimize_gs_ad`` initializes the site
                               tensor via simple update (``ipeps()``) instead of
                               random initialization.  Ignored when ``A_init``
                               is provided explicitly.
        gs_conv_criterion:     Outer-loop exit test for ``optimize_gs_ad``.
                               ``"grad_norm"`` (default since v0.9.0) exits
                               when ``||grad E||_2 < gs_grad_norm_tol`` -- a
                               stationarity test, as in variPEPS.  ``"dE"``
                               (the default before v0.9.0, deprecated) exits
                               when ``|E_k - E_{k-1}| < gs_conv_tol``, which
                               also fires when a line search barely moves or
                               right after a rollback / noise injection, with
                               the gradient still large.  ``"both"`` requires
                               both.  A run that exhausts ``gs_num_steps``
                               without meeting the criterion returns the best
                               state with ``converged=False`` in its history.
        gs_conv_tol:           ``|dE|`` tolerance; used only by the ``"dE"``
                               and ``"both"`` criteria.
        gs_grad_norm_tol:      ``||grad E||_2`` tolerance (default ``1e-5``,
                               variPEPS ``optimizer_convergence_eps``); used
                               by ``"grad_norm"`` and ``"both"``.
        gs_verbose:            If True, print AD optimization progress.
        gs_log_interval:       Print every N AD steps when ``gs_verbose`` is
                               enabled. The first and final steps are always
                               logged.
        gs_implicit_ad:        Use implicit differentiation through the
                               CTM fixed-point equation instead of
                               differentiating through unrolled CTM sweeps.
                               ``True`` by default: the implicit-diff path
                               (iterative VJP backward) is the recommended
                               AD path.  ``False`` opts into explicit AD
                               (backprop through unrolled CTM sweeps).
                               ``ctm.forward_gauge`` defaults to ``"auto"``,
                               which resolves to ``"bond_phase"`` on the
                               fused implicit path and to ``"phase"`` on the
                               explicit path (and on split CTM, ``chi_ramp``
                               and ``ctm_ad_mode`` runs).  An explicit value
                               is never promoted, and the implicit path
                               validates ``forward_gauge`` in
                               ``("phase", "bond_phase")``.  See
                               ``docs/guide/algorithms/ipeps_ad_paths.md``.
        gs_ctm_conv_tol_schedule:
                               Optional ramp for the CTM convergence
                               tolerance across AD optimization steps. A list
                               of ``(step_fraction, conv_tol)`` pairs: at each
                               AD step the optimizer looks up the tolerance
                               corresponding to ``step_idx / gs_num_steps``
                               and rebuilds the CTM config accordingly.
                               ``None`` (default) uses ``ctm.conv_tol``
                               throughout.  This is an advanced tuning knob
                               for large-chi runs where an initially loose
                               CTM is enough to start moving.
        gs_ctm_max_iter_schedule:
                               Optional ramp for ``ctm.max_iter`` across
                               AD optimization steps (issue #507).  Same
                               ``(step_fraction, value)`` schema as
                               ``gs_ctm_conv_tol_schedule``.  Caps the
                               accepted-step CTM converge — late steps
                               where the env is barely changing finish
                               in ~10-15 sweeps instead of the
                               early-descent budget.  Independent of
                               ``CTMConfig.probe_max_iter`` (issue #503),
                               which caps HZ probes.  ``None`` (default)
                               uses ``ctm.max_iter`` throughout.
        gs_chi_schedule_steps: Outer-loop χ schedule for
                               ``optimize_gs_ad_chi_schedule`` (#453 / #455).
                               List of ``(target_chi, max_steps_in_stage)``
                               pairs; ``None`` disables the schedule.
                               Each pair is one stage: "run up to
                               max_steps_in_stage optimizer iterations
                               at logical chi = target_chi, then advance".
                               Normally set by
                               ``optimize_gs_ad_chi_schedule`` internally;
                               users should not set it directly.
        gs_stall_recovery:     Stall-recovery mode for line-search failures
                               (issue #298).  ``"reset"`` clears L-BFGS
                               ``(s, y)`` history and rolls back to
                               ``best_params`` (variPEPS style);
                               ``"noise"`` (legacy) kicks the current params
                               by a ``gs_noise_amplitude`` Frobenius
                               perturbation with no rollback.  ``None``
                               (default) resolves to ``"reset"`` on every
                               unit cell (1-site was ``"noise"`` before
                               v0.9.0).  The ``ctm_ad_mode`` engines have no
                               stall recovery and ignore this field.
        gs_stall_recovery_retries:
                               Maximum consecutive resets allowed on the
                               ``"reset"`` recovery path before the
                               optimizer exits with ``best_params``.
                               Analogous to ``gs_noise_recovery_retries``
                               for the ``"noise"`` path.  Default ``5``
                               matches variPEPS's
                               ``optimizer_random_noise_max_retries``.
                               (issue #454)
        gs_fold_patience:      End the run (``stop_reason="ctm_fold"``)
                               after this many Hager-Zhang line searches in
                               a row that ended unconverged with at least
                               one probe whose CTM was rejected.  That is a
                               CTM fold: the fixed point at this chi ends a
                               short way along the descent direction, each
                               search stops just before it, and the energy
                               still falls (by 1e-9 per step at D=3, chi=16
                               C4v, #1219), so stall recovery never fires.
                               The run warns, names chi and returns as at
                               any other exit.  Raise chi, or set
                               ``chi_max`` with
                               ``ctmrg_heuristic_increase_chi=True``.  The
                               multisite probes never reject an
                               unconverged CTM (#1228), so there only dphi
                               probes refused by
                               ``adjoint_residual_ceiling`` count.
                               Default ``5``; ``0`` turns the stop off.
        gs_reject_energy_rise:
                               Roll back a line-search-accepted step whose
                               converged energy (the next step's gradient
                               forward) is above that line search's φ0 by
                               more than ``ctm.conv_tol``.  The φ probe that
                               accepted α is a forward-only CTM and can stop
                               on a plateau below the fixed point.  Two
                               converged CTMs at one point differ by up to
                               0.071 × ``conv_tol`` (#1224, Heisenberg J=1),
                               so a smaller rise is CTM noise.  If
                               ``gs_ctm_conv_tol_schedule`` changes
                               ``conv_tol`` between the accept and the
                               check, the larger value applies; the
                               threshold is never below 1e-12.  A rejection
                               rolls back to ``best_params`` and clears the
                               optimizer history, and the next step is the
                               retry.  The run ends with ``best_params``
                               when the energy rises on the retry too (a
                               further rollback restores the same start, so
                               the next retry repeats it, #1220), or after
                               ``gs_stall_recovery_retries + 1``
                               consecutive rejections.  Default ``True``;
                               ``False`` restores the old behaviour.
        gs_energy_floor:       Optional variational sanity floor on in-loop
                               best-state tracking (issue #298).  Candidate
                               energies strictly below this value are
                               rejected as non-variational CTM artifacts.
                               ``None`` (default) disables the check.
        gs_layout_recheck:     Seeded 2-site runs only: re-check the CTM
                               chi-leg layout at every step boundary and
                               restart the optimizer state when it changes.
        gs_layout_tie_rtol:    Hysteresis margin of that re-check (relative
                               to the cut's largest singular value).
        gs_log_probes:         Diagnostics.  Print one line per line-search
                               probe (``phi``: forward-only energy; ``dphi``:
                               implicit-AD ``value_and_grad``) with alpha,
                               energy, CTM sweeps, ``sv_diff``, the converged
                               flag and an md5 prefix of the seed env
                               (``cold`` if none).  With ``return_history``
                               the same records go to ``history["probes"]``.
                               A probe that ``on_unconverged="raise"`` rejects
                               shows ``E=inf``; diagnostics that no forward
                               wrote (explicit AD) show ``n/a`` (``None`` in
                               the record); backtracking probes have alpha
                               NaN.  Default ``False``; it costs one
                               device-to-host copy of the seed env per probe.
    """

    max_bond_dim: int = 2
    num_imaginary_steps: int = 100
    dt: float = 0.01
    #: ``su_independent_bond_lambdas`` is declared at the end of this class,
    #: keyword-only, so that it holds no positional slot -- see there.
    ctm: CTMConfig = field(default_factory=CTMConfig)
    svd_trunc_err: float | None = None
    gate_order: str = "sequential"
    unit_cell: str | Lattice = "1x1"  # "1x1", "2site", or Lattice(...)
    # AD ground-state optimization settings
    gs_optimizer: str = "lbfgs"  # "lbfgs", "cg", or "adam"
    gs_learning_rate: float = 1e-3
    gs_num_steps: int = 200
    gs_conv_tol: float = 1e-8
    # Outer convergence criterion for ``optimize_gs_ad``. ``"grad_norm"``
    # (the default since v0.9.0) matches variPEPS by exiting when
    # ``||grad E||_2 < gs_grad_norm_tol`` (a true stationarity test).
    # ``"dE"`` (the default before v0.9.0, **deprecated** — see
    # ``__post_init__``) exits when ``|E_step - E_step-1| < gs_conv_tol`` —
    # variationally fragile near flat minima, after a barely-moving line
    # search, or right after a stall recovery, where ``|dE|`` underflows
    # ``gs_conv_tol`` while the gradient is still large (|g| = 1e-2 .. 0.69
    # at "convergence" in the v0.9.0 validation runs).  ``"both"`` requires
    # both to hold simultaneously (most conservative). See issue #448.
    gs_conv_criterion: Literal["dE", "grad_norm", "both"] = "grad_norm"
    # Gradient-norm tolerance used by the ``"grad_norm"`` and ``"both"``
    # criteria. The default ``1e-5`` matches variPEPS
    # ``optimizer_convergence_eps``.
    gs_grad_norm_tol: float = 1e-5
    # Outer-loop χ schedule for ``optimize_gs_ad_chi_schedule``
    # (#453 / #455).  List of ``(target_chi, max_steps_in_stage)``
    # pairs.  Each pair specifies one stage: at most
    # ``max_steps_in_stage`` optimizer iterations at logical
    # chi = ``target_chi``, then advance to the next stage.  Envs
    # are padded to ``ctm.chi_max`` from step 1, so the JIT-compiled
    # kernels never see a shape change.
    #
    # ``None`` (default) means the schedule mechanism is disabled and
    # the inner optimizer uses ``ctm.chi`` throughout.
    # ``optimize_gs_ad_chi_schedule`` sets this field internally
    # (#455 PR 1: passes ``chi_schedule`` through directly without
    # cumulative conversion).
    gs_chi_schedule_steps: list[tuple[int, int]] | None = None
    gs_verbose: bool = False
    gs_log_interval: int = 10
    gs_max_grad_norm: float = 1.0  # gradient clipping (max global norm)
    # Reject a step whose new ``||grad||_2`` exceeds
    # ``gs_grad_spike_ratio * max(median(recent), 1.0)``, where
    # ``recent`` is the last ``gs_grad_spike_window`` accepted gradient
    # norms.  A 10x+ jump in gradient magnitude is the cleanest
    # signature of a non-variational collapse in 2-site implicit-AD
    # (see project_v9_collapse_findings.md).  On rejection the
    # optimizer rolls back to ``best_params``, clears L-BFGS history,
    # and reinits the optimizer state.  ``None`` (default) disables
    # the guard.  Honoured by the 1-site (``_optimize_gs_ad_tensor``)
    # and 2-site (``_optimize_gs_ad_tensor_2site``) Tensor AD loops.
    gs_grad_spike_ratio: float | None = None
    gs_grad_spike_window: int = 5
    gs_line_search: bool | None = None  # None = auto (True for lbfgs/cg)
    gs_line_search_max_steps: int = 8
    # Line search method: "armijo", "hager_zhang", or "auto".  "auto" (#509)
    # picks Armijo backtracking when ``ctm.chi < gs_line_search_hz_chi_threshold``
    # and Hager-Zhang otherwise.  Rationale: iPEPS-AD's gradient at small chi
    # carries CTM truncation noise of order ε_T that frequently exceeds HZ's
    # strong-Wolfe curvature tolerance (σ ≈ 0.9), so HZ wastes
    # ``value_and_grad`` calls hunting an unachievable Wolfe point and falls
    # back to a poor α.  Armijo only checks sufficient decrease, dodging the
    # noise entirely at ~5-10× lower per-probe cost.  Resolved once at
    # optimizer entry from ``ctm.chi``, not adaptively rebound mid-run.
    gs_line_search_method: str = "hager_zhang"  # "armijo", "hager_zhang", "auto"
    # χ threshold under which "auto" picks Armijo; at or above, HZ.
    # variPEPS notes the 2-site bipartite implicit-AD path is variational only
    # at χ ≥ 16 (warning at ``ipeps_optimize.py``); below that the gradient is
    # too noisy for strong Wolfe.  16 mirrors that threshold.
    gs_line_search_hz_chi_threshold: int = 16
    # Hager-Zhang line search inner iteration cap (bracket + secant loops in
    # ``_line_search.hager_zhang_line_search``).  Each iteration triggers
    # one ``value_and_grad`` call, so on chi-saturated 2-site implicit-AD
    # one runaway probe at the default 40 burns ~10 minutes.  Lowering to
    # 15-20 caps the worst case at the cost of accepting more
    # ``converged=False`` line searches.  Honoured on the iPEPS 1-site /
    # 2-site / multisite Tensor AD paths.
    gs_hz_max_iter: int = 40
    # Diagnostics: print one line per line-search probe (phi = forward-only
    # energy, dphi = implicit-AD value_and_grad) regardless of ``gs_verbose``,
    # with alpha, energy, CTM sweeps / sv_diff / converged flag and an md5
    # prefix of the seed env (``cold`` if none), so a false accept can be
    # replayed.  With ``return_history`` the same data lands in
    # ``history["probes"]``.  Costs a device-to-host copy of the seed env per
    # probe, so keep it off outside debugging.  Honoured on the iPEPS 1-site /
    # 2-site / multisite Tensor AD paths.
    gs_log_probes: bool = False
    # Chi-ceiling bail-out (variPEPS §2.8.2 mechanism).  When > 0 and the
    # CTM is at ``ctm.chi_max`` AND the bump indicator (``eps_T`` or
    # ``norm_smallest_S`` per ``chi_auto_bump_metric``) exceeds
    # ``chi_auto_bump_eps`` for this many consecutive optimizer steps,
    # the optimizer exits early and returns ``best_params``.  Counters
    # reset on a chi bump, a step that brings the indicator below
    # threshold, or stall recovery.  Default 0 disables the check
    # (existing behaviour).  Currently honoured only on the 2-site
    # Tensor AD path.
    gs_chi_ceiling_bailout: int = 0
    gs_noise_recovery_retries: int = 3  # max retries with noise injection on stall
    gs_stall_recovery_retries: int = 5  # max consecutive resets before giving up (#454)
    # Line searches in a row parked at a CTM fold before the run ends (#1219).
    gs_fold_patience: int = 5
    # Roll back an accepted step whose converged energy rose above φ0.
    gs_reject_energy_rise: bool = True
    gs_noise_amplitude: float = 0.1  # relative noise amplitude for recovery
    # Stall recovery mode for L-BFGS / CG line search failures.
    #   "noise"  -> inject gs_noise_amplitude Frobenius perturbation, no
    #               rollback (legacy; a kick near a settled energy can land
    #               where the CTM adjoint diverges).
    #   "reset"  -> clear L-BFGS (s, y) history, roll back params to best_params,
    #               force steepest descent on next step.  Matches variPEPS.
    #   None     -> "reset" on every unit cell (1-site was "noise" before
    #               v0.9.0).  Set by optimize_gs_ad at entry.  The
    #               ctm_ad_mode engines (c4v_reference, root_implicit*) have
    #               no stall recovery and ignore it.
    gs_stall_recovery: Literal["noise", "reset"] | None = None
    # Optional variational sanity floor on in-loop best-state tracking.  Any
    # candidate energy strictly below this value is rejected as a non-
    # variational CTM artifact (see issue #298).  None disables the check.
    gs_energy_floor: float | None = None
    # Seeded (``envs_init``) 2-site runs: re-check the CTM chi-leg layout at
    # the start of every optimizer step after the first, with one warm,
    # layout-adapting CTM call.  On a change the step is evaluated on the new
    # layout and the optimizer state (L-BFGS/CG history, best tracking) is
    # cleared.  False keeps the seed's layout frozen for the whole run.
    gs_layout_recheck: bool = True
    # Hysteresis margin of that re-check, relative to the cut's largest
    # singular value: a dropped value at most this much above a kept one is a
    # tie and the layout is kept.  Measured partner noise <= 1.5e-15 s_max,
    # closest real gap 5.6e-5 s_max (diag (j)).
    gs_layout_tie_rtol: float = 1e-8
    # Implicit differentiation through the CTM fixed point (iterative VJP
    # backward).  The gauge is ``ctm.forward_gauge``, whose default
    # ``"auto"`` resolves to ``"bond_phase"`` on this path (fused, no
    # ``chi_ramp``, ``ctm_ad_mode=None``; ``"phase"`` otherwise) -- and
    # ``validate_ctm_for_implicit_ad`` accepts only "phase" / "bond_phase".
    # This comment said "sigma gauge" until #808; sigma is an
    # *explicit*-AD option.
    gs_implicit_ad: bool = True
    # When True, optimize_gs_ad appends a trajectory dict (``energies``,
    # ``step_times``, ``jit_compile_time``, ``num_steps``, ``converged``,
    # ``stop_reason`` and per-path diagnostics) to its return tuple.
    # Default is False so existing callers see the same return shape.
    # Every AD path supports it; ``ctm_ad_mode="c4v_reference"`` raises.
    return_history: bool = False
    # Deprecated alias — use gs_implicit_ad instead.  Accepted for backwards
    # compatibility; mapped to gs_implicit_ad in __post_init__.
    gs_explicit_ad: bool | None = None
    gs_explicit_ad_steps: int = 20  # CTM steps for explicit AD backprop phase
    # Minimum warmup CTM steps (no gradient tracking); the warmup goes on
    # until the CTM converges at ctm.conv_tol, up to ctm.max_iter (#1084).
    gs_explicit_ad_warmup: int = 3
    # TBPTT cutoff (#506): when set, only the last K of ``gs_explicit_ad_steps``
    # sweeps are differentiated; the leading ``gs_explicit_ad_steps - K`` sweeps
    # use ``jax.lax.stop_gradient`` so JAX skips their backward.  CTM converges
    # geometrically, so the early-iteration backward contribution is bounded by
    # ``ρ^K × (full contribution)`` — negligible for ρ≲0.5 and K≳10.  ``None``
    # (default) keeps the full backward; an int 1..gs_explicit_ad_steps enables
    # truncation.  Composes with the existing per-step ``jax.checkpoint`` wrap
    # in ``ctm_energy_explicit`` to combine memory and compute savings.
    gs_explicit_ad_backward_steps: int | None = None
    su_init: bool = True  # initialize via simple update before AD
    gs_c4v: bool = False  # enforce C4v symmetry on site tensor during AD
    gs_projector_method: str | None = (
        None  # projector override for AD; None => use ctm.projector_method
    )
    # CTM recipe for the GS-AD path: "2x2" (Fishman, default) or "1x1"
    # (1-site moves that enable projector_method, incl. reduced-corner "qr").
    # "1x1" is DEPRECATED (#911): it reaches no fixed point in any reachable
    # configuration, so the projector_method it unlocks is only reachable on a
    # non-converging recipe.  For "qr"/"eigh" on a C4v state use
    # ctm_tensor_c4v, which runs all three methods at full rank.
    gs_recipe: str = "2x2"
    # CTM convergence tolerance schedule: list of (step_fraction, conv_tol) pairs.
    # Ramps conv_tol from loose (early) to tight (late) during AD optimization.
    # Example: [(0.0, 1e-5), (0.5, 1e-6), (0.8, 1e-7)]
    # None = use config.ctm.conv_tol throughout.
    gs_ctm_conv_tol_schedule: list[tuple[float, float]] | None = None
    # CTM max_iter schedule: list of (step_fraction, max_iter) pairs (#507).
    # Ramps the accepted-step CTM iteration cap across AD progress so late
    # steps — where the env is barely changing — bail in 10-15 sweeps
    # instead of the full early-descent budget (typically 75).  Mirrors
    # the ``gs_ctm_conv_tol_schedule`` lookup contract (largest threshold
    # ≤ ``step_idx / gs_num_steps`` wins).  ``None`` (default) uses
    # ``config.ctm.max_iter`` throughout.  Example late-stage cap:
    #
    #     gs_ctm_max_iter_schedule=[(0.0, 75), (0.5, 30), (0.8, 15)]
    #
    # Independent of ``CTMConfig.probe_max_iter`` (issue #503): that
    # caps HZ line-search probes; this caps the accepted-step CTM.
    gs_ctm_max_iter_schedule: list[tuple[float, int]] | None = None
    # CTM plateau-patience schedule: list of (step_fraction, plateau_patience)
    # pairs.  Ramps the early-bail patience across AD steps so callers can
    # keep a finite stop-loss while the CTM is plateauing (fast, approximate
    # gradients à la variPEPS ``optimizer_ctmrg_preconverged_eps``) and drop
    # to ``None`` at the final stage for strict variational gradients.
    # Example: ``[(0.0, 20), (0.7, None)]``.  ``None`` (default) uses
    # ``config.ctm.plateau_patience`` throughout.
    #
    # **Design note for auto-tuning frameworks**: kept parallel to
    # ``gs_ctm_conv_tol_schedule`` rather than bundled into a single rich
    # schedule so each schedule can be registered, sampled, and ablated
    # independently in a tuning registry.  Use
    # ``aligned_ctm_schedules(...)`` (helper in ``ipeps_config``) when
    # hand-writing configs that want the two ramps to share stage
    # fractions.
    gs_plateau_patience_schedule: list[tuple[float, int | None]] | None = None
    # Metric preconditioning (natural gradient, Rader et al. arXiv:2511.09546)
    gs_metric_precond: bool = True  # metric preconditioning for CG/L-BFGS
    metric_gmres_maxiter: int = 30  # Krylov dimension for metric inversion
    metric_gmres_tol: float = 1e-2  # GMRES tolerance (loose is fine)
    # Coarse-grained iPEPS: when set, optimize_gs_ad uses compute_energy_cg
    # instead of compute_energy_ctm_tensor.  Only valid with unit_cell="1x1".
    cg_gates: object | None = None
    # Checkpointing for long AD runs (see tenax.algorithms._checkpoint).
    # When ``gs_checkpoint_path`` is set, the optimizer writes
    # ``ckpt.last.pkl`` every ``gs_checkpoint_every`` steps and at every
    # chi-schedule stage boundary, plus a ``ckpt.best.pkl`` snapshot
    # each time the best-seen energy improves.  ``gs_resume=True``
    # loads ``ckpt.last.pkl`` at startup, validates config compat (a change
    # of ``max_bond_dim``, ``unit_cell``, ``gs_c4v``, ``gs_implicit_ad`` or
    # ``gs_recipe`` is refused, #794; others warn), and resumes from the
    # saved step.  Wired for ``unit_cell="2site"``, ``"1x1"`` (incl.
    # ``cg_gates``) and a multisite ``Lattice`` (#1245; a resume on a
    # different site order, bond list or neighbour map is refused).  The
    # dense C4v-reference and charged C4v paths raise
    # ``NotImplementedError`` if a path is set.
    gs_checkpoint_path: str | None = None
    gs_checkpoint_every: int = 10
    gs_resume: bool = False

    # Everything below is keyword-only.  Inserting a field among the ones
    # above silently rebinds existing positional calls: this option first
    # landed in slot 4, where ``iPEPSConfig(D, steps, dt, CTMConfig(chi=10))``
    # bound the CTMConfig to it -- truthy, so it enabled independent bonds
    # *and* dropped the CTM settings, with no exception raised.
    _: KW_ONLY

    #: Which simple-update engine :func:`~tenax.algorithms.ipeps.ipeps` runs
    #: (#869).
    #:
    #: ``"rewrite"`` (the default) is :mod:`~tenax.algorithms.ipeps_su`: it
    #: stores no bond spectrum, and it re-derives the gauge of each of the four
    #: bonds with ``gauge_fix`` before every bond step.  ``"legacy"`` is the
    #: engine of 0.9.x and before (``ipeps_simple_update``), which stores two
    #: spectra for the four bonds and updates them in place.  It is
    #: **deprecated**: it warns and will be removed.
    #:
    #: The two engines have the same ``dt -> 0`` limit, and the difference is
    #: linear in ``dt``: at the default ``dt=0.01`` on the Heisenberg model the
    #: rewrite's energy is higher by 2.6e-5 (D=2), 3.8e-6 (D=3) and 1.1e-5
    #: (D=4).  Fermionic sites always run on the legacy engine, with no
    #: warning, because the rewrite has no fermionic grading yet.
    su_engine: Literal["rewrite", "legacy"] = "rewrite"

    #: **Deprecated** (#869): use the default ``su_engine="rewrite"``, which
    #: stores no spectrum and gauges each of the four bonds on its own, so it
    #: can follow a dimerised state without this flag.  Setting it to ``True``
    #: warns; it acts only with ``su_engine="legacy"``.
    #:
    #: Track a separate Schmidt spectrum for each of the checkerboard's **four**
    #: bonds instead of one horizontal and one vertical for all four (#851).
    #:
    #: Off by default, and the default is not a placeholder for "not finished
    #: yet" -- it is a measured trade.  The four bonds are ``A.r<->B.l``,
    #: ``B.r<->A.l``, ``A.d<->B.u`` and ``B.d<->A.u``; sharing two spectra
    #: between them is wrong away from the fixed point, where they were measured
    #: to differ by up to 23% (horizontal) and 31% (vertical) during the
    #: transient.  But on a *translation-invariant* Hamiltonian they coincide at
    #: the fixed point -- measured agreement 1.2e-06 -- so the shared spectrum
    #: is asymptotically correct there and buys nothing at convergence.
    #:
    #: What it costs is robustness.  Sharing a spectrum forces the two
    #: horizontal bonds equal, which projects out the dimerising direction; four
    #: free bonds can follow it.  On isotropic Heisenberg at D=3 from a random
    #: start, 3 of 8 seeds converged to a horizontally dimerised state with
    #: ``|h_AB - h_BA|`` around 10-50% and a flat spectrum, against 1 of 8 with
    #: the shared spectrum.  A smaller ``dt`` did not escape it.
    #:
    #: Turn it on when the *state* may genuinely break the AB<->BA symmetry --
    #: a spontaneously dimerised or valence-bond phase, where two spectra
    #: cannot represent the answer and sharing one is not an approximation but
    #: a wrong answer.  Prefer a physical initial state with it: the trapped
    #: seeds converge correctly from a Neel-like start.
    #:
    #: It does **not** make the bonds inequivalent in the *Hamiltonian*.
    #: :func:`~tenax.algorithms.ipeps.ipeps` takes a single ``hamiltonian_gate``
    #: and :func:`~tenax.algorithms.ipeps_simple_update._simple_update_checkerboard_sweep`
    #: applies that one gate in all four phases, so an anisotropic model
    #: (``Jx != Jy``) cannot be expressed today whatever this flag is set to --
    #: setting it would silently evolve the uniform model instead.  Per-bond
    #: gates are #883.
    su_independent_bond_lambdas: bool = False

    def __post_init__(self):
        import warnings

        if self.gate_order != "sequential":
            _warn_no_effect("iPEPSConfig", "gate_order")
        if self.su_engine not in ("rewrite", "legacy"):
            raise ValueError(
                f"su_engine must be 'rewrite' or 'legacy', got {self.su_engine!r}"
            )
        if self.su_engine == "legacy":
            warnings.warn(
                "iPEPSConfig.su_engine='legacy' is deprecated and will be "
                "removed: the legacy simple update stores two bond spectra for "
                "the four bonds (#851, #869).  The default su_engine='rewrite' "
                "has the same dt -> 0 limit.",
                DeprecationWarning,
                stacklevel=3,
            )
        if self.su_independent_bond_lambdas:
            warnings.warn(
                "iPEPSConfig.su_independent_bond_lambdas is deprecated and will "
                "be removed.  The default su_engine='rewrite' stores no bond "
                "spectrum and gauges each of the four bonds on its own, so it "
                "needs no flag for a dimerised state; the flag acts only with "
                "su_engine='legacy'.",
                DeprecationWarning,
                stacklevel=3,
            )
        if self.gs_explicit_ad is not None:
            warnings.warn(
                "gs_explicit_ad is deprecated; use gs_implicit_ad instead "
                "(gs_implicit_ad=True is the new default, equivalent to "
                "gs_explicit_ad=False).",
                DeprecationWarning,
                stacklevel=2,
            )
            object.__setattr__(self, "gs_implicit_ad", not self.gs_explicit_ad)
        object.__setattr__(self, "gs_explicit_ad", None)

        # #727 note -- deliberately NOT a warning here.  An earlier version of
        # this block warned that ``chi_auto_bump`` could never fire with
        # ``gs_recipe="1x1"`` + ``projector_method`` in {"svd", "qr"}, because
        # eps_T is structurally 0.0 on those projector kernels (see
        # ``ctm_tensor``'s docstring for the measured table).  That warning was
        # **false on the path most callers are on**, and the reason is worth
        # keeping: whether the bump is live is a property of the *optimizer
        # path*, not of the config.
        #
        # ``ipeps_optimize.py:1279-1292`` re-measures eps_T with a non-JIT
        # ``_ctm_tensor_sweep(..., "eigh")`` whenever ``chi_auto_bump`` is on
        # and the CG path is not in use, precisely so the bump gets a genuine
        # number regardless of the configured projector.  So on the fused
        # single-site optimizer the trigger works fine on "svd".
        #
        # A config-time check cannot see which optimizer path will run (CG vs
        # not, fused vs split, 1-site vs 2-site all resolve later), so it can
        # only guess -- and a false warning about a dead trigger is worse than
        # none, because it teaches callers to ignore the real ones.  The
        # measured projector-kernel behaviour is documented and pinned in
        # ``tests/test_eps_t_blindness_727.py`` instead.

        valid_unit_cells = {"1x1", "2site"}
        if (
            not isinstance(self.unit_cell, Lattice)
            and self.unit_cell not in valid_unit_cells
        ):
            raise ValueError(
                f"unit_cell must be one of {valid_unit_cells} or a Lattice, "
                f"got {self.unit_cell!r}"
            )
        if self.cg_gates is not None and self.unit_cell != "1x1":
            raise ValueError(
                f"cg_gates requires unit_cell='1x1', got {self.unit_cell!r}"
            )
        if self.cg_gates is not None and self.su_init:
            raise ValueError(
                "cg_gates is incompatible with su_init=True "
                "(simple update uses the microscopic gate, not the CG gates)"
            )
        valid_stall_recovery = {None, "noise", "reset"}
        if self.gs_stall_recovery not in valid_stall_recovery:
            raise ValueError(
                f"gs_stall_recovery must be one of {valid_stall_recovery}, "
                f"got {self.gs_stall_recovery!r}"
            )
        valid_conv_criteria = {"dE", "grad_norm", "both"}
        if self.gs_conv_criterion not in valid_conv_criteria:
            raise ValueError(
                f"gs_conv_criterion must be one of {valid_conv_criteria}, "
                f"got {self.gs_conv_criterion!r}"
            )
        if self.gs_grad_norm_tol <= 0:
            raise ValueError(
                f"gs_grad_norm_tol must be positive, got {self.gs_grad_norm_tol}"
            )
        if self.gs_stall_recovery_retries < 0:
            raise ValueError(
                f"gs_stall_recovery_retries must be non-negative, "
                f"got {self.gs_stall_recovery_retries}"
            )
        if (
            isinstance(self.gs_fold_patience, bool)
            or not isinstance(self.gs_fold_patience, int)
            or self.gs_fold_patience < 0
        ):
            raise ValueError(
                "gs_fold_patience must be a non-negative int, "
                f"got {self.gs_fold_patience!r}"
            )
        if self.gs_grad_spike_ratio is not None and self.gs_grad_spike_ratio <= 1.0:
            raise ValueError(
                "gs_grad_spike_ratio must be > 1.0 (ratio above recent median), "
                f"got {self.gs_grad_spike_ratio}"
            )
        if self.gs_grad_spike_window <= 0:
            raise ValueError(
                "gs_grad_spike_window must be positive, "
                f"got {self.gs_grad_spike_window}"
            )
        if self.gs_hz_max_iter <= 0:
            raise ValueError(
                f"gs_hz_max_iter must be positive, got {self.gs_hz_max_iter}"
            )
        valid_line_search_methods = {"armijo", "hager_zhang", "auto"}
        if self.gs_line_search_method not in valid_line_search_methods:
            raise ValueError(
                f"gs_line_search_method must be one of {valid_line_search_methods}, "
                f"got {self.gs_line_search_method!r}"
            )
        if self.gs_line_search_hz_chi_threshold <= 0:
            raise ValueError(
                "gs_line_search_hz_chi_threshold must be positive, "
                f"got {self.gs_line_search_hz_chi_threshold}"
            )
        if self.gs_explicit_ad_backward_steps is not None:
            if self.gs_explicit_ad_backward_steps < 1:
                raise ValueError(
                    "gs_explicit_ad_backward_steps must be >= 1 (or None to "
                    "disable truncation), "
                    f"got {self.gs_explicit_ad_backward_steps}"
                )
            if self.gs_explicit_ad_backward_steps > self.gs_explicit_ad_steps:
                raise ValueError(
                    "gs_explicit_ad_backward_steps "
                    f"({self.gs_explicit_ad_backward_steps}) cannot exceed "
                    f"gs_explicit_ad_steps ({self.gs_explicit_ad_steps}); "
                    "set to None to backprop through all sweeps."
                )
        if self.gs_chi_ceiling_bailout < 0:
            raise ValueError(
                "gs_chi_ceiling_bailout must be >= 0 (0 disables), "
                f"got {self.gs_chi_ceiling_bailout}"
            )
        if self.gs_checkpoint_every <= 0:
            raise ValueError(
                f"gs_checkpoint_every must be positive, got {self.gs_checkpoint_every}"
            )
        if self.gs_resume and self.gs_checkpoint_path is None:
            raise ValueError("gs_resume=True requires gs_checkpoint_path to be set")
        if not (
            math.isfinite(self.gs_layout_tie_rtol) and self.gs_layout_tie_rtol >= 0.0
        ):
            raise ValueError(
                "gs_layout_tie_rtol must be finite and >= 0, got "
                f"{self.gs_layout_tie_rtol!r}"
            )
        if self.gs_conv_criterion == "dE":
            warnings.warn(
                "gs_conv_criterion='dE' is deprecated; it was the default "
                "before v0.9.0, and the default is now 'grad_norm' (issue "
                "#448). The dE criterion underflows near flat minima, after "
                "a barely-moving line search and after stall recoveries, "
                "declaring convergence while ||grad E|| is still large. "
                "Drop the argument to use 'grad_norm', or pass 'both' for "
                "the most conservative criterion.",
                DeprecationWarning,
                stacklevel=2,
            )
        if self.gs_recipe == "1x1":
            # Raised at config construction, not per gradient step: every AD and
            # optimizer path threads ``gs_recipe`` down to a CTM entry point, so
            # warning there would fire once per L-BFGS iteration.  The CTM
            # entry points warn too, for callers who never build a config.
            from tenax.algorithms._ctm_tensor_convergence import (
                _RECIPE_1X1_DEPRECATION,
            )

            warnings.warn(
                f"gs_recipe='1x1': {_RECIPE_1X1_DEPRECATION}",
                DeprecationWarning,
                stacklevel=2,
            )


def aligned_ctm_schedules(
    stages: list[tuple[float, float, int | None]],
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, int | None]],
]:
    """Build aligned ``conv_tol`` / ``plateau_patience`` schedules.

    Convenience for the common manual case where both ramps share stage
    fractions.  Each ``stages`` entry is ``(step_fraction, conv_tol,
    plateau_patience)``; returns ``(conv_tol_schedule, patience_schedule)``
    suitable for ``iPEPSConfig.gs_ctm_conv_tol_schedule`` and
    ``iPEPSConfig.gs_plateau_patience_schedule`` respectively.

    For auto-tuning frameworks: leave the two schedules unbundled at the
    config layer (so they can be tuned independently) and use this helper
    only when the user wants a single hand-written spec.

    Example::

        conv, patience = aligned_ctm_schedules(
            [(0.0, 1e-5, 20), (0.7, 1e-7, None)]
        )
        cfg = iPEPSConfig(
            ...,
            gs_ctm_conv_tol_schedule=conv,
            gs_plateau_patience_schedule=patience,
        )
    """
    conv_tol_schedule: list[tuple[float, float]] = []
    patience_schedule: list[tuple[float, int | None]] = []
    for frac, conv_tol, patience in stages:
        conv_tol_schedule.append((float(frac), float(conv_tol)))
        patience_schedule.append((float(frac), patience))
    return conv_tol_schedule, patience_schedule


class CTMEnvironment(NamedTuple):
    """The 8 CTM environment tensors (4 corners + 4 edge tensors).

    Corner convention (looking at a single site):
        C1 --- T1 --- C2
        |             |
        T4    [A]    T2
        |             |
        C4 --- T3 --- C3

    Corners (chi x chi tensors):
        C1: top-left     C2: top-right
        C3: bottom-right C4: bottom-left

    Edges (chi x D^2 x chi tensors, where D = PEPS bond dim):
        T1: top    T2: right
        T3: bottom T4: left

    All shapes use chi for environment bonds, D^2 for the PEPS bond (physical
    space of the doubled layer A * A^* is D^2 = D*D).
    """

    C1: jax.Array  # shape (chi, chi)
    C2: jax.Array  # shape (chi, chi)
    C3: jax.Array  # shape (chi, chi)
    C4: jax.Array  # shape (chi, chi)
    T1: jax.Array  # shape (chi, D2, chi) — top edge
    T2: jax.Array  # shape (chi, D2, chi) — right edge
    T3: jax.Array  # shape (chi, D2, chi) — bottom edge
    T4: jax.Array  # shape (chi, D2, chi) — left edge


class SplitCTMEnvironment(NamedTuple):
    """Split CTM environment keeping ket and bra layers separate.

    Corners are shared between ket and bra (shape ``(chi, chi)``).
    Each edge is split into a ket half ``(chi, D, chi_I)`` and a bra
    half ``(chi_I, D, chi)`` connected by an interlayer bond ``chi_I``.

    This reduces the projector cost from O(chi^3 * D^6) to
    O(chi^3 * D^3) (arXiv:2502.10298).
    """

    C1: jax.Array  # (chi, chi)
    C2: jax.Array  # (chi, chi)
    C3: jax.Array  # (chi, chi)
    C4: jax.Array  # (chi, chi)
    T1_ket: jax.Array  # (chi, D, chi_I)
    T1_bra: jax.Array  # (chi_I, D, chi)
    T2_ket: jax.Array  # (chi, D, chi_I)
    T2_bra: jax.Array  # (chi_I, D, chi)
    T3_ket: jax.Array  # (chi, D, chi_I)
    T3_bra: jax.Array  # (chi_I, D, chi)
    T4_ket: jax.Array  # (chi, D, chi_I)
    T4_bra: jax.Array  # (chi_I, D, chi)


def _su_warm_start_config(**kwargs) -> iPEPSConfig:
    """An ``iPEPSConfig`` for an optimizer's simple-update warm start.

    It forwards the caller's ``su_engine`` and ``su_independent_bond_lambdas``,
    which the caller's own config has already warned about, so their
    deprecation warnings are not repeated here.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"iPEPSConfig\.su_(engine|independent_bond_lambdas)",
            category=DeprecationWarning,
        )
        return iPEPSConfig(**kwargs)
