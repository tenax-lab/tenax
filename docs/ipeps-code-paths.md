# iPEPS Code Paths Overview

This document is the **architectural map** of Tenax's iPEPS stack: which
entry points dispatch to which CTM variant, where AD happens, and where
the known-broken or experimental paths live. For **user-facing
recommendations** (what config to use for a production AD run) see
[`docs/guide/algorithms/ipeps_ad_paths.md`](guide/algorithms/ipeps_ad_paths.md).

Paths marked **BROKEN** are known non-functional. Paths marked
**EXPERIMENTAL** have not been validated at production scale. Paths marked
**DEPRECATED** still run, but emit a ``DeprecationWarning`` that names the
replacement.

## Pipeline Graph

```
                         ┌─────────────────────┐
                         │  optimize_gs_ad()   │
                         │  ipeps_optimize.py  │
                         └─────────┬───────────┘
                                   │
                ┌──────────────────┼──────────────────┐
                │                  │                   │
          ┌─────▼─────┐    ┌──────▼──────┐    ┌──────▼──────┐
          │ su_init   │    │  random     │    │ A_init /    │
          │ (SU→AD)   │    │ (fallback)  │    │ AB_init     │
          │ (default) │    │             │    │ (explicit)  │
          └─────┬─────┘    └──────┬──────┘    └──────┬──────┘
                └──────────────────┼──────────────────┘
                                   │
                ┌──────────────────┼──────────────────┐
                │                                     │
       ┌────────▼────────┐                 ┌──────────▼──────────┐
       │ unit_cell="1x1" │                 │ unit_cell="2site"   │
       │ SINGLE_SITE     │                 │ CHECKERBOARD        │
       │                 │                 │                     │
       │ gs_c4v=True:    │                 │ gs_c4v=True:        │
       │  symmetrize_c4v │                 │  shared-tensor C4v  │
       │  + sublattice   │                 │  B = σ^y · A        │
       │  rotation       │                 │  (spin-1/2 only)    │
       │                 │                 │ gs_c4v=False:       │
       │                 │                 │  independent A,B    │
       │                 │                 │  (EXPERIMENTAL)     │
       └────────┬────────┘                 └──────────┬──────────┘
                └──────────────────┬──────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                                         │
     ┌────────▼──────────┐                  ┌───────────▼───────────┐
     │ gs_optimizer      │                  │ gs_optimizer          │
     │ = "lbfgs"         │                  │ = "cg"                │
     │ (default)         │                  │ Polak-Ribiere+        │
     │ + hager_zhang LS  │                  │ + metric_precond      │
     │ + metric_precond  │                  │   (natural gradient)  │
     │                   │                  │                       │
     └────────┬──────────┘                  └───────────┬───────────┘
              └────────────────────┬────────────────────┘
                                   │
                             ┌─────▼─────┐
                             │ loss_fn() │
                             │ E(A) via  │
                             │ CTM       │
                             └─────┬─────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                                                 │
 gs_implicit_ad=False                           gs_implicit_ad=True
 (explicit AD)                                  (default, RECOMMENDED)
          │                                                 │
 ┌────────▼─────────────────────┐                ┌──────────▼───────────────┐
 │ ctm_tensor_converge_explicit │                │ ctm_ad_mode selects      │
 │ (ad_utils.py)                │                │ the backward path:       │
 │                              │                └──────────┬───────────────┘
 │ warmup (stop_gradient)       │                           │
 │ ──── W steps ────            │                ┌──────────┴─────────┐
 │                              │                │                    │
 │ forward_gauge: passed         │                ▼                    ▼
 │   through unchanged           │         ctm_ad_mode=None      ctm_ad_mode=
 │   (no silent promotion)       │         (custom_vjp           "c4v_reference"
 │                              │          ctm_tensor_converge) (Francuz et al.,
 │ backprop (jax.checkpoint)    │                               dense 1-site
 │ ──── B steps ────            │          ┌───────┼───────┐    C4v, opt-in)
 │                              │          │               │
 │ gauge modes honored:         │          ▼               ▼    adjoint_solver:
 │   qr / phase / sigma / none  │        "vjp"        xxxxxxxxxxx  bicgstab /
 │                              │        (default,    x "gmres" x  gmres
 │                              │         w/ phase)   x BROKEN  x
 │                              │                     x issue   x  resolve_projector
 │                              │                     x #292    x  _backward
 │                              │                     xxxxxxxxxxx  enforces
 │                              │                                  svd + phase +
 │                              │                                  elementwise
 └────────┬─────────────────────┘
          │
          │ (both paths share the forward CTM stack below)
          │
          ▼
     ┌─────────────────┐
     │ Standard CTM    │
     │ _ctm_tensor_*   │
     │ double-layer a  │
     │ O(chi^3 D^6)    │
     └────────┬────────┘
              │
     ┌────────┼─────────────────────┐
     │        │                     │
 ┌───▼──────────────┐  ┌────────────▼─────────────────┐
 │ Standard CTM     │  │ C4v CTM                      │
 │ 4 moves/sweep    │  │ 1 move/sweep                 │
 │ general unit     │  │ ctm_tensor_c4v()             │
 │ cells            │  │                              │
 └───┬──────────────┘  │ projector="qr":              │
     │                 │  QR-CTMRG (2505.00494)       │
     │                 │  O(chi^2 D^2) per projector  │
     │                 └────────────┬─────────────────┘
     └──────────┬───────────────────┘
                │
       ┌────────┼────────────────────┐
       │        │                    │
 ┌─────▼────┐ ┌─▼────────┐  ┌────────▼────┐
 │ eigh     │ │ qr       │  │ svd         │
 │ ρ=CC†+…  │ │ QR+eigh  │  │ Fishman     │
 │ O(χ³ D⁶) │ │ O(χ³ D²) │  │ two-proj    │
 └──────────┘ └──────────┘  └─────────────┘
       │        │                    │
       └────────┼────────────────────┘
                │
     ┌──────────┼──────────┐
     │                     │
 ┌───▼─────────────┐  ┌───▼───────────────┐
 │ SymmetricTensor │  │ DenseTensor       │
 │ block-sparse    │  │ (or AD-traced)    │
 │ per-sector eigh │  │                   │
 │ stop_gradient   │  │ AD: regularized   │
 │                 │  │   SVD backward    │
 └─────────────────┘  └───────────────────┘

Legend:
  ┌────────┐  working path
  └────────┘

  xxxxxxxxxxxxxx
  x BROKEN    x  known broken / incomplete (issue #292)
  xxxxxxxxxxxxxx
```

## Other Entry Points

The graph above is the AD ground-state path.  These entry points sit beside
it:

| Entry point | What it runs | Files |
|---|---|---|
| ``ipeps()`` | The checkerboard simple update, then the CTM environments of the pair with the 2x2 recipe of ``ctm_tensor_2site`` (#1186), then the energy per site from the raw RDM builders of ``compute_energy_ctm_2site``: half the sum of the four bond energies of the cell.  ``compute_energy=False`` returns after the simple update.  On CPU, with ``compute_energy=True``, it raises before the simple update if the largest array of the energy step would hold ``2**31`` entries or more (#1201). | ``ipeps.py``, ``ipeps_simple_update.py``, ``ipeps_rdm.py`` |
| ``ctm()``, ``ctm_2site()`` | **DEPRECATED** in 0.9.3 (#1183, #1186).  ``ctm()`` runs ``ctm_tensor(recipe="2x2")``, and ``ctm_2site()`` runs the 2x2 recipe of ``ctm_tensor_2site``.  ``ctm()`` returns one raw-array ``CTMEnvironment`` named tuple, and ``ctm_2site()`` returns a pair. | ``ipeps_ctm_convergence.py``, re-exported by ``ipeps_ctm.py`` |
| ``ctm_split()`` | The raw-array split CTM (arXiv:2502.10298) of a 1x1 cell, with ``CTMConfig.chi_I``.  No library code calls it: the split AD path uses the Tensor-protocol split CTM, ``_split_ctm_tensor*.py``. | ``ipeps_ctm_convergence.py``, ``ipeps_ctm_moves.py`` |
| ``compute_spectrum()``, ``spectral_function()`` | **EXPERIMENTAL.**  The excitation spectrum and spectral weights of a 1-site iPEPS on a 2x2 cell, from ``(H_k - E0 N_k) v = omega N_k v``.  Both matrices are mixed second derivatives of the energy and log-norm densities through the CTM, with the complete momentum sum (#1174).  Dense real ``float64`` ``A`` only, at ``k = (pi, 0)``, ``(0, pi)`` or ``(pi, pi)``; Gamma raises.  An optional ``gate_nnn`` adds a next-nearest-neighbour gate (#1175).  ``spectral_function`` gives the Lorentzian-broadened ``S(k, omega)`` of one operator.  Validation, cost and limits: [the excitations guide](guide/algorithms/ad_excitations.md). | ``ipeps_excitations.py``, ``_ipeps_excitation_ctm.py`` |
| ``compute_excitations()`` | **DEPRECATED** (#1176): it truncates the momentum sum to nearest neighbours (#1052).  Use ``compute_spectrum``. | ``ipeps_excitations.py`` |

## Recommended Path (post-PR-#341)

For AFM models on the square lattice, the recommended path is
**implicit AD with the SVD (Fishman) projector + phase gauge +
element-wise CTM convergence**, the "trifecta" combination
empirically validated in PR #341.  ``resolve_projector_backward`` in
``ipeps_ad_policy.py`` enforces this combination at dispatch time and
raises ``ValueError`` if any of the three components is set
otherwise.  Explicit AD with QR projectors remains supported as a
secondary path (see below).

The trifecta describes the **fused fixed-point** implicit backward, so
that is the only path it gates.  ``ctm_ad_mode="c4v_reference"``,
``"root_implicit"`` and ``"root_implicit_symmetric"`` select different engines with different
requirements — the C4v sweep's own projector default is the isometric
``"eigh"``, and the root-implicit entry points read none of the three
knobs — so ``optimize_gs_ad`` skips the check for those three modes and
lets each engine validate itself (``validate_root_implicit_config`` for
the two root-implicit modes).  Until this was scoped, a C4v-reference run with the
projector C4v actually wants was refused at config time.  Note that the
PESS multisite path calls ``validate_ctm_for_implicit_ad`` directly and
is unaffected: it runs the fused backward and keeps all three rules.

The defaults already match the recommended combination:
``gs_implicit_ad=True``, ``ctm.projector_method="svd"``,
``ctm.forward_gauge="auto"`` (→ ``"bond_phase"`` here), ``ctm.ctm_conv_method="elementwise"``,
``gs_optimizer="lbfgs"``, ``gs_metric_precond=True``.  No silent gauge
or projector promotion is applied.

```python
from tenax import (
    iPEPSConfig, CTMConfig, optimize_gs_ad, sublattice_rotate_gate,
)

H_rot = sublattice_rotate_gate(H)        # map AFM → ferromagnetic

config = iPEPSConfig(
    unit_cell="1x1",
    gs_c4v=True,                         # enforce C4v symmetry
    # Defaults below are already correct for the recommended path:
    #   gs_implicit_ad=True
    #   gs_optimizer="lbfgs" + hager_zhang line search
    #   gs_metric_precond=True
    ctm=CTMConfig(
        chi=16,
        max_iter=80,
        # All three are defaults — shown here for visibility:
        projector_method="svd",          # Fishman two-projector
        forward_gauge="auto",            # → "bond_phase" here: phase fix + per-chi-index bond gauge (#841)
        ctm_conv_method="elementwise",
    ),
    su_init=True,
)

A_opt, env, E = optimize_gs_ad(H_rot, A_init=None, config=config)
```

For the **explicit-AD + QR-CTMRG** path that was the recommendation
through PR #291 (best-scaling projector at D=2 for ``chi ≥ 16``):

```python
config = iPEPSConfig(
    unit_cell="1x1",
    gs_c4v=True,
    gs_implicit_ad=False,                # explicit AD path
    gs_explicit_ad_steps=20,
    gs_explicit_ad_warmup=2,
    gs_projector_method="qr",
    ctm=CTMConfig(chi=16, max_iter=80, projector_method="qr"),
    su_init=True,
)
```

See [`docs/guide/algorithms/ipeps_ad_paths.md`](guide/algorithms/ipeps_ad_paths.md)
for the full benchmark table, the forward-gauge mode matrix, and the
``gs_ctm_conv_tol_schedule`` tuning knob.

## 2-site Shared-Tensor C4v (PR #304)

For AFM checkerboard unit cells the 2-site optimizer supports a
**shared-tensor C4v** mode, enabled by ``unit_cell="2site"`` together
with ``gs_c4v=True``. A single C4v-parameterized tensor ``A`` is
optimized and the second sublattice is derived as
``B = einsum("luRDs,sS->luRDS", A, U_sub)`` with ``U_sub = e^{iπσ^y/2}``.
This ties the two sublattices together and avoids the drift into
non-variational CTM artifacts that affects the unconstrained 2-site
path (issue #299).

Constraints:

- spin-1/2 only (physical dim ``d=2``); other dims raise ``ValueError``;
- ``gs_stall_recovery="noise"`` is rejected (the noise branch requires
  an ``(A, B)`` tuple — use ``"reset"`` or leave the default auto);
- metric preconditioning is skipped because ``params`` is a flat
  coefficient vector, not an ``(A, B)`` DenseTensor pair.

The unconstrained 2-site path (``gs_c4v=False``) still exists for
diagnostics but emits an ``experimental`` warning on entry; prefer the
shared-tensor path for AFM models.

## Reference-Mode C4v AD (PR #304, renamed in #306)

A reference implicit-AD path that follows the stable
fixed-point-differentiation construction of Francuz, Schuch, Vanhecke,
*PRR* **7**, 013237 (2025) — stable truncated-eigh backward plus an
implicit linear solve at the CTM fixed point. It is available for
**dense 1-site C4v** runs only, lives in
``src/tenax/algorithms/_ctm_tensor_c4v_reference_ad.py``, and is opt-in
via ``CTMConfig(ctm_ad_mode="c4v_reference")``.

```
Forward:  A (C4v-projected) → dense C4v CTM fixed point (single C/T)
Backward: stable truncated-eigh backward
        + implicit solve  (I - J^T) λ = g
          via bicgstab with gmres fallback
```

Strict gate — all of the following must hold, or the optimizer falls
back to the standard path:

- ``unit_cell="1x1"``,
- ``gs_c4v=True``,
- ``gs_implicit_ad=True``,
- ``ctm.ctm_ad_mode="c4v_reference"``.

Additional knobs on ``CTMConfig``: ``adjoint_solver`` (``"bicgstab"`` or
``"gmres"``), ``adjoint_maxiter``, ``adjoint_tol``. On solver failure
the Krylov adjoint raises rather than silently returning a
non-solution, and records a ``converged`` flag in the backward meta
dict. Dense tensors only for now — no SymmetricTensor path yet.

## Coarse-Grained iPEPS (PR #352 / #353)

For non-square lattices (honeycomb, kagome) Tenax provides a
**coarse-grained iPEPS (CG iPEPS)** path that maps the lattice onto the
1-site square pipeline by grouping a unit cell of physical sites into a
single tensor with effective physical dimension ``d_eff = d ** n_sites``.
The optimizer reuses the standard ``optimize_gs_ad`` square machinery —
no new CTM or AD path — only the gate construction and energy
contraction differ.

```python
import jax.numpy as jnp
from tenax import iPEPSConfig, optimize_gs_ad, honeycomb_cg_gates

cg = honeycomb_cg_gates(J=1.0)        # d_eff = 4 (two spin-1/2 sub-sites)
config = iPEPSConfig(
    unit_cell="1x1",
    cg_gates=cg,
    su_init=False,                     # cg_gates requires random init
    # Standard implicit-AD trifecta otherwise.
)
# The active Hamiltonian lives on cg_gates; optimize_gs_ad still reads
# gate.shape[0] for its dispatch / random A_init shape, so we pass a
# d_eff-shaped placeholder of the correct rank.
dummy_gate = jnp.zeros((4, 4, 4, 4))   # (d_eff, d_eff, d_eff, d_eff)
A_opt, env, E = optimize_gs_ad(dummy_gate, A_init=None, config=config)
```

``honeycomb_cg_gates`` builds 2 sub-sites per cell (``d_eff = 4``);
``kagome_cg_gates`` builds 3 sub-sites per up-triangle (``d_eff = 8``).
``CGGates.map_fn`` and ``CGGates.init_fn`` let the user parameterize the
CG tensor as a contraction of raw site tensors (e.g. for variational
restrictions or staggered initialization); when both are ``None`` the
optimizer treats the CG tensor itself as the variational parameter.

Constraints (enforced by ``iPEPSConfig.__post_init__``):

- requires ``unit_cell="1x1"``;
- incompatible with ``su_init=True`` (no SU on coarse-grained tensors).

This is the recommended path for honeycomb/kagome AFM ground states at
moderate ``D``; for native honeycomb topology see the next section.

## Native Honeycomb CTM (PR #347)

A separate, **native rank-4 honeycomb CTM** lives under
``src/tenax/algorithms/_ctm_honeycomb_*.py`` (re-exported via
``tenax.algorithms.honeycomb_ctm``). It works directly with the
two-sublattice honeycomb topology — 6 corners, 3 directions, 2
sublattice CTM tensors — rather than fusing the two sites into a CG
tensor. Public entry points: ``honeycomb_ctm_run`` (forward),
``honeycomb_ctm_energy_implicit`` (with implicit-AD backward),
``HoneycombCTMEnv`` (env container), ``compute_honeycomb_energy`` and
``compute_honeycomb_triangle_energy``.

The native path is more faithful to honeycomb geometry (smaller
effective bond dimension at the same ``chi``) but does **not** plug into
``optimize_gs_ad`` directly yet — wire-up is tracked separately. CG
iPEPS remains the easiest production-AD entry point for honeycomb until
that lands.

> **Note (PR #387 — kagome iPESS).** The native honeycomb CTM was
> originally motivated by serving kagome iPESS via a 2-sublattice
> honeycomb supersite construction (the design doc's "Convention A"
> + the M2b across-sublattice 2-site RDM follow-up to PR #347). PR #387
> instead delivered kagome iPESS through the **CG iPEPS** path
> (``kagome_cg_gates`` + ``optimize_gs_ad``, "Convention C" — square
> 1-site supersite with a dummy-bond), reusing the validated
> 1-site square AD pipeline. The kagome use case therefore no longer
> depends on the native honeycomb CTM. The native path remains
> useful for **honeycomb-native lattice models** (honeycomb Heisenberg,
> Kitaev, Lukin–Sotnikov bipartite) where the dummy-bond detour to a
> square iPEPS introduces SVD-degenerate-spectrum issues at AD time
> that the native path avoids by construction.

## Auto-χ_E Bump (variPEPS §2.8.2)

When the CTM truncation error `ε_T = ‖discarded SVs‖₂ / ‖SVs‖₂` exceeds
`chi_auto_bump_eps`, `optimize_gs_ad` increases `chi` by `chi_auto_bump_step`
between L-BFGS steps and zero-pads the cached environment as a warm start.
Disabled by default (opt-in). Mutually exclusive with `chi_ramp`.

The bump fires *between* optimizer steps — the implicit-AD GMRES linearisation
sees a fixed χ within each gradient evaluation, so AD correctness within a
single backward solve is unaffected.

> **Variational caveat (issue #511).** Implicit AD's variational guarantee
> requires the CTM env to be a *converged* fixed point at the current χ.
> End-of-outer-step `chi_auto_bump` (and scheduled `chi_ramp`) zero-pads
> env rows for newly-active χ indices: the first few gradient evaluations
> after a bump see a non-fixed-point env, during which the optimizer can
> descend to a non-physical "ghost minimum" below the true variational
> floor (v8b D=3 bipartite: E_best = −0.844 vs QMC ≈ −0.669).  For
> χ-grown runs **prefer `ctmrg_heuristic_increase_chi=True`** (in-CTM
> bump, see #492/#514), which grows χ *during* CTM convergence and
> never returns a partial env to the optimizer.  The end-of-outer-step
> `chi_auto_bump` path is retained for explicit-AD runs and for
> backwards-compatibility; see also memory note
> `feedback_drop_chi_schedule_protocol.md`.

```python
from tenax import iPEPSConfig, CTMConfig, optimize_gs_ad

config = iPEPSConfig(
    ctm=CTMConfig(
        chi=10,
        chi_auto_bump=True,
        chi_auto_bump_eps=1e-5,   # variPEPS §2.8.2 default
        chi_auto_bump_step=2,
        chi_max=40,               # hard ceiling; None = unbounded
    ),
    ...
)
A_opt, env, E = optimize_gs_ad(gate, A_init, config)
```

Reference: Naumann, Weerda, Rizzi, Eisert, Schmoll, *SciPost Phys. Lect. Notes* **86** (2024), §2.8.2.

> **Scope:** dense single-site (`unit_cell="1x1"`) path only.
> Block-sparse (SymmetricTensor) and multisite paths are tracked as follow-up issues.

## Stall Recovery (issue #298)

When the L-BFGS / CG line search cannot make progress the optimizer runs
``gs_stall_recovery``. The unset default resolves to ``"reset"`` on every
unit cell at dispatch time (``_normalize_stall_recovery``): roll back to
``best_params`` and clear the L-BFGS ``(s, y)`` history and CG beta state,
so the next step is a plain (preconditioned) steepest descent step from
the best iterate; after ``gs_stall_recovery_retries`` consecutive resets
the optimizer returns the best state. This covers the standard 1-site,
2-site and multisite dispatchers only: the ``ctm_ad_mode`` engines
(``"c4v_reference"``, ``"root_implicit"``, ``"root_implicit_symmetric"``)
dispatch before ``_normalize_stall_recovery`` and have no stall recovery,
so they ignore the setting.

``"noise"`` (legacy) injects a ``gs_noise_amplitude`` Frobenius
perturbation on the current params with no rollback. It was the 1-site
default until v0.9.0, for an SU-init plateau (gradient norms ≈ ``1e-10``)
that no longer reproduces -- the SU start has |g| = 0.30 at D=2 and 0.54
at D=3. A kick near a settled energy is destructive: it took a D=3 1x1
run from E=-0.66819 to -0.033 (the CTM adjoint then diverged), and the
2-site default was moved off it earlier for the same reason (#298, #520).

An explicit ``gs_stall_recovery`` setting is never overridden by the
dispatcher. For extra safety on 2-site runs, set ``gs_energy_floor`` to
a value below the expected variational minimum — any in-loop candidate
energy at or below the floor is rejected as a non-variational CTM
artifact. Both knobs are off / auto by default.

Since #1166 the standard 1-site, 2-site and multisite dispatchers also check
each line-search accept (``gs_reject_energy_rise``, default ``True``).  The φ probe that accepts a
step is a forward-only CTM, and it can stop on a plateau below the fixed
point.  If the converged energy of the step (the forward of the next
gradient) is above that line search's φ0, the optimizer rolls back to
``best_params`` and clears its history.  The retry (the step right after
the rollback) caps its line-search α at half the rejected α, so it tests a
nearer point; each further reject halves the cap again (#1223).  After
``gs_stall_recovery_retries + 1`` consecutive rejections the run ends with
``best_params`` and ``history["stop_reason"]`` is ``"energy_rise_budget"``.

The same dispatchers end a run parked at a CTM fold (#1219): after
``gs_fold_patience`` (default ``5``) Hager-Zhang line searches in a row
that ended unconverged after a probe whose CTM was rejected,
``history["stop_reason"]`` is ``"ctm_fold"`` and a ``RuntimeWarning``
names chi.

Issue #299 tracked a separate 2-site L-BFGS gap at χ=8 (``E ≈ -0.558``
against the literature ``-0.6548``) that was **not** a stall-recovery
problem.  PR #301 (adaptive Lorentzian broadening in the
``regularized_eigh`` backward) closed it on 2026-04-12.

## Status Summary

| Path                              | Status           | Notes                                                              |
|-----------------------------------|------------------|--------------------------------------------------------------------|
| Implicit AD (svd + phase + elementwise) | **Working** | **Default and recommended.** Enforced by ``resolve_projector_backward`` (PR #341). |
| Explicit AD (standard CTM)        | **Working**      | ``gs_implicit_ad=False``. Warmup + checkpoint. ``forward_gauge`` is accepted but **not applied** (``ctm_energy_explicit`` takes no gauge; explicit ``"bond_phase"`` is refused), #1074. |
| Implicit diff + VJP backward      | **Working**      | Regression-covered. Default ``ad_backward_method``; the ``forward_gauge="auto"`` default runs ``"bond_phase"`` (``"phase"`` with ``chi_ramp``); those two are the only values the implicit path accepts. |
| Implicit diff + GMRES backward    | **BROKEN**       | ``ad_backward_method="gmres"`` user knob still flagged unstable (spectral radius > 1); ``xfail`` regression, issue #292. The internal Python-loop CTM AD calls JAX's ``gmres_pytree_jax`` directly and is *not* gated by this knob. |
| C4v + sublattice rotation         | **Working**      | Recommended Zhang/Corboz-style path.                               |
| 2-site shared-tensor C4v          | **Working**      | ``unit_cell="2site"`` + ``gs_c4v=True``; spin-1/2 only (PR #304).  |
| 2-site independent A/B            | **EXPERIMENTAL** | Unconstrained 2-site AD; needs ``complex128`` site tensors to stay variational (real ``float64`` drifts non-variationally — see ``project_complex_tensors_variational`` notes / PR #341). |
| Reference-mode C4v AD             | **Working**      | ``ctm_ad_mode="c4v_reference"``; dense 1-site C4v only (PR #304).  |
| Charged C4v AD (``SymmetricTensor``) | **Working**   | A charged U(1)/Z_n C4v ``SymmetricTensor`` (a virtual charge with ``q != dual(q)``) with ``unit_cell="1x1"``, ``gs_c4v=True`` and no ``ctm_ad_mode``: implicit AD through the #1211 2-sublattice sweep at the frozen layout of its cold start, on the block data. FD-certified at D=2, χ=6 by the ``algorithm``-marked physics test (``tests/test_c4v_charged_ad_physics.py``, not in the required ``-m core`` checks) and at D=3, χ=36 in the benchmark (``benchmarks/ipeps_c4v_charged_ad.py``); at D=3, χ=36 a perturbed start from Hasik's U(1)-C4v state stops at the default gradient tolerance after 60 steps and a random start after 185 (``--steps 200``), both below the tenax energy of Hasik's state. Path 4b of [the AD-paths guide](guide/algorithms/ipeps_ad_paths.md). |
| Root-implicit AD                  | **Working**      | ``ctm_ad_mode="root_implicit"`` (arXiv:2607.15030): the dense 1x1 engine (PR #773), or with ``unit_cell="2site"`` the dense checkerboard cell engine (#894, PR #1005); a general ``Lattice`` raises ``NotImplementedError``. ``ctm_ad_mode="root_implicit_symmetric"``: the 1x1 symmetric (bosonic abelian) engine. No engine takes fermionic tensors (#1059). |
| QR-CTMRG (C4v)                    | **Working**      | Best-scaling projector at D=2 for explicit AD; recommended for ``chi ≥ 16`` on the explicit path. Implicit AD requires ``"svd"``. |
| Phase gauge (``forward_gauge``)   | **Working**      | variPEPS-style Frobenius + first-above-threshold phase fix per absorption. What the ``"auto"`` default runs with ``chi_ramp``; what it resolves to on explicit AD, split CTM and ``ctm_ad_mode``, though the explicit and split energies apply no forward gauge (#1074); explicit opt-out on implicit AD. |
| Bond-phase gauge (``forward_gauge``) | **Working**   | Phase fix + per-chi-index sign/phase aligned to the previous env (#841). What the ``"auto"`` default runs on the fused implicit-AD path; refused (when set explicitly) elsewhere. |
| Sigma gauge (``forward_gauge``)   | **Working**      | Transfer-matrix eigenvector alignment, **1-site only**. Breaks 2-site (inconsistent A/B alignment causes gradient explosion). Not auto-promoted; opt-in for 1-site users mirroring YASTN. Applied only by the legacy ``ad_utils`` paths: refused on implicit AD, ignored by ``optimize_gs_ad``'s explicit energy (#1074). |
| ``forward_gauge="none"``          | **Working**      | Diagnostic / benchmark mode; accepted on the explicit-AD path, which applies no gauge under ``optimize_gs_ad`` anyway (#1074). |
| ``forward_gauge="none"`` on JIT   | **EXPERIMENTAL** | JIT ``while_loop`` kernel falls back to ``"qr"``; known limitation.|
| ``gs_ctm_conv_tol_schedule``      | **Working**      | Loose-to-tight CTM tolerance ramp; optional tuning knob.           |
| Metric preconditioning            | **Working**      | Natural-gradient preconditioner for CG / L-BFGS.                   |
| Stall recovery (1-site)           | **Working**      | ``gs_stall_recovery="reset"`` auto-default since v0.9.0 (was ``"noise"``; the SU-init plateau it targeted no longer reproduces). |
| Stall recovery (2-site)           | **Working**      | ``gs_stall_recovery="reset"`` auto-default since #298/#520.        |
| 2-site L-BFGS at χ=8              | **Working**      | ``E_best ≈ -0.6602`` at D=2 with Lorentzian projector backward (issue #299 closed; post-convergence re-eval tracked separately by #317). |
| Lorentzian projector backward     | **Aspirational** | ``CTMConfig`` documents auto-promotion of ``"auto"`` to ``"lorentzian"`` when ``gs_implicit_ad=False`` + ``projector_method="eigh"``, but the ``"auto"`` resolver is **not yet implemented** (see ``_ctm_projector.py`` "Task 8 will resolve 'auto'"); ``"auto"`` currently behaves as ``"standard"``. Setting ``projector_backward="lorentzian"`` explicitly works. |
| 2x2 projector response (``"flow"``) | **Working** | ``projector_backward="flow"`` lets the 2x2 plaquette projectors' ``dP/dA`` reach the gradient (#983). ``"auto"`` resolves to it on implicit AD with the ``"bond_phase"`` gauge (#1028): relative AD-vs-FD error at D=3, χ=16/32 went from 6.8–74% frozen to 1–5e-6 flowing, adjoint residual ~3e-11. Elsewhere ``"auto"`` freezes; pass ``"flow"`` explicitly on explicit AD (``ctm_energy_explicit`` AD/FD 0.229..0.928 frozen vs 0.944..0.994 flowing). |
| Adjoint Arnoldi precheck          | **Legacy only**  | ``optimize_gs_ad`` passes ``arnoldi_precheck=False`` and never reads ``adjoint_arnoldi_precheck``. Only the legacy ``ad_utils`` backward reads it (default ``True``): it raises ``CTMRGGradientError`` when ``ρ(J^T) >= adjoint_arnoldi_threshold`` (default 5.0). There is no regularized fallback. |
| Adjoint residual ceiling          | **Working**      | ``adjoint_residual_ceiling=1.0`` (default): the 1-site, 2-site and multisite optimizers do not use a gradient whose adjoint solve ended above it, that is a NaN residual or a λ worse than λ = 0. A step gradient goes to the gradient-error recovery, and a dφ probe stops the line search (#1004). Fused implicit AD only. |
| Adjoint Tikhonov damping          | **Working**      | ``adjoint_tikhonov`` adds ``+τI`` to ``(I − J^T)`` to prevent Krylov stalls near a well-converged GS. Default ``None``: 0.0 on ``c4v_reference`` (the #1327 canonical gauge makes the undamped solve converge), 1e-6 on the charged C4v path. |
| Auto-χ_E bump (variPEPS §2.8.2)  | **Working**      | ``CTMConfig(chi_auto_bump=True, chi_auto_bump_eps=1e-5, chi_auto_bump_step=2, chi_max=N)``. Dense single-site path only; SymmetricTensor + multisite are follow-up issues. |
| Split CTM forward (raw arrays)    | **Working**      | ``ctm_split()``; no library code calls it (see Other Entry Points). |
| Split CTM + implicit diff         | **Working** (single-site, dense) | ``CTMConfig(fuse_virtual_legs=False)`` + ``unit_cell="1x1"`` routes the whole 1-site ``optimize_gs_ad`` through the split χ²·D⁴ forward, on either ``gs_recipe`` (the default ``"2x2"`` since #746, or ``"1x1"`` -- which collapses the environment to rank-1 corners and is bisection-only, see #726) (warm-start, line-search probe, final env all split-aware; returns a ``SplitCTMTensorEnv``). Γ-gauge-fixed fixed-point ``custom_vjp`` with Neumann backward (``ctm_energy_split_implicit``); env_init warm-start carries zero cotangent. Implicit grad matches the trusted explicit grad to ~1e-12. Dense ``DenseTensor`` only (``SymmetricTensor`` input refused; symmetric iPEPS uses the fused CTM); fixed χ (``chi_ramp`` / ``chi_auto_bump`` / ``ctmrg_heuristic_increase_chi`` rejected via ``validate_split_ctm_config``); memory win is large-D (D≳16). PR #648/#651/#652. |
| Split CTM + explicit diff         | **Working** (single-site, dense) | ``ctm_energy_split_explicit`` (unrolled warmup+backprop). Also dispatched through ``optimize_gs_ad`` via ``fuse_virtual_legs=False`` + ``gs_implicit_ad=False``; the unrolled forward re-initializes each eval (no env_init warm-start yet). No ``jax.checkpoint``, higher memory than implicit. |
| ``ipeps()`` (SU + CTM + energy)   | **Working**      | The 2x2 recipe of ``ctm_tensor_2site``, all four bonds (#1186). On CPU, refuses a ``2**31``-entry energy step before the simple update (#1201). |
| ``ctm()`` / ``ctm_2site()``       | **DEPRECATED**   | Since 0.9.3 they run the 2x2 recipe of ``ctm_tensor`` / ``ctm_tensor_2site`` (#1183, #1186). |
| Raw RDM builders on CPU           | **Working**      | The builders of ``compute_energy_ctm``, ``compute_energy_ctm_2site`` and ``compute_excitations`` refuse a contraction of ``2**31`` entries or more, because XLA on CPU can return zeros past that size (#1193, #1200). See the [gotchas](guide/gotchas.md). |
| Excitation spectrum (``compute_spectrum``) | **EXPERIMENTAL** | Complete momentum sum (#1174); dense real 1-site ``A``; ``(pi, 0)``, ``(0, pi)`` and ``(pi, pi)`` only. Validation and cost: the [excitations guide](guide/algorithms/ad_excitations.md). |
| ``compute_excitations``           | **DEPRECATED**   | Truncates the momentum sum to nearest neighbours (#1052, #1176). |
| Fermionic iPEPS AD                | **EXPERIMENTAL** | Wraps ``SymmetricTensor`` as ``DenseTensor``. Fermionic Koszul twist (`bar_super()`) added in PR #361 fixes super-algebra sign issues that previously broke fermionic AD with non-trivial parity sectors. |
| Coarse-grained iPEPS (honeycomb)  | **Working**      | ``cg_gates=honeycomb_cg_gates()`` + ``unit_cell="1x1"``; reuses square 1-site AD pipeline at ``d_eff=4`` (PR #352 / #353). |
| Coarse-grained iPEPS (kagome)     | **Working**      | ``cg_gates=kagome_cg_gates()`` + ``unit_cell="1x1"``; reuses square 1-site AD pipeline at ``d_eff=8`` (PR #352 / #353). |
| Kagome iPESS AD (Convention C)    | **Known defect** | ``kagome_xxz_pess_cg_gates()`` + ``optimize_pess_ad`` (the default ``loss_builder="convc"``, which warns). On simple-update states the CTM on the dummy-bond square supersite collapses to rank-1 corners, so the readout is not the kagome energy (#1002). Use ``loss_builder="exact"`` with ``kagome_xxz_pess_cg_gates_exact()`` (#991). |
| Native honeycomb CTM (rank-4)     | **Working** (forward + implicit-AD energy); not wired into ``optimize_gs_ad`` | 6-corner / 3-direction / 2-sublattice (PR #347). Originally motivated by kagome iPESS but the kagome use case ships through the CG path (PR #387) instead; native CTM now applies primarily to honeycomb-native models (Kitaev, hc Heisenberg). |

### Benchmark highlights (2D Heisenberg AFM)

| D | chi | Path                                        | E (best)   | Literature / exact |
|---|-----|---------------------------------------------|------------|--------------------|
| 2 | 16  | qr + phase + explicit AD (1-site C4v)       | -0.6628    | -0.660231 (converged D=2 χ=16 C4v optimum, 2026-10-30) |
| 2 | 8   | qr + phase + explicit AD (1-site C4v)       | -0.6610    | —                  |
| 2 | 8   | svd + phase + implicit AD (2-site C4v)      | -0.6602    | —                  |
| 3 | 16  | svd + phase + implicit AD (2-site C4v)      | -0.6521    | (50 steps, monotonic, 7.9 s/step) |
| 2 | 16  | svd + phase + implicit AD (2-site, complex128, non-C4v) | -0.6406 | variational; ≈1 min/step on GPU |
| 2 | 16  | svd + bond_phase + implicit AD (1x1, no C4v) | -0.6625143 | -0.66251430 (variPEPS 1x1); breaks C4v (#1072) |
| — | —   | QMC exact                                   | -0.66944   | Sandvik, PRB 56, 11678 (1997) |

Historical numbers.  The converged D=2, χ=16 C4v optimum is −0.660231 (the
recommended implicit-AD configuration, every route measured 2026-10-30), not
the "−0.6548" formerly quoted.  The unconstrained 1x1 optimum is −0.6625143
(#1072, 2026-11-30); it breaks C4v, so no C4v path reaches it.  The explicit-AD rows predate #1074 (the explicit energy
now applies no forward gauge), and −0.6628 lies *below* both optima, so it
is not a converged variational energy.

The 2-site non-C4v entry requires ``complex128`` site tensors —
``float64`` drifts non-variationally because the implicit-diff linear
system ``(I − J^T)λ = g`` is ill-conditioned in the real subspace.

See [`docs/guide/algorithms/ipeps_ad_paths.md`](guide/algorithms/ipeps_ad_paths.md)
for the full benchmark table and the projector × gauge comparison matrix.

## Config Cheat Sheet

| Setting               | Flag                        | Default          | Options                              |
|-----------------------|-----------------------------|------------------|--------------------------------------|
| Init                  | ``su_init``                 | ``True``         | ``False`` = random init              |
| Unit cell             | ``unit_cell``               | ``"1x1"``        | ``"2site"`` = checkerboard           |
| Optimizer             | ``gs_optimizer``            | ``"lbfgs"``      | ``"cg"`` / ``"adam"``                |
| Line search           | ``gs_line_search_method``   | ``"hager_zhang"``| ``"armijo"``                         |
| C4v symmetry          | ``gs_c4v``                  | ``False``        | ``True`` = enforce C4v               |
| AD method             | ``gs_implicit_ad``          | ``True``         | ``False`` = explicit AD              |
| Implicit AD mode      | ``ctm_ad_mode``             | ``None``         | ``"c4v_reference"`` (Francuz et al., 1-site C4v) / ``"root_implicit"`` (dense root-implicit AD, arXiv:2607.15030; ``unit_cell="1x1"`` or ``"2site"``) / ``"root_implicit_symmetric"`` (1x1 symmetric) |
| Implicit adjoint      | ``adjoint_solver``          | ``"bicgstab"``   | ``"gmres"`` (reference-mode only)    |
| Adjoint chain rule    | ``adjoint_chain_rule``      | ``"auto"``       | ``"auto"`` = ``"joint"`` on the fused CTM (indirect term from a joint GMRES solve; same gradient, D=3 first-step compile −23%) and the split CTM's own chain rule there; ``"separate"`` = pre-flip behaviour; explicit ``"joint"`` refused on split CTM |
| Adjoint max iters     | ``adjoint_maxiter``         | ``50``           | reference-mode only                  |
| Adjoint tol           | ``adjoint_tol``             | ``1e-8``         | reference-mode only                  |
| Adjoint Tikhonov      | ``adjoint_tikhonov``        | ``None`` (0.0 reference, 1e-6 charged) | ``0.0`` for strictly exact adjoint; raise to 1e-4…1e-3 near a well-converged GS |
| Adjoint Arnoldi precheck | ``adjoint_arnoldi_precheck`` | ``True``    | legacy ``ad_utils`` backward only; ``optimize_gs_ad`` does not run it |
| Adjoint Arnoldi threshold | ``adjoint_arnoldi_threshold`` | ``5.0``   | the legacy backward raises ``CTMRGGradientError`` at ρ(J^T) ≥ this |
| Adjoint residual ceiling | ``adjoint_residual_ceiling`` | ``1.0``    | ``None`` = off; refuse a gradient whose adjoint residual is above it (#1004) |
| Warmup steps          | ``gs_explicit_ad_warmup``   | ``3``            | stop_gradient CTM steps (explicit AD) |
| Backprop steps        | ``gs_explicit_ad_steps``    | ``20``           | differentiable CTM steps (explicit AD) |
| AD projector override | ``gs_projector_method``     | ``None``         | ``"qr"`` (recommended for explicit AD); implicit AD requires ``"svd"`` |
| Backward              | ``ad_backward_method``      | ``"vjp"``        | ``"gmres"`` (BROKEN — issue #292)    |
| Projector             | ``projector_method``        | ``"svd"``        | ``"eigh"`` / ``"qr"`` (recommended for explicit AD only)  |
| Projector backward    | ``projector_backward``      | ``"auto"``       | ``"standard"`` / ``"lorentzian"`` / ``"flow"`` (2x2 recipe: unfreeze ``dP/dA``, #983). ``"auto"`` → ``"flow"`` on implicit AD with ``"bond_phase"`` (#1028), otherwise frozen (``"standard"``) |
| Forward gauge         | ``forward_gauge``           | ``"auto"``       | ``"phase"`` / ``"bond_phase"`` / ``"qr"`` / ``"sigma"`` / ``"none"`` (``"auto"`` → ``"bond_phase"`` on fused implicit AD, else ``"phase"``; explicit values never promoted; implicit AD requires ``"phase"``/``"bond_phase"``) |
| CTM conv method       | ``ctm_conv_method``         | ``"elementwise"``| ``"sv"`` (singular-value); implicit AD requires ``"elementwise"`` |
| Conv tol schedule     | ``gs_ctm_conv_tol_schedule``| ``None``         | ``[(frac, tol), ...]``               |
| Metric precond        | ``gs_metric_precond``       | ``True``         | ``False`` = standard grad            |
| Stall recovery        | ``gs_stall_recovery``       | ``None``         | ``"noise"`` / ``"reset"`` (auto)     |
| Energy floor          | ``gs_energy_floor``         | ``None``         | ``float`` = reject below as non-variational |
| Reject energy rise    | ``gs_reject_energy_rise``   | ``True``         | ``False`` = keep a line-search step whose converged energy rose (#1166) |
| Log line-search probes | ``gs_log_probes``          | ``False``        | ``True`` = one line per probe; with ``return_history``, also in ``history["probes"]`` (#1168) |
| CG iPEPS gates        | ``cg_gates``                | ``None``         | ``honeycomb_cg_gates()`` / ``kagome_cg_gates()`` / custom ``CGGates`` (requires ``unit_cell="1x1"``, rejects ``su_init=True``) |
| Auto-χ_E bump         | ``chi_auto_bump``           | ``False``        | ``True`` = opt-in (§2.8.2)          |
| Bump threshold        | ``chi_auto_bump_eps``       | ``1e-5``         | variPEPS §2.8.2 default             |
| Bump step             | ``chi_auto_bump_step``      | ``2``            | additive increment per trigger      |
| Max χ ceiling         | ``chi_max``                 | ``None``         | ``int`` = hard cap on bumped χ      |
| CTM variant           | (function choice)           | standard         | split, C4v                          |

The static defaults
(``projector_method="svd"``, ``forward_gauge="auto"``, ``ctm_conv_method="elementwise"``)
are the AD-correct choices for both implicit and explicit AD.  For
the implicit-AD path these three values are *enforced* by
``resolve_projector_backward`` — any other combination raises
``ValueError`` at dispatch.  For the explicit-AD path
``optimize_gs_ad`` passes the user's configured gauge and projector
through unchanged.  ``build_ad_ctm_config`` performs **no silent
promotion** of any explicit value: only ``gs_projector_method`` (when
set) overrides ``ctm.projector_method``, and the ``forward_gauge="auto"``
default is resolved per path (``"bond_phase"`` on fused implicit AD with
no ``chi_ramp`` / ``ctm_ad_mode``, ``"phase"`` otherwise).

The dense 1x1 root-implicit engine additionally reads ``CTMConfig.rel_floor``,
the relative clamp on the retained CTM spectrum (``None`` uses the derived
``eps**(1/3)``).  The symmetric and cell engines derive the clamp from the
dtype, so setting ``rel_floor`` with them raises.  The root-implicit path
gates on a ``root_residual_warn`` that now defaults to ``None`` and is
resolved from that same clamp rather than a fixed
constant (#772/#778). Two conditions bound that relaxation, because it is
licensed only by the O(``rel_floor``) inconsistency clamping introduces:
it applies only when the clamp actually bound (``usable_rank < chi``) —
a state that never touched the clamp is still held to the tight ``1e-6``,
which it measurably meets (1.8e-13 covariant at χ=12) — and the derived
value is capped at ``1e-3``. Without that cap a gate proportional to
``rel_floor`` grows exactly as fast as the damage an over-raised clamp
does, so it could never fire on one: ``rel_floor=1e-2`` used to be
admitted at a gate of 1.0 with a gradient 25% wrong. That residual gate
is a sanity check on the characteristic equations the root satisfies, not
a proxy for gradient accuracy — do not tighten it expecting better
gradients.

## Key Files

| Responsibility                          | File                                          |
|-----------------------------------------|-----------------------------------------------|
| Main optimizer entry                    | ``src/tenax/algorithms/ipeps_optimize.py``    |
| Config dataclasses                      | ``src/tenax/algorithms/ipeps_config.py``      |
| Sublattice rotation, C4v symmetrization | ``src/tenax/algorithms/ipeps.py``             |
| CTM fixed-point AD (implicit/explicit)  | ``src/tenax/algorithms/ad_utils.py``          |
| CTM-to-energy AD entry points (Python-loop forward, configurable backward), standard and split CTM | ``src/tenax/algorithms/_ctm_energy_ad.py``, ``_split_ctm_energy_ad.py`` |
| AD dispatch policy (``resolve_projector_backward``, ``validate_ctm_for_implicit_ad``) | ``src/tenax/algorithms/ipeps_ad_policy.py`` |
| Root-implicit AD (dense 1x1, checkerboard cell, symmetric 1x1) | ``src/tenax/algorithms/ipeps_optimize_root_implicit.py``, ``_ctm_root_implicit_*.py``, ``_ctm_c4v_root_implicit.py`` (Phase 0, dense C4v; holds the adjoint solve that the other engines call) |
| CTM convergence policy (``on_unconverged``, ``CTMNotConvergedError``) | ``src/tenax/algorithms/_ctm_convergence_policy.py`` |
| Standard CTM (Tensor protocol)          | ``src/tenax/algorithms/_ctm_tensor*.py``      |
| C4v CTM + QR-CTMRG                     | ``src/tenax/algorithms/_ctm_tensor_c4v.py``   |
| Reference-mode C4v AD (Francuz et al.)  | ``src/tenax/algorithms/_ctm_tensor_c4v_reference_ad.py`` |
| Split CTM (Tensor protocol)             | ``src/tenax/algorithms/_split_ctm_tensor*.py``|
| CTM projectors (eigh/QR/SVD)            | ``src/tenax/algorithms/_ctm_projector.py``    |
| Metric preconditioning                  | ``src/tenax/algorithms/_metric_precond.py``   |
| Raw-array CTM API: deprecated ``ctm()`` / ``ctm_2site()``, ``ctm_split()`` | ``src/tenax/algorithms/ipeps_ctm*.py`` |
| Raw-array views of CTM environments     | ``src/tenax/algorithms/_ctm_env_dense.py``    |
| Multi-GPU dense CTM (GSPMD sharding)    | ``src/tenax/algorithms/ctm_sharding.py``      |
| Simple update                           | ``src/tenax/algorithms/ipeps_simple_update.py``, ``ipeps.py`` |
| Simple update with no stored bond spectrum (#882 Phase 2; not wired into ``ipeps()``) | ``src/tenax/algorithms/ipeps_su.py`` |
| Belief-propagation gauge                | ``src/tenax/algorithms/ipeps_bp_gauge.py``, ``ipeps_gauge.py`` |
| Energy computation                      | ``src/tenax/algorithms/_ctm_tensor_energy.py``, ``_split_ctm_tensor_energy.py`` |
| Raw RDM builders (the energy of ``ipeps()``, ``compute_energy_ctm*``) and the CPU size check | ``src/tenax/algorithms/ipeps_rdm.py``, ``_einsum_compat.py`` |
| Excitation spectrum (``compute_spectrum``, ``spectral_function``, deprecated ``compute_excitations``) | ``src/tenax/algorithms/ipeps_excitations.py``, ``_ipeps_excitation_ctm.py`` |
| Fermionic variant                       | ``src/tenax/algorithms/fermionic_ipeps.py``   |
| Coarse-grained iPEPS (honeycomb/kagome) | ``src/tenax/algorithms/coarse_grain.py``      |
| Kagome iPESS AD                         | ``src/tenax/algorithms/pess.py``, ``pess_optimize.py`` |
| Native honeycomb CTM (rank-4)           | ``src/tenax/algorithms/honeycomb_ctm.py``, ``_ctm_honeycomb_*.py`` |
| Fermionic Koszul twist (super-algebra)  | ``src/tenax/core/tensor.py`` (``bar_super()``, PR #361) |

## Related Documents

- [`docs/guide/algorithms/ipeps.md`](guide/algorithms/ipeps.md) — user guide
  for the iPEPS algorithm.
- [`docs/guide/algorithms/ctm.md`](guide/algorithms/ctm.md) — user guide
  for the CTM environment computation.
- [`docs/guide/algorithms/ipeps_ad_paths.md`](guide/algorithms/ipeps_ad_paths.md)
  — benchmarked recommendation for iPEPS AD (config, gauge mode matrix,
  critical components, known limitations).
- [`docs/guide/algorithms/ad_excitations.md`](guide/algorithms/ad_excitations.md)
  — the excitation spectrum and spectral function (``compute_spectrum``),
  with validation, cost and limits.
- [`docs/guide/gotchas.md`](guide/gotchas.md) — contractions of ``2**31``
  entries or more on CPU.
