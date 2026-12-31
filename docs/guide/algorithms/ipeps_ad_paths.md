# iPEPS AD Optimization Paths

This document summarizes the successful automatic differentiation (AD) paths
for iPEPS ground-state optimization in Tenax, based on extensive benchmarking
against the AFM Heisenberg model on the square lattice.

## Recommended Configuration

```python
from tenax import (
    CTMConfig,
    iPEPSConfig,
    heisenberg_gate,
    optimize_gs_ad,
    optimize_gs_ad_chi_schedule,
    sublattice_rotate_gate,
)

H_rot = sublattice_rotate_gate(heisenberg_gate())

config = iPEPSConfig(
    max_bond_dim=2,
    num_imaginary_steps=200,
    dt=0.05,
    ctm=CTMConfig(
        chi=16,
        max_iter=80,
        conv_tol=1e-8,
        projector_method="qr",  # fastest, best energy, scales to chi=64+
        # forward_gauge defaults to "auto": "bond_phase" on implicit AD
        # (#841); on explicit AD it resolves to "phase", which the explicit
        # energy does not apply (#1074)
    ),
    # Path 2, implicit AD -- the default, so this line only makes it explicit.
    # Swap to False for Path 1 (explicit AD through the unrolled sweeps) and
    # add gs_explicit_ad_steps=30, gs_explicit_ad_warmup=10; the benchmark
    # table below was measured on that path.
    gs_implicit_ad=True,
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,
    gs_c4v=True,
    su_init=True,
)

# Chi-ramping: cheap steps at chi=8, then refine at chi=16.  Do not ramp past
# the environment's numerical rank: at D=2 the corner has only 25 nonzero
# singular values, so a chi=24 or chi=32 stage cuts a degenerate multiplet or
# adds null directions and the CTM never converges (CTMNotConvergedError).
chi_schedule = [(8, 30), (16, 30)]
A_opt, env, E = optimize_gs_ad_chi_schedule(H_rot, None, config, chi_schedule)
```

### D ≥ 3 with C4v: let χ grow

χ ≥ D² is not enough for a C4v tensor at D=3 (#1219). C4v states need a larger
χ than unconstrained ones, because their corner spectrum decays more slowly. With
the C4v configuration of the iPEPS skill at D=3 and a fixed χ=16 (default
projectors, L-BFGS, Hager-Zhang, metric preconditioning, SU start 200 × 0.05,
`max_iter=60`), the χ=16 CTM fixed point ends a short way along the
descent direction (a fold) from step 126 on. Each line search stops just before
it, the accepted step falls from 2.9e-3 to 9.7e-6, and the energy falls only
1e-9 per step. The stalled state is 3.6e-4 above the unconstrained optimum in a
χ=64 scan.

Let χ grow inside the CTM instead:

```python
config = iPEPSConfig(
    max_bond_dim=3,
    num_imaginary_steps=200,
    dt=0.05,
    ctm=CTMConfig(
        chi=16,
        chi_max=32,
        ctmrg_heuristic_increase_chi=True,
        max_iter=200,
    ),
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,
    gs_c4v=True,
    su_init=True,
    gs_num_steps=400,  # 200 were not enough (below); 400 is not measured
)
A_opt, env, E = optimize_gs_ad(H_rot, None, config)
```

Measured on 12 CPU cores (2026-12-05) with `max_iter=60` and 200 steps: χ grew
to 20 at step 1, 24 at step 2 and 32 at step 24, and the run did not stall. It
was not converged after 200 steps (68 min, |g| = 2.2e-3, E still falling about
5e-6 per step). Its final cold CTM did not converge in 60 sweeps, hence
`max_iter=200` above. Cold χ scans (sv test at 1e-13):

| State | χ=32 | χ=48 | χ=64 |
|---|---|---|---|
| χ=16, stalled (step 145) | −0.6676720 | −0.6676821 | −0.6676832 |
| bump to χ=32, 200 steps | −0.6678981 | −0.6679537 | −0.6679626 |
| C4v at fixed χ=32, about 300 more steps after the stall | −0.6679453 | −0.6680180 | −0.6680332 |
| unconstrained 1x1 (optimized at χ=16) | −0.6680433 | −0.6680436 | −0.6680436 |

Compare states only after a χ scan of each: the energy at the optimization χ
ranks them wrongly (#1219).

## Benchmark Results

**Model**: AFM Heisenberg, D=2, C4v, explicit AD, 30 L-BFGS steps, RTX 4070 Ti GPU, float64

### Projector comparison at D=2

| Projector | chi=8 | chi=16 | chi=32 | chi=48 | chi=64 |
|-----------|-------|--------|--------|--------|--------|
| **qr** | -0.6610 (170s) | **-0.6628 (172s)** | -0.6602 (207s) | -0.6622 (259s) | -0.6541 (424s) |
| eigh | -0.6602 (176s) | -0.6602 (836s) | -0.6599 (452s) | — | — |
| svd | -0.6602 (195s) | -0.6602 (805s) | -0.6599 (1109s) | — | — |

**qr** gave the best energy at chi=16 (-0.6628), scaled to chi=64 (2.5x
slower than chi=8), and never gave NaN.  The rows were measured and labelled
with the phase gauge, before the routing under which `optimize_gs_ad`'s
explicit-AD energy applies no forward gauge (#1074); they were not
re-measured.  This page used to compare the phase and sigma gauges on
explicit AD as well ("6-9x faster").  That comparison does not describe the
current path, and it is removed (#1074).

### Reference energies (D=2)

| State | E |
|-------|---|
| Converged χ=16, C4v (recommended config, 2026-10-30) | -0.660231 |
| Converged χ=16, unconstrained 1x1 (#1072, 2026-11-30); breaks C4v | -0.6625143 |
| Exact (QMC, chi→∞) | -0.6694 |

Sigma gauge is applied only by the legacy ``ad_utils`` explicit-AD paths
and by ``ctm_energy_implicit`` called directly; ``optimize_gs_ad`` refuses
it on both paths (#808, #1074).

### C4v versus the unconstrained 1x1 ansatz at D=2 (#1072)

`gs_c4v=True`, as in the recommended configuration, optimizes inside the fully
symmetric (A1) subspace of C4v. At D=2 its optimum lies 2.3e-3 above the
optimum of the unconstrained 1x1 ansatz:

| Ansatz (sublattice-rotated gate, D=2, chi=16) | E/site | Measured |
|---|---|---|
| `gs_c4v=True` | −0.660231 | recommended configuration, 2026-10-30 |
| `gs_c4v=False`, random complex start | −0.6625143 | 2026-11-30; chi=16 to 64 agree to 4e-10; variPEPS gives −0.66251430 |

- **The unconstrained optimum breaks C4v.** It keeps one mirror and breaks the
  90° and 180° rotations. In the sublattice-rotated frame, one bond direction
  carries a vector chirality |⟨S_i × S_j⟩| = 3.9e-5 parallel to the
  magnetization, and E_h − E_v = ±7.8e-5. The square-lattice Néel state keeps
  the site-centred C4v, so this breaking is an effect of the small D.
- **The C4v path does not cause the gap.** The same code path, with the A1
  subspace replaced by the full tensor space, reaches −0.6625143. The C4v
  tensor also gives −0.660231 on the general (non-C4v) CTM.
- **The C4v optimum is a saddle of the unconstrained energy.** A
  `gs_c4v=False` run that starts on it stops at once (the gradient is zero
  there); a random kick of relative size 1e-3 takes it to −0.6625143. From the
  simple-update start of the recommended configuration (200 steps of
  `dt=0.05`), a `gs_c4v=False` run at chi=16 also ended at −0.660231 (11
  steps, 2026-11-27).
- Quote each energy with its ansatz. For the lowest D=2 energy, use
  `gs_c4v=False` with `su_init=False`: 3 of 4 random starts reached
  −0.6625143, and the fourth raised `CTMNotConvergedError` at the final
  energy. D ≥ 3 was not measured.

Measured with the protocol of `benchmarks/varipeps_compare`
(`projector_method="svd"`, implicit AD, L-BFGS), CPU, complex128.

## Working AD Paths

**Implicit AD (Path 2) is the recommended path and the one you get by
default** — `gs_implicit_ad` is `True` in `iPEPSConfig`. Explicit AD (Path 1)
is opt-in via `gs_implicit_ad=False`. Both paths share the same forward CTM
stack; they differ only in how gradients are computed.

The stability gap tracked by issue #292 was **specific to the legacy
`ad_utils` GMRES backward** (`ad_backward_method="gmres"`), not to implicit
differentiation as such. No entry point runs that backward, and
`ad_backward_method` is deprecated with no effect. The implicit backward is
the fused engine; `adjoint_method` picks its solver. These headings
previously read "Path 1 (Recommended)" / "Path 2 (Experimental)" while the code
defaulted to Path 2, so the guide recommended against its own default (#808).

### Path 1: Explicit AD (opt-in)

**Architecture**: Warmup CTM sweeps (no gradient) → N backprop sweeps with
`jax.checkpoint` and no gauge fix → gradients accumulate through the
unrolled graph.

```
Forward:  A → warmup sweeps (stop_gradient) → N CTM sweeps (no gauge fix, checkpointed) → energy
Backward: dE/dA via backprop through all N sweeps
```

**Converged warmup** (#1084): under `optimize_gs_ad` the warmup runs until the
corner singular values move by less than `CTMConfig.conv_tol`, for at least
`gs_explicit_ad_warmup` and at most `CTMConfig.max_iter` sweeps. The N
differentiated sweeps then start at a fixed point, even from a cold start
(step 1, or after a reset). The residual of the last differentiated sweep is
the gradient forward's `converged` flag, which `on_unconverged` acts on. The
measurement uses the `"sv"` metric, since this path applies no gauge fix.
Measured at D=3 (χ=16 and 24) on simple-update states, the former fixed 3 + 20
sweeps from a cold start left a residual of 1e-5 (1x1) to 1e-4 (2-site), with
an energy 1e-7 to 1e-6 from the converged one; warm starts were at round-off.
At D=2 the fixed sweeps already converged (residual 6e-15 or less).

**Strengths** (measured before #1074's routing, under which this path
applies no forward gauge; not re-measured): best reported energy at chi=16
(-0.6628 with qr projectors — below both converged D=2 χ=16 optima, −0.660231
for C4v and −0.6625143 for the unconstrained 1x1 ansatz (#1072), so not a
converged variational value), scales cleanly to chi=64+, never NaNs.

**Configuration**:
- `gs_implicit_ad=False` — backprop through unrolled steps (explicit AD; opt-in, the default is `True` / implicit diff).
- `gs_projector_method="qr"` — QR projectors (recommended for explicit AD).
- `forward_gauge`: leave it at `"auto"`, the config default.  The explicit
  energy (`ctm_energy_explicit`) and its warm-start,
  probe and final-evaluation forwards apply **no** forward gauge, so
  `optimize_gs_ad` raises `NotImplementedError` for every other value
  (`"phase"`, `"bond_phase"`, `"sigma"`, `"qr"`, `"none"`; #1074) instead of
  running the same ungauged sweep under a gauge's name.  Only the legacy
  `ad_utils` entry points apply the setting.
- `projector_backward="auto"` (config default) — when `projector_method="eigh"`
  and `gs_implicit_ad=False`, `optimize_gs_ad` auto-promotes to `"lorentzian"`,
  routing the projector VJP through the Francuz–Schuch–Vanhecke
  truncated-eigh kernel (`_lorentzian_eigh.py`) instead of the legacy
  `regularized_eigh` path. This closes the 2-site χ=8 convergence gap
  tracked in issue #299 (E_best improves from ≈ −0.558 to ≈ −0.6602 at
  D=2, χ=8). On the 2x2 recipe there is also `"flow"`, which additionally
  lets the plaquette projectors' `dP/dA` reach the gradient instead of
  returning them as `stop_gradient` constants (#983). On implicit AD with
  the `"bond_phase"` gauge, `"auto"` already resolves to `"flow"` (#1028).
  Set to `"standard"` to force the legacy backward, or
  `"lorentzian"` to opt in even when using `projector_method="qr"/"svd"`
  (the flag is a no-op on non-eigh projectors). Currently dense-only;
  U(1) `SymmetricTensor` support is deferred to Approach B of the plan.
- `gs_explicit_ad_steps=30` — number of backprop CTM sweeps.
- `gs_explicit_ad_warmup=10` — minimum warmup sweeps (stop_gradient); the
  warmup goes on until the CTM converges (#1084).

#### Projector response in the gradient (`projector_backward="flow"`)

`CTMConfig(projector_backward="flow")` lets the 2x2 plaquette projectors'
`dP/dA` reach the gradient instead of returning them as `stop_gradient`
constants (#983). `"standard"` and `"lorentzian"` freeze them. `"auto"`
(the default) resolves per path:

- **Implicit AD with the `"bond_phase"` gauge** (the default fused implicit
  path of `optimize_gs_ad`): `"auto"` is `"flow"` (#1028). Since #841 a
  direct `ctm_energy_implicit` call resolves its own default (`"auto"`) the
  same way, on the `"2x2"` recipe, and so do the PESS implicit losses; before,
  both froze by default, and a direct call at a near-optimal D=3 state gave a
  wrong-sign gradient. Of the PESS builders only
  `build_pess_loss_3site_multisite` reads `CTMConfig.projector_backward`; the
  others always use the default. Freezing the projectors there biased
  the gradient — relative AD-vs-FD error at D=3, χ=16/32 was 6.8–74% frozen
  against 1–5e-6 flowing, with the adjoint residual at ~3e-11. The adjoint is
  solvable because `"bond_phase"` gives the forward an element-wise fixed
  point (#841).
- **Every other path** (explicit AD, `"phase"` gauge,
  `ctm_ad_mode` engines): `"auto"` stays frozen. Pass `"flow"` explicitly on
  explicit AD (`gs_implicit_ad=False`). Measured AD-vs-finite-difference on `ctm_energy_explicit` goes from
  0.229–0.928 frozen to 0.944–0.994 flowing, and on a single CTM sweep from
  ratios spanning −7.98…+14.95 (wrong by up to 15×, sometimes wrong in sign)
  to 1.000000.
- Implicit AD needs a forward that actually converges element-wise: the
  adjoint `(I − Jᵀ)λ = dE/denv` linearizes around the fixed point, so an
  unconverged forward (too small `max_iter`) leaves the gradient unreliable
  whether the projectors flow or not. Flowing is the more fragile of the two
  there — on a 2-site U(1) start whose CTM never converges it was 121× off
  finite differences, then NaN, where frozen was 3–34% off — so when the
  flowing adjoint is not solved to `gmres_tol` (or the gradient is
  non-finite) the backward is redone with frozen projectors.
  `get_last_implicit_ad_diagnostics()["projector_backward_used"]` reports
  `"flow"` or `"frozen_fallback"`.
- An unsolved flowing adjoint is not always a bad one (#1275). On a state with
  exactly degenerate corner values the flowing residual stops falling,
  whatever the Krylov budget: on the #1136 D=3 SU Heisenberg state, 1.2e-8 at
  chi=8 and 1.14e-4 at chi=16. That part of `dE/denv` lies in a near-null
  space of the flowing `(I − Jᵀ)` that the gradient does not see. Kept at the
  plateau, the flowing gradient agreed with finite differences to 1e-8
  (chi=8) and 2.6e-6 (chi=16); the frozen fallback was 3.7% and 5.0% off. So
  a flowing adjoint that misses `gmres_tol` but stops at a relative residual
  of at most 1e-3 is kept if its gradient passes the slope check below, which
  then runs on any forward. The diagnostics report that residual as
  `flow_plateau_residual`. Above 1e-3, or if the check fails, the step falls
  back to frozen as before.
- The eager CTM forward is bit-identical either way — only the VJP changes.

On a forward that is not a fixed point, a solved flowing adjoint can still
give a gradient that is badly wrong (#1111). The backward therefore checks a
flowing gradient there: it evaluates the energy once more along the
gradient's descent direction and keeps the gradient only if the measured
change is 0.5-2x the predicted one. Otherwise it falls back to frozen
projectors. `get_last_implicit_ad_diagnostics()` reports the ratio as
`flow_slope_ratio` and the reason as `flow_fallback_reason`. The check costs
one extra forward CTM evaluation per non-stationary flowing step (often every
step at D>=3, #841): measured ~27% of the gradient's wall time at D=3 dense
chi=12 on CPU (2.39 s of 8.81 s), plus a one-time recompile of the forward's
programs inside the backward (per shape/chi; the backward runs under an empty
mesh trace context, so the forward's jit caches miss). Stationary forwards pay
nothing. The check catches grossly wrong flow gradients; it does not certify
that flow beats frozen (on a raw-`SymmetricTensor` version of the #1028
fixture flow is kept at r=0.746 with FD errors 35%/37% where frozen is
13%/4%). For
complex parameters it steps along `conj(G)`.

**No gauge fix in backprop**: this path differentiates the unrolled sweeps
as they are, and needs no element-wise fixed point: the gradient is that of
the energy after exactly these N sweeps.  The gauges that do act elsewhere
are the phase fix (Frobenius normalization plus a global phase per tensor,
as variPEPS's `_post_process_CTM_tensors`), which the implicit path below and
the legacy ``ad_utils`` paths apply, and sigma alignment (~40% slower per
sweep from power iteration), which only the legacy ``ad_utils`` paths and
direct ``ctm_energy_implicit`` calls apply.  ``optimize_gs_ad`` refuses
``"sigma"`` on both paths (#808, #1074).

### Path 2: Implicit AD (Recommended — the default)

**Architecture**: CTM converges to fixed point → backward solves the
implicit-differentiation linear system at the fixed point → gradients flow
back to the tensor without unrolling.

```
Forward:  A → CTM sweeps (bond_phase gauge by default) → converged env → energy
Backward: dE/dA via (I - J^T) λ = g  (VJP iteration or GMRES)
```

**Strengths on paper**: Fast convergence, memory-efficient (no unrolled
graph in memory).

**Current status**:
- `adjoint_method="fixed_point"` (default) — the fused Neumann loop, with a
  GMRES fallback when it does not converge.
- `adjoint_method="gmres"` — straight to the single-matvec GMRES solve.
- `ad_backward_method` is deprecated and has no effect. Its `"gmres"` value
  selected the legacy `ad_utils` backward (issue #292, the `xfail`
  `test_gmres_path_agrees_with_vjp` in `tests/test_ad_utils.py`), which no
  entry point runs.

**Configuration (for the VJP path only)**:
- `forward_gauge="auto"` — the `CTMConfig` default, which on this path
  (fused virtual legs, no `chi_ramp`, `ctm_ad_mode=None`) runs
  `"bond_phase"` (#841, below) in the loss and in every warm-start /
  line-search / final-evaluation forward; with `chi_ramp` it silently runs
  `"phase"` instead, and with a `ctm_ad_mode` engine it resolves to
  `"phase"`.  Set `forward_gauge="phase"` explicitly to opt out of
  the bond gauge.  These two are the only concrete values this path
  accepts; `validate_ctm_for_implicit_ad` (`ipeps_ad_policy.py`) raises
  `ValueError` for anything else, `"sigma"` included; there is no `sigma`
  branch in the check at all.
- `gs_implicit_ad=True` — use implicit differentiation. This is the
  `iPEPSConfig` default, so Path 2 is what you get without asking.

> This block used to read `forward_gauge="sigma"` — "required for stable
> element-wise convergence". That was stale rather than a second supported
> mode: transcribed verbatim it raises `ValueError` before the first CTM
> sweep (#808). The explicit AD path (Path 1) refuses it too, since it
> applies no forward gauge (#1074); only the legacy ``ad_utils`` paths
> apply sigma alignment.

**Adjoint residual ceiling** (`adjoint_residual_ceiling`, default `1.0`,
#1004):

The backward solves (I − Jᵀ)λ = b, with b = ∂E/∂env, and records the
relative residual ‖(I − Jᵀ)λ − b‖ / ‖b‖ of the λ that it uses. A solve that
misses `gmres_tol` logs a warning. When the residual is also above
`adjoint_residual_ceiling`, the 1-site, 2-site and multisite optimizers do
not use the gradient:

- A step gradient raises `AdjointResidualError`, a `CTMRGGradientError`, and
  the gradient-error recovery of the loop takes the step. Under
  `gs_stall_recovery="reset"` (the default) the loop rolls back to the best
  point. When the refusals spend `gs_stall_recovery_retries`, the run ends
  with `stop_reason="ctm_error_budget"`. Under the legacy `"noise"` the loop
  kicks the tensor up to `gs_noise_recovery_retries` times. After that it
  does not kick and does not stop, so each remaining step evaluates the same
  point again.
- A Hager-Zhang dφ probe gives no gradient. The line search stops and returns
  the best φ point that it found, as when its iterations run out.

The GMRES solve keeps the best of its iterates, with λ = 0 as the incumbent.
So λ = 0 records exactly 1.0, and a finite residual is never above 1.0. A
gradient at 1.0 has no response of the environment, but steps on it can still
lower the energy. So the default refuses only a NaN residual and a λ worse
than λ = 0. On an A100 the original report of #1004 showed residuals of 1e+44
(2026-09-16, older code).

A lower ceiling also refuses solves that beat λ = 0 but did not converge. The
2026-12-04 replay of #1004 used a 3-site cell, D=2, χ=8, 16 steps and
`gs_stall_recovery="noise"`. With `1e-2` the optimizer refused residuals of
0.29, 0.24 and 0.012, and the lowest energy stayed at −0.5286 (step 11).
Without the ceiling it used gradients at 0.29 to 1.0 and reached −0.5684 at
step 16. Under `"reset"`, `1e-2` refused the same point again after each
rollback.

Between `gmres_tol` and the ceiling the gradient is used, as before. `None`
turns the check off, and a ceiling below `gmres_tol` raises `ValueError`. Only
this path reads the setting; the other paths do not use this backward.

**Arnoldi spectral-radius precheck** (not run by `optimize_gs_ad`):

`adjoint_arnoldi_precheck` and `adjoint_arnoldi_threshold` are deprecated:
no entry point reads them, and a non-default value warns.
`optimize_gs_ad` does not read them. The loss passes `arnoldi_precheck=False` to the fused engine
(`ipeps_ad_policy.py`), so no optimizer step runs the precheck. Only the
legacy `ad_utils` implicit backward reads the two settings: it runs 20
Arnoldi iterations on Jᵀ and raises `CTMRGGradientError` when
ρ(Jᵀ) ≥ `adjoint_arnoldi_threshold` (default 5.0). Inspired by variPEPS
(Naumann et al., arXiv:2308.12358).

This is the YASTN approach (arXiv:2311.11894), adapted for JAX. It is what
runs unless you set `gs_implicit_ad=False`. Reach for Path 1 when you want
backprop through the unrolled sweeps — for a gauge other than `"phase"`, or
to avoid the implicit backward entirely — not as a general default.

#### Symmetric tensors: compile time and XLA fusion (CPU)

When JAX compiles a program, XLA runs an *instruction-fusion* pass by
default.  It merges chains of small operations into one combined kernel: a
reshape, a multiply, an add and a transpose become a single loop over the
data, and the intermediate arrays are never written to memory.  "Fused" below
means compiled with this pass (the default); "unfused" means compiled with
`xla_disable_hlo_passes=fusion`.  The numerical results are the same either
way.

Fusion helps a program made of a few large array operations, such as a dense
CTM sweep.  It hurts a block-sparse backward.  A `SymmetricTensor`
contraction emits one small operation per pair of charge blocks, so the
implicit-AD backward of a symmetric state is hundreds of thousands of
reshapes, scatters and small dots.  On a program that size the fusion pass
scales worse than linearly.  It also copies cheap operations into every
place that uses them, so the program grows.  On the D=3 U(1) chi=9
`dE/denv` program (329k HLO instructions) the optimized module grew 7x, the
compile took 8569 s fused and 905 s unfused, and the compiled program ran in
92 ms fused and 62 ms unfused.

So on CPU some implicit-AD backward programs of a large symmetric state are
compiled unfused automatically:

- `dE/denv`, the chain rule, the fused fixed-point backward (`"separate"`
  chain rule) and the joint adjoint solve (the Neumann loop and GMRES in one
  program) go unfused when a site tensor has a virtual leg (`u`, `d`, `l`,
  `r`) of dimension 3 or more, or 20 or more charge blocks.
- The `J^T` product, the eager GMRES solve and the linearise program contain
  only the sweep or its VJP.  They go unfused only when a site tensor has 20
  or more charge blocks (a many-sector U(1) state; a D=3 U(1) site has 35).

Under the default `"joint"` chain rule the backward linearises the
gauge-fixed sweep once (`_jit_linearize_joint`) and passes the saved
pullback to one joint adjoint solve (`_jit_joint_adjoint_solve`): the
Neumann loop and GMRES as phases of one program, which compiles the
transpose once.  It takes no `SymmetricTensor` argument, so the backward
picks its variant from the site tensors by the rules above.

Blocks are counted per site tensor, not per unit cell.  Everything else keeps
the default pipeline:

- the forward CTM sweep and the forward energy, at every size;
- D=2 states, for any unit cell;
- dense tensors;
- GPU and TPU (not measured);
- calls inside another `jax.jit`, `grad` or `vmap` trace;
- JAX older than 0.4.36.

The rule follows measurements on U(1), Z2 and fermionic 2-site states (CPU,
8 cores; fused / unfused):

| Program | D=2 | D>=3 |
|---|---|---|
| Forward sweep | fused faster | fused compiles 1.5-3.6x faster; run time within 8% |
| Sweep VJP (`J^T` product, GMRES) | fused faster | graded: fused compiles about 2x faster, run time within 15% or faster fused; many-sector U(1): unfused faster |
| `dE/denv` | fused faster or a tie | unfused runs 1.2-2.4x faster |
| Chain rule | fused 12x faster to compile | unfused compiles 3.4x faster and runs 2x faster |

The chain rule is the largest backward program.  Fermionic, fused / unfused
compile: 89 / 1062 s at D=2, 9363 / 2793 s at D=3, more than 8000 / 3018 s
at D=4.  Even unfused it is now the main compile cost of a D>=3 gradient.

The `dE/denv` warm run, fused / unfused:

| D, chi | U(1) | Z2 | fermionic |
|---|---|---|---|
| 2, 4-16 | 4.4 / 3.1 ms (chi=16) | 1.35 / 1.49 ms | 1.68 / 2.32 ms |
| 3, 6-9 | 14.7 / 10.5 ms (chi=6) | 8.65 / 7.41 ms | 26.3 / 10.9 ms |
| 4, 16 | - | 170 / 127 ms | 446 / 287 ms |
| 6, 36 | - | 11.5 / 10.0 s | 33.0 / 16.2 s |

Two measurements explain why the rule is not "unfused everywhere":

- With every block-sparse program unfused, a D=2 U(1) `optimize_gs_ad` step
  took 3388 s against 1396 s.
- At D>=3 the forward sweep and, for graded states, the sweep VJP gain
  nothing at run time unfused, and compile slower.

The operation count alone does not predict the outcome: a 52k-operation D=2
sweep favours fusion, while a 30k-operation D=2 `dE/denv` ties.  The block
count alone misses Z2 and fermionic states, which have 16 blocks per site at
every D.  Hence the bond-dimension rule.

The dispatch lives in `tenax.algorithms._block_sparse_jit` (#566, #1102).
Do not set `XLA_FLAGS=--xla_disable_hlo_passes=fusion` process-wide: that
also drops fusion for the forward sweep and for every small eager operation.
In one measurement it doubled the setup time, 582 s to 1249 s.

The GMRES adjoint (`adjoint_method="gmres"`, and the fallback when the fused
Neumann loop does not converge) compiles the sweep VJP once, like the fused
module.  JAX's own GMRES applied it at three places in one program, and XLA
compiled each one; the solver tenax uses instead applies it at one.  Measured
on CPU at D=2 chi=8 (U(1)), the first gradient with `adjoint_method="gmres"`
dropped from 3,729 s to 1,188 s.  At D=3 the fallback is common near a slowly
converging forward; one D=3 chi=16 run spent 12,357 s compiling it before this
change (not re-measured).

**Joint-VJP chain rule (the default).** `CTMConfig(adjoint_chain_rule="joint")`,
which the default `"auto"` runs on the fused CTM, takes the chain rule's
indirect term `J_params^T λ` from the adjoint solve.  `_jit_linearize_joint`
linearises the gauge-fixed sweep over `(params, env)` once per backward and
keeps the pullback.  One joint solve (`_jit_joint_adjoint_solve`) runs the
Neumann loop on the env half of that pullback and then GMRES, at one matvec
call site, so the transpose compiles once.  It is not the env-only program
of `"separate"`.  GMRES returns `J_params^T` of its best iterate.  It always
follows the loop in the same program, seeded with the loop's `λ` (usually
accepted after one matvec) or, when the loop gave up, started cold as the
fallback is.  So the separate params-VJP program (`_jit_chain_rule`,
the largest single compile at D=3) is never built.  The gradient equals
`"separate"` to round-off on every path.

Measured on the first optimization step of a U(1) D=3 chi=16 two-site
iPEPS on one A100 (empty compilation cache; the fused loop gave up and the
fallback ran):

| | `"separate"` | `"joint"` |
|---|---|---|
| XLA compile | 7,795 s | 5,977 s (−23%) |
| first step, wall | 8,231 s | 6,388 s (−22%) |
| warm value-and-grad | 4.7 / 3.8 s | 4.6 / 3.9 s |
| peak host RSS | 51.1 GB | 39.0 GB |

One run per mode; compile times on that host vary by about ±20%.  With
`benchmarks/bench_chain_rule_compile.py` (D=2 chi=8 dense single-site, CPU)
the GMRES-path backward compile drops 51%.  Carrying `J_params^T λ` through
the fused loop instead was measured and rejected: it doubled the fused
program's compile.  `"separate"` keeps the old programs, for reproducing
runs from before the flip.

#### Persistent compilation cache

`import tenax` turns on JAX's persistent compilation cache.  JAX writes each
compiled program that took 1 s or more to compile to disk, and a later
process that compiles the same program loads it from there instead.  The
default directory is `~/.cache/jax`; to use another one, set
`JAX_COMPILATION_CACHE_DIR` in the environment before Python starts.
JAX loads the cached programs and runs them without checking where they
came from, so anyone who can write to the cache directory can run code in
your process.  Do not point it at a directory that an untrusted user can
write to, such as a shared scratch area.

The cache can help the second and later runs only.  It does not shorten the
first compile of a program, and nothing else does: ahead-of-time
compilation (`jit(...).lower(...).compile()`) is the same compile at an
earlier time.

Loading a cached program is not free, and on CPU a large block-sparse
program costs most of a compile to load.  Measured on CPU, U(1) `dE/denv`
unfused (#1109 code, 16 cores); the load times are confirmed cache hits in
the JAX debug log:

| D, chi | first compile | load from cache |
|---|---|---|
| 2, 8 | 15.7 s | 6.2 s, 6.3 s |
| 3, 9 | 1048 s | 828 s, 872 s |

So do not count on the cache to remove the compile wall of a D>=3 symmetric
gradient on CPU: a repeat run saves about a fifth of it.  The cache also
stores the many small eager programs of the forward CTM; with it, the
setup of the D=3 run took 531-534 s against 700 s.  GPU is not measured.

The cache key is the compiled program, so a run misses the cache when any
of these changes:

- D, chi, the symmetry or the unit cell;
- the charge layout of a CTM chi leg, which sets the block shapes;
- the tenax code that builds the program;
- the JAX or jaxlib version, the backend, or the compiler options.

The cache has no size limit by default and nothing removes old entries.
One development machine had 32 GB in 25,555 entries, the largest 1.7 GB.  To
bound the directory, install `filelock` (not a tenax dependency) and set a
limit in bytes after `import tenax` and before the first compile:

```python
import jax
import tenax

jax.config.update("jax_compilation_cache_max_size", 20 * 2**30)  # 20 GiB
```

JAX then evicts the least recently used entries.  Set the limit on an empty
or new directory: entries written without a limit lack the access-time files
that eviction reads, so on an existing unbounded cache the eviction fails
with `FileNotFoundError` (JAX reports it as a warning) and the limit is not
applied.

To turn the cache off, call
`jax.config.update("jax_enable_compilation_cache", False)` after
`import tenax` and before the first compile.  JAX reads both settings once,
at the first compile.

For a timing measurement, use an empty directory per run, so that a cached
program does not appear as a fast compile.

### Path 3: 2-site Shared-Tensor C4v (Checkerboard AFM)

For antiferromagnetic models on the square lattice where the Néel order is
explicit in the unit cell, the 2-site shared-tensor C4v path optimizes a
**single** C4v-parameterized tensor ``A`` and derives ``B`` from ``A`` via
sublattice rotation on the physical leg:

```
B = einsum("luRDs,sS->luRDS", A, U_sub)     U_sub = e^{i π σ^y / 2}
```

This ties the two sublattices together, eliminating the A/B drift that
causes the unconstrained 2-site AD path to collapse into non-variational
CTM artifacts. The rotation is spin-1/2 specific — the path raises
``ValueError`` for physical dimension ``d ≠ 2``.

**Enable it with:**

```python
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=100, min_iter=50),
    gs_optimizer="lbfgs",
    gs_num_steps=50,
    gs_line_search=True,
    gs_explicit_ad_steps=10,
    gs_explicit_ad_warmup=2,
    su_init=True,
    num_imaginary_steps=100,
    dt=0.3,
    unit_cell="2site",
    gs_c4v=True,
)
_, _, E_gs = optimize_gs_ad(heisenberg_gate(), None, config)
```

**Constraints:**

- spin-1/2 only (``d=2``) — the physical-leg rotation is hard-coded
  to ``e^{i π σ^y/2}``,
- ``gs_stall_recovery="noise"`` is rejected with a clear error (the noise
  branch requires ``(A, B)`` tuple params; use the ``"reset"`` default or
  the ``"reset"`` auto-default for 2-site),
- metric preconditioning is skipped on this path because ``params`` is
  a flat coefficient vector rather than a ``(A, B)`` DenseTensor pair.

Compared to the legacy independent 2-site path (each sublattice parameterized
separately), the shared-tensor approach is stable across chi=8/16/20/24 at
D=2 Heisenberg, while the independent path diverges to unphysical
energies at chi>16.

### Path 4: Reference-Mode Dense C4v (Opt-In)

This opt-in path follows the stable fixed-point differentiation
construction of Francuz, Schuch, Vanhecke, *PRR* **7**, 013237 (2025)
for **dense 1-site C4v** runs:

```
Forward:  A (C4v-projected) -> dense C4v CTM fixed point (single C/T representation)
Backward: stable truncated-eigh backward + implicit solve
          (I - J^T) lambda = g  via bicgstab with gmres fallback
```

**Enable it with:**

```python
config = iPEPSConfig(
    gs_implicit_ad=True,
    gs_c4v=True,
    unit_cell="1x1",
    ctm=CTMConfig(
        chi=16,
        ctm_ad_mode="c4v_reference",
        adjoint_solver="bicgstab",  # or "gmres"
        adjoint_maxiter=50,
        adjoint_tol=1e-8,
    ),
)
```

**Current scope and constraints:**
- dense tensors only (no SymmetricTensor path yet),
- strict gate: `unit_cell="1x1"`, `gs_c4v=True`, `gs_implicit_ad=True`,
  `ctm.ctm_ad_mode="c4v_reference"`,
- supports `gs_num_steps>0` optimization with implicit gradients.

### Path 4b: Charged C4v Symmetric Input

A charged C4v `SymmetricTensor` has a virtual charge q with `q != dual(q)`:
for U(1) any q ≠ 0, for Z_n any q other than 0 and n/2. `ctm_tensor_c4v`
runs it as the 2-sublattice state (A, negate(A)) (#1211). With
`unit_cell="1x1"`, `gs_c4v=True` and no `ctm_ad_mode`, `optimize_gs_ad`
optimises it on the block data, with no densified environment:

```
Cold start:  the #1211 sweep to sv-convergence; its layout L is frozen
Forward:     e <- align(F_L(e; A), e) to an element-wise fixed point
Backward:    (I - J^T + tau I) lambda = g by gmres_eager (restart 30),
             then dA = (dF/dA)^T lambda
Optimiser:   L-BFGS (memory 10) with the Hager-Zhang or Armijo line search
```

F_L is the sweep with its projector built at the frozen layout L (the
number of kept states per charge). `align` fixes the one free sign of each
chi index against the previous iterate, so the iteration converges
element-wise and the implicit function theorem applies.

**Enable it with:**

```python
from tenax import (CTMConfig, iPEPSConfig, heisenberg_gate, optimize_gs_ad,
                   sublattice_rotate_gate)

config = iPEPSConfig(
    unit_cell="1x1",
    gs_c4v=True,
    su_init=False,
    ctm=CTMConfig(chi=16, max_iter=500, conv_tol=1e-10),
)
# A_charged: a SymmetricTensor with labels u, d, l, r, phys whose four
# virtual faces carry equal flow-weighted charges, at least one of them
# not self-dual.
A, env, E = optimize_gs_ad(sublattice_rotate_gate(heisenberg_gate()),
                           A_charged, config)
```

**Options and caveats:**
- The start is projected to C4v and rebuilt with every block its charges
  allow; it need not be C4v. Its legs can be in any order: the projection
  finds them by label.
- The layout L stays frozen for the run. After each evaluation a free
  ranking runs at the fixed point; a different layout is logged once and
  listed in `history["layout_mismatch_steps"]` (with `return_history=True`),
  and the run keeps L.
- A random start can freeze a layout that the free ranking rejects at every
  later step. At D=3, χ=36 (below) the random start froze
  `((-2, 7), (0, 22), (2, 7))` (kept states per charge), and at its 200-step
  end state the frozen-layout E is 1.6e-8 above the eager free-layout E. A
  restart from the returned tensor runs a new cold start and freezes the
  layout found there: from that end state it froze
  `((-4, 1), (-2, 9), (0, 16), (2, 9), (4, 1))`, and 50 more steps logged no
  mismatch.
- The solve reads `adjoint_tol` (default 1e-8), `adjoint_maxiter` (default
  50) and `adjoint_tikhonov` (default 1e-6). `adjoint_maxiter` counts GMRES
  restarts: after one initial residual, each restart costs 31 matvecs (30
  Krylov steps and one residual). `history["adjoint_matvecs"]` lists the
  matvecs of each step's solve; one gradient took 32 (one restart) at D=2,
  χ=6 and at D=3, χ=36. The solve fails closed: a relative residual above
  max(10·`adjoint_tol`, 1e-12) raises `RuntimeError`. The Tikhonov term
  biases the gradient by about τ/(1 − ρ) relative, with ρ the spectral
  radius of the sweep Jacobian; set `adjoint_tikhonov=0.0` for an exact
  gradient (the FD tests do).
- A forward with no element-wise fixed point raises `CTMNotConvergedError`;
  the loop resets to the best point within `gs_stall_recovery_retries`. A
  line-search trial without a fixed point is a bad point.
- The loop keeps an L-BFGS pair (s, y) when s·y > 1e-8 |s||y|, the rule of
  every L-BFGS loop (see L-BFGS + Hager-Zhang Line Search). At D=3,
  χ=36, once |s||y| fell to about 1e-9, an absolute floor s·y > 1e-10
  stopped keeping pairs: in a 16-step restart from a run's end state it kept
  the first pair and dropped the next 14, and |g| alternated between about
  8.6e-6 and 2.2e-5.
- At D=3, χ=36 the default stop, |g| < `gs_grad_norm_tol` = 1e-5, does not
  mean that the energy has converged (see Measured, below).
- With `return_history=True` the history holds `ctm_converged` (one `True`
  per recorded step) and none of the 1x1 path's other `ctm_*` lists
  (`ctm_sv_diff`, `ctm_step_multiplier`, `ctm_stationarity`). It adds the
  per-step lists `forward_sweeps`, `adjoint_matvecs` and `adjoint_residual`,
  and `layout` and `layout_mismatch_steps`. It has no `jit_compile_time`:
  `step_times` has one entry per recorded step, as many as `energies` (the
  dense 1x1 path records one fewer and puts the first step in
  `jit_compile_time`), so `step_times[0]` includes the first step's compile.
- Refused: `gs_implicit_ad=False`, complex data, `projector_method="qr"`
  (`"svd"` and `"eigh"` both select the #1211 block projector), a
  `forward_gauge` other than `"auto"`/`"bond_phase"`,
  `ctm_conv_method="sv"`, `projector_backward` `"standard"` or
  `"lorentzian"`, `on_unconverged="warn"`, the χ-changing knobs and
  schedules, `gs_stall_recovery="noise"`, `gs_checkpoint_path`,
  `gs_recipe="1x1"`, `cg_gates`, `gs_optimizer`
  other than `"lbfgs"`, `gs_line_search=False`, `ctm_mixing > 0`, `ctm_anderson_depth > 0` and a
  `device_mesh` that is not `None`.
- Not applied: `gs_metric_precond`, `gs_max_grad_norm`,
  `gs_reject_energy_rise`, `gs_grad_spike_ratio`, `gs_log_interval` and
  `gs_log_probes`. Not read: `adjoint_solver`, `adjoint_method`,
  `adjoint_chain_rule`, `adjoint_degen_tol`, `adjoint_diag_shift`,
  `adjoint_arnoldi_precheck`, `adjoint_arnoldi_threshold`,
  `adjoint_residual_ceiling`, `stationarity_tol`, `ad_backward_method`,
  `gmres_tol`, `gmres_restart`, `gmres_maxiter`,
  `gmres_precondition`, `ad_regularize_svd`, `min_iter`, `renormalize`,
  `plateau_patience`, `probe_max_iter`, `probe_conv_tol`. The GMRES
  restart length is fixed at 30, the SVD and eigh backwards are always
  Lorentzian-regularized, the forwards always normalise and have no
  minimum sweep count and no plateau exit (a forward that does not reach
  `conv_tol` raises after `max_iter` sweeps), and each line-search trial
  runs with `max_iter` and `conv_tol`. The settings that act only through
  a refused setting or on another engine are not read either: the
  `chi_auto_bump_*` and `ctmrg_heuristic_increase_chi_*` sub-settings,
  `chi_max`, `qr_warmup_steps`, `rel_floor` and `ctm_chunk_size`.
- A charged C4v site with `unit_cell="2site"` and `gs_c4v=True` is refused:
  the 1x1 charged ansatz is already the 2-sublattice state.
- `jax.grad` through `ctm_tensor_c4v` itself still raises on charged
  input; the AD runs through this path only.
- The dense 1x1 C4v optimiser cannot start from an exact-U(1) state: its
  dense CTM 2-cycles at step 1. That is one reason for this path.

**Measured** (CPU, float64, Heisenberg J1, sublattice-rotated gate):

| D | χ | Start | E | ‖g‖ | Steps | Reference |
|---|---|---|---|---|---|---|
| 2 | 16 | exact_u1_d2 at 1.15·t | −0.660231093468 | 9.34e-06 | 14 | −0.66023109348 (peps-torch) |
| 2 | 16 | random U(1) C4v | −0.582762987478 | 8.95e-06 | 22 | −0.582762987484 (a second local minimum, see below) |
| 3 | 36 | Hasik, perturbed | −0.6646015169325314 | 9.36e-06 | 60 | −0.6646014335147759 (tenax energy of Hasik's state) |
| 3 | 36 | random U(1) C4v | −0.6646013793235275 | 3.05e-04 | 100, not converged | −0.6646014335147759 |
| 3 | 36 | random U(1) C4v, `--steps 200` | −0.6646024915789478 | 9.90e-06 | 185 | −0.6646014335147759 |

E is the energy that the loop returns, at the frozen layout. Both D=2 starts
lie in the one-parameter D=2 U(1) C4v family A[0000, 0] = 1,
A[e_k, 1] = t, of which `exact_u1_d2` (peps-torch) is one point; the first
start scales its t by 1.15. The random start (t = 1.549) lies on the outer
flank of a second local minimum of the family, at t = 1.131, and the run
ends there.

Converged FD at χ=6 (4 checks on two U(1) fixtures and one Z4 fixture,
τ = 0): grad_err < 0.2·fd_unc. fd_unc is the largest difference between
neighbouring central differences around the plateau pair, for h from 1e-2
to 1e-6. Dense parity at χ=16: |E − E_dense| = 1.11e-16 against the dense
`ctm_tensor` energy of the returned tensor, and 5.64e-10 against the dense
1x1 C4v optimiser. The dense optimiser starts from the same D=2 start plus
a 1e-3 C4v kick, because its CTM 2-cycles on the exact-U(1) start (above).

D=3, χ=36, Hasik's U(1)-C4v state (`benchmarks/ipeps_c4v_charged_ad.py`):
the first gradient, with its compile, takes 117.9 s; the median later step
takes 10.63 s (perturbed start) and 7.96 s (random start); the peak RSS is
5669 MiB. The FD check in 3 directions at a perturbed state gives
grad_err ≤ 0.79·fd_unc. The tenax energy of Hasik's state differs from his
`.dat` value (tenax minus `.dat`) by 2.35e-11 at χ=36, 2.37e-13 at χ=54
(where tenax keeps 53 states) and −2.32e-14 at χ=72.

The perturbed start (a C4v kick of relative size 0.05 off Hasik's state)
stops at step 60, 8.3e-8 below the tenax energy of Hasik's state. The
random start has not converged after the benchmark's 100 steps (5.42e-8
above it). With `--steps 200` it reaches the default stop at step 185, and
its eager free-layout energy is 1.0742e-6 below the tenax energy of Hasik's
state at χ = 36, 54 and 72. Continued at `gs_grad_norm_tol=1e-7`, the
perturbed end state and the random 200-step end state differ in eager
energy by 7.3e-11 at each of χ = 36, 54 and 72, with the same eager
layouts, and both are 1.080e-6 below the tenax energy of Hasik's state at
every χ (the perturbed one is −0.6646025135693818 at χ=72).
Neither continuation reached |g| < 1e-7. So the default stop (|g| < 1e-5)
ended the perturbed run at step 60, 9.97e-7 above the energy that its own
continuation reached. The tenax C4v subspace has 12 parameters here, as
many as Hasik's elementary tensors; whether the two span the same space was
not checked.

(root-implicit-ad)=
### Path 5: Root Implicit AD (Opt-In; dense 1×1, C4v 1×1 and 2-site checkerboard)

Root implicit differentiation of the CTMRG fixed point, following
Burgelman et al., [arXiv:2607.15030](https://arxiv.org/abs/2607.15030).
Instead of back-propagating the CTM sweep, the environment is
characterised by a system of *characteristic equations* `F(y, p) = 0` in
modified variables, and the gradient comes from the implicit function
theorem:

```
Forward:  A -> CTM fixed point -> root parametrisation y* with F(y*, p) = 0
Backward: solve the adjoint of F -- no SVD or eigh backward anywhere in
          the gradient path
```

**Here, this is an accuracy/stability lever, not a speed one.** The paper
(§VI) times the gradient's linear solve against nested fixed-point
differentiation in three cases.  Implicit differentiation is faster at every
size for C4v CTMRG (§VI.1) and for single-site boundary MPS (§VI.2), both on
the Heisenberg model.  For CTMRG without spatial symmetry on a 2×2 cell
(§VI.3, Fermi–Hubbard, fZ2 × U(1) tensors) the fixed-point method is usually
faster at low and moderate D and chi, and implicit wins only at large D and
chi, with better asymptotic scaling.  The engines here are the §V ones
(asymmetric CTMRG); the §III C4v engine exists
(`_ctm_c4v_root_implicit.py`) but no `ctm_ad_mode` selects it.  The paper
does not time single-site asymmetric CTMRG.  Against our own default
backward, the §V engines are slower at every size measured (the table
below).  The reason to reach for it is #566 and #687:
the block-sparse SVD/eigh VJP compile wall, and the accuracy floor of the
SVD backward on a degenerate discarded spectrum. At `D=3, chi=4` explicit
back-propagation returns **NaN for every entry** — the SVD backward
divides by `s_i^2 - s_j^2` — while this path stays finite and
finite-difference-correct.

**Enable it with:**

```python
config = iPEPSConfig(
    max_bond_dim=2,
    unit_cell="1x1",
    su_init=True,
    gs_num_steps=40,
    gs_optimizer="adam",
    gs_learning_rate=1e-2,
    gs_line_search=False,
    gs_metric_precond=False,          # unsupported here; warns and falls back
    ctm=CTMConfig(chi=6, max_iter=100, conv_tol=1e-10,
                  ctm_ad_mode="root_implicit"),
)
```

**Current scope: dense 1×1 (asymmetric or C4v) and dense 2-site checkerboard cells; block-sparse 1×1.**

- `ctm_ad_mode="root_implicit"` — the dense asymmetric engine. Takes a
  `DenseTensor`; a `SymmetricTensor` is refused and points at the mode
  below.
- `ctm_ad_mode="root_implicit"` with **`gs_c4v=True`** on a 1×1 cell — the
  paper's §III C4v engine (`c4v_root_implicit_energy_and_grad`). The
  optimizer steps the coefficients in the orthonormal C4v basis, as the
  default `gs_c4v` path does, so no update leaves the symmetric subspace;
  the coefficient gradient is the engine's `dE/dA` projected on that basis.
  Dense only. As on every C4v path, a Néel-ordered model needs
  `sublattice_rotate_gate`. Against `ctm_ad_mode="c4v_reference"` on the
  same states (`benchmarks/bench_c4v_root_implicit.py`) it matches finite
  differences to 1e-7 and is 1.0–2.2× faster per gradient at D=2–4,
  χ=8–36; the forward CTM dominates at the larger sizes.

  ```python
  config = iPEPSConfig(
      max_bond_dim=2,
      unit_cell="1x1",
      gs_c4v=True,
      gs_implicit_ad=True,
      gs_num_steps=40,
      gs_line_search=False,
      gs_metric_precond=False,
      ctm=CTMConfig(chi=8, max_iter=200, conv_tol=1e-10,
                    ctm_ad_mode="root_implicit"),
  )
  A_opt, env, E = optimize_gs_ad(sublattice_rotate_gate(heisenberg_gate()),
                                 None, config)
  ```
- `ctm_ad_mode="root_implicit_symmetric"` — the `SymmetricTensor` engine
  (#715 Phase 3), where this path's reason to exist actually pays off:
  #566 and #687 are the block-sparse SVD/eigh VJPs, and there are none
  here. **It needs an explicit `A_init`**, because nothing in the library
  builds a symmetric initial state — `su_init` runs the dense simple update
  and the random fallback builds a dense array — so the charge structure
  you want optimised has to be the one you pass in. A single gradient costs
  ~180 s and 4.8 GB at D=2, χ=4, so budget accordingly.

  The environment returned at the end is converged by the *ordinary*
  forward CTM, which truncates differently: the engine takes per-sector
  SVDs and orders the renormalised bond by charge, the forward CTM takes
  one global SVD and orders by singular value. At finite χ those retain
  different directions, so the reported energy does not equal the last one
  the loop descended — measured 4.7e-04 apart at D=2, χ=4. Both are
  legitimate variational energies of the same `A_opt`.

- **`unit_cell="2site"` is supported on the dense engine** (#894): with
  `ctm_ad_mode="root_implicit"`, `optimize_gs_ad(..., unit_cell="2site")`
  runs the multisite (cell) engine on the 2x2 checkerboard tie
  `a=(0,0)=(1,1)`, `b=(0,1)=(1,0)` — the bipartite square lattice. It
  differentiates the *physical* two-site energy, whose RDMs span adjacent
  cells so the inter-cell bond gauge cancels. (Before #894 this raised
  `NotImplementedError`: the multisite engine then differentiated only a
  one-site observable `tr(ρ₁ₛᵢₜₑ · op)`, and a two-site Hamiltonian gate
  could not be passed as that `op`.) A general `Lattice` (kagome, honeycomb,
  ...) is not a rectangular periodic grid and is refused rather than silently
  optimising the wrong model. `root_implicit_symmetric` stays 1×1 only.
  The cell engine's forward tests convergence element by element, so it
  also fixes the bond gauge inside degenerate and near-degenerate
  singular-value clusters, which a per-column phase pin cannot see
  (#1322). Inside a pair split by `gap`, the SVD fixes the rotation of the
  two vectors only to about `eps * s_max / gap`, so values closer than
  `sqrt(eps) * s_max` count as one cluster. Each sweep rotates its new bond
  gauges onto the input environment inside those clusters, and rotates
  `S` with them, so the rotation is an exact gauge even for a split pair.
  - On the legacy simple-update D=3 Heisenberg state (2-site cell), every
    retained value of every cut is in an exact pair at chi=6 and chi=16.
    Before the fix the energy converged to 1e-16 but the element change
    stayed at 0.5-1.2 after 200 sweeps. Now, at chi=16, the forward
    converges in 95 sweeps to 1.3e-12, the root residual is 1.8e-12, and
    the gradient matches a central finite difference to 4e-10 (h=1e-5).
  - On the rewrite's D=3 state (the default since #1314), the pairs are
    split by 6e-12 to 6.6e-10 of `s_max`. With a cluster width of 1e-12,
    the element change stalled near 6e-8 at chi=16. Now the forward
    converges in 15 sweeps to 1.8e-11, the root residual is 8.6e-11, and
    the gradient matches finite differences to 4e-9 (h=1e-5).

  The final environment that `optimize_gs_ad` returns comes from the
  ordinary forward CTM, which has the same element-wise test. On the
  2-site cell that forward now resolves `forward_gauge="auto"` to
  `"bond_phase"`, as on the default path, not to `"phase"`. With `"phase"`
  it stopped on the plateau bail on the legacy state (a change of 1.05 at
  sweep 43, chi=16).

- **Rejected rather than silently ignored:** `chi_auto_bump`, `chi_ramp`,
  `ctmrg_heuristic_increase_chi`,
  `gs_checkpoint_path`, `cg_gates`, `gs_optimizer="cg"`, `gs_c4v` on the
  2-site cell or with `root_implicit_symmetric` (no engine there projects
  into the C4v basis), and `rel_floor` on any variant but the dense
  asymmetric 1×1 one (only that engine takes a rank-clamp override). These depend on behaviour this path does not have,
  so it refuses them instead of quietly dropping them.
- **Warns and falls back:** `gs_metric_precond` and `gs_line_search`. Both
  are effectively default-on, so refusing them would reject this path's own
  default configuration.

#### Configuration with the rank clamp spelled out

```python
config_root = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(
        chi=6,
        max_iter=100,
        conv_tol=1e-10,
        ctm_ad_mode="root_implicit",
        # Relative clamp on the retained CTM spectrum. None (the default) uses
        # the derived eps**(1/3): the covariant equations depend on S cubically,
        # so a retained direction below that cannot be resolved in working
        # precision and would produce NaN gradients. Raise it only to diagnose
        # a state whose environment is rank-deficient -- clamping past the
        # genuinely-weighted directions breaks the equations rather than
        # regularising them, which the root-residual gate then rejects.
        rel_floor=None,
    ),
    unit_cell="1x1",          # or "2site" for the checkerboard cell (#894)
    gs_num_steps=20,
    gs_optimizer="adam",
)
A_opt, env, E_gs = optimize_gs_ad(gate, None, config_root)  # 1x1 AFM: sublattice_rotate_gate(gate)
```

(measure-gradient-error)=
#### Measuring the gradient error

Root-implicit gradient accuracy is state-dependent and **not** predicted by any
diagnostic the engine reports (#785) — the root residual is anti-correlated
with it, and `usable_rank`, the retained-spectrum ratios and the site tensor's
own conditioning all fail too. Measured across seeds at one conditioning,
gradient error spans 3.4e-06 to 7.7e-03. So measure it once on a
representative state with `measure_gradient_error` before a long run; it costs
a few CTM convergences.

```python
from tenax import measure_gradient_error
from tenax.algorithms._ctm_root_implicit_asym import (
    asym_root_implicit_energy_and_grad,
)

report = measure_gradient_error(
    lambda t: asym_root_implicit_energy_and_grad(t, gate, chi=6)[:2], A_opt
)
print(report.summary())
```

`relative_error` is a measurement only when `is_resolved`. When it is not,
check `fd_divergence`: only a SMALL value means the gradient is accurate to
about `unresolved_bound` (the larger of the two thresholds it is tested
against, so `is_resolved` is exactly `relative_error > unresolved_bound`) —
the good case. A large one means the differences are still moving — the bound
then carries that, so it is honest but wide. NaN means no two steps probed
commensurable directions: the scan is indeterminate, and `unresolved_bound` is
NaN too, because nothing established a floor to report.

#### The rank clamp, and what the residual gate does and does not mean

The covariant equations carry `S^-1` on both corner legs plus the Eq. 73
quartic roots, so their dependence on the retained spectrum is *cubic*: a
direction whose weight is below `eps^(1/3)` relative to the largest cannot
be resolved in float64, and retaining one makes `‖F(y*)‖` explode.
`_rank_capped_spectrum` clamps those directions (#772).

Physical states routinely trip this. A `D=2` simple-update Heisenberg
state has a `usable_rank` of **3 at every chi from 4 to 24** — its
environment simply does not support more — so every production chi
over-provisions and the clamp always fires. Once it does, `y*` cannot
satisfy the equations below the clamp level however long it is polished,
and the residual floor grows as `sqrt(chi - usable_rank)`. The gate
follows that floor and stays strict (`1e-6`) only where the clamp is
inert, i.e. where a well-conditioned state genuinely reaches ~1e-16
(#779).

> **The root residual is not a measure of gradient accuracy.** Measured
> against a converged directional finite difference, it mispredicts in
> both directions: it rejects a simple-update state whose gradient is
> correct to `3.1e-08` and accepts a poorly-conditioned one whose gradient
> is off by `4.4e-05`. What it reports is whether `y*` solves the
> equations. Tracking a real gradient-quality signal is #785.

#### Do not over-provision chi on this path

**Raising `chi` past the number of directions the state's environment
actually supports makes the gradient *worse*.** This inverts the usual
"a larger `chi` is at worst wasted work" intuition, and it is specific to
this path — it follows from the rank clamp above, which is part of the map
being differentiated.

Measured on one state, changing nothing but `chi`:

| | `usable_rank` | gradient error |
|---|---|---|
| `chi=4` | **4 / 4** (clamp inert) | **7.7e-10** |
| `chi=8` | 4 / 8 (clamp fires) | **2.1e-08** |

**27x worse from raising `chi` alone.** The state supports four directions
either way; at `chi=8` the extra four are noise, the clamp fires on them,
and `y*` stops being an exact root. Every full-rank cut measured
differentiates to ~1e-9, and every clamped one to 3e-8 or worse.

Practical consequence: pick `chi` for this path from where the corner
spectrum actually decays, not by the usual "raise it until the energy stops
moving". A χ-scan that looks converged in *energy* can still be losing
gradient accuracy, because the energy is far less sensitive to the clamp
than the gradient is.

Note this does not make clamped runs unusable — the physical simple-update
state is clamped at *every* chi (`usable_rank=3` from 4 to 24) and its
gradient is accurate to 3.1e-08, which drove the 40-step optimization
below. It means the accuracy band widens, and that `usable_rank < chi` is
the only signal available for it (#785).

#### Benchmark

`D=2`, `chi=6`, square-lattice AFM Heisenberg, Adam at `lr=1e-2` from a
simple-update start:

| step | E/site |
|------|--------|
| 1 (SU start) | -0.481981694887 |
| 5 | -0.525497737892 |
| 10 | -0.579427060195 |
| 20 | -0.623884726814 |
| 30 | -0.636958101476 |
| 40 | **-0.642224027865** |

Monotone at every step, and above the exact ground state (-0.669437) as a
`D=2` state must be.

**Cross-check against explicit AD**, same start, same 40 Adam steps:

| path | E/site | wall-clock |
|------|--------|------------|
| root implicit | -0.642224022008 | 926.4 s |
| explicit AD (Path 1) | -0.643015471158 | 14.8 s |
| difference | 7.9e-04 | **63x slower** |

The two land 7.9e-04 apart, and explicit AD is still descending at
`dE = 2.4e-04` per step at step 40 — so that gap is roughly three steps of
remaining progress, not a disagreement between the gradients.

The 63x is the point to take seriously, and it is not a defect to be tuned
away: it fits the paper's §VI.3, where asymmetric CTMRG wins only at large D
and chi. **Do not choose this path for speed.** Choose it when explicit back-propagation cannot produce a
gradient at all — at `D=3, chi=4` it returns NaN for every entry while this
path is finite and finite-difference-correct — or to avoid the block-sparse
SVD/eigh VJP compile wall (#566, #687).

**Against the default implicit backward** (Path 2), measured 2026-12-30 with
`benchmarks/bench_root_implicit_ad.py`: Heisenberg, the same simple-update
start (200 × 0.05) and the same optimizer for both modes (L-BFGS, no line
search, no metric preconditioner, since this path runs neither), CTM
`conv_tol=1e-8`, CPU, 12 cores.  "Per step" is the steady cost of one L-BFGS
step, with compilation, the simple update and the first CTM taken out.

| cell | D, chi | default per step | root implicit per step | ratio | peak RSS (default / root) |
|------|--------|------------------|------------------------|-------|---------------------------|
| 1×1 | 2, 8 | 0.24 s | 6.4 s | 26× | 1.2 / 2.4 GB |
| 1×1 | 2, 16 | 0.67 s | 7.9 s | 12× | 1.4 / 2.5 GB |
| 1×1 | 3, 16 | 1.87 s | 6.6 s | 3.5× | 1.8 / 3.0 GB |
| 2-site | 2, 8 | 0.24 s | 35.5 s | 145× | 1.8 / 5.4 GB |
| 2-site | 3, 16 | 11.0 s | 58.3 s on 6 cores (#1322) | — | 2.4 / 6.9 GB |

After 11 steps the two modes reach the same energy: −0.66023109 at D=2 on
both cells, and 1.2e-5 apart at D=3 on 1×1.  The 2-site D=3 root-implicit
row was measured after the #1322 fix, on 6 cores rather than 12 and from
the legacy simple-update start (before #1314), so its ratio is not given;
it reached −0.66034718 after 11 steps.  On 1×1 the root-implicit step
cost is nearly flat in D and chi here (6.4 to 7.9 s), so the ratio falls as
the default path's cost grows; where they cross is not measured.  At D=2,
chi=16 on the 2-site cell neither mode ran: both forward CTMs stopped just
above `conv_tol` (`CTMNotConvergedError`).  Run one case with:

```
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/bench_root_implicit_ad.py \
  --mode root_implicit --unit-cell 1x1 --size large --steps 10 --out OUT.json
```

**The C4v engine** (§III, `_ctm_c4v_root_implicit.c4v_root_implicit_energy_and_grad`;
no `ctm_ad_mode` selects it) against the `"c4v_reference"` backward, measured
2026-12-30 with `benchmarks/bench_c4v_root_implicit.py`: one energy and
gradient on the same C4v state (a few `c4v_reference` L-BFGS steps from a
fixed random start; at D=4 the optimized D=3 state embedded with 1e-2 noise,
because the reference adjoint returned a NaN residual while building it), the
rotated Heisenberg gate, forward `conv_tol=1e-10`, CPU, 12 cores.  "Error" is
the relative error of `g · v` against a central difference (h=1e-4) along one
fixed C4v direction `v`.

| D | chi | root C4v | `c4v_reference` | speed-up | root error | reference error |
|---|-----|----------|-----------------|----------|------------|-----------------|
| 2 | 8 | 0.17 s | 0.36 s | 2.2× | 1.0e-7 | 2.0 |
| 2 | 16 | 0.19 s | 0.43 s | 2.2× | 1.1e-7 | 2.0 |
| 2 | 32 | 0.42 s | 0.53 s | 1.3× | 1.1e-7 | 9.3e-3 |
| 3 | 9 | 0.42 s | 0.59 s | 1.4× | 1.0e-7 | 6.8e-3 |
| 3 | 18 | 0.64 s | 0.83 s | 1.3× | 1.1e-7 | 5.0e-2 |
| 3 | 36 | 1.66 s | 1.64 s | 1.0× | 3.8e-7 | 9.3e-4 |
| 4 | 16 | 1.33 s | 1.20 s | 0.9× | 9.0e-9 | 1.4e-1 |
| 4 | 32 | 5.50 s | 5.44 s | 1.0× | 6.4e-8 | 1.5e-1 |

The times include the forward CTM, which dominates at the larger sizes, so
the two are level there (run to run, a ratio moved by about 10%).  Peak RSS
is 5–15% lower on the root path.  The energies agree to 2e-11.  The C4v
engine's gradient is FD-accurate at every size; the `c4v_reference`
gradient is not (a factor of 3 at D=2, chi=8 and 16, with its own forward
and with or without damping, BiCGStab or GMRES, at `adjoint_tol=1e-10`; #1324).

## Seeded symmetric 2-site runs: the layout re-check

A 2-site run seeded with `envs_init` (for example from
`symmetric_layout_seed`, see {doc}`ctm`) keeps the seed's chi sector layout
inside each optimizer step: the traced projector cannot change it, and the line
search needs one fixed function of the step length.  Between steps the layout
is re-checked:

- `gs_layout_recheck` (default `True`) — at the start of every optimizer step
  after the first, run one warm, layout-adapting CTM call at the current
  tensors.  After a resume (`gs_resume=True`) the first resumed step is
  re-checked too, because its tensors were updated after the checkpointed
  evaluation.  A change is acted on only when that call converged *and*
  certified its layout as a global top-chi cut.  On a change, the step is
  evaluated on the new layout, and the optimizer state is cleared: the
  metric L-BFGS / CG history, a fresh `init` for any optax optimizer (L-BFGS
  or Adam), best-energy tracking, and the line-search reuse.  `False` keeps
  the seed's layout for the whole run.
- `gs_layout_tie_rtol` (default `1e-8`) — the re-check's hysteresis margin,
  relative to the largest singular value at the cut: a dropped value at most
  this much above a kept one is a tie, and the layout is kept.  Measured on the
  D=2 U(1) XXZ point: partner noise up to 1.5e-15, closest real gap 5.6e-5.
  Must be finite and `>= 0`.

The re-check is skipped for a dense seed (no chi layout).  With `return_history=True`, `history["layout_changes"]` lists the steps
where the layout changed, and `history["layout_recheck_uncertified"]` the
steps where a re-check found a different layout but did not certify it (not
acted on).  A layout that recurs during a run raises a `RuntimeWarning`: the
re-check is flip-flopping between layouts.

Known limit: the re-check fixes a stale layout, not a too-small chi.  On the
D=2 U(1) XXZ Δ=0.3 point at chi=8, the optimizer still follows the chi=8
truncation bias below the variational bound; the converged chi=12 energy is
higher by 7.6e-4 at step 17 and by 1.0e-2 at step 27.

## Configuration recipes

The configurations below, one per path, in one script. Each runs on the
square-lattice Heisenberg gate; `examples/heisenberg_ipeps_ad.py` compares
random vs simple-update initialization, and
`examples/heisenberg_ipeps_excitations.py` optimizes the D=2 state with the
recommended configuration and computes its spectrum and spectral weights at
X, (0, pi) and M with `compute_spectrum`. The root-implicit configuration is
under {ref}`root-implicit-ad`.

```python
import jax.numpy as jnp
from tenax import (
    iPEPSConfig,
    CTMConfig,
    optimize_gs_ad,
    optimize_gs_ad_chi_schedule,
    sublattice_rotate_gate,
)

# Build a 2-site Heisenberg gate
Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])
gate = jnp.einsum("ij,kl->ikjl", Sz, Sz) + 0.5 * (
    jnp.einsum("ij,kl->ikjl", Sp, Sm) + jnp.einsum("ij,kl->ikjl", Sm, Sp)
)
# A 1x1 ansatz puts the same tensor on both sublattices, so the Neel state
# needs the sublattice-rotated gate.  With the plain gate the 1x1 runs below
# optimize the ferromagnet (E ~ +0.497 after 8 steps vs -0.6602 rotated).
gate_1x1 = sublattice_rotate_gate(gate)

# Explicit-AD configuration: L-BFGS + explicit AD + QR projectors.
# Leave forward_gauge at "auto": ctm_energy_explicit applies no forward
# gauge, so the sweeps are ungauged and any other value raises (#1074).
# (On implicit AD "auto" runs "bond_phase", #841.)  Reaches E=-0.6628 at D=2, chi=16, below the
# converged D=2, chi=16 C4v optimum of -0.660231 (the recommended
# configuration above, 2026-10-30) and the unconstrained 1x1 optimum of
# -0.6625143 (#1072), so not a converged variational energy.
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(
        chi=16,
        max_iter=80,
        projector_method="qr",  # recommended projector for explicit AD
        # Explicit AD's "auto" freezes the 2x2 projectors; let them flow.
        # (On implicit AD "auto" already resolves to "flow", #1028.)
        projector_backward="flow",
    ),
    gs_implicit_ad=False,  # opt into explicit AD (the default is implicit)
    gs_projector_method="qr",
    gs_optimizer="lbfgs",  # L-BFGS with Hager-Zhang line search
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,  # metric preconditioning (Rader et al.)
    gs_c4v=True,  # C4v basis parameterization
    su_init=True,
)
A_opt, env, E_gs = optimize_gs_ad(gate_1x1, None, config)
print(f"Ground-state energy: {E_gs:.6f}")

# Chi-ramping schedule: progressively increase chi for faster convergence.
# Each entry is (chi, num_steps) — run `num_steps` AD steps at logical χ=chi.
# Internally the schedule runs as a single `optimize_gs_ad` call with envs
# padded to max(chi) from step 1, so the JIT-compiled CTM / energy / backward
# kernels never see a shape change (issue #453).
chi_schedule = [(4, 30), (8, 30), (16, 20)]
A_opt, env, E_gs = optimize_gs_ad_chi_schedule(gate_1x1, None, config, chi_schedule)

# 2-site shared-tensor C4v AD for antiferromagnets (Neel order)
# A single C4v-parameterized tensor is optimized; B is derived from A via
# sublattice rotation B = e^{i pi sigma^y/2} on the physical leg.  This
# ties the two sublattices together and avoids the A/B drift that makes
# the unconstrained 2-site AD path unstable.  Spin-1/2 (d=2) only.
config_2site = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=100, min_iter=50),
    gs_optimizer="lbfgs",
    gs_explicit_ad_steps=10,
    gs_explicit_ad_warmup=2,
    gs_num_steps=50,
    gs_line_search=True,
    unit_cell="2site",
    gs_c4v=True,
    su_init=True,
    num_imaginary_steps=100,
    dt=0.05,
)
(A_opt, B_opt), (env_A, env_B), E_gs = optimize_gs_ad(gate, None, config_2site)

# SVD (Fishman) projectors — alternative to eigh and QR
config_svd = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=50, projector_method="svd"),
    gs_num_steps=200,
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
)
A_opt, env, E_gs = optimize_gs_ad(gate_1x1, None, config_svd)

# Opt-in reference-mode dense C4v mode (Francuz et al., App. C-F)
config_reference = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(
        chi=16,
        max_iter=80,
        projector_method="eigh",
        ctm_ad_mode="c4v_reference",
        adjoint_solver="bicgstab",
        adjoint_maxiter=50,
        adjoint_tol=1e-8,
    ),
    gs_implicit_ad=True,
    gs_c4v=True,
    unit_cell="1x1",
    gs_num_steps=100,
    gs_optimizer="adam",
)
A_opt, env, E_gs = optimize_gs_ad(gate_1x1, None, config_reference)
```

The explicit-AD configuration reaches E=-0.6628 at D=2, chi=16, below the
converged D=2, chi=16 C4v optimum of -0.660231 and the unconstrained 1x1
optimum of -0.6625143 (#1072). The chi-ramping schedule runs internally as a single
`optimize_gs_ad` call with envs padded to `max(chi)` from step 1, so the
JIT-compiled CTM / energy / backward kernels never see a shape change
(issue #453). For excitations, run `compute_spectrum` on a converged ground
state; see {doc}`ad_excitations`.

## Forward Gauge Mode Matrix

Tenax supports five concrete ``forward_gauge`` modes plus the ``"auto"``
default, which resolves per path (``ipeps_config.resolve_forward_gauge``).
Their intended use is summarized below:

| Mode | Explicit AD (Path 1) | Implicit AD (Path 2, VJP) | Notes |
|------|----------------------|----------------------------|-------|
| ``"auto"`` (default) | Accepted; the explicit energy and its forwards apply no forward gauge (#1074) | Runs ``"bond_phase"``; resolves to ``"phase"`` with ``chi_ramp`` or ``ctm_ad_mode`` | Resolved silently at the path entry; never reaches a CTM. The legacy ``ad_utils`` paths run ``"phase"``. |
| ``"phase"`` | Refused (`NotImplementedError`): no gauge is applied here (#1074) | Accepted (explicit opt-out of the bond gauge) | Cheapest gauge fix; Frobenius + differentiable phase fix. Works for 1-site and 2-site. |
| ``"bond_phase"`` | Refused (`NotImplementedError`) | **Accepted (what ``"auto"`` runs)**, #841 | ``"phase"`` plus one sign/phase per chi index of every bond family, aligned to the previous env. Exact gauge transform. Removes the per-bond-index Z2 sign cycle that keeps ``"phase"`` from an element-wise fixed point (D=3 fermionic t-V, chi=12: stationarity residual 0.805 → ~5e-9). Not with ``chi_ramp`` or ``ctm_ad_mode`` set (those engines own their CTM); explicit AD refuses it too. Charge sectors are grouped by block structure, not values: a bond whose stored blocks are numerically disconnected (exact zeros from rank deficiency) is only partly aligned, and the #841 stationarity guard then warns. |
| ``"qr"`` | Refused (`NotImplementedError`, #1074) | Refused (`ValueError`) | Forward-only CTM, notebooks, diagnostics. |
| ``"sigma"`` | Refused (`NotImplementedError`, #1074) | Refused (`ValueError`) | Power iteration (30 steps) per sweep. |
| ``"none"`` | Refused (`NotImplementedError`, #1074) | Refused (`ValueError`) | Legacy ``ad_utils`` paths: isolates gauge-fix cost from projector cost. |

The Path 2 column is a hard gate, not a preference: `validate_ctm_for_implicit_ad`
accepts `forward_gauge="phase"` or `"bond_phase"` and nothing else, and it narrows by neither
`chi` nor unit cell — so the older "at large chi (1-site only)" qualifier on
the `sigma` row described a configuration that never ran (#808).

**No silent gauge promotion**: only the ``"auto"`` default is resolved.
On implicit AD ``optimize_gs_ad`` passes an explicit ``ctm.forward_gauge``
through unchanged; explicit AD
refuses every value but ``"auto"`` (#1074); and an explicit ``"bond_phase"``
on any other path that cannot honour it raises.  This was
previously achieved through an auto-promotion of ``"qr"`` → ``"phase"``;
the promotion was removed in PR #343 in favor of a static ``"phase"``
default, which ``"auto"`` replaced once ``"bond_phase"`` (#841) became the
implicit path's best gauge while other paths cannot take it.

The legacy GMRES backward (``ad_backward_method="gmres"``, now deprecated
with no effect) is tracked as an open gap — see issue #292 and the
``xfail``-marked regression test in ``tests/test_ad_utils.py``. No entry
point runs it.

## Critical Components

### 1. Phase Gauge Fixing (implicit AD and the legacy ``ad_utils`` paths; not applied by ``optimize_gs_ad``'s explicit-AD energy, #1074)

The phase gauge fix is two differentiable steps applied to every
corner and edge after each CTM sweep:

1. **Frobenius normalization** — divides each tensor by its Frobenius norm
   so that absorbed-layer singular values cannot exponentially grow or
   shrink across sweeps.
2. **Global phase fix** — picks the first sufficiently large element of
   each tensor and rotates the global U(1) phase so that this element is
   real-positive (variPEPS ``_post_process_CTM_tensors`` convention).

Together they remove the dominant gauge ambiguity at negligible cost —
no power iteration, no eigensolve, fully differentiable.

### 2. Sigma Gauge Fixing (legacy ``ad_utils`` explicit-AD paths only; not applied by ``optimize_gs_ad``, #1074)

Sigma gauge aligns each iteration's environment to the previous one using
transfer matrix eigenvectors, making element-wise convergence monotonic.

**It is not available on the implicit-diff path.** This section used to say the
opposite — "required for the implicit-diff backward" — and that was stale:
`validate_ctm_for_implicit_ad` accepts `forward_gauge="phase"` /
`"bond_phase"` (and the `"auto"` default that resolves to one of them) and
raises `ValueError` for every other value, `"sigma"` included (#808). What the implicit
backward actually needs from the forward pass is element-wise convergence to a
well-conditioned fixed point, and phase gauge delivers that at a fraction of the
cost — no power iteration, no eigensolve.

**Implementation**: Power iteration (30 iterations) computes the leading
eigenvector of the double-layer transfer matrix. This is fully
JAX-differentiable, unlike `jnp.linalg.eig`.

**Sweep mutation fix (PR #291)**: The multisite CTM sweep used to mutate
the environment dict in-place. A shallow copy (`envs = dict(envs)`) at
the start of each sweep ensures callers that saved a reference to the
input dict (for sigma gauge comparison) still see the pre-sweep
environments. Before this fix, sigma gauge in the Python convergence
loop silently degenerated into a no-op.

### 3. Projector Methods

**qr** (recommended for explicit AD): QR-factored small eigenproblem. Best
benchmarked energy at D=2 with the phase gauge and scales cleanly to
chi=64+. Fails for AD **without** a gauge fix (phase or sigma).

**eigh**: Forms density matrix ρ = C1g·C1g† + C4g·C4g† and eigendecomposes.
Best energy with sigma gauge; slower than qr for large chi. Block-sparse
path available for SymmetricTensor.

**svd** (Fishman): Cross-product M = C1g†·C4g, SVD, projector P = C4g·V·S^{-1/2}.
Works with sigma gauge (E=-0.6624). The S^{-1/2} weighting is differentiable
(no stop_gradient), allowing gradient flow through singular values.

### 4. SVD Projector: Two-Projector Fishman

The two-projector Fishman formulation (arXiv:2502.10298) computes a
bi-orthogonal pair:

- P_1 = C4g·V·S^{-1/2} (applied to C1g side)
- P_2 = C1g·U·S^{-1/2} (applied to C4g side)

satisfying P_1†·P_2 = I. Both corners get clean projections (S^{1/2}·U†
and S^{1/2}·V†), and gradients flow through all SVD factors (U, S, V).

For eigh/qr projectors, P_1 = P_2 = P (standard isometric projector).

This matches the variPEPS and YASTN implementations. The remaining
differences are in numerical conditioning: variPEPS uses 2×2 enlarged
corners with Fishman low-rank pre-truncation; YASTN uses QR pre-factoring
of half-corners; Tenax uses neither (QR backward is unstable for
rank-deficient matrices during AD).

### 5. L-BFGS + Hager-Zhang Line Search

Second-order optimization with approximate Wolfe conditions. Metric
preconditioning (Rader et al., arxiv:2511.09546) uses the environment metric
tensor as a natural gradient preconditioner.

The L-BFGS loops that `optimize_gs_ad` runs itself keep a curvature pair
(s, y) when s·y > 1e-8 |s||y|: the angle of s and y decides, not their size.
These are the dense 1x1, 2-site and multisite loops with
`gs_metric_precond=True` (the default), and the charged C4v loop (Path 4b).
With `gs_metric_precond=False`, optax's `scale_by_lbfgs` keeps its own pairs.

The dense loops used an absolute floor, s·y > 1e-10, before. Measured at D=2
Heisenberg, χ=16 with `gs_grad_norm_tol=1e-7`, that floor dropped every pair
below |g| ≈ 8e-6, all with s·y > 0 and cos(s, y) = 0.26–0.99. With the
relative rule the smallest |g| fell 1.4× (1x1 with C4v) and 5.7× (2-site
with C4v), at the same energy (within 6e-12). At the default
`gs_grad_norm_tol=1e-5` the two rules took the same decision at every pair,
at D=2 (1x1 with C4v, 1x1 with the metric H0, 2-site with C4v) and at D=3
(both 1x1 configurations). The multisite loop was not measured.

### 6. C4v Symmetry Enforcement

For the square lattice with C4v-symmetric Hamiltonians, enforcing C4v symmetry
on the site tensor reduces the parameter space from D²d to ~D²d/8, improving
optimization stability and speed.

## Known Limitations

1. **Legacy GMRES implicit backward**: the ``ad_utils`` backward that
   ``ad_backward_method="gmres"`` selected is documented unstable (spectral
   radius > 1 without tight sigma-gauge alignment), and its regression test
   is marked ``xfail`` in ``tests/test_ad_utils.py`` (#292). No entry point
   runs it, and ``ad_backward_method`` is deprecated with no effect.

2. **``forward_gauge="none"``**: The ``"none"`` gauge is honored
   end-to-end as a benchmark / diagnostic mode. It skips all gauge
   fixing in the CTM loop.

3. **2-site explicit AD**: Like the 1-site path, it applies no forward
   gauge and refuses any value but ``"auto"`` (#1074). For antiferromagnetic
   models, prefer the 2-site **shared-tensor C4v path** (Path 3) over
   the unconstrained 2-site optimizer, which is known to drift apart
   and produce unphysical energies. The unconstrained path emits an
   ``experimental`` warning on entry.

4. **SymmetricTensor**: Block-sparse tensors fall back to the Python loop
   (not JIT-traceable). Both phase and sigma gauge work on this path, but
   with dense fallbacks for gauge fixing.

5. **Sigma gauge cost**: ~40% overhead from power iteration per sweep.
   ``optimize_gs_ad`` refuses it on both paths (#808, #1074); only the
   legacy ``ad_utils`` paths and direct ``ctm_energy_implicit`` calls apply
   it.  It is kept because it is still correct and because it gives the
   exact transfer-matrix alignment when you want that specifically.

6. **Root implicit AD has no gradient-quality signal**: the root residual
   it reports says whether `y*` solves the characteristic equations, and
   that is measurably *not* the same as whether the gradient is accurate —
   it mispredicts in both directions (see Path 5). `usable_rank` does not
   separate the cases either. Gradient accuracy on this path has to be
   established by finite differences — `measure_gradient_error` runs that
   scan (see {ref}`measure-gradient-error`) — not by anything the engine
   reports at run time. Tracked by issue #785.

## Unconverged CTM forwards (`on_unconverged`)

The implicit gradient is only valid at a CTM fixed point, and an energy from
an unconverged environment can even fall below the variational bound (#1059,
#1060). So by default (`CTMConfig(on_unconverged="raise")`) `optimize_gs_ad`
acts on every forward's `converged` flag:

- **Gradient forward:** raises `CTMNotConvergedError`. The optimizer resets to
  the best params and restores the best environment if it is certified
  converged there, or writes `ckpt.last.pkl` and re-raises when it cannot
  recover.
- **Warm-start cache:** an unconverged environment is never cached, except on
  a cold start when nothing is cached yet.
- **Line search:** an unconverged φ trial returns `+inf` and is rejected; an
  unconverged dφ (Hager–Zhang) trial ends that line search, keeping the best
  converged φ point found so far.
- **Final energy:** a fresh evaluation first; if it does not converge, the
  energy comes from a warm environment certified converged at exactly those
  params, and `history["final_env_source"]` records which.

`CTMConfig(on_unconverged="warn")` keeps the old control flow and emits
`CTMNotConvergedWarning` instead.  Inside one `optimize_gs_ad` run it emits
at most one warning per check site (gradient, warm-start cache, line search,
final energy) and optimizer step (#1083); a step's further unconverged
forwards at that site are counted, not shown.  The next warning that is shown
says how many similar ones were suppressed, a run that ends with suppressed
warnings still pending logs the count at INFO level, and
`history["ctm_warnings_suppressed"]` (with `return_history=True`) holds the
run's total.  The final best-point and last-iterate evaluations are counted
separately.  Calls outside `optimize_gs_ad`, and `on_unconverged="raise"`, are
unchanged.

**Stationarity gate (`stationarity_tol`, opt-in, #1080).** The loop's
`converged` verdict does not certify an element-wise fixed point: `"sv"`
certifies the corner spectra only, and `"elementwise"` can stop on a dip of a
bond-sign limit cycle (#841). A forward can then report `converged=True`
with a stationarity residual of about 0.7, and its implicit gradient is not
valid. The residual is the sup-norm change of the environment under one more
gauged CTM step; it is recorded each step in `history["ctm_stationarity"]`.
`CTMConfig(stationarity_tol=t)` treats a converged forward whose residual is
above `t`, or NaN, as unconverged: it goes to `on_unconverged` as above, and
the message names the residual and `t`. The default `None` keeps the gate
off, because the residual depends on the gauge (#841, #983) and no threshold
is calibrated yet. For scale, the #841 warning uses `max(100 * conv_tol,
1e-8)`. The gate acts where the residual is measured: the fused implicit-AD
gradient forward and Hager–Zhang dφ probes of `optimize_gs_ad` (1x1, 2-site,
multisite) and the PESS optimizers. Explicit AD and the root-implicit engines
do not measure it, so the gate does not act there.

**Coverage.** All of this applies to the fused-CTM implicit-AD optimizers for
`unit_cell="1x1"` and `"2site"`, and for multisite `Lattice` unit cells
(#1228, #1244). All three write `ckpt.last.pkl` before a re-raise when
`gs_checkpoint_path` is set; multisite does so since #1245. A multisite
resume is refused if the lattice's site order, bonds or neighbour map
changed, because the saved per-site tensors and environments follow that
order. With explicit AD (`gs_implicit_ad=False`)
the fused gradient forward is checked as well (#1084), on the residual of its
last differentiated sweep; see Path 1 for its converged warmup. Where a forward is
not checked, the optimizer continues on an unconverged forward without raising
or warning.

**Root-implicit engines** (`ctm_ad_mode="root_implicit"` on `"1x1"`, with or
without `gs_c4v`, and on `"2site"`, and `"root_implicit_symmetric"`) check two
forwards (#1084): each step's gradient forward, which the engine runs itself,
and the CTM behind the final energy. The gradient forward is checked before
the engine's root-residual gate. Its convergence measure is the largest
element-wise change of the normalised environment over the last sweep, not
the corner singular values, and the message names it as such; the C4v engine
is the exception, and reports the change of the normalised corner singular
values. These engines have no rollback,
line search or warm-start cache, and they refuse `gs_checkpoint_path`, so under
`"raise"` an unconverged forward stops the run with `CTMNotConvergedError` and
leaves no checkpoint.

## Stall recovery (`gs_stall_recovery`)

When the L-BFGS / CG line search fails to make progress, the optimizer
runs a stall-recovery routine. Two modes are supported on the standard
1-site, 2-site and multisite dispatchers. The ``ctm_ad_mode`` engines
(``"c4v_reference"``, ``"root_implicit"``, ``"root_implicit_symmetric"``)
have no stall recovery: they skip a failed step and continue, and ignore
``gs_stall_recovery`` whether it is set or not.

- ``"reset"`` (default on every unit cell) — roll back to
  ``best_params``, clear the L-BFGS ``(s, y)`` history and the CG beta
  state, so the next iteration is a plain (preconditioned) steepest
  descent step from the best iterate; after ``gs_stall_recovery_retries``
  consecutive resets the optimizer returns the best state. This is what
  variPEPS does.
- ``"noise"`` (legacy) — inject a ``gs_noise_amplitude`` (default 10 %)
  Frobenius perturbation on the *current* params and reset the L-BFGS
  history, with no rollback. It was the 1-site default until v0.9.0, to
  break the C4v run off an SU-init plateau with gradient norms ~1e-10;
  that plateau no longer reproduces (the SU start has |g| = 0.30 at D=2
  and 0.54 at D=3). Near a settled energy the kick is destructive: on
  D=3 χ=16 Heisenberg it took a 1x1 run from E=-0.66819 to -0.033, after
  which the CTM adjoint diverged, and a 1x1 C4v run from -0.6668 to
  -0.50. On 2-site it was retired earlier for the same reason (#298,
  #520).

Leaving ``gs_stall_recovery=None`` (the default) selects ``"reset"``. An
explicit user setting is never overridden.

For extra safety on 2-site runs, set ``gs_energy_floor`` to a value a
bit below the expected variational minimum (e.g. ``2 * E_literature``).
Any in-loop candidate energy at or below the floor is rejected as a
non-variational CTM artifact — this catches pathological "best"
states arising from the ``_rdm2x1_tensor_2site`` trace-normalization
at near-zero trace. The check is off by default
(``gs_energy_floor=None``).

## Why a run stopped (`history["stop_reason"]`)

With `return_history=True`, `history["stop_reason"]` names the exit that
ended the optimizer loop (#1220). Before it, only the verbose log said why:
a run that spent a recovery budget and a run that used all its steps both
return `converged=False`.

| `stop_reason` | The loop ended because | Optimizers |
|---|---|---|
| `"converged"` | the `gs_conv_criterion` test passed | all |
| `"max_steps"` | it ran all `gs_num_steps` steps (also `gs_num_steps=0`) | all |
| `"stall_budget"` | failed line searches spent `gs_stall_recovery_retries` | 1-site, 2-site, multisite, charged C4v |
| `"ctm_error_budget"` | refused gradients (an adjoint residual above `adjoint_residual_ceiling`, #1004) spent the same budget | 1-site, 2-site, multisite |
| `"energy_rise_budget"` | `gs_reject_energy_rise` rejects spent the same budget | 1-site, 2-site, multisite |
| `"ctm_fold"` | `gs_fold_patience` Hager-Zhang line searches in a row ended unconverged after probes whose CTM was rejected: a CTM fold, raise chi (#1219) | 1-site, 2-site, multisite |
| `"chi_ceiling_bailout"` | chi stayed at `chi_max` for `gs_chi_ceiling_bailout` steps | 2-site |

"All" is the 1-site, 2-site and multisite optimizers (C4v or not, implicit
or explicit AD), the charged C4v path (Path 4b) and the root-implicit
engines (Path 5). The reference-mode dense C4v path (Path 4) refuses
`return_history`.

- A run that raises (for example `CTMNotConvergedError` with no retry
  left) returns no history.
- A chi stage that converges under `gs_chi_schedule_steps` moves to the
  next stage. That is not an exit.
- `stop_reason` names the exit; `converged` says whether to trust the
  result. On the root-implicit engines, a run whose test passed after a
  step with a masked (non-finite) gradient has `stop_reason="converged"`
  and `converged=False` (#792).

## Known open problems

- **2-site L-BFGS convergence gap at χ=8** — The 2-site AD path with
  L-BFGS + Hager-Zhang + metric precond + SU init reaches only
  ``E/site ≈ -0.56`` at D=2 χ=8 in 20 steps, vs. the ≈-0.65 literature
  value documented in issue #298's trajectory study. The gap is not
  a stall-recovery problem (the reset branch never fires on this
  trajectory); root cause is under investigation. Tracked by issue
  #299.

## References

- Francuz, Schuch, Vanhecke, *PRR* **7**, 013237 (2025) — Stable AD through CTM
- Rader et al., arXiv:2511.09546 (2025) — Metric preconditioning
- Zhang, Yang, Corboz, arXiv:2505.00494 (2025) — Chi-ramping schedule
- Naumann et al., arXiv:2502.10298 (2025) — Split CTMRG with two-projector formulation
- Fishman et al., *PRB* **98**, 235148 (2018) — SVD (Fishman) projectors
