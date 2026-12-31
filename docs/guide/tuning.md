# Tuning guide

This page is a cross-cutting reference for the most-tuned parameters in
Tenax, grouped by *what you are trying to do* rather than by which
dataclass a field lives on.

A **machine-readable registry** of these parameters lives at
`src/tenax/tuning/registry.py`. Future autotuning / hyperparameter-search
tooling should consume `tenax.tuning.all_params()` rather than re-parsing
this page.

```python
from tenax.tuning import all_params, params_by_category, TuningCategory

for p in params_by_category(TuningCategory.ACCURACY):
    print(p.fully_qualified_name(), p.default, p.hint.range)
```

> **Authoritative defaults** live in the dataclasses
> (`tenax.algorithms.ipeps_config.CTMConfig`,
> `tenax.algorithms.ipeps_config.iPEPSConfig`, etc.). This page and the
> registry mirror them — if you see a mismatch, the dataclass wins.

---

## Quick-reference: what to tune first

| Goal | First knob | Then | Last resort |
|---|---|---|---|
| Energy not converging | `CTMConfig.chi` ↑ | `iPEPSConfig.gs_num_steps` ↑ | `gs_optimizer` → `lbfgs` |
| AD forward is slow | `CTMConfig.chi_ramp` | loosen `conv_tol` | reduce `chi` |
| AD backward `Krylov failed to converge` | `adjoint_tikhonov` → `1e-4` | `adjoint_maxiter` ↑ | loosen `adjoint_tol` |
| L-BFGS stalls at a plateau | `gs_stall_recovery="reset"` | `su_init=False` | `gs_metric_precond=False` |
| NaN during optimization | `projector_backward="lorentzian"` | `forward_gauge="phase"` | check for degenerate singular values |
| Benchmark for paper | `gs_num_steps ≥ 2000` | `adjoint_tikhonov=0` | tighten `conv_tol` to `1e-10` |

---

## Accuracy knobs

The two knobs that dominate everything else are `CTMConfig.chi` and
`iPEPSConfig.gs_num_steps`. Tune them first; everything else is
secondary.

### `CTMConfig.chi` — CTM environment bond dimension

- **Default:** `20`
- **Scale:** log₂ (typical values 4, 8, 16, 32, 64)
- **Cost:** `O(chi⁶)` runtime per CTM sweep, `O(chi⁴)` memory
- **When to raise:** the ground-state energy still changes as you
  increase `chi`. For D≤3 square iPEPS, `chi ∈ [16, 32]` is usually
  enough. Kagome or D>3 typically need `chi ≥ 64`.
- **C4v at D=3:** `chi=16` is not enough (#1219). The `chi=16` CTM fixed
  point ends a short way along the descent direction, and the line search
  parks there: the run stalled 3.6e-4 above the unconstrained optimum
  (`chi=64` scan). With `chi=16, chi_max=32,
  ctmrg_heuristic_increase_chi=True` the same run reached `chi=32` at step
  24 and did not stall (200 steps, 68 min on 12 CPU cores, not yet
  converged). Set `max_iter` above 60: a cold `chi=32` CTM did not converge
  in 60 sweeps.
- **When *not* to raise:** doubling `chi` is roughly 64× slower. Pin
  `chi` and tune optimizer knobs first.

### `CTMConfig.max_iter` + `CTMConfig.conv_tol`

Convergence budget for a single CTM sweep-loop.

- **Defaults:** `max_iter=100`, `conv_tol=1e-8`
- Raise `max_iter` to 200–500 when `conv_tol` is tight (1e-10) near
  criticality.
- **Schedule trick:** use `iPEPSConfig.gs_ctm_conv_tol_schedule` to
  ramp `conv_tol` from loose → tight during AD optimization:
  ```python
  iPEPSConfig(
      gs_ctm_conv_tol_schedule=[(0.0, 1e-5), (0.5, 1e-7), (0.8, 1e-9)],
      ...,
  )
  ```
  Saves 10–30% runtime on long runs with no accuracy loss.

---

## Stability knobs (AD paths)

The iPEPS AD paths are sensitive to gauge choices and to near-singular
linear systems in the backward pass. These knobs don't affect forward
accuracy but *do* determine whether the backward pass produces finite,
well-conditioned gradients.

See `docs/guide/algorithms/ipeps_ad_paths.md` for the full matrix of
which AD path pairs with which gauge.

### `CTMConfig.forward_gauge`

Values: `"auto"` (default), `"phase"`, `"bond_phase"`, `"qr"`, `"sigma"`,
`"none"`

- `"auto"`: resolves per path — `"bond_phase"` on the fused implicit-AD
  path (no `chi_ramp`, `ctm_ad_mode=None`), `"phase"` everywhere else.
- `"phase"`: variPEPS-style Frobenius normalization + phase fix per
  absorption, applied on the implicit-AD path (1-site and 2-site) and by
  the legacy `ad_utils` paths; set it explicitly to opt the implicit path
  out of the bond gauge.  Under `optimize_gs_ad` the explicit-AD and split
  energies apply no forward gauge; explicit AD refuses it (#1074).
- `"bond_phase"`: `"phase"` plus a per-chi-index sign/phase aligned to
  the previous environment (#841).  Implicit AD only.
- `"qr"`: legacy QR gauge.  Forward-only CTM, notebooks, diagnostics.
  Explicit user choice is preserved — no silent promotion.
- `"sigma"`: transfer-matrix eigenvector alignment, required for
  element-wise CTM convergence at large chi.  1-site path only.
  `optimize_gs_ad` refuses it on both AD paths (#808, #1074).
- `"none"`: diagnostic only.  Expect instabilities.

**No silent gauge promotion** in AD paths: only `"auto"` is resolved; if
you pass `"qr"` you get `"qr"`.  Set `forward_gauge` explicitly to
override the default.

### `CTMConfig.ad_regularize_svd` (deprecated)

Deprecated, no effect: no optimizer or CTM entry point reads it, and a non-default value warns. The SVD backward is chosen by `projector_backward`
(`"lorentzian"` is the Lorentzian-regularized one; Francuz et al.,
arXiv:2311.11894).

### `CTMConfig.adjoint_tikhonov` (default `None`)

Tikhonov damping on the linear adjoint system

```
((I - J^T) + τ·I) λ = g
```

solved during implicit-diff CTM. Near a fixed point, `J` has
eigenvalues approaching 1 along the slowest modes, so `(I - J^T)` is
near-singular and the Krylov solver stalls. Adding `τ·I` bounds the
condition number at the cost of a small O(τ) gradient bias.

| τ | Use case |
|---|---|
| `None` (default) | the path's own value: `0.0` for `ctm_ad_mode="c4v_reference"`, `1e-6` for the charged C4v path |
| `0.0` | strictly exact gradient; the reference mode's default since #1327, whose canonical-gauge sweep makes the undamped solve converge |
| `1e-6` | robustness floor — smaller than `adjoint_tol`, so it can't bias beyond already-accepted tolerance; the charged C4v default |
| `1e-4` | first fallback when you hit `"Krylov adjoint failed to converge"` |
| `1e-3` | benchmark / smoke-run setting; noticeable bias (~0.1%) but reliably stable |
| `≥ 1e-2` | too aggressive — gradient direction is wrong |

Read by `ctm_ad_mode="c4v_reference"` and by the charged C4v path. On the
reference mode, τ = 1e-6 biased the gradient by 1.6e-6-9.4e-6 relative on
the 8 states of `benchmarks/bench_c4v_root_implicit.py`; τ = 0 matched a
central FD to 1.0e-8-2.6e-7 at the same cost (see the C4v reference path in
{doc}`algorithms/ipeps_ad_paths`).

References: Liao et al. (arXiv:1903.09650), Francuz et al.
(arXiv:2311.11894), variPEPS (arXiv:2308.12358).

### `CTMConfig.adjoint_tol`, `adjoint_maxiter`, `adjoint_solver`

Krylov solver knobs for the implicit-diff adjoint. The effective
residual target is `max(10 × adjoint_tol, 1e-12)`. The solver order is
BiCGStab → GMRES (automatic fallback).

- Loosen `adjoint_tol` to `1e-5` when the outer optimizer is near the
  ground state; tighten to `1e-10` for publication-quality gradients.
- `adjoint_maxiter=50` is tight. Raise to `200+` for tight `adjoint_tol`
  or ill-conditioned systems.

### `CTMConfig.adjoint_residual_ceiling` (default `1.0`)

The largest relative adjoint residual ‖(I − Jᵀ)λ − b‖ / ‖b‖ at which the
1-site, 2-site and multisite optimizers still use an implicit-AD gradient
(#1004). Above it, a step gradient goes to the gradient-error recovery
(`gs_stall_recovery`; `stop_reason="ctm_error_budget"` when the budget is
spent), and a Hager-Zhang dφ probe stops the line search. Between
`gmres_tol` and the ceiling the gradient is used, with a warning.

- The default refuses a NaN residual and a λ worse than λ = 0. λ = 0
  records exactly 1.0. Its gradient has no environment response, and the
  optimizer uses it.
- A lower ceiling also refuses solves that beat λ = 0 without converging.
  In the 2026-12-04 replay of #1004, `1e-2` kept the lowest energy at
  −0.5286; without the ceiling the run reached −0.5684 in 16 steps.
- `None` turns the check off, which gives the behaviour before #1004.
- A ceiling below `gmres_tol` raises `ValueError`. The fused implicit-AD
  engine is the only reader.

See "Adjoint residual ceiling" in `docs/guide/algorithms/ipeps_ad_paths.md`.

---

### `CTMConfig.stationarity_tol` (default `None`, opt-in)

The CTM loop can report `converged=True` on an environment that is not a
fixed point; the #841 stationarity residual (one more gauged CTM step's
sup-norm change, in `history["ctm_stationarity"]`) shows it. With
`stationarity_tol` set, a forward whose residual is above it counts as
unconverged and goes to `on_unconverged` (#1080). Off by default, because no
threshold is calibrated yet: read `history["ctm_stationarity"]` of a run
first. See [the AD paths guide](algorithms/ipeps_ad_paths.md) for where it
acts.

## Optimizer knobs

### `iPEPSConfig.gs_optimizer`

Values: `"cg"` (default), `"lbfgs"`, `"adam"`

- **CG** — preconditioned conjugate gradient. Best with
  `gs_metric_precond=True`. Fast, stable, recommended default.
- **L-BFGS** — often reaches slightly lower energies than CG but can
  stall in bad basins. Pair with `gs_stall_recovery="reset"` for
  robustness.
- **Adam** — robust to noisy gradients (useful for large-chi with
  loose CTM `conv_tol`) but slower to converge. Needs `gs_learning_rate`
  in `1e-3..1e-2`.

### `iPEPSConfig.gs_num_steps`

| Purpose | Typical |
|---|---|
| Smoke test / CI | 10–50 |
| Benchmark | 100–500 |
| Publication (variPEPS-style) | 2000+ |

### `iPEPSConfig.gs_conv_criterion` (default `"grad_norm"`)

Exit test for the outer loop.  `"grad_norm"` (default since v0.9.0) stops at
`‖∇E‖₂ < gs_grad_norm_tol` (default `1e-5`, variPEPS's
`optimizer_convergence_eps`).  The pre-v0.9.0 default `"dE"`
(`|ΔE| < gs_conv_tol`) is deprecated: it declared convergence with
`‖∇E‖` between `1e-2` and `0.69` in all four D=2/3 square-Heisenberg
validation runs.  `"both"` needs both.  `gs_conv_tol` is read only by `"dE"`
and `"both"`.  Runs that never reach the tolerance stop at `gs_num_steps`
and report `converged=False`.  With `return_history=True`,
`history["stop_reason"]` names the exit that ended the run (section "Why
a run stopped" in `docs/guide/algorithms/ipeps_ad_paths.md`).

### `iPEPSConfig.gs_metric_precond` (default `True`)

Metric preconditioning (natural gradient) via the local tangent-space
metric `N_ij = <∂ᵢψ | ∂ⱼψ>`. Applied through GMRES. Roughly 1.5–3×
slower per step but dramatically faster outer-loop convergence.

Reference: Rader et al., arXiv:2511.09546.

### `iPEPSConfig.gs_line_search_method`

Values: `"armijo"`, `"hager_zhang"` (default)

Hager-Zhang is stronger and matches variPEPS; it is the default because
Python-loop CTM forward makes each energy evaluation cheap.  Armijo is
cheaper per step — use it when evaluation cost dominates.

Reference: Hager & Zhang, SIAM J. Optim. 16(1):170–192 (2005).

### `iPEPSConfig.gs_stall_recovery`

Values: `None` (auto), `"noise"`, `"reset"`

- **`"reset"`** — clear L-BFGS `(s, y)` history, roll back to
  `best_params`, force steepest descent on the next step. This is what
  variPEPS does.
- **`"noise"`** (legacy) — inject a `gs_noise_amplitude` Frobenius
  perturbation when the line search stalls, with no rollback. A kick
  near a settled energy is not undone: on D=3 Heisenberg it took a 1x1
  run from E=-0.66819 to -0.033.
- **`None`** (default) — `"reset"` on every unit cell (1-site was
  `"noise"` before v0.9.0). The `ctm_ad_mode` engines (`"c4v_reference"`, `"root_implicit"`,
  `"root_implicit_symmetric"`) have no stall recovery and ignore this
  setting.

### `iPEPSConfig.gs_fold_patience` (default `5`)

The run ends with `stop_reason="ctm_fold"` and a `RuntimeWarning` after this
many Hager-Zhang line searches in a row that ended unconverged after at least
one probe whose CTM was rejected (#1219). `0` turns the stop off.

- **What it detects:** a CTM fold. The CTM fixed point at this chi ends a
  short way along the descent direction. Each line search stops just before
  it and accepts a tiny step, and the energy still falls, so stall recovery
  never fires. At D=3, chi=16 C4v every line search from step 126 on had
  both signs, the accepted step fell from 2.9e-3 to 9.7e-6, and the energy
  fell 1e-9 per step for 20 steps.
- **What it does not count:** an unconverged line search with no rejected
  probe (common: 9 of the first 14 steps of that run stopped at the
  `max_step` cap), or a rejected probe in a search that converged.
- **The fix is a larger chi:** raise `chi`, or set `chi_max` with
  `ctmrg_heuristic_increase_chi=True`. Stall recovery does not help: a
  restart from the stalled state at the same chi, with a fresh history and
  a cold environment, stalled at once.
- **Multisite:** its line-search probes never reject an unconverged CTM
  (#1228), so there only dφ probes refused by `adjoint_residual_ceiling`
  count.
- The count is not checkpointed: a resumed run starts it at zero.

### `iPEPSConfig.gs_reject_energy_rise` (default `True`)

The line search accepts a step on its φ probe, a forward-only CTM
warm-started from the step's environment. A probe that stops on a CTM
plateau can report a decrease that the converged fixed point does not
have. In the symmetric S5 run (chi=8), the probe was below
φ0 = -0.5729735284, but the next step's converged energy was
-0.5728248944.

With this flag on, each step compares its converged energy with the φ0
of the line search that made the point. If the energy rose by more than
the threshold below, the optimizer rolls back to `best_params`,
resets the environment, and clears the L-BFGS / CG / optax state.

- **Threshold (#1224).** A rise counts only if it is larger than
  `CTMConfig.conv_tol`, and never below 1e-12. Two converged CTMs at one
  point do not give the same energy: the element-wise stop leaves the
  tail of a geometric series, and the start (cold, or warm from a nearby
  point) sets its sign. A scan of `conv_tol` from 1e-6 to 1e-12
  (Heisenberg J=1, 1x1 states at D=2 and D=3, chi=16 to 48) measured a
  spread of at most 0.071 × `conv_tol` (D=3 C4v state, chi=24). The
  threshold is 14 times that. At the default `conv_tol=1e-8`, the rises
  rejected in #1219 (+1.9e-11 to +1.2e-10) pass, and a false accept like
  the +1.5e-4 of #1166 is still rejected. If `gs_ctm_conv_tol_schedule`
  changes `conv_tol` between the accept and the check, the larger of the
  two applies. The reject log prints the threshold.
- The threshold is absolute and assumes couplings of order 1. The CTM
  energy noise scales with the gate, so normalise a gate with much larger
  couplings to J=1. The accept test of the line search and the stall
  test keep the 1e-12 floor: in steps 75 to 81 of the chi=32 run of
  #1219, the accepted steps lowered E by 2.5e-10 to 6.7e-9 each, all
  below 1e-8.
- The check is skipped after a rollback and after a chi change, because
  the two energies are not comparable then. With
  `ctmrg_heuristic_increase_chi=True`, the chi of the CTM environment is
  compared (the CTM grows it without changing `CTMConfig.chi`).
- The step after a rollback is the retry. It starts from `best_params`
  with a cold environment and no history, so without a change it would
  take the rejected step again: in the D=3 C4v run of #1219 at chi=32
  (CPU), rejects 3 to 6 repeated reject 2 (the same φ0, α and rise,
  +5.657e-11). So the retry's line search is capped at half the rejected
  α (#1223): the Hager-Zhang `max_step`, and the first Armijo step. Each
  further reject halves the cap again, and an accept that keeps its
  decrease removes it. (That #1219 rise is CTM noise, below the threshold
  of #1224, so those rejects no longer occur at the default `conv_tol`.)
- `gs_stall_recovery_retries` limits the number of consecutive rejects:
  after `gs_stall_recovery_retries + 1` of them, the run stops
  (`"energy_rise_budget"`). A step that keeps its decrease sets the
  count back to zero. With
  `gs_stall_recovery_retries=0` there is no retry.
- The pending φ0 (with its chi and `conv_tol`), the reject count and the
  retry cap are saved in checkpoints. A φ0 saved before #1224 has no
  `conv_tol`; the check then uses the current one.
- Applies to the 1-site, 2-site and multisite AD optimizers, with HZ
  and Armijo line searches. The `ctm_ad_mode` engines do not use it.

Set `gs_reject_energy_rise=False` to get the behaviour before #1166.

---

## Initialization

### `iPEPSConfig.su_init` (default `True`)

Initialize via simple update before AD. Usually a good idea — SU gives
you a state already close to the ground state manifold.

**Exception:** for the sublattice-rotated Heisenberg Hamiltonian, SU
converges to the classical `|↑↑⟩` product state, which is a
gradient-zero extremum at `E = -0.5/site`. L-BFGS cannot escape it. Use
`su_init=False` (random init) for this model, at the cost of a less
informative start.

---

## Method selection

### `iPEPSConfig.gs_implicit_ad` (default `True`)

- **`True`** (implicit) — solve the fixed-point adjoint equation.
  Required by the `ctm_ad_mode="c4v_reference"` path (Francuz et al.
  App. C–F). Lower memory but needs `adjoint_tikhonov > 0` near the GS.
- **`False`** (explicit) — differentiate through unrolled CTM sweeps via
  `jax.checkpoint`. Recommended path post PR #291. Memory scales with
  `gs_explicit_ad_steps`.

### `iPEPSConfig.gs_c4v` (default `False`)

Enforce C4v symmetry on the site tensor during AD by parameterizing in
a C4v basis. For D=2, reduces the parameter count from 16 → ~4 and is
**the only stable 1-site iPEPS AD path in Tenax today** for
C4v-symmetric models (square Heisenberg after sublattice rotation,
XXZ, TFIM).

### `CTMConfig.projector_method`

Values: `"eigh"` (default), `"qr"`, `"svd"` (Fishman)

- `"eigh"`: default for forward CTM.
- `"qr"`: cheaper at large `chi` (> 32); use for forward-only runs.
- `"svd"`: Fishman projector; the only fully AD-stable choice post
  PR #291. If you're differentiating through CTM and not already
  using it, switch.

Reference: Fishman et al., arXiv:1711.01288.

---

## Performance-only knobs

These don't change numerics (within tolerance) but speed things up.

### `CTMConfig.gmres_precondition` (deprecated)

Deprecated, no effect: no optimizer or CTM entry point reads it, and a non-default value warns.

### `CTMConfig.gmres_maxiter` (default `200`)

Maximum total GMRES iterations for the implicit-AD backward solve.
The Krylov restart size is set by `gmres_restart` (default 20); the
outer iteration budget is `gmres_maxiter`.  Increase when difficult
CTM fixed points (large chi, near-critical) need more iterations to
satisfy `gmres_tol`; decrease to bound runtime when accepting a
looser solve.

### `CTMConfig.gmres_restart` (default `20`)

Krylov dimension between restarts in GMRES.  Larger restart values
give better convergence per outer iteration but use more memory
(quadratic in `gmres_restart`).  Default 20 balances memory and
convergence for typical iPEPS adjoint systems.

### `CTMConfig.chi_ramp` (default `None`)

Run CTM convergence in stages at increasing chi.  Each stage does a
fixed number of sweeps at a small chi before the final stage converges
at the target chi.  Example: ``chi_ramp=[(8, 10), (16, 10), (32, None)]``
does 10 sweeps at chi=8, 10 at chi=16, then converges at chi=32.
Benchmarks show 1.2–2.1× GPU speedup with identical energies.

### `CTMConfig.adjoint_chain_rule` (default `"auto"`)

`"joint"` gets the chain rule's indirect term out of a GMRES adjoint solve
over `(params, env)` instead of compiling a separate params-VJP program, the
largest single backward compile at D≥3.  The default `"auto"` runs `"joint"`
on the fused CTM; the split CTM (`fuse_virtual_legs=False`) keeps its own
chain rule and refuses an explicit `"joint"`.  The gradient is the same as
`"separate"` to round-off and warm steps cost the same.  Measured at U(1) D=3
chi=16 on one A100, step 1: compile 7,795 → 5,977 s (−23%), peak RSS
51 → 39 GB.  Set `"separate"` only to reproduce runs from before the flip.  Details under "Symmetric tensors: compile time
and XLA fusion" in `docs/guide/algorithms/ipeps_ad_paths.md`.

### Persistent compilation cache (on by default)

`import tenax` makes JAX store compiled programs in `~/.cache/jax`
(override with `JAX_COMPILATION_CACHE_DIR`), so a repeat run can load a
program instead of compiling it.  On CPU, loading a large block-sparse
backward costs most of a compile (D=3 U(1): 870 s against 1048 s).  The
first compile is not shortened, and the directory has no size limit by
default.  See "Persistent compilation cache" in
`docs/guide/algorithms/ipeps_ad_paths.md`.

## Diagnostics knobs

### `iPEPSConfig.gs_log_probes` (default `False`)

Prints one line per line-search probe, so that a false accept can be
traced and replayed.  The line search accepts α on its probes, and a
probe whose CTM stopped early can report a decrease that the converged
energy does not have (#1166).  Each line has the form:

```
[iPEPS-AD:2site-tensor] step 12 probe phi alpha=5.000e-03 E=-0.5729735284 sweeps=41 sv_diff=8.312e-09 conv=True seed=3fa2c1d0
```

- `phi` is the forward-only energy probe; `dphi` is the implicit-AD
  `value_and_grad` probe.
- `seed` is an md5 prefix of the env that the probe's CTM starts from
  (`cold` if none).
- `E=inf`: `on_unconverged="raise"` rejected the probe.
- `sweeps=n/a sv_diff=n/a conv=n/a`: no forward wrote diagnostics (a
  `dphi` probe under explicit AD, `gs_implicit_ad=False`).
- `alpha=nan`: a backtracking (`armijo`) probe, which has no HZ alpha.

With `return_history=True` the same data goes to `history["probes"]`, one
dict per probe with the keys `step`, `kind`, `alpha`, `energy`, `sweeps`,
`sv_diff`, `converged` and `seed` (`None` for `n/a`).  The flag does not
change the optimization.  It costs one device-to-host copy of the seed
env per probe, so keep it off outside debugging.  Used on the 1-site,
2-site and multisite Tensor AD paths.

---

## See also

- `docs/guide/algorithms/ipeps_ad_paths.md` — AD mode matrix
- `docs/ipeps-code-paths.md` — which function goes with which config
- `src/tenax/tuning/registry.py` — machine-readable parameter metadata
- `src/tenax/algorithms/ipeps_config.py` — authoritative dataclass
  defaults (always the source of truth)
