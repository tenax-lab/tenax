---
name: tenax-ipeps-workflow
description: >
  Guide graduate students through iPEPS calculations for 2D quantum lattice
  models using Tenax. Covers the full pipeline: simple update (imaginary time
  evolution), AD-based ground-state optimization via optimize_gs_ad with CTM
  environments, and quasiparticle excitation spectra and spectral functions
  via compute_spectrum and spectral_function (compute_excitations is
  deprecated).
  Supports 1-site and 2-site unit cells. Use this skill when the user mentions
  iPEPS, PEPS, 2D tensor networks, projected entangled pair states, corner
  transfer matrix (CTM), simple update, imaginary time evolution for 2D,
  AD optimization of tensor networks, quasiparticle excitations, or Brillouin
  zone dispersion. Also trigger for "2D Heisenberg ground state", "Neel order",
  "2D phase diagram", or any request to go beyond 1D DMRG to 2D systems.
---

# iPEPS Workflow — 2D Ground States and Excitations with Tenax

This skill guides students through infinite Projected Entangled Pair State
(iPEPS) calculations using Tenax. iPEPS is the natural tensor network ansatz
for 2D quantum systems in the thermodynamic limit.

## When to Use iPEPS vs Cylinder DMRG

| | Cylinder DMRG | iPEPS |
|---|---|---|
| **Geometry** | Finite cylinder (open x, periodic y) | Infinite 2D plane |
| **Finite-size effects** | Yes (finite Lx and Ly) | No (infinite, but finite D) |
| **Best for** | Quasi-1D, moderate Ly | Truly 2D, ordered phases |
| **Main parameter** | Bond dim χ (MPS) | Bond dim D (PEPS) + χ (CTM) |
| **Tenax function** | `dmrg()` with cylinder MPO | `ipeps()` or `optimize_gs_ad()` |

Rule of thumb: if the system has clear 2D order (Néel, VBS) or you want the
thermodynamic limit directly, use iPEPS. If you need high accuracy for finite
systems or entanglement entropy, use cylinder DMRG.

---

## Stage 1: Define the Model and Build the Gate

iPEPS works with nearest-neighbor gates (two-site operators), not MPOs.

### Pre-built gates

Tenax provides ready-made gates for common models:

```python
from tenax import heisenberg_gate, xxz_gate

# Isotropic Heisenberg: H = Sz Sz + 0.5 (S+ S- + S- S+)
gate = heisenberg_gate()

# Anisotropic XXZ: H = delta * Sz Sz + 0.5 (S+ S- + S- S+)
gate_xxz = xxz_gate(delta=1.5)  # delta=1.0 recovers Heisenberg
```

Both return a `DenseTensor` with shape `(2, 2, 2, 2)` and labels
`(si, sj, si_out, sj_out)`. They also work as plain `jax.Array` gates.

### Building a custom gate

For models without a pre-built gate, construct the two-site operator manually:

```python
import jax.numpy as jnp

# Spin-1/2 operators
Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])

# Custom gate example: J1-J2 nearest-neighbor part
gate = jnp.einsum("ij,kl->ikjl", Sz, Sz) \
     + 0.5 * (jnp.einsum("ij,kl->ikjl", Sp, Sm)
             + jnp.einsum("ij,kl->ikjl", Sm, Sp))
```

The gate has shape `(d, d, d, d)` = `(2, 2, 2, 2)` for spin-1/2. The indices
are `(ket_i, ket_j, bra_i, bra_j)`.

### Physics checkpoint

Ask the student: "Is this a frustrated model? Does the ground state break a
symmetry (e.g., Néel order for Heisenberg)? This determines the unit cell size."

---

## Stage 2: Simple Update (Imaginary Time Evolution)

The simple update is the fastest way to get an initial iPEPS. It applies
imaginary time evolution gates e^{-δτ h} to evolve toward the ground state,
using a Trotter decomposition.

`ipeps()` always runs the **2-site checkerboard** simple update (A on one
sublattice, B on the other, all four inequivalent bonds driven) and returns a
pair. It ignores `iPEPSConfig.unit_cell`; that field only matters for
`optimize_gs_ad` (Stage 3).

```python
from tenax import iPEPSConfig, CTMConfig, ipeps

config = iPEPSConfig(
    max_bond_dim=2,              # iPEPS bond dimension D
    num_imaginary_steps=200,     # Number of Trotter steps
    dt=0.05,                     # Imaginary time step δτ (0.3 gives E ≈ -0.645)
    ctm=CTMConfig(chi=10, max_iter=40),  # CTM used to measure the energy
)
energy, (A, B), (env_A, env_B) = ipeps(gate, None, config)
print(f"Energy per site: {energy:.6f}")  # -0.656790 for Heisenberg
```

`ipeps()` measures the returned pair with the 2x2 recipe of `ctm_tensor_2site`
at `config.ctm.chi`, and sums the four bonds of the cell (since 0.9.3; before
it, a legacy 2-site CTM printed −0.630276 here). To measure at another chi, or
a symmetric pair, call the Tensor CTM yourself:

```python
from tenax import ctm_tensor_2site, compute_energy_ctm_tensor_2site

env_A, env_B = ctm_tensor_2site(A, B, chi=16)
E = compute_energy_ctm_tensor_2site(A, B, env_A, env_B, gate, d=2)
```

The config above gives −0.656790 both ways. `ctm_tensor` on `A` alone measures
the uniform state of `A`, a different state (#900). Use
`ipeps(..., compute_energy=False)` to get just `(None, (A, B), None)` as a warm
start.

⚠️ **Simple update was fixed in v0.9.0** (#667, #865): before that it converged
to the product state (D=2 Heisenberg −0.548), and a "D=3" `ipeps()` state was in
effect D=2. Recompute any earlier simple-update result.

The stored bond weights λ are **not** the Schmidt spectra after a non-unitary
sweep (#869). Before reading λ as a spectrum (entanglement entropy, truncation
error, a symmetric CTM gauge), re-derive them with the BP gauge — an exact gauge
transformation, so the state does not move:

```python
from tenax import BondWeights, bp_gauge_checkerboard

# A, B: bare Vidal Gamma tensors; lam_h, lam_v: the weights they carry
stored = BondWeights(h_AB=lam_h, h_BA=lam_h, v_AB=lam_v, v_BA=lam_v)
A, B, weights, info = bp_gauge_checkerboard(A, B, stored)
```

The weights are required (pass `BondWeights.ones(D, D)` for genuinely
unweighted bonds); `ipeps()` returns physical-form tensors, so this applies to
Gamma/λ pairs you hold yourself.

**AD stage: prefer the shared-tensor C4v path for spin-1/2 AFMs.**
Under AD (Stage 3), the unconstrained 2-site optimizer is known to drift
and produce unphysical energies. For Heisenberg-like models, add
`gs_c4v=True` to the 2-site config: Tenax optimizes a single
C4v-parameterized tensor `A` and derives `B` from `A` by sublattice
rotation (`B = e^{i π σ^y/2}` on the physical leg). This is stable across
χ=8–24 at D=2 Heisenberg and is the recommended 2-site path. It requires
physical dimension d=2.

### Key parameters

| Parameter | Role | Guidance |
|-----------|------|----------|
| `max_bond_dim` (D) | iPEPS expressiveness | Start D=2, increase to 3,4,5 |
| `dt` | Trotter time step | Start 0.05–0.1 (0.3 has large Trotter error), reduce for accuracy |
| `num_imaginary_steps` | Evolution length | 200–500; increase if not converged |
| `ctm.chi` | CTM environment bond dim | χ ≥ D² for accuracy; start 10–20. Not enough for C4v at D=3: χ=16 stalls (#1219), so set `chi_max` with `ctmrg_heuristic_increase_chi=True` |
| `ctm.max_iter` | CTM convergence iterations | 40–100; a cold CTM at χ=32, D=3 needs more than 60 |
| `unit_cell` | AD ansatz (ignored by `ipeps()`) | "1x1" or "2site" for `optimize_gs_ad` |

### What to watch for

- **Energy not decreasing** → δτ too large (Trotter error dominates). Reduce dt.
- **Dimerised result** → by default each bond pair shares one spectrum;
  `su_independent_bond_lambdas=True` frees all four (for genuinely dimerised
  phases only). Do not judge A vs B by `‖A − B‖` (gauge-dependent); compare
  one-site RDMs from one joint 2-site RDM.
- **Energy converged but too high** → D too small, or CTM χ too small.

---

## Stage 3: AD-Based Ground-State Optimization

The simple update gives a good initial state but is approximate (it ignores
the environment during updates). For higher accuracy, use automatic
differentiation (AD) to variationally optimize the iPEPS tensors directly.

Tenax supports two AD paths:

1. **Implicit AD** (default, recommended): differentiates through the CTM
   fixed point via VJP iteration (Francuz et al., PRR 7, 013237).  The
   ``forward_gauge="auto"`` default runs ``"bond_phase"`` here (phase fix
   plus a per-chi-index bond gauge, #841; ``"phase"`` with ``chi_ramp``).
   Memory-efficient and variational.
2. **Explicit AD**: backpropagates through unrolled CTM steps.  Uses QR
   projectors.  ``"auto"`` resolves to ``"phase"`` here, but the explicit
   energy (``ctm_energy_explicit``) applies no forward gauge, so under
   ``optimize_gs_ad`` the setting has no effect on this path (an explicit
   ``"bond_phase"`` is refused); only the legacy ``ad_utils`` entry points
   apply it.
   Faster per step but uses more memory.  Set `gs_implicit_ad=False` to
   enable.

No silent gauge promotion in either path — only the ``"auto"`` default
is resolved; an explicit ``ctm.forward_gauge`` (``"phase"``,
``"bond_phase"``, ``"qr"``, ``"sigma"``, ``"none"``) is preserved as-is.

### Recommended AD configuration

A 1-site (`unit_cell="1x1"`, the default) ansatz uses one tensor on both
sublattices, so an antiferromagnet needs the **sublattice-rotated** gate;
with the plain Heisenberg gate the 1x1 optimizer starts from a ferromagnet
(E ≈ +0.5).

The simple-update start needs enough imaginary time. With the `iPEPSConfig`
defaults (100 steps of `dt=0.01`) this block raises `CTMNotConvergedError` at
step 1, because the first CTM at chi=16 does not converge; with 200 steps of
`dt=0.05` it reaches E = −0.660231, the C4v optimum (measured 2026-11-18). The "Recommended
Configuration" of `docs/guide/algorithms/ipeps_ad_paths.md` uses the same
start, with QR projectors and a chi schedule of 8 then 16.

```python
from tenax import (iPEPSConfig, CTMConfig, optimize_gs_ad,
                   heisenberg_gate, sublattice_rotate_gate)

H_rot = sublattice_rotate_gate(heisenberg_gate())  # 1x1 AFM needs this

config = iPEPSConfig(
    max_bond_dim=2,
    num_imaginary_steps=200,  # the simple-update start: the defaults
    dt=0.05,                  # (100 x 0.01) fail at step 1, see above
    ctm=CTMConfig(
        chi=16,
        max_iter=60,
        # forward_gauge="auto" is the default: "bond_phase" on implicit AD;
        # on explicit AD it resolves to "phase" but no gauge is applied (#1074).
    ),
    # gs_implicit_ad=True is the default (implicit diff + VJP backward)
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,
    gs_c4v=True,
    su_init=True,
)

# Can start from scratch or from simple-update result
A_opt, env, E_gs = optimize_gs_ad(H_rot, None, config)  # 1x1: (A, env, E)
print(f"Ground-state energy: {E_gs:.6f}")  # D=2, chi=16 C4v optimum ≈ -0.6602
```

### Explicit AD configuration (alternative; no forward gauge is applied, #1074)

Use this if implicit AD is too slow or you need unrolled backprop:

```python
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(
        chi=16,
        projector_method="qr",
        max_iter=60,
    ),
    gs_implicit_ad=False,             # explicit AD
    gs_explicit_ad_steps=30,          # CTM steps to differentiate
    gs_explicit_ad_warmup=10,         # warmup steps (no gradient)
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,
    gs_c4v=True,
    su_init=True,
)
A_opt, env, E_gs = optimize_gs_ad(H_rot, None, config)
```

### Chi-ramping schedule

For production calculations, ramp chi from small to large. Each level
warm-starts from the previous optimized tensor, avoiding cold starts at
large chi (Zhang, Yang & Corboz, arXiv:2505.00494):

```python
from tenax import optimize_gs_ad_chi_schedule

# D=2: stop at chi=16, as the guide's "Recommended Configuration" does
# (docs/guide/algorithms/ipeps_ad_paths.md).  With the config above, a
# (32, 15) stage raised CTMNotConvergedError (2026-11-18).
chi_schedule = [(8, 30), (16, 20)]
A_opt, env, E_gs = optimize_gs_ad_chi_schedule(H_rot, None, config, chi_schedule)
```

It returns the same tuple as `optimize_gs_ad` for the unit cell.

Each tuple is `(chi, num_optimization_steps)`. The schedule overrides
`config.ctm.chi` and `config.gs_num_steps` at each level.

To grow chi *inside* CTM convergence (recommended over a between-step
ramp, which zero-pads the env and can corrupt the fixed point), use the
in-CTM auto-bump (variPEPS §2.8.2):

```python
config = iPEPSConfig(
    max_bond_dim=D,
    ctm=CTMConfig(
        chi=8,
        chi_max=32,
        ctmrg_heuristic_increase_chi=True,  # grows chi during CTM convergence
    ),
    gs_num_steps=100,
)
```

The env is always re-converged at the new chi before the optimizer sees
it. The legacy `CTMConfig.chi_ramp` and `chi_auto_bump` knobs still work
but emit `DeprecationWarning` and are slated for removal (issue #512) —
prefer `ctmrg_heuristic_increase_chi`.

### Key AD tips

- **Default `forward_gauge="auto"`** runs `"bond_phase"` on implicit AD.
  On explicit AD it resolves to `"phase"`, which has no effect there (see
  the explicit-AD tip below).  Set `forward_gauge="phase"` explicitly to opt
  the implicit path out of the bond gauge.  No silent promotion: the user's explicit choice is
  preserved.
- **Sigma gauge (`forward_gauge="sigma"`)** aligns CTM environments via
  power iteration of the transfer matrix (1-site).  Under `optimize_gs_ad`
  it is refused on implicit AD and ignored by the explicit-AD energy
  (#1074); only the legacy `ad_utils` paths and direct `ctm_energy_implicit`
  calls apply it.
- **Explicit AD (`gs_implicit_ad=False`)** applies no forward gauge under
  `optimize_gs_ad`: `"auto"` resolves to `"phase"`, but `ctm_energy_explicit`
  ignores it (#1074).
  Use `projector_method="qr"` for best performance with explicit AD.
- **Start with SU init (`su_init=True`).** The simple update provides a good
  starting tensor that avoids bad local minima. Without it, random
  initialization often converges to excited states. Give it enough
  imaginary time: the defaults (100 steps of `dt=0.01`) are too short for
  the recommended configuration above, which starts at chi=16.
- **`gs_c4v=True` gives the C4v optimum, not the unconstrained one** (#1072).
  At D=2, χ=16 it gives −0.660231; the 1x1 ansatz without C4v reaches
  −0.6625143 from a random start by breaking C4v down to one mirror. The C4v
  optimum is a saddle of the unconstrained energy: a `gs_c4v=False` run from
  the SU start also ended there. Say which ansatz an energy belongs to.
- **Use L-BFGS with Hager-Zhang line search** (`gs_optimizer="lbfgs"`,
  `gs_line_search_method="hager_zhang"`) for best convergence. CG also
  works but requires more steps.
- **Metric preconditioning (`gs_metric_precond=True`)** applies the
  natural gradient (Rader et al., arXiv:2511.09546), which dramatically
  improves convergence for L-BFGS and CG.
- **Convergence is a gradient test** (`gs_conv_criterion="grad_norm"`,
  default since v0.9.0): the loop stops at `‖∇E‖₂ < gs_grad_norm_tol`
  (`1e-5`), otherwise at `gs_num_steps` with `converged=False` in the
  history.  `gs_conv_tol` only matters for `"dE"`/`"both"`.  Do not switch
  back to `"dE"` to make a run "converge" sooner — it stops on a tiny
  `|ΔE|` that a barely-moving line search or a stall rollback produces with
  `‖∇E‖` still at `1e-2`–`0.7`.  Quote `|g|` alongside the energy.
- **Projector response is in the gradient** (v0.9.0): on the default fused
  implicit path, `CTMConfig.projector_backward="auto"` resolves to `"flow"`
  (#1028), with a slope check that falls back to frozen projectors when a
  flowing gradient on a non-stationary forward is grossly wrong (#1111).
  `projector_backward="standard"` restores the pre-v0.9.0 frozen projectors.
- **Stall recovery** defaults to `gs_stall_recovery="reset"` (roll back to the
  best point and clear the L-BFGS history) on every unit cell; `"noise"` is the
  legacy kick.
- **Root-implicit engines** (`ctm_ad_mode="root_implicit"`, and the
  block-sparse `"root_implicit_symmetric"` wired to `optimize_gs_ad` in
  v0.9.0) differentiate the CTM root directly; `measure_gradient_error`
  compares any `energy_and_grad` callable against finite differences. The
  optimizer wiring was measured on the dense engine at D=2 only; the
  symmetric and multisite engines are untested there, and symmetric U(1)
  iPEPS-AD at D≥3 is **not** certified (#1101).
- **Adjoint residual ceiling** (`adjoint_residual_ceiling=1.0`, default,
  #1004): when the implicit-AD adjoint solve ends above this relative
  residual, the optimizer does not use the gradient. The default refuses a
  NaN residual and a λ worse than λ = 0; λ = 0 records exactly 1.0 and is
  used. A lower value also refuses solves that beat λ = 0 without
  converging (`1e-2` stalled the #1004 replay). A step gradient goes
  to stall recovery (`stop_reason="ctm_error_budget"` when the budget is
  spent), and a line-search probe stops the search. `None` turns it off.
  The Arnoldi precheck (`adjoint_arnoldi_precheck`) does not run under
  `optimize_gs_ad`; only the legacy `ad_utils` backward reads it.

- **First gradient takes hours at D≥3 (symmetric tensors)**: that is XLA
  compiling the implicit-AD backward, not the solve; later steps take
  seconds.  The default `adjoint_chain_rule="auto"` already runs the
  joint-VJP chain rule (first-step compile −23% and 12 GB less peak memory
  at U(1) D=3 chi=16 on an A100, same gradient); check the config does not
  set `"separate"`.  Keep the persistent compilation cache on so a rerun
  reuses the programs.

### 2-site C4v shared-tensor configuration

For Heisenberg-like AFMs, the shared-tensor C4v path is recommended. It
needs the same simple-update start as the 1x1 block: with the defaults it
raised `CTMNotConvergedError` at step 33 (2026-11-18).

```python
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(
        chi=16,
        max_iter=100,
        min_iter=50,
    ),
    unit_cell="2site",
    gs_c4v=True,
    gs_optimizer="lbfgs",
    gs_num_steps=50,
    su_init=True,
    num_imaginary_steps=200,
    dt=0.05,
)
A_opt, env, E_gs = optimize_gs_ad(gate, None, config)
```

### Split-CTM AD (large-D, lower memory)

For large bond dimension, the split (ket/bra-separated) CTM avoids forming
the fused χ²·D⁶ double layer and contracts at χ²·D⁴ instead. Enable it with
`fuse_virtual_legs=False` on a single-site config — the whole optimizer
(CTM, line-search probe, warm-start, final env) runs through the split
forward and returns a `SplitCTMTensorEnv`:

```python
config = iPEPSConfig(
    max_bond_dim=D,
    unit_cell="1x1",
    # gs_recipe defaults to "2x2" — do NOT set "1x1" here.  It is deprecated
    # (#911) and reaches no fixed point: measured on the split path it collapses
    # the corner to rank 1 at every chi, with the energy bit-identical to 12
    # digits across chi=4..32.  "2x2" has been the working split recipe since
    # #746.  ``unit_cell="1x1"`` is a different knob and is correct here.
    gs_implicit_ad=True,          # implicit AD (default) — the validated split path
    ctm=CTMConfig(
        chi=chi,
        chi_I=chi,                # interlayer bond; None => chi_I = chi
        fuse_virtual_legs=False,  # split χ²·D⁴ forward instead of fused χ²·D⁶
    ),
    su_init=True,
)
A_opt, env, E_gs = optimize_gs_ad(gate, None, config)  # env is a SplitCTMTensorEnv
```

Constraints (each raises a clear `NotImplementedError` otherwise):

- **Single-site dense only** (v0.9.0) — `unit_cell="1x1"`, `DenseTensor`, on the default
  `gs_recipe="2x2"`. The split CTM is dense-only: SymmetricTensor (U(1)/Z_n or
  fermionic) input is refused; use the fused CTM for symmetric iPEPS. (`gs_recipe="1x1"` is still *accepted* on this path but deprecated and
  non-convergent — #911.)
- **Fixed chi** — the χ-changing knobs (`chi_ramp`, `chi_auto_bump`,
  `ctmrg_heuristic_increase_chi`) and CTM schedules are rejected; pick one
  `chi`. `gs_metric_precond` auto-disables with a warning.
- **The memory win is large-D** — below D≈16 the default fused path
  (`fuse_virtual_legs=True`) is just as fast and the cleaner choice; reach
  for split when the fused χ²·D⁶ double layer no longer fits.

The implicit gradient matches the trusted explicit-AD gradient to ~1e-12.
The split energy at production `chi_I=chi` is an *approximation* of the
fused energy — they coincide exactly only at the lossless `chi_I = chi·D`.

### Key differences from simple update

- **More accurate** — optimizes the full variational energy, not a local
  approximation.
- **Slower** — each step requires CTM convergence + backward pass through it.
- **Sensitive to initialization** — starting from a simple-update result
  helps avoid bad local minima.
- **Learning rate matters** — if loss oscillates, reduce `gs_learning_rate`.
  If convergence is too slow, increase it.

### Physics insight

Explain to students: "The simple update is like a mean-field approximation
for the environment — each bond is updated independently. The AD optimization
treats the full 2D environment exactly (up to CTM truncation), which is why
it's more accurate but more expensive. This is analogous to going from
Hartree-Fock to a correlated method in quantum chemistry."

---

## Stage 4: Quasiparticle Excitations

Once you have an optimized ground state, Tenax can compute quasiparticle
excitation spectra at arbitrary Brillouin zone momenta, following
Ponsioen et al. (SciPost Phys. 12, 006, 2022).

`compute_excitations` is deprecated (#1052). Use it only for a rough scan at
momenta `compute_spectrum` cannot reach.

```python
from tenax import ExcitationConfig, compute_excitations, make_momentum_path

# Define a path through the Brillouin zone
momenta = make_momentum_path("brillouin", num_points=20)

# Compute excitation energies
exc_config = ExcitationConfig(num_excitations=3, chi=16)
# Pass the same gate the ground state was optimized with (H_rot for 1x1 AFM;
# momenta are then in the sublattice-rotated frame)
result = compute_excitations(A_opt, env, H_rot, E_gs, momenta, exc_config)

print(result.energies.shape)  # (num_momenta, num_excitations) = (20, 3)
```

### Spectrum with spectral weights

`compute_excitations` truncates the momentum sum, so its low energies are not
reliable (#1052). For (pi,0), (0,pi) and (pi,pi) use `compute_spectrum`, and compare
at least two chi values:

```python
from tenax import SpectrumConfig, compute_spectrum, heisenberg_gate, spectral_function

config = SpectrumConfig(chi=16, checkpoint_dir="runs/x_chi16")
result = compute_spectrum(A_opt, H_rot, (np.pi, 0.0), {"Sy": Sy_real}, config)
S = spectral_function(result, "Sy", np.linspace(0, 5, 501), eta=0.1)

# J1-J2: pass gate_nnn, with a state optimised for the same couplings. Next-nearest
# neighbours share a sublattice, so gate_nnn is the unrotated gate (this holds for
# S.S and XXZ). Another gate_nnn is another run: give it its own checkpoint_dir.
config_j2 = SpectrumConfig(chi=16, checkpoint_dir="runs/x_chi16_j2")
result_j2 = compute_spectrum(
    A_j2, H_rot, (np.pi, 0.0), {"Sy": Sy_real}, config_j2,
    gate_nnn=J2 * heisenberg_gate(),
)
```

Negative modes mean chi is too small: raise it. If they stay at larger chi, the state
is not a ground state of the gates given. `null_tol` sets the size of the
subspace and it moves the modes, so scan it: a rerun with the same `checkpoint_dir`
reuses all columns. See the
[guide](../../../docs/guide/algorithms/ad_excitations.md) for the workflow, cost,
diagnostics and benchmarks.

### Interpreting results

- **Gapped spectrum** → the lowest excitation energy is > 0 everywhere in
  the BZ. Indicates a gapped phase (e.g., valence bond solid).
- **Gapless at specific k-points** → indicates spontaneous symmetry breaking
  (Goldstone modes) or a critical point.
- **For the Heisenberg antiferromagnet** → expect gapless magnon excitations
  at k = (π, π) (the antiferromagnetic wavevector).

### Plotting the dispersion

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for n in range(result.energies.shape[1]):
    ax.plot(result.energies[:, n], label=f"Band {n}")
ax.set_xlabel("Momentum path index")
ax.set_ylabel("Excitation energy")
ax.legend()
plt.savefig("dispersion.png")
```

---

## Stage 4b: Lattice Abstraction and Multi-Site CTM

For lattices beyond simple square (1-site) or checkerboard (2-site), Tenax
provides a declarative `Lattice` class with built-in geometries and a
`ctm_multisite()` entry point for 3+ site unit cells.

### Built-in lattices

```python
from tenax import square, checkerboard, honeycomb, triangular, kagome

lat = kagome()      # 3 sites (u, v, w) per unit cell
print(lat.sites)    # ('u', 'v', 'w')
print(lat.bonds)    # Bond connectivity
print(lat.neighbor_map)  # site -> {left/right/top/bottom -> neighbor}
```

Available factories: `square()` (1-site), `checkerboard()` (2-site),
`honeycomb()` (2-site), `triangular()` (1-site with diagonal bonds),
`kagome()` (3-site).

`optimize_gs_ad(unit_cell=lat)` sums each site's right and bottom neighbour in
`neighbor_map` (the square lattice coloured by that map) and, since 0.9.3,
refuses a `Lattice` whose non-empty `bonds` are not exactly those pairs (#1004).
So `honeycomb()`, `triangular()` and `kagome()` raise there. For honeycomb,
differentiate `honeycomb_ctm_energy_implicit`; for kagome, use
`optimize_pess_ad(..., loss_builder="exact")` with `kagome_xxz_pess_cg_gates_exact`
gates (the `"convc"` default is not the kagome energy, #1002). A cell that drops
some copies of a bond (a brick wall on a 2x2 cell) still passes and runs as the
full square lattice. `ctm_multisite()` takes any `Lattice`.

### Custom lattices

```python
from tenax import Lattice, Bond

my_lattice = Lattice(
    sites=("a", "b", "c"),
    # The six right/bottom bonds of neighbor_map; optimize_gs_ad refuses others.
    bonds=tuple(
        Bond(i, j, direction)
        for direction in ("horizontal", "vertical")
        for i, j in (("a", "b"), ("b", "c"), ("c", "a"))
    ),
    neighbor_map={
        "a": {"left": "c", "right": "b", "top": "c", "bottom": "b"},
        "b": {"left": "a", "right": "c", "top": "a", "bottom": "c"},
        "c": {"left": "b", "right": "a", "top": "b", "bottom": "a"},
    },
)
```

### Multi-site CTM with ctm_multisite()

For 3+ site unit cells, use `ctm_multisite()`. The single-site entry point
is `ctm_tensor()`; `ctm()` is deprecated since 0.9.3.
Note: `ctm_2site()` is deprecated since 0.9.3 and runs the 2x2 recipe of
`ctm_tensor_2site`; call `ctm_tensor_2site()` for 2-site cells, and
`optimize_gs_ad()` with `unit_cell="2site"` for AD optimization.

`ctm_multisite()` accepts string-keyed site tensors and a `Lattice`:

```python
from tenax import ctm_multisite, kagome
from tenax import ctm_tensor, ctm_tensor_2site

lat = kagome()
# site_tensors: dict mapping site names to DenseTensor/SymmetricTensor
envs = ctm_multisite(site_tensors, lat, chi=16, max_iter=60)
# envs["u"], envs["v"], envs["w"] are the converged CTMTensorEnv objects
```

For 1-site and 2-site cells, prefer `ctm_tensor()` and `ctm_tensor_2site()`
which are optimized for those cases. `ctm_tensor(A, chi)` returns
`(env, max_truncation_error)`; all three default to `recipe="2x2"` (the
deprecated `"1x1"` recipe collapses to rank-1 corners, #911). Check
`rank(C1) > 1` before trusting a CTM reference.

---

## Stage 4c: Split-CTM (Alternative CTM Method)

For large bond dimensions, the split-CTM algorithm keeps ket and bra layers
separate, reducing the projector cost from O(chi^3 D^6) to O(chi^3 D^3):

```python
from tenax import ctm_split, compute_energy_split_ctm, CTMConfig

config = CTMConfig(chi=20, chi_I=40, max_iter=60)
env_split = ctm_split(A, config)
E = compute_energy_split_ctm(A, env_split, gate, d)
```

The `chi_I` parameter controls the interlayer bond dimension. Set `chi_I >= chi`
(typical: `chi_I = 2 * chi`). The split CTM is dense-only: since v0.9.0 every
split entry point refuses `SymmetricTensor` input with `NotImplementedError`.

---

## Stage 5: Convergence Studies

Guide students through systematic convergence checks:

### D-scaling (iPEPS bond dimension)

```python
for D in [2, 3, 4, 5]:
    config = iPEPSConfig(
        max_bond_dim=D,
        # chi grows inside the CTM up to chi_max (D=2: 16, D=3: 36).  A fixed
        # chi of D**2 + 4 (13 at D=3) parks the optimizer at a CTM fold (#1219).
        ctm=CTMConfig(
            chi=D**2 + 4,
            chi_max=4 * D**2,
            ctmrg_heuristic_increase_chi=True,
            max_iter=200,
        ),
        gs_optimizer="lbfgs",
        gs_line_search_method="hager_zhang",
        gs_metric_precond=True,
        gs_c4v=True,
        su_init=True,
    )
    A, env, E = optimize_gs_ad(H_rot, None, config)
    print(f"D={D}: E/site = {E:.8f}")
```

Rule of thumb: CTM χ should be at least D² for reliable results. For C4v at
D ≥ 3 it is not enough. At D=3, χ=16 the χ=16 CTM fixed point ends a short way
along the descent direction (a fold), the line search parks there, and the run
stalls 3.6e-4 above the unconstrained optimum (χ=64 scan, #1219). C4v states need a
larger χ than unconstrained ones: their corner spectrum decays more slowly. Let χ
grow (`chi_max` with `ctmrg_heuristic_increase_chi=True`), and compare states
only after a χ scan of each.

### χ-scaling via chi-ramping

Fix D and ramp χ to check CTM convergence:
```python
from tenax import optimize_gs_ad_chi_schedule

D = 3
config = iPEPSConfig(
    max_bond_dim=D,
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,
    gs_c4v=True,
    su_init=True,
)
chi_schedule = [(10, 30), (20, 20), (40, 15), (60, 10)]
A, env, E = optimize_gs_ad_chi_schedule(H_rot, None, config, chi_schedule)
print(f"Final energy: {E:.8f}")
```

---

## Reference Values

| Model | iPEPS D=2 | iPEPS D→∞ (extrap.) | QMC/exact |
|-------|-----------|-------------------|-----------|
| 2D Heisenberg | −0.660231 (AD, C4v, χ=16); −0.6625143 (AD, 1x1 without C4v, breaks C4v, #1072); −0.6593 (SU, measured with `ctm_tensor_2site`) | ≈ −0.6694 | −0.6694 |
| J1-J2 at J2/J1=0.5 | model-dependent | — | Debated |

---

## Common Pitfalls

| Symptom | Cause | Fix |
|---------|-------|-----|
| Energy much too high | D or χ too small | Increase both |
| AD optimization diverges | Learning rate too high | Reduce `gs_learning_rate` |
| 2-site AD drifts to unphysical energy | Unconstrained 2-site optimizer | Use `gs_c4v=True` (shared-tensor sublattice rotation) |
| AD gradients noisy/chaotic | eigh projector + explicit AD | Switch to `projector_method="qr"` |
| Implicit VJP backward diverges | ρ(J^T) ≫ 1 at CTM fixed point | Increase χ, or switch to explicit AD (`gs_implicit_ad=False`) |
| `stop_reason="ctm_error_budget"`; log says `adjoint residual ... > adjoint_residual_ceiling` | The implicit-AD adjoint solve returned NaN or a λ worse than λ = 0, or missed a lowered ceiling (#1004) | Increase χ, or switch to explicit AD path |
| NaN at large chi (chi>16) | eigh backward without regularization | Use QR projectors; on explicit AD with eigh, `"auto"` already promotes to `projector_backward="lorentzian"` |
| First AD step takes hours, later steps seconds | Backward compile (symmetric D≥3) | Keep the default `adjoint_chain_rule="auto"` (not `"separate"`); keep the compilation cache on |
| `stop_reason="ctm_fold"` with a `RuntimeWarning` naming chi | χ too small: the CTM fixed point ends a short way along the descent direction, and `gs_fold_patience` line searches in a row parked there (#1219; D=3 C4v at χ=16) | Raise χ, or set `chi_max` with `ctmrg_heuristic_increase_chi=True`; stall recovery does not help |
| CTM not converging | χ too small or max_iter too low | Increase both; `ctmrg_heuristic_increase_chi=True` (+ `chi_max`) grows χ in-CTM (`chi_ramp` is deprecated) |
| Wrong symmetry breaking | Wrong unit cell | Try "2site" for AFM order |
| 1x1 Heisenberg AD gives E ≈ +0.5 | Plain gate on a uniform ansatz | Pass `sublattice_rotate_gate(heisenberg_gate())` |
| `converged=False` after many steps | Gradient test (`grad_norm`, default since v0.9.0) not met | Expected more often than with the old `dE` test; quote `‖∇E‖`, don't switch back to `"dE"` |
| NaN in gradients | SVD degeneracy | Reduce learning rate, check gate is Hermitian |

## Pedagogical Notes

- Connect to solid state: iPEPS is a variational wavefunction for the
  thermodynamic limit, like a Jastrow wavefunction but structured as a
  tensor network.
- The CTM is the 2D analog of the left/right environments in DMRG — it
  summarizes the infinite 2D surroundings of a local patch.
- Excitation spectra from iPEPS are the tensor-network analog of spin-wave
  theory, but non-perturbative.
