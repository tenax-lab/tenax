# Corner Transfer Matrix (CTM)

The Corner Transfer Matrix (CTM) method computes the environment of an
infinite 2D tensor network (iPEPS) by iteratively absorbing rows and columns
until convergence.

## Background

CTM represents the infinite environment using 4 corner tensors (C1–C4) and
4 edge tensors (T1–T4). Each sweep grows the corners/edges by absorbing the
double-layer tensor, then truncates back to bond dimension χ via a projector.

Tenax provides three CTM variants:

### Standard CTM (``ctm_tensor``)

The general-purpose CTM using the Tensor protocol (works with both
``DenseTensor`` and ``SymmetricTensor``). Uses 4 directional moves per sweep.

- Supports ``"eigh"`` and ``"qr"`` projector methods.
- For fermionic ``SymmetricTensor``, automatically uses paired moves
  (``_ctm_tensor_paired_moves``) to prevent charge-sector divergence.
  Falls back to ``DenseTensor`` when paired moves cannot be applied.
- The bonds of a ``SymmetricTensor`` cell must contract: ``r`` with ``l`` and
  ``d`` with ``u``, each with opposite flows and identical charges. Otherwise
  ``ctm_tensor`` raises ``ValueError`` and names the bond (#1210). A
  ``DenseTensor`` pairs legs by position, so it is not checked. Charged C4v
  input (below) fails this check: its bonds pair negated charges, so ``A``
  describes the 2-sublattice state ``(A, negate(A))``. Run it with
  ``ctm_tensor_c4v`` or ``ctm_tensor_2site(A, negate(A))``.

### C4v CTM (``ctm_tensor_c4v``)

Exploits C4v point-group symmetry for 1-site unit cells. Stores only one
corner and one edge, performing a **single move per sweep**. This eliminates
the charge-distribution divergence entirely.

- Only valid for models without sublattice structure. A charged
  ``SymmetricTensor`` does not change this: its charges alternate between the
  two sublattices, but its state is the uniform state of ``todense(A)`` (see
  below), so an antiferromagnet still needs ``sublattice_rotate_gate``.
- Returns a full ``CTMTensorEnv`` by expanding via C4v symmetry relations.
- Measure the env with ``compute_energy_ctm_tensor(A, env, H, d)`` and the same
  ``A``.
- **Fixed-point check (#833).** A C4v environment cannot represent a fixed
  point that breaks the C4 rotation. On some states the general ``ctm_tensor``
  converges to such a fixed point (``E_h != E_v``), and the two energies then
  differ: on a random C4v D=3 state at chi=12 (seed 7), general E_h = 0.216598
  and E_v = 0.220623, C4v E_h = E_v = 0.218444, a relative gap of 7.6e-4. The
  C4v environment is then an equal superposition of the two broken ones: its
  corner eigenvalues come in exact (+l, -l) pairs. So on ``DenseTensor`` input
  with bosonic indices, ``ctm_tensor_c4v`` warns, or raises ``RuntimeError``
  with ``strict=True``, when every eigenvalue pair of its corner cancels to
  1e-8 relative. Measured: the pair defect is at most 6e-16 on the two D=3
  seeds that break C4 (chi 6, 12, 16) and at least 0.16 on every other case
  tried (four D=3 seeds, six D=2 seeds, a near-product state). **The check
  does not fire at odd chi:** there the same two seeds give 1.3e-4 to 8.0e-4
  (chi 11 and 13), against at least 0.24 on the other cases. Charged,
  self-dual ``SymmetricTensor`` and fermionic input is not checked.

**Charged input.** A bosonic ``SymmetricTensor`` is C4v input only when its
four faces carry the same flow-weighted charge at each position: ``u``, ``l``
OUT with charges ``q``, and ``d``, ``r`` IN with ``sym.dual(q)``. Any other
layout raises ``ValueError``. A tensor that conserves the uniform U(1) (``d``
IN with the charges of ``u``) is not C4v input; use ``ctm_tensor``. If a
virtual charge is not self-dual (U(1) ``[-1, 1]``, or Z3 charge 1), the bonds
conserve the staggered U(1) (staggered Z_n for Z_n input), and ``A`` describes
the 2-sublattice state ``(A, negate(A))``. ``negate`` replaces each charge
``q`` with ``sym.dual(q)`` and keeps the data, so this is the uniform state of
``todense(A)``. peps-torch builds its U(1) C4v state the same way (Hasik,
Poilblanc and Becca, SciPost Phys. 10, 012 (2021)). ``ctm_tensor_c4v`` runs a
2-sublattice sweep on such input (#762, #763), and
``compute_energy_ctm_tensor`` measures the 2-sublattice state.

| Input | Sweep |
|---|---|
| ``DenseTensor`` | C4v sweep |
| fermionic ``SymmetricTensor`` | densified, then the C4v sweep |
| bosonic ``SymmetricTensor``, self-dual charges (Z2, all-zero U(1), Z4 charge 2) | C4v sweep |
| bosonic ``SymmetricTensor``, a charge that is not self-dual | 2-sublattice sweep |

- On charged input, ``projector_method`` must be ``"eigh"`` and the data must
  be real; otherwise ``NotImplementedError``.
- The chi legs can carry fewer than ``chi`` states. The sweep keeps each
  mirror pair (``q``, ``sym.dual(q)``) whole, so a cut that falls inside a
  pair drops that pair. On the #762 fixture, chi=3, 7 and 9 keep 2, 6 and 8
  states and give the energies of chi=2, 6 and 8. Read the kept dimension
  from ``env.C1`` when you scan chi.
- ``compute_energy_ctm_tensor`` raises ``ValueError`` for a charged ``A`` with
  an env that was not built for it. An example is the env of the general
  ``ctm_tensor`` on ``todense(A)``. The general ``ctm_tensor`` refuses the
  charged ``A`` itself and names the bond (#1210).
- Cost, on a charged D=2 U(1) state (the #762 fixture, CPU,
  ``conv_tol=1e-10``): the 2-sublattice sweep took 12 s at chi=8 (54 sweeps)
  and 30 s at chi=16 (164 sweeps). ``ctm_tensor_c4v`` on ``todense(A)`` took
  1.6 s and 1.8 s, and the energies agree to 4e-10. At D=2, the block
  bookkeeping costs more than the blocks save.
- A dense CTM is not always a reference for a charged state: its truncation
  does not keep the (q, ``sym.dual(q)``) pairs exact. On a monomer-dimer U(1)
  state (``vc = [0, 1]``) at chi=8, the energies of the dense ``ctm_tensor`` and
  of the block-sparse ``ctm_tensor_2site(A, negate(A))`` differ by 5.1e-2.

### 2-site CTM (``ctm_tensor_2site``)

For checkerboard (A/B sublattice) unit cells. Maintains separate environments
for each sublattice.

- Supports Heisenberg antiferromagnet, Néel order, and other models with
  2-sublattice structure.
- Also available for general multi-site unit cells via ``ctm_multisite``.

## Configuration

CTM is configured via ``CTMConfig`` (used in iPEPS pipelines) or directly
via function arguments:

```python
from tenax import CTMConfig

ctm_cfg = CTMConfig(
    chi=32,                      # environment bond dimension
    max_iter=100,                # maximum CTM iterations
    conv_tol=1e-10,              # convergence tolerance on corner singular values
    forward_gauge="auto",       # "auto" (default), "phase", "bond_phase", "qr", "sigma", or "none"
    projector_method="svd",     # "svd" (Fishman, default), "eigh", or "qr"
)
```

### Growing chi inside CTM convergence

The recommended way to let the environment bond dimension grow is the in-CTM
χ-bump of variPEPS §2.8.2 (Naumann et al., SciPost Phys. Lect. Notes 86, 2024):
set ``ctmrg_heuristic_increase_chi=True`` together with a ``chi_max`` ceiling.
CTM convergence then raises ``chi`` by ``ctmrg_heuristic_increase_chi_step_size``
whenever the smallest kept singular value (relative to the largest) of a
projector SVD exceeds ``ctmrg_heuristic_increase_chi_threshold``, so the
environment is always converged at the new χ before the optimizer sees it.

```python
ctm_cfg = CTMConfig(chi=9, chi_max=16, ctmrg_heuristic_increase_chi=True)
```

This avoids the zero-padded-environment cliff-edge artifact that the legacy
end-of-outer-step ``chi_auto_bump`` and the scheduled ``chi_ramp`` (below)
introduce between L-BFGS steps. Both legacy knobs still work but emit a
``DeprecationWarning`` (issue #512) and will be removed in a future release.

### Chi ramping (deprecated)

```{warning}
``chi_ramp`` is deprecated and emits a ``DeprecationWarning`` (#512). Replace
``chi_ramp=[(9, 20), (12, 20), (16, 20)]`` with
``chi=9, chi_max=16, ctmrg_heuristic_increase_chi=True``.
```

The ``chi_ramp`` field runs CTM convergence in stages at increasing chi,
reducing total cost by doing cheap sweeps at small chi before the final
convergence:

```python
ctm_cfg = CTMConfig(
    chi=32,
    chi_ramp=[(8, 10), (16, 10), (32, None)],  # (chi, num_sweeps)
)
```

Each tuple is ``(chi, num_sweeps)``. The last entry (or any with
``num_sweeps=None``) runs to convergence. Environments are
re-initialized when chi changes between stages. Benchmarks show
1.2–2.1× speedup on GPU with identical energies.

### Forward gauge

The ``forward_gauge`` parameter controls how gauge ambiguity is resolved
after each CTM sweep. Five modes are supported, plus the ``"auto"`` default:

| Value | Description |
|-------|-------------|
| ``"auto"`` (default) | Resolved per path (``resolve_forward_gauge``): ``"bond_phase"`` on the fused implicit-AD path with no ``chi_ramp`` and ``ctm_ad_mode=None``; ``"phase"`` everywhere else (explicit AD, split CTM, ``chi_ramp``, ``ctm_ad_mode`` engines, legacy ``ad_utils`` paths). Never warns. |
| ``"phase"`` | variPEPS-style Frobenius normalization + phase fixing. Cheapest gauge fix. Applied by ``ctm_energy_implicit`` (accepted on the implicit path, 1-site and 2-site) and the legacy ``ad_utils`` paths. What ``"auto"`` resolves to off the implicit path, but ``optimize_gs_ad``'s explicit and split energies apply no forward gauge; explicit AD refuses it set explicitly (#1074). |
| ``"bond_phase"`` | Implicit-AD path only (``ctm_energy_implicit``): ``"phase"`` plus one sign/phase per chi index of every bond family, aligned to the previous environment (#841). An exact gauge transform that pins the per-bond-index signs the projector SVD re-draws each sweep. On the 2x2 recipe, a bosonic env (dense or symmetric) with exactly degenerate corner values also gets the aligned sweep (see "Degenerate corner values" below, #1136). What ``"auto"`` runs on the implicit path; set explicitly elsewhere, it raises. |
| ``"qr"`` | Legacy QR decomposition on corners with sign-fixed diagonal. Fast and stable for simple update and forward-only CTM. |
| ``"sigma"`` | Transfer-matrix eigenvector alignment via power iteration. Required for element-wise CTM convergence at large chi (1-site path). ``optimize_gs_ad`` refuses it on both AD paths (#808, #1074). |
| ``"none"`` | No gauge fix. Diagnostic / benchmark mode only — isolates the cost of gauge fixing from the rest of the sweep. Not recommended for production runs. |

Without a gauge fix, the ``eigh`` projector CTM converges spectrally (corner
singular values stabilize) but is chaotic element-wise — the individual
tensor entries keep fluctuating between iterations, which makes implicit
differentiation ill-conditioned. ``forward_gauge="phase"`` fixes this with
negligible overhead, while ``forward_gauge="sigma"`` is appropriate when
strict element-wise convergence is needed at large chi.

### Degenerate corner values (#1136)

When the kept corner spectrum has exactly degenerate values, for example the
pairs of a spin-symmetric simple-update state, the projector SVD returns a
new basis inside each degenerate block on every sweep. The move's per-tensor
phase rule then gives each output tensor its own sign. A gauge that is
applied to the environment after the sweep cannot undo this: it must solve a
sign-assignment problem. On a D=3 χ=16 simple-update Heisenberg state (16
kept corner values = 8 exact pairs) the element-wise residual stayed at 0.64
after 1000 sweeps, while the spectra and the energy were stationary.

With ``forward_gauge="bond_phase"`` on the 2x2 recipe, a bosonic environment
(dense, or a non-fermionic ``SymmetricTensor`` one, #1274) whose input corners hold an exact pair of kept values (two values within
1e-9 of each other relative to the largest, both above 1e-8 of it) gets an
*aligned* sweep: after each direction's moves, every bond family that the
direction created is rotated by one unitary ``V`` (``V`` on out-legs,
``conj(V)`` on in-legs, an exact gauge) onto the sweep's input, and the
move's phase rule is applied again. ``V`` comes from the tensors that no
later move of the sweep changes (a corner is final only after its second
move), as one polar factor per family and charge sector, refined by
alternating polar factors where a corner does not fix it (the first
direction, rank-deficient corners). At a fixed point the sweep then returns
its input element by element. Measured from a cold start, element-wise
residual, no other change:

| state | plain bond_phase loop | aligned |
|---|---|---|
| D=3 χ=16 SU (400 steps) | 0.64 after 1000 sweeps | below 1e-13 at sweep 57; at most 1.2e-14 over the last 20 of 200 sweeps |
| D=3 χ=8 SU (100 steps) | 0.63 after 250 sweeps (best 7e-9) | 1.0e-14 after 250 sweeps |

A symmetric environment is aligned per charge sector. On a symmetric state an
exact pair matters only if it lies inside one charge block: the block-sparse
SVD cannot rotate one sector into another. Measured on the D=3 χ=8 SU state
above (U(1)-Sz, 100 steps at dt=0.05), cold start, element-wise residual:

| environment | plain bond_phase loop | aligned |
|---|---|---|
| U(1): each pair split across the +q and -q blocks | converged, 18 sweeps (3.8e-13) | converged, 18 sweeps (3.7e-13) |
| the same tensors relabelled to Z2 (q mod 2): each pair inside one block | not converged after 300 sweeps (0.35) | converged, 18 sweeps (3.7e-13) |

Every other sweep is the plain one, bit for bit: a state without pairs, where
the plain loop already converges element-wise (the smallest gap measured on
the non-degenerate test states was 3.1e-5), and every fermionic environment.
On a fermionic simple-update state without pairs the aligned loop did not
converge (element-wise 0.24, plain 1.5e-13): its first direction starts from
intermediate corners, and there they are in the wrong sign basin. So a
degenerate fermionic state still does not converge element-wise (#1274).

``V`` is a gauge choice: the energy and every RDM are unchanged, and ``V``
is computed from ``stop_gradient`` inputs and applied as a constant in the
implicit backward.  The forward, the stationarity check and the backward all
run the aligned sweep, so they share one fixed point.

**No silent gauge promotion.** Only the ``"auto"`` default is resolved;
``optimize_gs_ad`` passes an explicitly configured ``forward_gauge`` through
unchanged.  Set it explicitly (e.g. ``"phase"``) to override the default.

### Projector methods

``projector_method`` selects how each sweep truncates back to χ:

| Value | Description |
|-------|-------------|
| ``"svd"`` (default) | Fishman two-projector SVD with safe singular-value handling. |
| ``"eigh"`` | Hermitian eigendecomposition of the corner density matrix. |
| ``"qr"`` | Reduced-corner QR-CTMRG isometry (Zhang, Yang & Corboz, arXiv:2505.00494). |

```{warning}
**``projector_method`` is consulted only on the ``"1x1"`` recipe, and that
recipe is deprecated (#911).** The ``"2x2"`` default hardcodes Fishman SVD and
ignores this parameter entirely -- ``svd``/``eigh``/``qr`` give bit-identical
``2x2`` energies.

This page used to say "set ``gs_recipe="1x1"`` + ``gs_projector_method="qr"`` to
run reduced-corner QR-CTMRG under the implicit-diff AD optimizer". Do not: #911
measured that recipe reaching **no** fixed point in any reachable
configuration, for any state with D > 1. (D=1 is the one exception -- rank 1 is
the maximum reachable corner rank there, so the collapse is vacuous and ``1x1``
matches ``2x2`` exactly -- but the recipe is still being removed.)
Under ``svd`` it collapses the corner to rank 1; under ``eigh``/``qr`` it holds
full rank but limit-cycles, with the energy ranging over 3.4e-3--4.9e-3 across
the last 40 of 240 sweeps.

For ``qr`` or ``eigh`` on a C4v-symmetric state, use ``ctm_tensor_c4v`` -- a
different function that calls the same projector and runs all three methods at
full rank. It does not always reach the fixed point of ``recipe="2x2"`` (#833).
On 6 random C4v-symmetric D=3 states at chi=12, 4 agree with ``2x2`` to 1e-14.
On the other 2, both runs converge, and the energies differ by 7.6e-4 and
1.7e-3 (relative). It is not known which fixed point is correct. The
SymmetricTensor/block-sparse ``"qr"`` path is a later phase.
```

### AD backward method

`CTMConfig.adjoint_method` picks the implicit-AD adjoint solver:
`"fixed_point"` (default) runs the fused Neumann loop and falls back to GMRES
when it does not converge; `"gmres"` goes straight to the single-matvec GMRES
solve.  `ad_backward_method` is deprecated and has no effect: it selected a
legacy backward (`ad_utils.ctm_tensor_converge`) that no entry point runs
(#292).  See {doc}`ipeps_ad_paths` for the complete recommended
configuration.

## Example — standalone CTM

```python
from tenax import ctm_tensor, ctm_tensor_c4v, compute_energy_ctm_tensor

# A is an iPEPS site tensor (DenseTensor or SymmetricTensor)
# with 5 legs (u, d, l, r, phys).  ctm_tensor refuses a charged C4v
# SymmetricTensor with a ValueError (#1210); ctm_tensor_c4v runs it.
env, _ = ctm_tensor(A, chi=32, max_iter=100, conv_tol=1e-10)  # (env, max truncation error)
E = compute_energy_ctm_tensor(A, env, hamiltonian_gate, d=2)

# Or with C4v symmetry (1-site, no sublattice; a charged SymmetricTensor A
# describes the 2-sublattice state (A, negate(A)), see "Charged input" above)
env_c4v = ctm_tensor_c4v(A, chi=32, max_iter=100, conv_tol=1e-10)
E_c4v = compute_energy_ctm_tensor(A, env_c4v, hamiltonian_gate, d=2)
```

(ctm-convergence-check)=
## Checking whether the CTM actually converged

`ctm_tensor`, `ctm_split` and the deprecated `ctm` and `ctm_2site` return an
environment whether or not the sweep met `conv_tol` — running out of `max_iter`
is not an error. Pass `return_meta=True` for a `CTMConvergenceInfo` saying which
happened, rather than inferring it from an energy that silently moves with
`max_iter` (#839). `info.diff` is the convergence criterion — the change in the
corner singular values, not in the energy. `ipeps()` performs this check itself
and warns.

`ctm_tensor` returns the info as a *third* element after
`(env, max_truncation_error)`:

```python
from tenax import ctm_tensor
from tenax.algorithms._ctm_diagnostics import env_is_collapsed

env, eps_T, info = ctm_tensor(A, chi=16, max_iter=100, return_meta=True)
if not info.converged:
    # inf means the criterion never produced a value: either fewer than two
    # sweeps ran, or a compared corner could not show change and the
    # criterion refused to certify it (#898).  More sweeps fix the first, and
    # a corner that recovers to rank > 1; they do not fix one that stays at
    # rank 1.  A rank-1 corner is exact when no correlation crosses it, as in a
    # product or a dimer state, and it is also what the collapse of #747
    # leaves.  In both cases the edge tensors can still move: compare the
    # energy at two values of max_iter.  A zero or non-finite corner is broken.
    reason = "rank <= 1" if env_is_collapsed(env) else "budget"
    print(f"not certified ({reason}): {info.n_iter} sweeps, diff {info.diff:.2e}")
```

`ctm_tensor` also takes a keyword-only `min_iter` (default 1; #976). With it,
`converged` is set only after `min(min_iter, max_iter)` sweeps, QR warm-up
sweeps included: until then the loop keeps sweeping, even when the criterion
is already below `conv_tol`. The cap at `max_iter` keeps a small budget
convergeable, and `0` sets no minimum. The `CTMConfig`-based entry points
apply the same rule with `CTMConfig.min_iter` (default 10): `ctm()` passes it
to `ctm_tensor(min_iter=...)`, and `ctm_2site()` and `ipeps()` to the
multisite loop of `ctm_tensor_2site`. `CTMConfig` raises `TypeError` on a
`min_iter` that is not an integer, or is a bool, and `ValueError` on a
negative one, when it is built, by its constructor or by
`dataclasses.replace`. So a bad value given to a config is refused at every
entry point that takes one, `ctm_split()` included. Setting `min_iter` on a
config after it was built runs no check. The two loops check the value that
they receive, before they build anything, so `ctm()`, `ctm_2site()` and
`ipeps()` refuse such a value; `ipeps()` reaches its loop only after the
simple update. `ctm_split()` does not check such a value, and the AD
optimizers check it only when they rebuild the config, at a step of a
schedule or when chi grows.

`ctm_tensor_2site` warns instead when the environment is not converged (or
the hold test left it unverified). Pass `strict=True` to raise
`CTMNotConvergedError` in its place (#1059); the default `strict=False` warns
and returns the environment.

### Which criterion implicit AD needs (#1013)

`CTMConfig.ctm_conv_method` is `"elementwise"` (compare the env tensors
between sweeps) or `"sv"` (compare the corner singular values). Implicit AD
requires `"elementwise"`, and `optimize_gs_ad` refuses `"sv"`. The implicit
adjoint needs the env to be a fixed point of the gauge-fixed step. `"sv"`
certifies only the corner spectra, so it can stop on an env that still
moves.

Measured on `main` (94186880), CPU, float64, `ctm_energy_implicit` with
`forward_gauge="bond_phase"`, `conv_tol=1e-10`. "Stationarity" is the #841
residual of one more step (threshold 1e-8). "Warm vs cold" is the relative
gradient difference between a cold start and a start from the env of a
nearby state, the property #351 protects.

| state | criterion | sweeps (cold) | stationarity (cold / warm) | warm vs cold |
|---|---|---|---|---|
| D=4 1-site, χ=16 (`docs/benchmarks/d4_chi_scaling/A_opt.pkl`) | elementwise | 24 | 1.9e-11 / 2.0e-11 | 3.7e-9 |
| | sv | 21 | 2.6e-10 / 2.6e-10 | 4.4e-9 |
| D=3 1-site, χ=16 (40 AD steps, E = -0.668031755611) | elementwise | 33 | 3.6e-11 / 2.8e-11 | 5.6e-8 |
| | sv | 24 | **1.2e-8 / 1.8e-8** | **3.8e-5** |

- On both states the gradient agrees with a central finite difference
  (h = 1e-3, 3e-4, 1e-4) within the FD uncertainty, 1.6e-8 (D=4) and 6.0e-8
  (D=3). That FD cannot separate the two criteria. Stationarity and
  warm-vs-cold can: on D=3, `"sv"` stops above the #841 threshold, and its
  warm- and cold-start gradients differ 700 times more.
- On a state with exactly degenerate corner values (#1136; D=3 simple update,
  χ=8), `"elementwise"` on `main` never converges (stationarity 1.19), and
  reports that. `"sv"` reports convergence at stationarity 7.4e-7 (cold) and
  4.8e-3 (warm). With the aligned sweep of #1136, both are stationary
  (6.2e-11 and 1.7e-10).
- For a forward-only run (a χ scan, one energy), `"sv"` is fine: the energy
  does not depend on the gauge, and `"sv"` stops a few sweeps earlier.

(ctm-hold-test)=
## Mixing for two-state cycles

`CTMConfig(ctm_mixing=β)` (default `0.0`, off) damps the element-wise CTM
forward, `E ← (1−β)·F(E) + β·E`. That maps a fixed-point multiplier λ to
`(1−β)λ + β`, so a sweep stuck in an exact two-state cycle (λ ≈ −1, the χ=20
case of #1060) converges with β ≈ 0.3. The price is slower convergence of
modes with λ near +1.

- Fixed points are unchanged. Convergence is still certified on the
  undamped residual `|F(E) − E|`, and the implicit backward linearises the
  undamped `F`.
- Requires `forward_gauge="bond_phase"` and `ctm_conv_method="elementwise"`:
  averaging is only meaningful between environments in one fixed gauge.
- A sweep whose start and output differ in layout (leg order, flows or
  dimensions) is a plain step that cannot certify convergence; mixing
  resumes on the next sweep. That is the first sweep of every cold start:
  the initial environment does not use the step's leg order and flows.
  Before #1239 every cold start with `ctm_mixing > 0` raised a
  `ValueError`, so `optimize_gs_ad` failed at step 1.
- `CTMConvergeInfo.step_multiplier` reports the signed λ estimate of the last
  two sweeps: near −1 is a flip cycle mixing cures, near +1 a slow
  contraction it slows further, NaN fewer than two comparable sweeps. A log
  therefore names which failure an unconverged forward hit.
- When that multiplier is −0.9 or below, the `CTMNotConvergedError` /
  `CTMNotConvergedWarning` message calls it a two-state cycle and suggests
  `ctm_mixing` between 0.5 and 0.9. Mixing does not cure every cycle, and
  it costs sweeps where the plain forward converges. Measured on warm starts
  from the symmetric 2-site XXZ benchmark (D=3, χ=16, S5 checkpoints 40–49):
  of 16 forwards that converge with and without mixing, β=0.5 needed 3.9×
  the sweeps in total (1.6–8.3× per forward; same energy to 6e-10). Of the
  two forwards that cycle without mixing, one (the step-51 forward)
  converged in 10 sweeps for β from 0.4 to 0.9 but still cycled at β=0.3;
  the other still cycled for every β from 0.5 to 0.9. So turn mixing on
  where a cycle is reported, not as a default.
- Mixing does not cure a forward that wanders without a sign pattern (the
  χ=14 case of #1060).

## Anderson acceleration

`CTMConfig(ctm_anderson_depth=m)` (default `0`, off) replaces the plain
update with type-II Anderson acceleration (Walker & Ni, SIAM J. Numer. Anal.
49, 1715 (2011)) on the gauge-fixed environment, #1264. Each sweep fits the
residual `F(E) − E` with the last `m` residual differences (a real least-squares
problem) and extrapolates. Linear mixing damps every mode by one factor;
Anderson fits several modes at once, without a β to tune.

- Same requirements and guarantees as mixing: `forward_gauge="bond_phase"`,
  `ctm_conv_method="elementwise"`, convergence certified on the undamped
  residual, and the implicit backward linearises the plain `F`. The gradient
  at a converged environment is the same with and without Anderson
  (measured: relative difference 4.5e-13, D=2 χ=8).
- `ctm_mixing=β` then damps the Anderson update. With an empty history (the
  first sweep, after a restart) the update is plain mixing.
- The history restarts on a layout or χ change (a cold start's first sweep,
  an in-CTM χ bump), when its least-squares problem stays ill-conditioned
  after the oldest columns are dropped, and when the residual after an
  accelerated step grows more than tenfold.
  `CTMConvergeInfo.anderson_restarts` counts the last two.
- Near the fixed point the extrapolation amplifies the step's round-off, and
  the residual stalls at about 1e-9 (2-norm). After 10 accelerated sweeps
  without a new smallest residual, Anderson stops for the rest of the call and
  the loop takes plain (mixed) steps; `CTMConvergeInfo.anderson_stalled`
  reports it. So Anderson saves sweeps down to about `conv_tol=1e-9` and none
  below. On one near-product D=2 χ=8 state it stalled at 1e-10 element-wise
  and the plain steps after it did not certify `conv_tol=1e-11` in 400 sweeps,
  where plain iteration from the cold start did (348 sweeps). Keep
  `conv_tol` at 1e-8 to 1e-9 with Anderson.
- `CTMConvergeInfo.step_multiplier` is NaN under Anderson: successive
  residuals no longer come from one linear map.

Measured on the `varipeps_compare` 2-site χ=16 starts (CPU, float64, cold
start, `conv_tol=1e-8`, 300 sweeps, no plateau bail):

| start | plain | m=3 | m=5 | m=8 | m=5, β=0.5 |
|---|---|---|---|---|---|
| D=2 | converged, 82 sweeps | converged, 19 | converged, 19 | – | – |
| D=3 (#1238) | not converged, 2.0e-2 | not converged, 8.2e-3 | not converged, 2.3e-2 | not converged, 2.4e-2 | not converged, 9.2e-3 |

The numbers after "not converged" are the last element-wise residuals. On
the #1238 start every depth stalls, with a best 2-norm residual of about
1.1e-2, and ends on plain steps. So Anderson is an option to try on a slow
forward, not a cure for every forward that does not converge.

## A converged CTM can be a saddle: the hold test

`conv_tol` compares *successive* sweeps, and that cannot tell an attractor
from a saddle: at a saddle successive sweeps agree to 1e-10 while a small
displacement grows every sweep (#1035 measured one on a fermionic D=3 χ=12
state, escaping at ×1.041/sweep to a stable fixed point 1.4e-2 away).
`ctm_tensor_2site` and `ctm_multisite` can therefore run a **hold test**
once the criterion passes (opt-in: pass `hold_sweeps=40`; the default `0` is
off): two copies perturbed by
`hold_perturbation` (relative, default 1e-6; independent deterministic
directions) and the point itself are stepped side by side, and each
displacement is measured in a gauge-invariant metric (per-leg, per-sector
singular values of every environment tensor, blind to χ-bond order and
signs) and renormalised whenever it shrinks 1e-3 — a power iteration, so a
weakly excited unstable direction still surfaces. The point is accepted only
if every direction's fitted growth rate over the last `hold_sweeps // 2`
sweeps (default window at 40) is below 1 — never on early contraction alone;
a fit that still grows is re-tested on later windows up to
`3 * hold_sweeps`, since a stable point can amplify a perturbation for a
while before contracting it. On a saddle the loop keeps iterating from the
perturbed point and walks on to the attractor. If `max_iter` runs out first
— hold steps count toward it, three per hold sweep — it warns that the
environment is not converged; if the criterion passes with fewer than
`3 * hold_sweeps` steps left, it stops, reports the sweeps actually run, and
warns that the point is unverified. A pass means no growth was seen
within the window, not a proof: a weakly excited unstable mode that grows
only slightly faster than slowly decaying stable modes can need more sweeps
than the window to show (e.g. ×1.01 against ×0.99 takes ~230). The metric is
also per tensor, so a mode that rotates one side of a shared χ bond relative
to the other is invisible to it. With the default `hold_sweeps=0` the loop uses successive-sweep
agreement alone, as before.

`ctm_hold_test` runs the same test on any environment, e.g. a seed before it
goes to `optimize_gs_ad(envs_init=...)` or the environment an implicit-AD
forward returned:

```python
from tenax import ctm_hold_test

held = ctm_hold_test({(0, 0): A, (1, 0): B}, {(0, 0): env_A, (1, 0): env_B}, chi=12)
print(held.passed, held.rate)  # rate: fitted per-sweep growth, < 1 = attractor
```

(split-ctmrg)=
## Split-CTMRG

```python
from tenax import CTMConfig, ctm_split, compute_energy_split_ctm

# Split-CTMRG keeps ket/bra layers separate for O(χ³D³) projector cost
# instead of O(χ³D⁶). That is a projector-cost bound, not a peak-memory one:
# measured against the fused path it buys ~1.5x in chi at D=8 and ~2x at D=12
# on one GPU, and nothing at D=10 (#825).
config = CTMConfig(chi=20, max_iter=100, chi_I=10)
env = ctm_split(A, config)
E = compute_energy_split_ctm(A, env, gate, d=2)
```

Split-CTMRG keeps the ket/bra layers as separate CTM environment tensors, for
O(χ³D³) *projector* cost instead of O(χ³D⁶), and works with both
`DenseTensor` and `SymmetricTensor` via the Tensor protocol (Naumann et al.,
arXiv:2502.10298). This is a projector **cost** bound, not a peak-memory one:
the realized `value_and_grad` peak is 1.02–2.7× below the fused path depending
on χ, and converges to ~1× at the memory ceiling (#825).

Energy entry points: `compute_energy_split_ctm_tensor_2site` and
`compute_energy_split_ctm_tensor_multisite` cover 2-site checkerboard and
multisite unit cells (kagome PESS, etc.) at large D; ``ctm_split_tensor`` /
``compute_energy_split_ctm_tensor`` are the single-site Tensor-protocol
versions (see {doc}`ipeps`).

### Split-CTM AD ground-state optimization

`optimize_gs_ad` with `CTMConfig(fuse_virtual_legs=False)` drives the
single-site optimizer (`unit_cell="1x1"`) **and** the 2-site checkerboard
optimizer (`unit_cell="2site"`) through the split χ²·D⁴ forward instead of the
fused χ²·D⁶ double layer.

- **Recipe.** Both run on the default `gs_recipe="2x2"` (single-site since
  #746); `gs_recipe="1x1"` remains reachable but collapses the environment to
  rank-1 corners and is bisection-only — see #726.
- **Gradient.** Implicit AD via a Γ-gauge-fixed fixed-point `custom_vjp`
  (Neumann backward; the 2-site case differentiates the coupled
  `(env_A, env_B)` fixed point), with the line-search probe, warm-start, and
  final environment all routed through the same split forward (returns
  `SplitCTMTensorEnv`). The implicit gradient matches the trusted explicit-AD
  gradient to machine precision in the non-degenerate regime (~1e-15; the
  SU(2)-symmetric Heisenberg point carries a degenerate-SV SVD-backward floor
  on the explicit reference).
- **Scope.** The split CTM is dense-only and experimental (frozen by design):
  `SymmetricTensor` input, U(1)/Z_n or fermionic, is refused with
  `NotImplementedError`; symmetric iPEPS uses the fused CTM
  (`fuse_virtual_legs=True`).  Its memory win is a large-D effect, where
  symmetric iPEPS-AD in tenax already loses to dense, so the symmetric split
  path was dropped rather than kept frozen (it had carried #907, #1024 and
  #1048).
- **Fixed χ.** The χ-changing knobs are rejected on this path.
- **Memory.** The win over fused is a large-D effect (D≳16). Measured at
  `recipe="2x2"` on one A100-80GB it reaches χ=96/48/32 at D=8/10/12 against
  the fused path's χ=64/48/16, i.e. 1.5× / 1.0× / 2.0× in χ, and the per-cell
  peak advantage shrinks from 2.66× at χ=16 to 1.02× at the ceiling (#825).

References: Naumann et al., arXiv:2502.10298.

## Chi sector layout and the layout seed

With `SymmetricTensor` input, each chi leg of the environment splits into
charge sectors.  The *layout* is the size of each sector on every leg.  Under
AD the traced projector keeps the layout it is handed (#929), so a 2-site AD
run seeded with `envs_init` optimizes on that layout.  `symmetric_layout_seed`
builds that seed:

```python
from tenax import layout_of, same_layout, symmetric_layout_seed

seed = symmetric_layout_seed(A, B, gate, ctm_cfg, forced_sweeps=300)
envs_init = seed.envs_init
```

It converges an eager 2-site CTM from a cold start, so the layout can change
between sweeps (#1098).  Then it runs `forced_sweeps` more sweeps with no
convergence stop.  `stable` is False when those sweeps move the energy by
`energy_tol` (default `1e-10`) or more, or change the layout: a cold CTM can
certify convergence on a point it later leaves (#1096).

The result fields:

- `envs_init`, `layout` — the cold environment and its layout
  (`layout_of(envs_init)`).
- `energy_cold`, `energy_forced`, `stable` — the forced-sweep check.
- `cold_converged`, `cold_iterations` — the cold solve's status.
- `cut_gap` — the smallest relative gap `(s[chi-1] - s[chi]) / s[chi-1]` over
  all corners, read from a second cold solve at `chi + gap_extra_chi`
  (default 4).  A value near 0 means the cut at `chi` falls inside a
  (near-)degenerate set, so the layout is not unique.  Example: for the D=2
  U(1) XXZ Δ=0.3 state at chi=8, the cut splits a 3-fold degenerate triplet
  (s/s0 = 9.36709e-3 in sectors -4, 0, +4) and `cut_gap` is roundoff.
- `gap_converged` — whether that larger-chi solve converged.  If it is False,
  do not trust `cut_gap`.

`layout_of(envs)` returns the layout as a dict keyed by
`(coord, field, leg label)`.  It includes the double-layer legs, whose sectors
are fixed by the site tensors; filter on the chi legs if you need only those.
`same_layout(a, b)` compares two layouts.

Dense input is accepted; its chi legs carry one sector each.

### Ties across sectors and layout cycles (#1101)

The eager cut keeps the global top chi values over all sectors.  When the
cut falls inside a group of tied values in different sectors, tie-breaking
picks the sector.  On a model with a `+q`/`-q` symmetry (XXZ) the `+q` and
`-q` spectra tie exactly at a symmetric layout, and a chi that splits such a
pair breaks the symmetry.  Measured (U(1) XXZ Δ=0.3, D=3, 2-site, cold
`python_loop_ctm_converge`, 300 sweeps):

| chi | layout | converged | E |
|---|---|---|---|
| 8 | symmetric | yes (55 sweeps) | -0.5563475465 |
| 10 | split | no | -0.5547380056 |
| 12 | split | no | -0.5565468655 |
| 16 | symmetric | yes (193 sweeps) | -0.5567418025 |

At the symmetric layouts the `±q` values agree to 3e-15 of `s_max`.  After a
split they do not: the environment itself breaks the symmetry (at chi=12,
`q=+6` drops 9.7e-3 while `q=-6` keeps 2.2e-2).  So the split is visible only
at the cut where it happens.

The layout phase therefore warns once (`UserWarning`, naming #1101) when an
eager cut splits values tied within 1e-10 of `s_max` across sectors.  Ties
below 1e-8 of `s_max` (the zeros of a rank-deficient spectrum) do not count.
Pick a chi that keeps tied groups whole.  The phase also stops on a layout
cycle of any period (it detected only two-cycles before; a re-entered phase
cycled with period 3 and ran to the cap).  The cut itself does not change.

During the run, the optimizer re-checks the layout at every step boundary
(`gs_layout_recheck`); see {doc}`ipeps_ad_paths`.

## API

**1-site:**

- ``ctm_tensor(A, chi, ...)`` — general 4-move CTM.
- ``ctm_tensor_c4v(A, chi, ...)`` — C4v single-move CTM (a 2-sublattice sweep on charged input).
- ``compute_energy_ctm_tensor(A, env, H, d)`` — energy from CTM environment.

**2-site:**

- ``ctm_tensor_2site(A, B, chi, ...)`` — checkerboard CTM.
- ``compute_energy_ctm_tensor_2site(A, B, env_A, env_B, H, d)`` — 2-site energy.

**Multi-site:**

- ``ctm_multisite(site_tensors, lattice, chi, ...)`` — general unit cell.

## Implementation Details

The ``CTMTensorEnv`` is a ``NamedTuple`` with 8 fields:

```
C1(c1_d, c1_r)  T1(t1_l, u2, t1_r)  C2(c2_l, c2_d)
T4(t4_d, l2, t4_u)      a(u2,d2,l2,r2)      T2(t2_u, r2, t2_d)
C4(c4_r, c4_u)  T3(t3_r, d2, t3_l)  C3(c3_u, c3_l)
```

Edges carry the fused double-layer (dimension D²). Corners are χ × χ.

## References

- Nishino & Okunishi, *J. Phys. Soc. Jpn.* **65**, 891 (1996) -- CTM method.
- Corboz et al., *Phys. Rev. B* **90**, 195114 (2014) -- CTM for iPEPS.
- Francuz et al., *Phys. Rev. Research* **7**, 013237 (2025) --
  Stable AD of CTM (sigma gauge, custom SVD VJP, implicit differentiation).
