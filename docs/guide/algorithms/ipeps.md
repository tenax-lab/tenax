# iPEPS

Infinite Projected Entangled Pair States (iPEPS) is a variational ansatz for
2D quantum lattice models. Tenax implements the **simple update** for
optimisation and the **Corner Transfer Matrix (CTM)** method for computing
observables.

## Background

An iPEPS represents a 2D quantum state as a tensor network where each site has
a local tensor $A[u,d,l,r,s]$ with four virtual bonds and one physical index.
For translationally invariant states, a single-site unit cell suffices.

### Simple update

Fast imaginary time evolution:

1. Before each bond step, re-derive the gauge of all four bonds with the
   belief-propagation fixed point (`gauge_fix`).
2. Apply $\exp(-\delta\tau\, H_{\text{bond}})$ on the bond.
3. SVD to restore tensor-product form; truncate to bond dimension $D$.

No bond spectrum is stored between steps (#869): a non-unitary gate on one bond
changes the spectra of the others, so a stored one goes stale.

### CTM environment

The Corner Transfer Matrix method approximates the infinite environment of a
PEPS site using 8 tensors (4 corners + 4 edges):

```
C1 --- T1 --- C2
|             |
T4    [A]    T2
|             |
C4 --- T3 --- C3
```

CTM iteratively absorbs rows and columns until the corner singular values
converge. The projectors used to truncate the enlarged corners are built
from an eigendecomposition (`eigh`) of the half-row/half-column density
matrices. For AD-based optimization, use `truncated_svd_ad` instead
(see {doc}`ad_excitations`).

## Configuration

```python
from tenax import iPEPSConfig, CTMConfig

ctm_config = CTMConfig(
    chi=20,              # CTM environment bond dimension
    max_iter=100,        # maximum CTM iterations
    conv_tol=1e-8,       # convergence tolerance on corner singular values
    renormalize=True,
    forward_gauge="auto",   # "auto" (default), "phase", "bond_phase", "qr", "sigma", or "none"
)

config = iPEPSConfig(
    max_bond_dim=2,            # PEPS virtual bond dimension D
    num_imaginary_steps=100,   # imaginary time evolution steps
    dt=0.05,                   # time step size
    ctm=ctm_config,
)
```

### Forward gauge

The ``forward_gauge`` option in ``CTMConfig`` controls how gauge ambiguity is
fixed after each CTM sweep during the forward pass. Five modes are supported,
plus the ``"auto"`` default that picks one per path:

| Value | Description |
|-------|-------------|
| ``"auto"`` (default) | Resolved per path: ``"bond_phase"`` on the fused implicit-AD path (no ``chi_ramp``, ``ctm_ad_mode=None``), ``"phase"`` everywhere else. |
| ``"phase"`` | variPEPS-style Frobenius normalization + phase fixing. Cheapest gauge fix. Refused on explicit AD, where ``optimize_gs_ad``'s explicit energy applies no forward gauge (#1074). |
| ``"bond_phase"`` | ``"phase"`` plus a per-chi-index sign/phase aligned to the previous environment (#841); removes the per-index Z2 sign 2-cycle the SVD projectors re-draw each sweep. Implicit AD only; what ``"auto"`` runs there. |
| ``"qr"`` | Legacy QR decomposition on each corner with sign-fixed diagonal. Fast and stable for simple update and forward-only CTM. |
| ``"sigma"`` | Transfer-matrix eigenvector alignment via power iteration. Required for element-wise convergence at large chi (1-site path). ``optimize_gs_ad`` refuses it on both AD paths (#808, #1074). |
| ``"none"`` | No gauge fix. Diagnostic / benchmark mode only. |

**Forward gauge default**: ``forward_gauge`` defaults to ``"auto"``, which
runs ``"bond_phase"`` on the implicit-AD path and resolves to ``"phase"`` on
the explicit path, where ``optimize_gs_ad``'s explicit energy applies no
forward gauge and refuses any other value (#1074) — the implicit-AD
path in fact *requires* one of those two and validates it
(``projector_method`` in ``("svd", "qr")``, ``forward_gauge`` in
``("phase", "bond_phase")``, ``ctm_conv_method="elementwise"``). There is **no
silent gauge promotion**: if you set ``forward_gauge="phase"``, ``"sigma"`` or
``"none"`` explicitly, implicit AD takes that choice as-is (and then refuses
``"sigma"`` and ``"none"``); explicit AD refuses all three (#1074).

See {doc}`ipeps_ad_paths` for the complete post-PR-#291 recommended
configuration, benchmark results, and the split between the explicit-AD
and implicit-diff paths.

### Choosing `dt`

Larger time steps (`dt=0.1`–`0.3`) converge faster but can overshoot;
smaller steps (`dt=0.01`) are safer but need more iterations. A good
strategy is to start with `dt=0.1` for quick exploration and reduce it
for final production runs. The 2-site unit cell often benefits from
larger `dt` because the two independent tensors converge more slowly.

## Example -- 2D Heisenberg model

```python
import jax.numpy as jnp
from tenax import iPEPSConfig, CTMConfig, ipeps

# Heisenberg gate: H = Sz Sz + 0.5 (S+ S- + S- S+)
Sz = 0.5 * jnp.array([[1, 0], [0, -1]], dtype=jnp.float32)
Sp = jnp.array([[0, 1], [0, 0]], dtype=jnp.float32)
Sm = jnp.array([[0, 0], [1, 0]], dtype=jnp.float32)
I2 = jnp.eye(2, dtype=jnp.float32)

H_bond = (
    jnp.kron(Sz, Sz)
    + 0.5 * jnp.kron(Sp, Sm)
    + 0.5 * jnp.kron(Sm, Sp)
).reshape(2, 2, 2, 2)

config = iPEPSConfig(
    max_bond_dim=2,
    num_imaginary_steps=200,
    dt=0.05,  # dt=0.01 is still at -0.649916 after 200 steps
    ctm=CTMConfig(chi=10, max_iter=50),
)

energy, (A, B), (env_A, env_B) = ipeps(H_bond, initial_peps=None, config=config)
print(f"Energy per site: {energy:.6f}")  # -0.658867
```

## Result

`ipeps()` always runs the 2-site checkerboard simple update and returns a
3-tuple (it does not read `iPEPSConfig.unit_cell`, which only selects the
`optimize_gs_ad` ansatz):

| Element | Type | Description |
|---------|------|-------------|
| `energy` | `float` | Energy per site |
| `(A, B)` | `tuple[DenseTensor, DenseTensor]` | Site tensors of the two sublattices |
| `(env_A, env_B)` | `tuple[CTMEnvironment, CTMEnvironment]` | CTM environments, not necessarily converged: `ipeps()` warns when its CTM did not converge |

With `compute_energy=False` it returns `(None, (A, B), None)`.

## CTMEnvironment

The `CTMEnvironment` named tuple contains the 8 environment tensors:

- **Corners** (`C1`, `C2`, `C3`, `C4`): shape `(chi, chi)`
- **Edges** (`T1`, `T2`, `T3`, `T4`): shape `(chi, D^2, chi)`

## Using CTM standalone

`ctm_tensor()` computes the environment of one site tensor `A` repeated on
every site: a `DenseTensor` or `SymmetricTensor` with 5 legs
`(u, d, l, r, phys)`, such as the tensor that `optimize_gs_ad()` returns with
`unit_cell="1x1"`. A checkerboard pair `(A, B)` needs
`ctm_tensor_2site(A, B, chi, ...)` instead. `ipeps()` always returns such a
pair, and so does `optimize_gs_ad()` with `unit_cell="2site"`. `ctm_tensor` on
`A` alone measures the uniform state of `A`, and it raises no error. A raw
`(D, D, D, D, d)` array `data` becomes a site tensor with
`DenseTensor(data, indices)`, where the five `TensorIndex` legs are labelled
`u`, `d`, `l`, `r`, `phys` with flows `OUT`, `IN`, `OUT`, `IN`, `IN`:

```python
import numpy as np
from tenax import DenseTensor, FlowDirection, TensorIndex, U1Symmetry

D, d = data.shape[0], data.shape[4]
sym = U1Symmetry()
# A dense tensor carries no symmetry, so every charge is zero.
charges = np.zeros(D, dtype=np.int32)
phys_charges = np.zeros(d, dtype=np.int32)
indices = (
    TensorIndex.from_charges(sym, charges.copy(), FlowDirection.OUT, label="u"),
    TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="d"),
    TensorIndex.from_charges(sym, charges.copy(), FlowDirection.OUT, label="l"),
    TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="r"),
    TensorIndex.from_charges(sym, phys_charges.copy(), FlowDirection.IN, label="phys"),
)
A = DenseTensor(data, indices)
```

```python
from tenax import compute_energy_ctm_tensor, ctm_tensor

env, _eps_T, info = ctm_tensor(A, chi=20, max_iter=100, return_meta=True)
if not info.converged:
    print(f"not converged after {info.n_iter} sweeps, diff {info.diff:.2e}")
E = compute_energy_ctm_tensor(A, env, hamiltonian_gate, d=2)
```

```{warning}
`ctm()` is deprecated since 0.9.3 and emits a `DeprecationWarning`. It now runs
`ctm_tensor(recipe="2x2")` and returns the raw-array `CTMEnvironment` it always
returned, so its environments changed in 0.9.3. The 1-site sweep it ran before
often did not converge: on the Ising PEPS at beta=0.2, where C(1,0) has
Onsager's exact value, it stopped at chi=12, 16 and 32 without converging, with
C(1,0) errors of 7.6e-4, 4.3e-4 and 4.3e-4. The 2x2 recipe converges at the
same chi and agrees with Onsager's exact value to roundoff (below 1e-15). Three
behaviours differ from before:

- `ctm()` does not run under `jax.jit`, because `ctm_tensor` is a Python loop.
- `initial_env` raises `ValueError`, because `ctm_tensor` has no warm start.
- A `CTMConfig.projector_method` other than `"svd"` is ignored with a
  `UserWarning`, because the 2x2 recipe always uses Fishman SVD.
```

## 2-site checkerboard unit cell

A single-site unit cell cannot capture antiferromagnetic (Néel) order
because both sublattices share the same tensor. The 2-site checkerboard
unit cell has independent tensors $A$ (sublattice 0) and $B$ (sublattice 1).
Simple update (`ipeps()`) always uses it; for `optimize_gs_ad`, select it
with `unit_cell="2site"` in `iPEPSConfig`.

On the checkerboard every neighbour of $A$ is $B$ and vice versa, which
is the minimal unit cell for Néel-ordered states.

### Simple update on the checkerboard

```python
import jax.numpy as jnp
from tenax import iPEPSConfig, CTMConfig, ipeps

# Build a 2-site Heisenberg gate
Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])
gate = jnp.einsum("ij,kl->ikjl", Sz, Sz) + 0.5 * (
    jnp.einsum("ij,kl->ikjl", Sp, Sm) + jnp.einsum("ij,kl->ikjl", Sm, Sp)
)

# 2-site checkerboard iPEPS — captures Neel order
config = iPEPSConfig(
    max_bond_dim=2,
    num_imaginary_steps=200,
    dt=0.05,
    ctm=CTMConfig(chi=10, max_iter=40),
)
energy, (A, B), (env_A, env_B) = ipeps(gate, None, config)
print(f"Energy per site: {energy:.6f}")  # -0.658867
```

The checkerboard has **four** inequivalent bonds — `A.r<->B.l`, `B.r<->A.l`,
`A.d<->B.u`, `B.d<->A.u` — and the simple update gauges each one on its own
before every bond step, so it can follow a state that breaks the AB↔BA
symmetry (a dimerised or valence-bond phase) with no option.

With `initial_peps=None` the run starts from a Néel-like product state, index
0 on every virtual leg. `A` is mostly physical basis state `a` and `B` mostly
`b`, where `(a, b)` is the pair with the lowest bond energy ⟨ab|H|ab⟩ among the
pairs the bond Hamiltonian can move. On `heisenberg_gate()` that is up and
down; on a sublattice-rotated gate it is the same physical state in that frame.
The fully polarised pair of `xxz_gate(delta <= 0)` is excluded: it is an exact
eigenstate, and imaginary time never leaves it. Each other physical state has
an amplitude of about 1e-2, drawn independently for `A` and `B` from a fixed
seed. That gives the start an overlap with every sector of a conserved quantity
such as total Sz, and it breaks the A↔B symmetry: on the ferromagnetic
`xxz_gate(delta=-2)` the run reaches E = −1.000000 (the polarised ground state)
at 1600 steps of `dt=0.05`, and the X-basis Ising gate `X ⊗ X` reaches its
product minimum −2 at D=1.
Not a random pair: from a maximally random pair this engine converges to a
Néel state times a virtual loop at D ≥ 4 (E = −0.5 on the Heisenberg model,
#869). A supplied `initial_peps` is evolved as given. A supplied pair at
another bond dimension is resized to `max_bond_dim` when
`num_imaginary_steps` is a positive multiple of 4 (whole bond cycles);
otherwise `ipeps()` raises (#890).

#### The legacy engine (deprecated)

Until 0.9.x, `ipeps()` ran an engine that stores two spectra for the four
bonds and updates them in place. It is still there, deprecated:

```python
config = iPEPSConfig(..., su_engine="legacy")  # DeprecationWarning
```

`su_independent_bond_lambdas=True` (four stored spectra, #851) acts only with
`su_engine="legacy"`, and is deprecated too. Fermionic states always run on the
legacy engine, with no warning, because the new one has no fermionic grading
yet; use `fpeps()` for them.

The two engines have the same `dt → 0` limit, and their difference is linear in
`dt`. Measured on the Heisenberg model, the new engine's energy at a converged
β is higher by 2.6e-3·dt (D=2), 3.8e-4·dt (D=3) and 1.1e-3·dt (D=4): 2.6e-5,
3.8e-6 and 1.1e-5 at `dt=0.01`. At a short β the start decides more than the
engine: at the default 100 steps of `dt=0.01`, the new engine from the Néel
start gives −0.6247 (D=2), −0.6254 (D=3) and −0.6260 (D=4); the legacy engine
from its random start gives +0.4924, −0.4503 and −0.0063.

Neither engine makes the bonds inequivalent in the *Hamiltonian*: `ipeps()`
takes a single `hamiltonian_gate` and applies it to all four bonds, so an
anisotropic model (`Jx != Jy`) cannot be expressed today. Per-bond gates are
#883.

`ipeps()` measures the returned pair with the 2x2 recipe of `ctm_tensor_2site`
at `config.ctm.chi`, and reports half the sum of the four bond energies of the
cell. The example above prints −0.658867, and the energy is −0.6588671210 at
χ = 16, 24 and 32 (`conv_tol=1e-10`); the legacy engine gives −0.656790 for it.
Before 0.9.3 the same example printed
−0.630276, with the warning "CTM did not converge in ipeps()": `ipeps()`
measured with a legacy 2-site CTM whose two environments did not share a basis,
so its energy moved with the bond gauge of the pair, and it summed only the two
bonds that start on `A`. The −0.65933 that this guide gave as the accurate
number came from `ctm_tensor` on `A` alone, which measures the uniform state of
`A`, a different state (#900).

When you want only the simple-update state — as a warm start or fixture — skip
that measurement entirely:

```python
_, (A, B), _ = ipeps(gate, None, config, compute_energy=False)
# returns (None, (A, B), None): no CTM is run, no energy is computed
```

Simple update itself was fixed in #667; if
you have results from before that, note it converged to the product state and
that *smaller* `dt` made it worse — see the changelog.

See `examples/heisenberg_ipeps_su.py` for 1-site and 2-site unit cell examples.

(bp-gauge)=
### Belief-propagation gauge (correct bond weights)

Simple update stores each bond's Schmidt spectrum straight from the SVD that
produced it. A *non-unitary* gate on a neighbouring bond changes this bond's
Schmidt values, and they are never recomputed, so the stored weights drift away
from the spectra they are taken to be. `bp_gauge_checkerboard` re-derives all
four of them by solving the belief-propagation fixed point (bond weights on a
PEPS *are* BP messages) and re-gauges the tensors to match:

```python
from tenax import BondWeights, bp_gauge_checkerboard

# A, B are bare Vidal Gamma tensors; lam_h, lam_v are the weights they carry.
stored = BondWeights(h_AB=lam_h, h_BA=lam_h, v_AB=lam_v, v_BA=lam_v)
A, B, weights, info = bp_gauge_checkerboard(A, B, stored)
print(info.converged, info.iterations)
print(weights.h_AB, weights.h_BA)   # the two horizontal bonds, resolved separately
```

The weights are required, and are not an initial guess: in Vidal form the state
is `... Γ_A λ Γ_B ...`, so `λ` is half of what you are handing over. A fresh
random pair whose bonds really are unweighted passes `BondWeights.ones(D, D)`.

Every step is a gauge transformation, so the physical state is unchanged to
machine precision — only the weights move. Measured on simple update's own
converged D=3 output, the stored spectrum is `[1, 0.16586, 0.01564]` where the
BP-consistent one is `[1, 0.14243, 0.01130]`: 15% off on the second Schmidt
value and ~35% on the tail. Use this before reading `lambda` as a Schmidt
spectrum — entanglement entropy, truncation-error estimates, or the symmetric
gauge handed to a CTM.

This corrects the *weights*, not simple update's dynamics; it does not change
the state `ipeps()` converges to.

### `ctm_tensor_2site()` -- standalone 2-site CTM

`ctm_tensor_2site(A, B, chi, ...)` computes the environments of a checkerboard
pair `(A, B)` of `DenseTensor` or `SymmetricTensor` site tensors, such as the
pair `ipeps()` returns:

```python
from tenax import compute_energy_ctm_tensor_2site, ctm_tensor_2site

env_A, env_B = ctm_tensor_2site(A, B, chi=20, max_iter=100)
E = compute_energy_ctm_tensor_2site(A, B, env_A, env_B, H_bond, d=2)
```

It warns when the environments are not converged; `strict=True` raises
`CTMNotConvergedError` instead (see the CTM guide).

```{warning}
`ctm_2site()` is deprecated since 0.9.3 and emits a `DeprecationWarning`. It now
runs the 2x2 recipe of `ctm_tensor_2site` and returns the raw-array
`CTMEnvironment` pair it always returned, so its environments changed in 0.9.3.
The sweep it ran before built each sublattice's new boundary from that
sublattice's own corners and edges, with a projector of its own, so the two
environments did not share a basis at the A|B seams: on three D=2 simple-update
states, each in two bond gauges at χ = 6 and 8, the energy of `ipeps()` ranged
from −0.7815 to +0.8171, while `ctm_tensor_2site` agreed with the 1-site CTM of
each state to 4e-11. Three behaviours differ from before:

- `ctm_2site()` does not run under `jax.jit`, because the 2x2 recipe is a Python loop.
- A `CTMConfig.projector_method` other than `"svd"` is ignored with a
  `UserWarning`, because the 2x2 recipe always uses Fishman SVD.
- With `return_meta=True`, the fields of `info` are Python scalars, not JAX arrays.
```

### `compute_energy_ctm_2site()` -- 2-site energy

Compute the energy per site for a 2-site checkerboard iPEPS given
converged environments:

```python
from tenax import compute_energy_ctm_2site

energy = compute_energy_ctm_2site(A, B, env_A, env_B, H_bond, d=2)
```

The cell has four bonds, `A.r–B.l`, `B.r–A.l`, `A.d–B.u` and `B.d–A.u`, and two
sites, so $E/\text{site} = \tfrac{1}{2}\,(E_h^{AB} + E_h^{BA} + E_v^{AB} + E_v^{BA})$.
Before 0.9.3 this function summed only the two bonds that start on `A` (#493
fixed the same count in `compute_energy_ctm_tensor_2site`): singlets on every
`A.r–B.l` bond then read −0.75 per site instead of −0.375. `A` and `B` are raw
arrays (`A.todense()` for the tensors `ipeps()` returns); `env_A` and `env_B`
are raw-array `CTMEnvironment`s, as `ipeps()` returns them.

### AD ground-state optimization

`optimize_gs_ad()` uses automatic differentiation through the CTM
fixed-point equation to compute exact gradients of the energy with
respect to the site tensor, then optimises with optax:

```python
from tenax import iPEPSConfig, CTMConfig, optimize_gs_ad

config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=20, max_iter=100),
    gs_optimizer="adam",
    gs_learning_rate=1e-3,
    gs_num_steps=200,
    gs_verbose=True,      # print optimization progress
    gs_log_interval=10,   # print every 10 AD steps
)
A_opt, env, E_gs = optimize_gs_ad(H_bond, A_init=None, config=config)
```

Set ``gs_verbose=False`` (default) to disable console output.

#### Simple update initialization

Starting AD optimization from a random tensor can cause large gradients
and slow convergence.  Setting ``su_init=True`` runs simple update first
(using the ``num_imaginary_steps`` and ``dt`` already in the config) to
produce a physically reasonable starting point:

```python
config = iPEPSConfig(
    max_bond_dim=2,
    num_imaginary_steps=200,
    dt=0.01,
    ctm=CTMConfig(chi=20, max_iter=100),
    gs_num_steps=200,
    gs_learning_rate=1e-3,
    su_init=True,
)
A_opt, env, E_gs = optimize_gs_ad(H_bond, A_init=None, config=config)
```

When ``A_init`` is provided explicitly, ``su_init`` is ignored.

With the default ``su_engine="rewrite"``, ``optimize_gs_ad`` adds a small
generic perturbation (relative norm 1e-3, fixed seed) to the simple-update
tensors before the first step.  From the Neel start the simple update keeps
the structure of a conserved charge: on the Heisenberg gate at D=2, 84% of
the entries are below 1e-2 of the largest.  Without the perturbation, the
CTM of the first L-BFGS step did not converge at chi = 6 to 12 (#1314).  The
cause is not known yet (#1317), so the perturbation is a workaround.  The
tensors that ``ipeps()`` returns are not perturbed, and a CTM run directly on
them can stall the same way (#1317).

#### Convergence criterion

The outer loop stops when ``gs_conv_criterion`` is met, or after
``gs_num_steps``:

| Criterion | Stops when | Notes |
|-----------|------------|-------|
| ``"grad_norm"`` (default since v0.9.0) | ``‖∇E‖₂ < gs_grad_norm_tol`` (``1e-5``) | Stationarity test; variPEPS's outer criterion |
| ``"dE"`` (default before v0.9.0, deprecated) | ``\|E_k − E_{k−1}\| < gs_conv_tol`` (``1e-8``) | Also fires when a line search barely moves or right after a stall rollback, with ``‖∇E‖`` still large |
| ``"both"`` | both of the above | Most conservative |

``‖∇E‖₂`` is the L2 norm of the raw (unpreconditioned) Euclidean gradient
with respect to the optimizer's parameters — the C4v basis coefficients when
``gs_c4v=True``, the site tensors otherwise. A run that exhausts
``gs_num_steps`` returns its best state with ``converged=False`` in the
history; a non-finite gradient never counts as convergence. To restore the
pre-v0.9.0 behaviour, pass ``gs_conv_criterion="dE"`` (it emits a
``DeprecationWarning``).

#### Optimizer selection

The AD optimizer is chosen via ``gs_optimizer`` in ``iPEPSConfig``:

| Optimizer | Setting | Best for |
|-----------|---------|----------|
| L-BFGS | ``gs_optimizer="lbfgs"`` (default) | Fast convergence near minimum |
| Adam | ``gs_optimizer="adam"`` | Stable convergence, noisy gradients |
| Conjugate gradient | ``gs_optimizer="cg"`` | Memory-efficient alternative to L-BFGS |

L-BFGS and CG run a line search by default (``gs_line_search=None`` resolves
to ``True`` for them): **Hager-Zhang** (``gs_line_search_method="hager_zhang"``,
the default) or Armijo backtracking (``"armijo"``). Each trial step runs a
fresh CTM convergence to evaluate the energy, avoiding stale-environment
artifacts. Metric preconditioning (``gs_metric_precond``, Rader et al.,
arXiv:2511.09546) uses the environment metric as a natural-gradient
preconditioner.

```python
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=50),
    gs_optimizer="lbfgs",
    gs_num_steps=30,
    gs_line_search_max_steps=8,
    su_init=True,
)
A_opt, env, E_gs = optimize_gs_ad(H_bond, None, config)
```

For Adam, a **cosine learning rate schedule** (lr → lr/10) is automatically
applied when ``gs_num_steps > 20``.

#### Explicit CTM differentiation

Set ``gs_implicit_ad=False`` to backpropagate through unrolled CTM
iterations instead of using implicit differentiation (the default
``gs_implicit_ad=True`` uses implicit diff). The forward pass runs
``gs_explicit_ad_warmup`` CTM sweeps without gradient tracking, then
``gs_explicit_ad_steps`` sweeps with full backpropagation.

```python
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=50, projector_method="qr"),
    gs_implicit_ad=False,      # opt into explicit AD (default is implicit)
    gs_explicit_ad_steps=20,   # CTM steps with gradient tracking
    gs_explicit_ad_warmup=3,   # warmup steps (no gradient)
    gs_projector_method="qr",  # QR projectors scale cleanly to chi >= 16
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_num_steps=50,
)
A_opt, env, E_gs = optimize_gs_ad(H_bond, None, config)
```

Explicit AD is the **recommended** AD path on the 1-site C4v workflow
(``gs_c4v=True``). Each CTM sweep is a single move, the unrolled graph stays
manageable, and the backward pass avoids the implicit-diff linear solve
entirely.

```{note}
Leave ``forward_gauge`` at ``"auto"`` on this explicit path. Under
``optimize_gs_ad`` the explicit energy (``ctm_energy_explicit``) and its
forwards apply no forward gauge, so any other value raises
``NotImplementedError`` (#1074); only the legacy ``ad_utils`` entry points
apply the setting.
```

#### CTM convergence tolerance schedule

``iPEPSConfig.gs_ctm_conv_tol_schedule`` ramps the CTM convergence tolerance
from loose to tight across the AD optimization. It accepts a list of
``(step_fraction, conv_tol)`` pairs: at each AD step the optimizer looks up
the tolerance corresponding to the current ``step_index / gs_num_steps``
fraction and rebuilds the CTM config accordingly.

```python
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=80, conv_tol=1e-7),
    gs_num_steps=50,
    gs_ctm_conv_tol_schedule=[(0.0, 1e-5), (0.5, 1e-6), (0.8, 1e-7)],
)
```

This is an advanced tuning knob — leaving it at ``None`` (the default) uses
``ctm.conv_tol`` throughout, which is fine for most runs.

#### Chi-ramping schedule

Starting AD optimization at a large chi can be slow and unstable.
``optimize_gs_ad_chi_schedule`` runs optimization at progressively
increasing chi values, using the converged tensor from each level to
warm-start the next:

```python
from tenax import optimize_gs_ad_chi_schedule, iPEPSConfig, CTMConfig

config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=8, projector_method="qr"),
    gs_projector_method="qr",
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_c4v=True,
    su_init=True,
)

# (chi, num_steps) pairs — chi and gs_num_steps are overridden per stage
A_opt, env, E_gs = optimize_gs_ad_chi_schedule(
    H_bond, None, config, [(8, 30), (16, 20)]
)
```

This follows the approach of Zhang, Yang & Corboz (arXiv:2505.00494).
The base ``config`` provides all other settings (optimizer, line search,
metric preconditioning, etc.); only ``chi`` and ``gs_num_steps`` change
per stage.

#### Backward method selection

The backward pass for CTM implicit differentiation (``gs_implicit_ad=True``)
solves ``(I - J^T) λ = g``; ``CTMConfig.adjoint_method`` picks the solver:

| Method | Setting | Description |
|--------|---------|-------------|
| Fixed point | ``adjoint_method="fixed_point"`` (default) | Neumann loop on the fused engine, with a GMRES fallback when it does not converge. |
| GMRES | ``adjoint_method="gmres"`` | Straight to the single-matvec GMRES solve. |

``ad_backward_method`` is deprecated and has no effect: it selected a legacy
backward that no entry point runs (#292).

**To avoid the implicit-diff linear solve entirely**: set
``gs_implicit_ad=False`` (explicit AD is opt-in; the default
``gs_implicit_ad=True`` uses implicit diff). Explicit AD does not use the
``(I - J^T)`` solve at all and is the fastest path on the 1-site C4v
workflow.

```python
# Explicit-AD configuration — explicit AD + QR projectors (forward gauge not applied, #1074)
config = iPEPSConfig(
    max_bond_dim=2,
    ctm=CTMConfig(chi=16, max_iter=100, projector_method="qr"),
    gs_implicit_ad=False,  # opt into explicit AD (default is implicit)
    gs_projector_method="qr",
    gs_optimizer="lbfgs",
    gs_line_search_method="hager_zhang",
    gs_metric_precond=True,
    gs_c4v=True,
    gs_num_steps=100,
    su_init=True,
)
```

For AD-based excitation spectra on top of an optimised iPEPS, see
{doc}`ad_excitations`. For the full benchmarked recommendation (including
when to reach for ``forward_gauge="sigma"``, ``forward_gauge="none"``, or
the ``gs_ctm_conv_tol_schedule`` knob) see {doc}`ipeps_ad_paths`.

## Model gates

Pre-built 2-site Hamiltonian tensors:

- `heisenberg_gate` — dense `DenseTensor` with trivial charges.
- `heisenberg_gate_u1sz` — U(1)-Sz block-sparse `SymmetricTensor` with charges
  `[+1, −1]` for spin-↑/↓.
- `xxz_gate` — XXZ anisotropy.
- `xxz_gate_u1sz` — U(1)-Sz block-sparse `SymmetricTensor` for XXZ with charges `[+1, −1]`.
- `xxz_gate_z2` — Z2 block-sparse `SymmetricTensor` for XXZ with charges `[0, 1]` (spin-down parity).
- `xxz_z2_init_pair` — Random Z2-symmetric 2-site iPEPS pair `(A, B)` with alternating virtual charges.
- `spinless_fermion_gate` — fPEPS hopping + interaction + chemical potential
  (`FPEPSConfig.mu`), with `FermionParity` symmetry; see {doc}`fpeps`.

For honeycomb and kagome lattices see {doc}`honeycomb_kagome`.

## Split-CTMRG with Tensor protocol

The `ctm_split_tensor()` function provides a polymorphic split-CTMRG that
works with both `DenseTensor` and `SymmetricTensor` iPEPS site tensors.
It uses `bar()` (conjugate + flip flows, no charge dual) for the bra layer
instead of `dagger()`, which ensures correct physical-trace block matching
for nontrivial U(1) or fermionic charges.

```python
from tenax import ctm_split_tensor, compute_energy_split_ctm_tensor

env = ctm_split_tensor(A, chi=20, max_iter=100, chi_I=10)
E = compute_energy_split_ctm_tensor(A, env, H_bond, d=2)
```

`A` can be either a `DenseTensor` or `SymmetricTensor` with 5 legs
`(u, d, l, r, phys)`. For the 2-site/multisite entry points, the
projector-cost vs memory trade-off and split-CTM AD, see {ref}`split-ctmrg`.

## Fermionic iPEPS (fPEPS)

Tenax supports fermionic PEPS using `SymmetricTensor` with `FermionParity`
symmetry. All contractions and decompositions automatically handle Koszul
signs (fermionic anticommutation).

### Spinless fermion example

```python
import jax
from tenax import FPEPSConfig, spinless_fermion_gate, fpeps, sublattice_gap

config = FPEPSConfig(D=2, ctm_chi=8, num_imaginary_steps=200, dt=0.05, V=4.0)
gate = spinless_fermion_gate(config)
energy, (A, B), (env_A, env_B) = fpeps(gate, config, key=jax.random.PRNGKey(0))
print(f"Energy per site: {energy:.6f}")
print(f"CDW gap: {sublattice_gap(A, B, env_A, env_B):.4f}")
```

The `spinless_fermion_gate()` builds $H = -t \sum (c^\dagger_i c_j + \text{h.c.}) + V \sum n_i n_j$
as a `SymmetricTensor` with `FermionParity` charges. The simple update uses
`contract()` (sign-free) and `svd()`, whose matricization carries the
Koszul signs; see {ref}`fermionic-sign-convention`.

Use `fpeps()`, not `ipeps()`, for a fermionic state. The simple update of
`ipeps()` is graded, but its energy step makes the pair dense and drops the
fermionic signs: on a D=2 t-V pair at V=1 it gave −0.1322 where the graded CTM
gives −0.2113. So `ipeps()` with a fermionic gate or site and
`compute_energy=True` raises `NotImplementedError`. With
`compute_energy=False` it returns the simple-update state; measure that with
`ctm_tensor_2site` and `compute_energy_ctm_tensor_2site`.

The state and environment are **pairs** (#878): the t-V ground state at finite
`V` is a checkerboard charge-density wave, which is inherently two-site.
`sublattice_gap` measures that charge order — it is a one-body probe, so a
nonzero value is evidence of a CDW but a zero does *not* certify that a single
tensor would suffice. See [Fermionic iPEPS (fPEPS)](fpeps.md) for the full
statement, the warm-restart form, and the two standing caveats (seed
dependence, and #392's uncertified energy).
