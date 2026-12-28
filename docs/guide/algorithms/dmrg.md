# DMRG

The Density Matrix Renormalization Group (DMRG) finds the ground state of a 1D
quantum Hamiltonian given as a Matrix Product Operator (MPO).

## Background

DMRG variationally optimises a Matrix Product State (MPS) by sweeping through
the chain and updating one or two site tensors at a time. At each step it
solves a local eigenvalue problem (Lanczos) for the effective Hamiltonian
projected into the MPS subspace, then truncates via SVD to control the bond
dimension.

Key properties of the Tenax implementation:

- **2-site and 1-site** variants (`DMRGConfig.two_site`).
- **Cython BLAS fast path** — fused Lanczos solver and block-sparse
  contractions via direct BLAS calls with zero Python reentry. When Cython
  extensions are available, the entire Lanczos solve runs in a single Cython
  call, eliminating Python loop overhead.
- **GPU/TPU acceleration** — `DMRGConfig(accelerator="jit")` for JIT-compiled
  sweeps on GPU/TPU; `accelerator="sharded"` for multi-GPU runs via GSPMD.
  The JIT sweeps keep `max_bond_dim` states at every bond and run
  `lanczos_max_iter` Lanczos steps: they do not read `svd_trunc_err` or
  `lanczos_tol`. With `svd_trunc_err` set, the default `accelerator="auto"`
  uses the Python loop; an explicit `"jit"` or `"sharded"` warns (#1297).
- Outer sweep loop is a Python for-loop (bond dimensions change dynamically).
- The effective Hamiltonian matvec is `@jax.jit` compiled.

## Configuration

```python
from tenax import DMRGConfig

config = DMRGConfig(
    max_bond_dim=64,       # maximum MPS bond dimension
    num_sweeps=30,         # full left-right sweep cycles
    convergence_tol=1e-10, # stop early when |dE| < tol
    two_site=True,         # 2-site DMRG (allows bond growth)
    lanczos_max_iter=50,   # Lanczos iteration cap
    lanczos_tol=1e-12,     # Lanczos convergence tolerance
    noise=0.0,             # density-matrix perturbation
    verbose=True,
)
```

## Example -- Heisenberg chain

```python
import jax
from tenax import (
    DMRGConfig, dmrg,
    build_mpo_heisenberg, FiniteMPS, U1Symmetry,
)

L = 20
mpo = build_mpo_heisenberg(L, Jz=1.0, Jxy=1.0, hz=0.0)  # U(1) block-sparse
mps = FiniteMPS.random(
    L=L, d=2, chi=4, key=jax.random.PRNGKey(0),
    symmetric=True, symmetry=U1Symmetry(), target_charge=0,  # must match the MPO type
)

config = DMRGConfig(max_bond_dim=64, num_sweeps=30, verbose=True)
result = dmrg(mpo, mps, config)

print(f"Energy:    {result.energy:.10f}")
print(f"Converged: {result.converged}")
print(f"Sweeps:    {len(result.energies_per_sweep)}")
```

## 1-site DMRG and subspace expansion (DMRG3S)

`two_site=False` runs 1-site DMRG.  It cannot grow a bond or open a charge
sector on its own, so pair it with `subspace_expansion=True` (DMRG3S) to grow
`chi` from a small start.  Both dense and symmetric (`SymmetricTensor`) MPS run
the same algorithm; the symmetric path stays block-sparse (no `todense()`).

```python
config = DMRGConfig(
    max_bond_dim=64,
    num_sweeps=20,
    two_site=False,
    subspace_expansion=True,
    hybrid_mixing=True,       # McCulloch post-expansion (default)
    expansion_num_extra=0,    # Delta per step; 0 = max(1, chi // 10)
    svd_trunc_err=None,       # optional truncation-error cut
)
```

- **`hybrid_mixing=True` (default): post-expansion.**  After each local
  solve, the site keeps its largest states and adds the `Delta` strongest
  directions of the expansion tensor `P = env . M . W` from outside the
  site's whole range, at zero weight.  The next local solve gives them their
  weight.  During the sweeps a bond holds up to `max_bond_dim + Delta`
  states, and the next SVD across it cuts it back to `max_bond_dim`.  The
  R->L half of the last sweep adds no state, so the returned MPS is within
  `max_bond_dim`.  On early convergence, closing sweeps that add no state do
  the same.  The cut changes the energy (by 0.05 at L=8, `max_bond_dim=2`,
  Delta=3), so `converged` is checked again: the closing sweeps go on until
  the energy changes by less than `convergence_tol`, or the sweep budget
  ends.  They show as extra entries in `energies_per_sweep`.  No state is
  added that the neighbor cannot carry.
- **`hybrid_mixing=False`: fixed alpha.**  `[M | alpha P]` is truncated by
  SVD (Hubig et al., PRB 91, 155115); `mixing_factor` sets alpha.

Measured on the L=10 Heisenberg chain from a `chi=2` start, `max_bond_dim=16`,
8 sweeps, energy minus the 2-site DMRG energy: dense post-expansion 2e-11,
symmetric post-expansion 1e-6 (its centre bonds reach 14-16 of 16 in that
budget), fixed alpha (both paths) below 2e-11; every bond within its
physical limit.  Keeping each bond within `max_bond_dim` at every step
instead (dropping `Delta` optimized states for the new ones) ended 4.4e-4
above plain 1-site DMRG at L=8, `chi=8`, which is why a bond may hold
`max_bond_dim + Delta` mid-sweep.  Before #1297, `hybrid_mixing=True` scaled the
expansion by a truncation error that is always 0, so the dense default never
grew a bond, and the symmetric path ignored `hybrid_mixing`,
`expansion_num_extra` and `svd_trunc_err`.  Before #1299, 1-site sweeps never
optimized the last site and stopped at a state that is not an eigenstate.

## Result object

`dmrg()` returns a `DMRGResult` named tuple:

| Field | Type | Description |
|-------|------|-------------|
| `energy` | `float` | Final ground-state energy |
| `energies_per_sweep` | `list[float]` | Energy at the end of each sweep |
| `mps` | `TensorNetwork` | Optimised MPS |
| `truncation_errors` | `list[float]` | Truncation error at each bond update |
| `converged` | `bool` | Whether energy converged within tolerance |

## MPO construction

`build_mpo_heisenberg` builds the standard 5-state MPO for the XXZ
Heisenberg model:

$$H = J_z \sum_i S^z_i S^z_{i+1} + \frac{J_{xy}}{2} \sum_i (S^+_i S^-_{i+1} + S^-_i S^+_{i+1}) + h_z \sum_i S^z_i$$

For custom Hamiltonians, see the {doc}`auto_mpo` tutorial.

## Example -- 2D Heisenberg cylinder

For 2D systems, map the lattice to a 1D chain (column-major ordering) and
use `AutoMPO` to build the long-range MPO:

```python
import jax
from tenax import AutoMPO, DMRGConfig, FiniteMPS, dmrg

Lx, Ly, N = 8, 4, 32
auto = AutoMPO(L=N, d=2)
for x in range(Lx):
    for y in range(Ly):
        # Within-ring bond (periodic y-direction)
        i, j = x * Ly + y, x * Ly + (y + 1) % Ly
        auto += (1.0, "Sz", min(i,j), "Sz", max(i,j))
        auto += (0.5, "Sp", min(i,j), "Sm", max(i,j))
        auto += (0.5, "Sm", min(i,j), "Sp", max(i,j))
        # Between-ring bond (open x-direction)
        if x < Lx - 1:
            i, j = x * Ly + y, (x + 1) * Ly + y
            auto += (1.0, "Sz", i, "Sz", j)
            auto += (0.5, "Sp", i, "Sm", j)
            auto += (0.5, "Sm", i, "Sp", j)

mpo = auto.to_mpo(compress=True)
mps = FiniteMPS.random(L=N, d=2, chi=16, key=jax.random.PRNGKey(0))
config = DMRGConfig(max_bond_dim=200, num_sweeps=15, verbose=True)
result = dmrg(mpo, mps, config)
print(f"E/N = {result.energy / N:.8f}")
```

See `examples/heisenberg_cylinder.py` for a complete working example with
4x2, 6x3, and 8x4 cylinders and exact-diagonalisation cross-checks.

## Label conventions

MPS and MPO tensors follow these leg-label conventions:

**MPS site tensors:**

- Left virtual bond: `v{i-1}_{i}`
- Physical leg: `p{i}`
- Right virtual bond: `v{i}_{i+1}`
- All sites are 3-leg; boundary sites have trivial dimension-1 bonds
  (`v_-1_0` at site 0, `v{L-1}_{L}` at site L-1)

**MPO site tensors:**

- Left MPO bond: `w{i-1}_{i}`
- Top physical (ket): `mpo_top_{i}`
- Bottom physical (bra): `mpo_bot_{i}`
- Right MPO bond: `w{i}_{i+1}`
