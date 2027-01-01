# TRG

The Tensor Renormalization Group (TRG) is a coarse-graining algorithm for
computing the partition function of 2D classical lattice models.

## Background

Starting from a single-site tensor $T_{udlr}$ (up, down, left, right)
placed on every site of an infinite 2D square lattice, TRG iteratively
reduces the lattice size by a factor of 2 via:

1. **SVD splitting**: decompose the tensor into half-tensors along
   horizontal and vertical directions.
2. **Plaquette contraction**: contract four half-tensors around a plaquette
   to form the coarse-grained tensor.

The partition function estimate is tracked via log normalisation:

$$\frac{\ln Z}{N} = \sum_k \frac{\ln \| T_k \|}{2^{k+1}}$$

Reference: Levin & Nave, PRL 99, 120601 (2007).

## Configuration

```python
from tenax import TRGConfig

config = TRGConfig(
    max_bond_dim=16,      # maximum chi after each coarse-graining step
    num_steps=20,         # number of RG iterations
    svd_trunc_err=None,   # optional: truncation error threshold
)
```

## Example -- 2D Ising model

```python
import math
from tenax import TRGConfig, trg, compute_ising_tensor, ising_free_energy_exact

# Critical temperature of the 2D Ising model
beta_c = math.log(1 + math.sqrt(2)) / 2

# Build the initial tensor for the partition function
tensor = compute_ising_tensor(beta_c, J=1.0)

# Run TRG
config = TRGConfig(max_bond_dim=16, num_steps=20)
log_Z_per_site = trg(tensor, config)

# Compare with the exact Onsager solution
f_trg = float(-log_Z_per_site / beta_c)  # free energy per site, f = -ln(Z)/(N*beta)
f_exact = ising_free_energy_exact(beta_c)
print(f"TRG   f = {f_trg:.8f}")
print(f"Exact f = {f_exact:.8f}")
```

## Helper functions

### `compute_ising_tensor(beta, J=1.0)`

Builds the 4-leg transfer-matrix tensor for the 2D Ising model:

$$T_{udlr} = \sum_s \sqrt{Q_{u,s}} \sqrt{Q_{d,s}} \sqrt{Q_{l,s}} \sqrt{Q_{r,s}}$$

where $Q_{a,b} = \exp(\beta J \, \sigma_a \sigma_b)$.

Returns a `DenseTensor` with legs `("up", "down", "left", "right")`.

### `ising_free_energy_exact(beta, J=1.0)`

Computes the exact 2D Ising free energy per site via numerical integration of
the Onsager formula. Useful as a benchmark for TRG convergence.

(gilt-tnr)=
## Gilt-TNR

GILT (graph-independent local truncation, Hauru-Delcamp-Mizera PRB 97, 045111)
removes corner-double-line short-range entanglement from the plaquette before
each TRG step. At the Ising critical point the free-energy error at chi=16 drops
from 4.7e-6 to below 1e-6; at chi=8 plain TRG and Gilt-TNR are equal (7e-5).

```python
from tenax import GiltConfig, GiltTNRConfig, gilt_tnr, compute_ising_tensor

beta_c = 0.44068679350977147  # Onsager critical point
T = compute_ising_tensor(beta_c, symmetric=True)  # dense also works

config = GiltTNRConfig(max_bond_dim=8, num_steps=20, gilt=GiltConfig(gilt_eps=1e-6))
log_z_per_n = gilt_tnr(T, config)
```

`gilt_eps` is measured against the sum-normalized environment spectrum (the
convention of Hauru et al.'s reference code); `gilt_plaquette` is also exported
standalone for use in other coarse-graining schemes.

For the HOTRG counterpart (`gilt_hotrg`) see {ref}`gilt-hotrg`.

## Convergence

TRG accuracy improves with `max_bond_dim`. Measured for the 2D Ising model at
$\beta_c$ after 24 steps, against the closed form
$\ln Z/N = \tfrac12\ln 2 + 2G/\pi$ ($G$ is Catalan's constant):

| `max_bond_dim` | Relative error |
|----------------|----------------|
| 4 | 2.9e-4 |
| 8 | 6.9e-5 |
| 16 | 4.7e-6 |
| 24 | 1.1e-6 |
| 32 | 5.7e-7 |
| 48 | 1.8e-7 |

See `examples/ising_trg.py` and `examples/ising_hotrg.py` for full TRG and HOTRG
examples at multiple temperatures compared against the Onsager exact solution.

For better accuracy at the same bond dimension, consider {doc}`hotrg` with
`isometry="eigh"`, or {ref}`gilt-tnr` above.
