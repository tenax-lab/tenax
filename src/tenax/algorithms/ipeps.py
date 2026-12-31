"""Infinite Projected Entangled Pair States (iPEPS) algorithm.

iPEPS is a variational ansatz for 2D quantum lattice models. The state is
represented as a PEPS (Projected Entangled Pair States) tensor network where
each site has a local tensor A[u,d,l,r,s] (up,down,left,right,physical).

For infinite systems, we use a unit cell (typically 1x1 for translationally
invariant states) and compute observables using the Corner Transfer Matrix (CTM)
method to approximate the infinite environment.

This module implements:
1. Simple update: fast imaginary time evolution optimization
2. CTM algorithm: environment computation for expectation values
3. Energy evaluation using CTM environment

Reference:
- Corboz et al., PRB 81, 165104 (2010) (CTM)
- Jiang et al., PRB 78, 134432 (2008) (simple update)
"""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms import _einsum_compat
from tenax.algorithms.ipeps_config import CTMEnvironment, iPEPSConfig
from tenax.algorithms.ipeps_ctm_convergence import _ctm_2site_via_2x2
from tenax.algorithms.ipeps_rdm import _raw_rdm_peak_entries, compute_energy_ctm_2site
from tenax.algorithms.ipeps_simple_update import (
    _make_trotter_gate_tensor,
    _simple_update_checkerboard_sweep,
    _to_physical_pair,
)
from tenax.algorithms.ipeps_su import _su_evolve, _SUState
from tenax.core import EPS
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry, ZnSymmetry
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor


def heisenberg_gate(dtype=jnp.float64) -> DenseTensor:
    """Build the 2-site Heisenberg Hamiltonian as a DenseTensor.

    ``H = Sz Sz + 0.5 (S+ S- + S- S+)`` on two spin-1/2 sites, returned
    as a 4-leg tensor with labels ``(si, sj, si_out, sj_out)``.
    """
    Sz = jnp.array([[0.5, 0.0], [0.0, -0.5]], dtype=dtype)
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=dtype)
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=dtype)
    H = jnp.kron(Sz, Sz) + 0.5 * (jnp.kron(Sp, Sm) + jnp.kron(Sm, Sp))
    sym = U1Symmetry()
    charges = np.zeros(2, dtype=np.int32)
    indices = (
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="si"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="sj"),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="si_out"
        ),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="sj_out"
        ),
    )
    return DenseTensor(H.reshape(2, 2, 2, 2), indices)


def heisenberg_gate_u1sz(dtype=jnp.float64) -> SymmetricTensor:
    """Build the 2-site Heisenberg Hamiltonian as a U(1)-Sz SymmetricTensor.

    Identical numerics to :func:`heisenberg_gate`
    (``H = Sz Sz + 0.5 (S+ S- + S- S+)``) but the physical legs carry
    U(1) charges ``[+1, -1]`` for ``{up, down}`` (units of ``2*Sz``,
    matching the ``S+``/``S-`` charge-(+/-)2 convention in
    ``tests/test_observables.py``). Sz conservation makes the gate
    block-sparse. Returned as a 4-leg ``SymmetricTensor`` with labels
    ``(si, sj, si_out, sj_out)``.
    """
    Sz = jnp.array([[0.5, 0.0], [0.0, -0.5]], dtype=dtype)
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=dtype)
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=dtype)
    H = jnp.kron(Sz, Sz) + 0.5 * (jnp.kron(Sp, Sm) + jnp.kron(Sm, Sp))
    sym = U1Symmetry()
    charges = np.array([1, -1], dtype=np.int32)  # Sz = +1/2, -1/2 -> 2*Sz
    indices = (
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="si"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="sj"),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="si_out"
        ),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="sj_out"
        ),
    )
    return SymmetricTensor.from_dense(H.reshape(2, 2, 2, 2), indices)


def heisenberg_u1sz_init_pair(
    D: int, key: jax.Array
) -> tuple[SymmetricTensor, SymmetricTensor]:
    """Build a random U(1)-Sz-symmetric 2-site iPEPS pair ``(A, B)``.

    Each site tensor has 5 legs ``(u, d, l, r, phys)`` with flows
    ``u=OUT, d=IN, l=OUT, r=IN, phys=IN`` (matching
    ``_build_initial_fpeps_tensor``). Physical charges are ``[+1, -1]``
    (2*Sz, where Sz=+1/2 maps to +1 and Sz=-1/2 maps to -1); virtual
    charges cycle through ``[0, +1, -1, 0, +1, -1, ...]`` over bond
    dimension ``D`` so that the Sz-conservation law
    ``-q_u + q_d - q_l + q_r + q_phys = 0`` has non-trivial solutions
    (pure ``±1`` virtual charges produce a parity obstruction: all
    virtual contributions are even while physical charges are odd,
    giving zero valid sectors). Both tensors are Sz-conserving; the AFM
    correlations emerge from optimization within the Sz=0 sector.

    Args:
        D:   Virtual bond dimension. Must be ``>= 2``: at D=1 the only
             virtual charge is 0 and no Sz-conserving sector with a charged
             physical leg exists (the tensor would be all-zeros).
        key: JAX random key (split internally for A and B).

    Returns:
        Tuple ``(A, B)`` of SymmetricTensors.

    Raises:
        ValueError: if ``D < 2``.
    """
    if D < 2:
        raise ValueError(f"D must be >= 2 for non-trivial Sz blocks; got D={D}")
    sym = U1Symmetry()
    pattern = [0, 1, -1]
    virt_charges = np.array([pattern[i % 3] for i in range(D)], dtype=np.int32)
    phys_charges = np.array([1, -1], dtype=np.int32)

    indices = (
        TensorIndex.from_charges(
            sym, virt_charges.copy(), FlowDirection.OUT, label="u"
        ),
        TensorIndex.from_charges(sym, virt_charges.copy(), FlowDirection.IN, label="d"),
        TensorIndex.from_charges(
            sym, virt_charges.copy(), FlowDirection.OUT, label="l"
        ),
        TensorIndex.from_charges(sym, virt_charges.copy(), FlowDirection.IN, label="r"),
        TensorIndex.from_charges(
            sym, phys_charges.copy(), FlowDirection.IN, label="phys"
        ),
    )

    kA, kB = jax.random.split(key)
    A = SymmetricTensor.random_normal(indices, kA)
    B = SymmetricTensor.random_normal(indices, kB)
    return A, B


def xxz_gate(delta: float = 1.0, dtype=jnp.float64) -> DenseTensor:
    """Build the 2-site XXZ Hamiltonian as a DenseTensor.

    ``H = delta * Sz Sz + 0.5 (S+ S- + S- S+)`` on two spin-1/2 sites.

    Args:
        delta: Anisotropy parameter. delta=1 is isotropic Heisenberg,
               delta=0 is XX model, delta->inf is Ising limit.
        dtype: Array dtype.

    Returns:
        4-leg DenseTensor with labels ``(si, sj, si_out, sj_out)``.
    """
    Sz = jnp.array([[0.5, 0.0], [0.0, -0.5]], dtype=dtype)
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=dtype)
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=dtype)
    H = delta * jnp.kron(Sz, Sz) + 0.5 * (jnp.kron(Sp, Sm) + jnp.kron(Sm, Sp))
    sym = U1Symmetry()
    charges = np.zeros(2, dtype=np.int32)
    indices = (
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="si"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="sj"),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="si_out"
        ),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="sj_out"
        ),
    )
    return DenseTensor(H.reshape(2, 2, 2, 2), indices)


def _xxz_matrix(delta: float, dtype) -> jax.Array:
    Sz = jnp.array([[0.5, 0.0], [0.0, -0.5]], dtype=dtype)
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=dtype)
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=dtype)
    H = delta * jnp.kron(Sz, Sz) + 0.5 * (jnp.kron(Sp, Sm) + jnp.kron(Sm, Sp))
    return H.reshape(2, 2, 2, 2)


def _symmetric_gate(H: jax.Array, sym, charges: np.ndarray) -> SymmetricTensor:
    indices = (
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="si"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="sj"),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="si_out"
        ),
        TensorIndex.from_charges(
            sym, charges.copy(), FlowDirection.OUT, label="sj_out"
        ),
    )
    return SymmetricTensor.from_dense(H, indices)


def xxz_gate_u1sz(delta: float = 1.0, dtype=jnp.float64) -> SymmetricTensor:
    """2-site XXZ Hamiltonian as a U(1)-Sz SymmetricTensor.

    Same numerics as :func:`xxz_gate`; physical charges ``[+1, -1]`` (2*Sz).
    Unrotated: the sublattice-rotated gate does not conserve Sz (#939).
    """
    return _symmetric_gate(
        _xxz_matrix(delta, dtype), U1Symmetry(), np.array([1, -1], dtype=np.int32)
    )


def xxz_gate_z2(delta: float = 1.0, dtype=jnp.float64) -> SymmetricTensor:
    """2-site XXZ Hamiltonian as a Z2 SymmetricTensor.

    The Z2 charge is the number of down spins mod 2 (up=0, down=1); the
    Sz Sz term keeps it and S+S- / S-S+ change it by 0, so XXZ conserves it.
    """
    return _symmetric_gate(
        _xxz_matrix(delta, dtype), ZnSymmetry(2), np.array([0, 1], dtype=np.int32)
    )


def xxz_z2_init_pair(D: int, key: jax.Array) -> tuple[SymmetricTensor, SymmetricTensor]:
    """Random Z2-symmetric 2-site iPEPS pair ``(A, B)``.

    Legs ``(u, d, l, r, phys)`` with flows as :func:`heisenberg_u1sz_init_pair`;
    virtual charges alternate ``[0, 1, 0, 1, ...]``, physical ``[0, 1]``.
    """
    if D < 2:
        raise ValueError(f"D must be >= 2 for non-trivial Z2 blocks; got D={D}")
    sym = ZnSymmetry(2)
    virt = np.array([i % 2 for i in range(D)], dtype=np.int32)
    phys = np.array([0, 1], dtype=np.int32)
    indices = (
        TensorIndex.from_charges(sym, virt.copy(), FlowDirection.OUT, label="u"),
        TensorIndex.from_charges(sym, virt.copy(), FlowDirection.IN, label="d"),
        TensorIndex.from_charges(sym, virt.copy(), FlowDirection.OUT, label="l"),
        TensorIndex.from_charges(sym, virt.copy(), FlowDirection.IN, label="r"),
        TensorIndex.from_charges(sym, phys.copy(), FlowDirection.IN, label="phys"),
    )
    kA, kB = jax.random.split(key)
    return (
        SymmetricTensor.random_normal(indices, kA),
        SymmetricTensor.random_normal(indices, kB),
    )


def symmetrize_c4v(A: jax.Array) -> jax.Array:
    """Project an iPEPS tensor onto the C₄ᵥ-invariant subspace.

    Averages over the 8 elements of the C₄ᵥ point group (4 rotations
    + 4 reflections) acting on the virtual indices ``(u, d, l, r)``.
    The physical index is left unchanged.

    This is the standard symmetrization projector::

        A_sym = (1/8) Σ_{g ∈ C₄ᵥ} g(A)

    When used inside an AD loss function, JAX differentiates through
    the linear projection, effectively constraining the gradient to
    the symmetric subspace.

    Args:
        A: iPEPS site tensor of shape ``(D, D, D, D, d)`` with
           legs ``(u, d, l, r, phys)``.

    Returns:
        Symmetrized tensor of the same shape.

    Reference: Corboz, PRB 94, 035133 (2016), Sec. II.
    """
    # C₄ rotations: E, C₄, C₂, C₄⁻¹
    a0 = A  # E:    (u, d, l, r, s)
    a1 = jnp.transpose(A, (3, 2, 0, 1, 4))  # C₄:   (r, l, u, d, s)
    a2 = jnp.transpose(A, (1, 0, 3, 2, 4))  # C₂:   (d, u, r, l, s)
    a3 = jnp.transpose(A, (2, 3, 1, 0, 4))  # C₄⁻¹: (l, r, d, u, s)
    # Reflections: σ_v, σ_h, σ_d, σ_d'
    a4 = jnp.transpose(A, (0, 1, 3, 2, 4))  # σ_v:  (u, d, r, l, s)
    a5 = jnp.transpose(A, (1, 0, 2, 3, 4))  # σ_h:  (d, u, l, r, s)
    a6 = jnp.transpose(A, (3, 2, 1, 0, 4))  # σ_d:  (r, l, d, u, s)
    a7 = jnp.transpose(A, (2, 3, 0, 1, 4))  # σ_d': (l, r, u, d, s)
    return (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7) / 8.0


def build_c4v_basis(D: int, d: int = 2) -> np.ndarray:
    """Build the canonical orthonormal basis of the C₄ᵥ-invariant subspace.

    Each basis vector is the normalized sum of the canonical basis vectors
    of ℝ^{dD⁴} over one orbit of the C₄ᵥ group, which acts by permuting
    the virtual indices ``(u, d, l, r)``.  Distinct orbits have disjoint
    supports, so the vectors are orthonormal with no decomposition.  Rows
    are ordered by the smallest flat index of their orbit, and every entry
    is non-negative.

    The basis is a function of ``(D, d)`` alone.  An earlier version took
    an SVD of the symmetrized vectors, whose singular values are all
    equal, so the basis it returned depended on the BLAS kernel, and the
    same coefficients gave a different tensor on a different CPU.

    Called once at optimizer initialization (not JIT-traced).

    Args:
        D: Bond dimension.
        d: Physical dimension (default 2).

    Returns:
        NumPy array of shape ``(n, D⁴d)`` where
        ``n = d(D⁴ + 2D³ + 3D² + 2D) / 8``.
    """
    shape = (D, D, D, D, d)
    total = D**4 * d
    # The C4v elements as index permutations of (u, d, l, r); see
    # symmetrize_c4v, whose transposes these invert (the group is closed,
    # so the orbits are the same).
    perms = (
        (0, 1, 2, 3),
        (3, 2, 0, 1),
        (1, 0, 3, 2),
        (2, 3, 1, 0),
        (0, 1, 3, 2),
        (1, 0, 2, 3),
        (3, 2, 1, 0),
        (2, 3, 0, 1),
    )
    seen = np.zeros(total, dtype=bool)
    rows = []
    for flat in range(total):
        if seen[flat]:
            continue
        idx = np.unravel_index(flat, shape)
        virt, s = idx[:4], idx[4]
        orbit = sorted(
            {
                int(np.ravel_multi_index(tuple(virt[k] for k in p) + (s,), shape))
                for p in perms
            }
        )
        seen[orbit] = True
        v = np.zeros(total)
        v[orbit] = 1.0 / np.sqrt(len(orbit))
        rows.append(v)
    if not rows:
        return np.zeros((0, total))
    return np.stack(rows, axis=0)


def c4v_coeffs_from_tensor(A: jax.Array, basis: jax.Array | np.ndarray) -> jax.Array:
    """Project an iPEPS tensor onto the C₄ᵥ basis.

    Args:
        A: Tensor of shape ``(D, D, D, D, d)``.
        basis: Orthonormal basis of shape ``(n, D⁴d)`` from
            :func:`build_c4v_basis`.

    Returns:
        Coefficient vector of shape ``(n,)``.
    """
    return jnp.array(basis) @ A.reshape(-1)


def c4v_tensor_from_coeffs(
    coeffs: jax.Array,
    basis: jax.Array | np.ndarray,
    shape: tuple[int, ...],
) -> jax.Array:
    """Reconstruct a C₄ᵥ-symmetric tensor from coefficients.

    Args:
        coeffs: Coefficient vector of shape ``(n,)``.
        basis: Orthonormal basis of shape ``(n, D⁴d)``.
        shape: Target tensor shape, e.g. ``(D, D, D, D, d)``.

    Returns:
        Tensor of shape *shape*, guaranteed C₄ᵥ-symmetric.
    """
    return (jnp.array(basis).T @ coeffs).reshape(shape)


def sublattice_rotate_gate(gate: Tensor | jax.Array, d: int = 2) -> Tensor | jax.Array:
    """Apply sublattice rotation to a 2-site Hamiltonian gate.

    Performs ``H → (I ⊗ U†) H (I ⊗ U)`` where ``U = e^{iπσ^y/2}``
    is the spin-π rotation around the y-axis on the second site.
    This maps an antiferromagnetic Hamiltonian to a ferromagnetic one,
    so the Néel ground state becomes a uniform state representable by
    a single C₄ᵥ-symmetric iPEPS tensor.

    For the spin-1/2 Heisenberg model:
        ``S·S → -(S^x S^x - S^y S^y + S^z S^z)``

    Reference: Corboz, PRB 94, 035133 (2016).

    Args:
        gate: 2-site gate with shape ``(d, d, d, d)`` as a
              :class:`DenseTensor` (labels ``si, sj, si_out, sj_out``)
              or raw JAX array.
        d: Physical dimension (default 2 for spin-1/2).

    Returns:
        Rotated gate in the same format as input.

    Example::

        gate = heisenberg_gate()
        gate_rot = sublattice_rotate_gate(gate)
        # Now use single-site C4v CTM:
        env = ctm_tensor_c4v(A, chi=20)
        E = compute_energy_ctm_tensor(A, env, gate_rot)
    """
    if d != 2:
        raise NotImplementedError(
            f"sublattice rotation currently supports d=2 only, got d={d}"
        )

    is_tensor = isinstance(gate, Tensor)
    gate_arr = gate.todense() if is_tensor else jnp.asarray(gate)
    gate_arr = gate_arr.reshape(d, d, d, d)

    # U = e^{iπ σ^y / 2} = iσ^y = [[0, 1], [-1, 0]]
    U = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=gate_arr.dtype)
    U_dag = jnp.conj(U).T

    # H_rot[i,j,k,s] = U†[j,a] H[i,a,k,b] U[b,s]
    gate_rot = jnp.einsum("ja,iakb,bs->ijks", U_dag, gate_arr, U)

    if is_tensor:
        return DenseTensor(gate_rot, gate.indices)
    return gate_rot


def _wrap_as_dense_tensor(arr: jax.Array) -> DenseTensor:
    """Wrap a raw ``jax.Array`` iPEPS site tensor as a ``DenseTensor``.

    Assumes shape ``(D, D, D, D, d)`` with trivial U(1) charges
    (all zeros) and labels ``(u, d, l, r, phys)``.
    """
    arr = jnp.asarray(arr)
    D = arr.shape[0]
    d = arr.shape[4]
    sym = U1Symmetry()
    charges = np.zeros(D, dtype=np.int32)
    phys_charges = np.zeros(d, dtype=np.int32)
    indices = (
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.OUT, label="u"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="d"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.OUT, label="l"),
        TensorIndex.from_charges(sym, charges.copy(), FlowDirection.IN, label="r"),
        TensorIndex.from_charges(
            sym, phys_charges.copy(), FlowDirection.IN, label="phys"
        ),
    )
    return DenseTensor(arr, indices)


def _validate_initial_bond_dim(t: Tensor, name: str, D: int) -> None:
    """Reject an ``initial_peps`` site whose virtual bonds disagree with
    ``config.max_bond_dim`` on the default simple-update path.

    The default sweep writes a ``max_bond_dim``-sized bond into the tensor it is
    handed, so a site built for a different D fails several frames down at the
    first bond it touches -- ``cannot reshape array of shape (D0,) into shape
    [...]`` -- in both directions (growing 2->4 and shrinking 4->2), #890.  The
    signature and docstring gave no hint the two had to agree; raise a clear
    error at the boundary instead.

    The callers that can re-dimension skip this check: the rewrite engine
    when ``num_imaginary_steps`` is a positive multiple of four (whole cycles,
    #897), and the legacy engine with ``su_independent_bond_lambdas=True``.
    """
    labels = t.labels()
    virt = {
        lbl: int(t.indices[labels.index(lbl)].dim)
        for lbl in ("u", "d", "l", "r")
        if lbl in labels
    }
    if any(v != D for v in virt.values()):
        distinct = sorted(set(virt.values()))
        hint = (
            f"set config.max_bond_dim={distinct[0]} to match"
            if len(distinct) == 1
            else "give the site uniform virtual bonds equal to max_bond_dim"
        )
        raise ValueError(
            f"ipeps(): initial_peps site {name} has virtual bond dimensions "
            f"{virt}, which disagree with config.max_bond_dim={D}. The default "
            f"simple update re-dimensions a supplied state only over whole "
            f"four-bond cycles, and only if each bond's first SVD can reach "
            f"max_bond_dim: d times the product of a site's other three "
            f"virtual dims must be at least max_bond_dim (#890, #897) -- "
            f"{hint}, or set num_imaginary_steps to a positive multiple of 4."
        )


def _refuse_fermionic_energy(hamiltonian_gate, initial_peps) -> None:
    """Refuse a fermionic energy that ``ipeps()`` would compute sign-free.

    The simple update of ``ipeps()`` is graded for fermionic tensors
    (``_graded_bond_update``), but its energy step makes the pair dense and
    runs the dense 2x2 CTM and ``compute_energy_ctm_2site``, which carry no
    fermionic signs.  So the energy is the hard-core-boson energy of the
    state, with no warning.  Measured on a D=2 t-V pair (80 SU steps,
    chi=12): -0.1322 against -0.2113 from the graded CTM at V=1, mu=2;
    +0.1546 against -0.2194 at V=0.  ``optimize_gs_ad`` refuses the same class
    (``_refuse_sign_free_fermionic``, #1059).
    """
    from tenax.algorithms._ctm_graded import is_fermionic

    sites = initial_peps if isinstance(initial_peps, tuple) else ()
    if not (is_fermionic(hamiltonian_gate) or any(is_fermionic(t) for t in sites)):
        return
    raise NotImplementedError(
        "ipeps() cannot compute the energy of a fermionic state: its CTM "
        "energy step makes the tensors dense, which drops the fermionic signs "
        "and gives the hard-core-boson energy. Use fpeps() for a fermionic "
        "ground state and its energy, or pass compute_energy=False to get the "
        "(graded) simple-update state and measure it with ctm_tensor_2site "
        "and compute_energy_ctm_tensor_2site."
    )


def ipeps(
    hamiltonian_gate: Tensor | jax.Array,
    initial_peps: tuple[Tensor, Tensor] | tuple[jax.Array, jax.Array] | None,
    config: iPEPSConfig,
    *,
    compute_energy: bool = True,
) -> tuple[
    float | None,
    tuple[Tensor, Tensor],
    tuple[CTMEnvironment, CTMEnvironment] | None,
]:
    """Run 2-site iPEPS simple update + CTM for a 2D quantum lattice model.

    Always uses the Tensor-protocol 2-site simple update path.  Raw JAX
    arrays are automatically wrapped as ``DenseTensor`` with trivial U(1)
    charges.

    Algorithm overview:

    1. Simple update (imaginary time evolution) -- before each bond step,
       re-derive the gauge of the four bonds (``gauge_fix``), apply
       ``exp(-dt * H_bond)`` on the bond and SVD-truncate to D.  No bond
       spectrum is stored between steps (:mod:`~tenax.algorithms.ipeps_su`,
       #869).  ``config.su_engine="legacy"`` runs the deprecated engine of
       0.9.x, which stores two spectra; fermionic states always run on it,
       since the new one has no fermionic grading.
    2. CTM environments of the pair -- the 2x2 recipe of
       :func:`ctm_tensor_2site`, with ``config.ctm``'s ``chi``, ``max_iter``,
       ``conv_tol``, ``renormalize`` and ``min_iter``.
    3. Energy per site -- half the sum of the four bond energies of the cell.

    Until 0.9.3 steps 2-3 used a legacy 2-site CTM whose two environments did
    not share a basis, so the energy moved with the bond gauge of the pair,
    and summed only the two bonds that start on ``A``.

    Args:
        hamiltonian_gate: The 2-site Hamiltonian as a 4-leg tensor of shape
                          ``(d, d, d, d)`` representing H on a bond.
        initial_peps:     Tuple ``(A, B)`` of site tensors (Tensor or raw
                          JAX arrays), evolved as given, or ``None`` for the
                          Neel-like product state: the lowest-energy pair of
                          physical basis states that the bond Hamiltonian
                          can move, plus about 1e-2 of every other physical
                          state (independent on A and B),
                          index 0 on every virtual leg (see ``_neel_pair``);
                          a random pair under ``su_engine="legacy"``.
        config:           iPEPSConfig.
        compute_energy:   When ``False``, return right after simple update:
                          ``(None, (A, B), None)``.  The state never depends
                          on the CTM -- steps 2-3 exist only to measure it --
                          so callers that want the simple-update state alone
                          (fixture builders, warm starts) skip the
                          measurement instead of paying for an environment
                          they discard and being warned about a number they
                          never read (#937).

    Returns:
        ``(energy_per_site, (A, B), (env_A, env_B))``, or
        ``(None, (A, B), None)`` with ``compute_energy=False``.  ``env_A`` and
        ``env_B`` are raw-array ``CTMEnvironment`` named tuples, each field with
        its legs in the order ``CTMTensorEnv`` documents.

    Raises:
        TypeError: If ``initial_peps`` is neither a tuple nor ``None``.
        NotImplementedError: With ``compute_energy=True``, if the gate or a
            site of ``initial_peps`` is fermionic: the energy step is dense and
            would drop the fermionic signs.  Use :func:`fpeps`, or pass
            ``compute_energy=False`` (the simple update is graded).
        ValueError: If a site of ``initial_peps`` has virtual bonds other than
            ``config.max_bond_dim`` and ``num_imaginary_steps`` is not a
            positive multiple of 4 (on the legacy engine: unless
            ``su_independent_bond_lambdas=True``), #890.
            Also on CPU with ``compute_energy=True``, before the simple
            update, if the largest array of the energy step,
            max(D^8 d^2, chi^2 D^6, chi^2 D^2 d^2, d^4) entries for
            ``chi = config.ctm.chi`` and ``D = config.max_bond_dim``, has
            2**31 entries or more (#1193).  Use a smaller chi or D, or a GPU;
            or pass ``compute_energy=False``, which returns the simple-update
            state with no CTM, no energy and no size check.
    """
    if initial_peps is not None and not isinstance(initial_peps, tuple):
        raise TypeError(
            f"ipeps() requires initial_peps to be a tuple of two tensors "
            f"or None, got {type(initial_peps).__name__}"
        )
    if compute_energy:
        _refuse_fermionic_energy(hamiltonian_gate, initial_peps)

    # Convert gate to dense JAX array for CTM energy evaluation
    gate_dense = (
        hamiltonian_gate.todense()
        if isinstance(hamiltonian_gate, Tensor)
        else jnp.array(hamiltonian_gate)
    )
    d = gate_dense.shape[0]
    D = config.max_bond_dim

    # Initialize A and B tensors — default is random
    if initial_peps is not None:
        A_raw, B_raw = initial_peps
        A = A_raw if isinstance(A_raw, Tensor) else _wrap_as_dense_tensor(A_raw)
        B = B_raw if isinstance(B_raw, Tensor) else _wrap_as_dense_tensor(B_raw)
    legacy = _runs_legacy_engine(hamiltonian_gate, initial_peps, config)
    if initial_peps is not None:
        # Re-dimensioning a supplied state needs whole cycles on the rewrite
        # and independent spectra on the legacy engine; otherwise validate the
        # bonds up front rather than fail deep in the sweep (#890).
        steps = config.num_imaginary_steps
        can_resize = (
            config.su_independent_bond_lambdas
            if legacy
            else (
                steps > 0
                and steps % 4 == 0
                and _bonds_can_reach(A, D)
                and _bonds_can_reach(B, D)
            )
        )
        if not can_resize:
            _validate_initial_bond_dim(A, "A", D)
            _validate_initial_bond_dim(B, "B", D)
    elif not legacy:
        A, B = _neel_pair(D, gate_dense)
    else:
        key_A, key_B = jax.random.split(jax.random.PRNGKey(0))
        A_data = jax.random.normal(key_A, (D, D, D, D, d))
        B_data = jax.random.normal(key_B, (D, D, D, D, d))
        A = _wrap_as_dense_tensor(A_data)
        B = _wrap_as_dense_tensor(B_data)

    # On CPU the energy step refuses a contraction of 2**31 entries or more
    # (#1193).  Its largest array follows from chi, D and d, so refuse here,
    # before the simple update, and not after the whole run.  The run goes
    # where a committed site or gate is, so the platform test reads all three.
    if compute_energy and _einsum_compat._on_cpu((A, B, hamiltonian_gate)):
        chi = config.ctm.chi
        size = _raw_rdm_peak_entries(chi, D, d)
        if size >= _einsum_compat._CPU_SIZE_LIMIT:
            raise ValueError(
                f"ipeps(): at chi={chi}, D={D} and d={d}, the largest array of "
                f"the energy step has {size:,d} entries, 2**31 or more.  XLA on "
                "CPU returns zeros, and raises no error, when it transposes "
                "some arrays this large (#1193), so the energy step refuses "
                "it.  Use a smaller chi or D, or a GPU; or pass "
                "compute_energy=False to get the simple-update state alone."
            )

    # Normalize
    norm_A = float(A.norm())
    if norm_A > EPS:
        A = A * (1.0 / norm_A)
    norm_B = float(B.norm())
    if norm_B > EPS:
        B = B * (1.0 / norm_B)

    # Build Trotter gate via Tensor protocol
    gate = _make_trotter_gate_tensor(hamiltonian_gate, config.dt, site_tensor=A)

    if not legacy:
        # The rewrite (#869): no stored spectrum, a fresh gauge per bond step,
        # and the pair in absorbed form -- the form this function returns.
        # The default start is the Neel product state (_neel_pair); a supplied
        # pair is evolved as given, so a warm start keeps its state.
        state = _SUState.from_pair(A, B)
        state = _su_evolve(state, gate, D, config.num_imaginary_steps)
        A, B = state.A, state.B
    else:
        A, B = _legacy_simple_update(A, B, gate, D, config)

    # The state is complete here; the CTM below exists only to measure it.
    if not compute_energy:
        return None, (A, B), None

    return _measure_pair(A, B, gate_dense, d, config)


#: Scale of the other physical states in the default start (``_neel_pair``).
_NEEL_PERTURBATION = 1e-2
#: Seed of the default start's perturbation, so the start is deterministic.
_NEEL_SEED = 0

#: Relative size of the generic perturbation on an SU-derived AD start
#: (``_perturb_su_start``).
_SU_START_PERTURBATION = 1e-3
#: Seed of that perturbation, so the AD start is deterministic.
_SU_START_SEED = 1314


def _perturb_su_start(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    """Add a small generic perturbation to the site tensors of an SU start.

    From the Neel start of ``_neel_pair`` the simple update keeps the
    structure of a conserved charge: on the Heisenberg gate the D=2 state
    has 84% of its entries below 1e-2 of the largest.  From the first L-BFGS
    step on, the dense CTM of ``optimize_gs_ad`` then did not converge at
    chi = 6 to 12, where it converged from the random legacy start (#1314).
    The cause is not known (#1317); this perturbation is a workaround, and it
    does not cure chi = 16.

    Each ``DenseTensor`` gets Gaussian noise of norm about
    ``_SU_START_PERTURBATION`` (1e-3) times its own norm, from a fixed seed,
    independent for each tensor.  The dtype does not change.  Any other
    tensor type is returned as it is: its block structure is the point.
    """
    rng = np.random.default_rng(_SU_START_SEED)
    out = []
    for T in tensors:
        if not isinstance(T, DenseTensor):
            out.append(T)
            continue
        data = np.asarray(T.todense())
        noise = rng.standard_normal(data.shape)
        if np.iscomplexobj(data):
            noise = noise + 1j * rng.standard_normal(data.shape)
        noise *= _SU_START_PERTURBATION * np.linalg.norm(data) / np.linalg.norm(noise)
        out.append(
            DenseTensor(jnp.asarray((data + noise).astype(data.dtype)), T.indices)
        )
    return tuple(out)


def _neel_pair(D: int, gate_dense: jax.Array) -> tuple[DenseTensor, DenseTensor]:
    """The default start of the rewrite engine: a Neel-like product state.

    ``A`` is mostly physical basis state ``a`` and ``B`` mostly state ``b``,
    with index 0 on every virtual leg, at bond dimension ``D``.  Each other
    physical state has an amplitude of magnitude 0.5 to 1.5 times
    ``_NEEL_PERTURBATION`` (1e-2) and a random sign, drawn **independently for
    A and B** from a fixed seed.

    ``(a, b)`` is the product of basis states with the lowest bond energy
    ``<ab|H|ab>`` (the first one, on a tie) **among those the bond Hamiltonian
    can move**, i.e. ``|ab>`` is not an exact eigenvector of ``H``.  Only if no
    such pair exists (a diagonal ``H``, where the classical minimum is exact)
    is the minimum taken over all pairs.

    - On ``heisenberg_gate()`` this is ``(0, d - 1)``: up and down.
    - On a sublattice-rotated gate (``sublattice_rotate_gate``, which the
      1-site optimizers pass) it is ``(0, 0)``, the same physical Neel state
      in that frame.  A fixed ``(0, d - 1)`` there is the ferromagnet, an exact
      eigenstate: measured, E = +0.500000 after 200 steps.
    - On ``xxz_gate(delta)`` with ``delta <= 0`` the fully polarised pair has
      the lowest (or a tied) diagonal energy, but it is an exact eigenstate of
      every bond gate, so imaginary time never leaves it (measured: E = 0 at
      ``delta=0``, -0.25 at ``delta=-0.5``; #1314 review).  It is excluded.

    The perturbation gives the start an overlap with every sector of a
    conserved quantity, e.g. total ``S^z``, so the evolution is not trapped in
    the sector of ``(a, b)`` when the ground state lies in another one (the
    ferromagnetic ``xxz_gate(delta < -1)``).  It is independent on the two
    sublattices so that the start breaks the A <-> B symmetry: with the same
    perturbation on both, a tie that picks ``a == b`` (X-basis Ising,
    ``H = X (x) X``) starts A = B, and at ``D=1`` the truncation keeps that
    symmetric state, E = 0 against the exact -2 (#1314 review).  A sign flip
    between the sublattices would only move the trap, to ``H = -X (x) X``.

    Not a random pair: from a maximally random pair the rewrite collapses at
    ``D >= 4`` to a Neel state times a virtual loop that the gauge cannot
    remove (E = -0.5 on the Heisenberg model, #869).  Not a random product
    state either: it is far from the ground state, and a short run (the
    default ``num_imaginary_steps=100`` at ``dt=0.01``) ends far from it.
    """
    d = gate_dense.shape[0]
    H = np.asarray(gate_dense).reshape(d * d, d * d)
    diag = np.real(np.diagonal(H))
    off = np.linalg.norm(H - np.diag(np.diagonal(H)), axis=0)
    movable = off > 1e-12 * max(float(np.max(np.abs(H))), 1e-300)
    candidates = np.flatnonzero(movable) if movable.any() else np.arange(d * d)
    a, b = divmod(int(candidates[np.argmin(diag[candidates])]), d)

    rng = np.random.default_rng(_NEEL_SEED)

    def site(k: int) -> DenseTensor:
        mag = _NEEL_PERTURBATION * rng.uniform(0.5, 1.5, size=d)
        phys = mag * rng.choice([-1.0, 1.0], size=d)
        phys[k] = 1.0
        t = jnp.zeros((D, D, D, D, d)).at[0, 0, 0, 0, :].set(jnp.asarray(phys))
        return _wrap_as_dense_tensor(t)

    return site(a), site(b)


def _bonds_can_reach(t: Tensor, D: int) -> bool:
    """``True`` if every bond SVD of a first cycle can give ``D`` values.

    A bond step splits the pair across one bond, and the SVD has at most
    ``d * (product of the site's other three virtual dims)`` values on each
    side.  A pair grown from small bonds (D=1 with ``d=2`` to ``max_D=3``)
    cannot reach ``max_D`` on its first bond, and ``_su_evolve`` would raise
    at step 0 (#1314 review).  Read from the starting dims; later steps of the
    cycle only see more.
    """
    labels = t.labels()
    dims = {leg: int(t.indices[labels.index(leg)].dim) for leg in ("u", "d", "l", "r")}
    d = int(t.indices[labels.index("phys")].dim)
    return all(
        d * math.prod(v for k, v in dims.items() if k != leg) >= D for leg in dims
    )


def _runs_legacy_engine(hamiltonian_gate, initial_peps, config: iPEPSConfig) -> bool:
    """``True`` if ``ipeps()`` runs the legacy simple update.

    That is when ``config.su_engine == "legacy"`` (deprecated), and always for
    a fermionic gate or site: the rewrite has no fermionic grading, and the
    legacy engine's bond update is graded (``_graded_bond_update``).
    """
    if config.su_engine == "legacy":
        return True
    from tenax.algorithms._ctm_graded import is_fermionic

    sites = initial_peps if isinstance(initial_peps, tuple) else ()
    return is_fermionic(hamiltonian_gate) or any(is_fermionic(t) for t in sites)


def _legacy_simple_update(A, B, gate, D: int, config: iPEPSConfig):
    """The legacy (0.9.x) simple update: stored spectra, Vidal form."""

    # Simple update iterations — cycle through all FOUR bonds of the
    # checkerboard unit cell, tracking a separate Schmidt spectrum for each.
    #
    # Evolving only (A.r<->B.l) and (A.d<->B.u) leaves (B.r<->A.l) and
    # (B.d<->A.u) untouched: A is then always the left/top site of every gate,
    # so it only ever picks up bond weight on its r/d legs and half the lattice
    # bonds end up with none at all.  That state is spuriously dimerized and its
    # 1-site RDM is indefinite (#667).
    #
    # Storing one horizontal and one vertical spectrum for the four bonds is
    # the separate defect #851: phases 0 and 2 wrote the same slot, so
    # ``num_imaginary_steps % 4`` decided whether the AB or the BA bond's gauge
    # was stamped onto the whole lattice.
    A, B, lambdas = _simple_update_checkerboard_sweep(
        A,
        B,
        gate,
        D,
        config.num_imaginary_steps,
        independent_bonds=config.su_independent_bond_lambdas,
    )

    # The sweep keeps the state in Vidal form; the CTM contracts the physical
    # (symmetric-gauge) tensor, with each leg's own sqrt(lambda).
    A, B = _to_physical_pair(A, B, lambdas)

    return A, B


def _measure_pair(A, B, gate_dense, d: int, config: iPEPSConfig):
    """CTM environments and energy per site of the returned pair."""
    # CTM environments (uses dense arrays): the 2x2 recipe of ctm_tensor_2site,
    # as raw CTMEnvironments in the leg order compute_energy_ctm_2site
    # contracts.  The legacy 2-site sweep it replaced in 0.9.3 gave energies
    # that moved with the bond gauge (tests/test_ipeps_2site_energy.py).
    A_dense = A.todense()
    B_dense = B.todense()
    env_A, env_B, ctm_info, ctm_detail = _ctm_2site_via_2x2(
        A_dense, B_dense, config.ctm, return_meta=True, _return_detail=True
    )

    # #839: this return signature has no slot for convergence status, and the
    # energy below is computed from the environment either way -- so an
    # environment that merely ran out of sweeps used to be indistinguishable
    # from a converged one.  Warn rather than raise: a non-converged CTM is a
    # normal intermediate state during simple update (short imaginary time, a
    # deliberately small max_iter), and raising would break every such caller.
    # Same policy as ``check_ctm_env`` for a collapsed environment (#747).
    if not bool(ctm_info.converged):
        diff = float(ctm_info.diff)
        if math.isinf(diff) and ctm_info.n_iter >= 2:
            # #898: every sweep after the first compares the corner spectra,
            # and the helper runs no hold test and no QR warm-up, so an
            # infinite criterion here means a compared spectrum could not show
            # change: rank <= 1 below what the state can reach, or zero or
            # non-finite.  Whether more sweeps can help differs per corner,
            # and only the loop knows which corners recovered, which are
            # broken, and whether chi=1 forces rank 1: quote its diagnosis.
            advice = (
                f". The CTM loop reports (A is site (0, 0), B is site "
                f"(1, 0)): {ctm_detail}"
            )
        else:
            advice = (
                " and may not be a converged value -- it can move with "
                "max_iter. Raise max_iter, or measure the returned pair with "
                "ctm_tensor_2site(A, B, chi, ...), which warns with the loop's "
                "own diagnosis (strict=True raises instead)."
            )
        warnings.warn(
            f"CTM did not converge in ipeps(): ran the full "
            f"max_iter={config.ctm.max_iter} sweeps at chi={config.ctm.chi} "
            f"without reaching conv_tol={config.ctm.conv_tol:g} (final "
            f"criterion {diff:.3g}). The returned energy is computed from that "
            f"environment{advice}",
            UserWarning,
            stacklevel=3,
        )

    # Compute energy
    energy = compute_energy_ctm_2site(A_dense, B_dense, env_A, env_B, gate_dense, d)

    return float(energy), (A, B), (env_A, env_B)
