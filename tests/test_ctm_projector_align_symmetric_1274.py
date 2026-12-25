"""#1274: a bosonic SymmetricTensor env with exact corner pairs is aligned.

The fixture is a D=3 U(1)-Sz simple-update Heisenberg pair relabelled to Z2
(charge q mod 2).  After simple update every leg's U(1) charges have one
parity ({0, +-2} or {+-1}), so each Z2 leg is one sector and the two exact
corner pairs lie inside one charge block, where the projector SVD can rotate
them.  (On the U(1) original each pair is split across the +q and -q
blocks, and the plain loop already converges: 18 sweeps.)
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import tenax.algorithms._ctm_tensor_convergence as tc  # noqa: E402
from tenax import iPEPSConfig  # noqa: E402
from tenax.algorithms._ctm_projector_align import (  # noqa: E402
    bosonic_envs,
    has_exact_pair,
)
from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge  # noqa: E402
from tenax.algorithms._ctm_tensor_convergence import (  # noqa: E402
    CHECKERBOARD_NEIGHBORS,
)
from tenax.algorithms.ipeps import (  # noqa: E402
    heisenberg_gate_u1sz,
    heisenberg_u1sz_init_pair,
    ipeps,
)
from tenax.core.index import TensorIndex  # noqa: E402
from tenax.core.symmetry import ZnSymmetry  # noqa: E402
from tenax.core.tensor import SymmetricTensor  # noqa: E402

CHI = 8


def _to_z2(T):
    z2 = ZnSymmetry(2)
    idx = tuple(
        TensorIndex.from_charges(
            z2, (np.asarray(i.charges) % 2).astype(np.int32), i.flow, label=i.label
        )
        for i in T.indices
    )
    # todense() is licensed: a D=3 site tensor has 162 entries (CLAUDE.md).
    return SymmetricTensor.from_dense(T.todense(), idx)


@pytest.fixture(scope="module")
def z2_pair():
    cfg = iPEPSConfig(max_bond_dim=3, num_imaginary_steps=100, dt=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(
            heisenberg_gate_u1sz(),
            heisenberg_u1sz_init_pair(D=3, key=jax.random.PRNGKey(0)),
            cfg,
            compute_energy=False,
        )
    return {
        (0, 0): _to_z2(A * (1.0 / A.norm())),
        (1, 0): _to_z2(B * (1.0 / B.norm())),
    }


def _converge(sites, max_iter):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return python_loop_ctm_converge(
            sites,
            CHECKERBOARD_NEIGHBORS,
            chi=CHI,
            max_iter=max_iter,
            conv_tol=1e-12,
            conv_method="elementwise",
            forward_gauge="bond_phase",
            plateau_patience=None,
        )


@pytest.fixture(scope="module")
def aligned(z2_pair):
    return _converge(z2_pair, 100)


def test_the_exact_pairs_lie_inside_one_charge_block(aligned):
    """Regime: without an in-block pair this file tests nothing."""
    envs, _info = aligned
    assert bosonic_envs(envs)
    assert bool(has_exact_pair(envs))
    for c, e in envs.items():
        C = e.C1
        assert isinstance(C, SymmetricTensor)
        smax = np.linalg.svd(np.asarray(C.todense()), compute_uv=False)[0]
        in_block = 0
        for blk in C.blocks.values():
            s = np.linalg.svd(np.asarray(blk), compute_uv=False) / smax
            in_block += int(np.sum((s[:-1] - s[1:] < 1e-9) & (s[1:] > 1e-8)))
        assert in_block >= 1, c


def test_the_aligned_sweep_converges_elementwise(aligned):
    _envs, info = aligned
    # Measured: 18 sweeps, 3.7e-13.
    assert info.converged, info


def test_the_plain_sweep_does_not(z2_pair, monkeypatch):
    """The gate before #1274 (dense envs only): no alignment here."""
    import tenax.algorithms._ctm_python_loop as pl

    # The fixture's run compiled the step with the gate open; a new trace
    # must see the patched gate.
    monkeypatch.setattr(tc, "bosonic_envs", lambda envs: False)
    monkeypatch.setattr(pl, "_JIT_STEP_CACHE", {})
    jax.clear_caches()
    _envs, info = _converge(z2_pair, 100)
    # Measured: still 0.35 after 300 sweeps.
    assert not info.converged, info
    assert info.sv_diff > 1e-6, info
