"""#1306 defect 1: the implicit-AD forward adapts the chi layout on a cold start.

``_sigma_gauged_ctm_converge`` (the forward of ``ctm_energy_implicit``) ran
only jitted sweeps, so a cold start kept the cold-init chi tiling, which its
own probe rejected.  #1098 had fixed this in ``python_loop_ctm_converge``
only.  The fixture is the #1098 one (D=2 XXZ Delta=0.3, 2-site simple
update).  Measured before the fix, symmetric minus dense energy: 8.30e-5
(Z2, chi=8) and 6.64e-6 (U(1)-Sz, chi=6).

A warm start keeps its layout (rulings R21/R23 of #1098: within one
optimizer step the layout is frozen), and dense input runs no eager sweep.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

import tenax.algorithms._ctm_python_loop as cpl
from tenax import CTMConfig, ipeps, iPEPSConfig
from tenax.algorithms._ctm_energy_ad import _sigma_gauged_ctm_converge
from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor_2site
from tenax.algorithms.ipeps import heisenberg_u1sz_init_pair, xxz_gate
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import ZnSymmetry
from tenax.core.tensor import DenseTensor, SymmetricTensor

jax.config.update("jax_enable_x64", True)

D = 2
GATE = xxz_gate(0.3)
CHI = {"u1": 6, "z2": 8}


def _z2_init_pair(key):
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


@pytest.fixture(scope="module", params=["z2", "u1"])
def case(request):
    init = {
        "u1": lambda k: heisenberg_u1sz_init_pair(D, k),
        "z2": _z2_init_pair,
    }[request.param]
    A0, B0 = init(jax.random.PRNGKey(0))
    su = iPEPSConfig(
        max_bond_dim=D, num_imaginary_steps=200, dt=0.05, ctm=CTMConfig(chi=8)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(GATE, (A0, B0), su, compute_energy=False)
    A = A * (1.0 / (A.norm() + 1e-10))
    B = B * (1.0 / (B.norm() + 1e-10))
    return request.param, A, B


def _converge(A, B, chi, env_init=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        envs, _, info = _sigma_gauged_ctm_converge(
            {(0, 0): A, (1, 0): B},
            CHECKERBOARD_NEIGHBORS,
            chi=chi,
            max_iter=600,
            conv_tol=1e-11,
            projector_method="svd",
            renormalize=True,
            projector_backward="auto",
            qr_warmup_steps=3,
            env_init=env_init,
            forward_gauge="bond_phase",
            conv_method="elementwise",
            min_iter=4,
            return_info=True,
            **kw,
        )
    return envs, info


def _energy(A, B, envs):
    g = GATE.todense()
    return float(
        compute_energy_ctm_tensor_2site(A, B, envs[(0, 0)], envs[(1, 0)], g, 2)
    )


def _dense(t):
    return DenseTensor(t.todense(), t.indices)


def _count_eager(monkeypatch):
    calls = []
    real = cpl._eager_ctm_sweep

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(cpl, "_eager_ctm_sweep", spy)
    return calls


def test_a_cold_implicit_forward_matches_the_dense_energy(case, monkeypatch):
    name, A, B = case
    chi = CHI[name]
    Ad, Bd = _dense(A), _dense(B)
    envs_d, info_d = _converge(Ad, Bd, chi)
    assert info_d.converged, (name, info_d)
    e_dense = _energy(Ad, Bd, envs_d)

    eager = _count_eager(monkeypatch)
    envs, info = _converge(A, B, chi)
    assert info.converged, (name, info)
    assert info.layout_certified, (name, info)
    assert len(eager) > 0, name  # the cold start ran the layout phase
    err = abs(_energy(A, B, envs) - e_dense)
    # Before the fix: 8.3e-5 (z2) and 6.6e-6 (u1).
    assert err < 1e-9, (name, err)


def test_a_warm_implicit_forward_keeps_its_layout(case, monkeypatch):
    # A warm start in the cold-init tiling (the pre-#1306 output) is not
    # re-laid: within one optimizer step the layout is frozen (R21/R23).
    name, A, B = case
    chi = CHI[name]
    envs, _ = _converge(A, B, chi, eager_layout_sweeps=0)
    cold = cpl._cold_init_layout({(0, 0): A, (1, 0): B}, chi)
    assert cpl._chi_layout(envs) == cold, name  # the regime
    eager = _count_eager(monkeypatch)
    envs2, info = _converge(A, B, chi, env_init=envs)
    assert info.converged, (name, info)
    assert eager == [], name
    assert cpl._chi_layout(envs2) == cold, name


def test_a_dense_implicit_forward_runs_no_eager_sweep(case, monkeypatch):
    name, A, B = case
    eager = _count_eager(monkeypatch)
    _converge(_dense(A), _dense(B), CHI[name])
    assert eager == []


def test_a_capped_layout_phase_is_reported_uncertified(case):
    # One eager sweep cannot settle the layout from the cold tiling: the
    # forward's info must say so (the field defaults to True).
    name, A, B = case
    _, info = _converge(A, B, CHI[name], eager_layout_sweeps=1)
    assert not info.layout_certified, name
